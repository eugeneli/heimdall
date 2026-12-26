"""Metal kernels for the ReCaVSR engine on Apple Silicon, compiled at run time through torch.mps.compile_shader (no Xcode).

KV layout everywhere: [slot, head, token, dim], half. A slot is one latent frame ("plane") of H*W tokens. Keys are stored
fully rotated: RoPE only depends on position differences, so rotating every plane once by its absolute frame number gives
the same attention as the reference's rolling window, and nothing is rotated again when the window moves.

compile_shader passes Python ints as int64: small int tables go through ints()."""
import functools

import torch, torch.nn.functional as F

LOG2E = 1.4426950408889634

_ATTN = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#define TD (D / 8)
#define U _Pragma("clang loop unroll(full)")
typedef simdgroup_matrix<half, 8, 8> hm;
typedef simdgroup_matrix<float, 8, 8> am;
typedef float2 a2;
inline int2 span_of(int q, int w, int n, int clamped) {          // [first, last) key coordinate a query sees
    int a = q - w / 2;
    if (clamped) { a = clamp(a, 0, n - w); return int2(a, a + w); }
    return int2(max(a, 0), min(a + w, n));
}
// One threadgroup = one simdgroup = one head, QB query frames x TR rows x TC columns (8 queries). Keys and values are read as 8x8 blocks
// straight from device memory (8 keys along a row): no threadgroup memory, no barriers, 1.8x the speed of the version with
// shared key tiles on an M2 Pro. The softmax runs over the blocks as they come (running max, earlier sums rescaled).
kernel void window_attention(
    device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
    device half* O [[buffer(3)]], device const int* slots [[buffer(4)]], device const int* a_ [[buffer(5)]], constant float& scale [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]])
{
    const int H = a_[0], W = a_[1], planes = a_[2], gqa = a_[3], wh = a_[4], ww = a_[5], clamped = a_[6];
    const int span = H * W, head = tid.y, kvh = head / gqa, TX = (W + TC - 1) / TC;
    const int y0 = tid.x / TX * TR, x0 = tid.x % TX * TC, t0 = tid.z * QB;
    const short qd = lane / 4, fr = (qd & 4) + ((lane / 2) % 4), fc = (qd & 2) * 2 + (lane % 2) * 2;
    const int qy = y0 + fr / TC, qx = x0 + fr % TC;
    const bool good = qy < H && qx < W;
    const int2 sy = span_of(min(qy, H - 1), wh, H, clamped), sx = span_of(min(qx, W - 1), ww, W, clamped);
    const int by = span_of(y0, wh, H, clamped).x, ey = span_of(min(y0 + TR - 1, H - 1), wh, H, clamped).y;
    const int bx = span_of(x0, ww, W, clamped).x, ex = span_of(min(x0 + TC - 1, W - 1), ww, W, clamped).y;
    hm q[QB][TD]; am acc[QB][TD]; float maxi[QB], den[QB];
    U for (int j = 0; j < QB; j++) {
        device const half* src = Q + ((size_t(t0 + j) * a_[7] + head) * span + (good ? qy * W + qx : 0)) * D + fc;
        U for (int d = 0; d < TD; d++) {
            reinterpret_cast<thread half2&>(q[j][d].thread_elements()) = good ? half2(src[d * 8], src[d * 8 + 1]) : half2(0);
            acc[j][d] = am(0);
        }
        maxi[j] = -1e30f; den[j] = 0;
    }
    for (int p = 0; p < planes; p++) {
        device const half* Kp = K + (size_t(slots[p]) * a_[8] + kvh) * span * D;
        device const half* Vp = V + (size_t(slots[p]) * a_[8] + kvh) * span * D;
        for (int ky = by; ky < ey; ky++) {
            const bool oky = ky >= sy.x && ky < sy.y;
            for (int xs = bx; xs < ex; xs += 8 * KB) {               // KB x 8 keys; the last run slides back inside the row, repeats masked
                const int xa = min(xs, W - 8 * KB);
                const int at = (ky * W + xa) * D;
                bool2 ok[KB];
                U for (int b = 0; b < KB; b++) {
                    const int2 kx = xa + b * 8 + fc + int2(0, 1);
                    ok[b] = oky & (kx >= max(sx.x, xs)) & (kx < sx.y);
                }
                am S[QB][KB];
                U for (int j = 0; j < QB; j++) U for (int b = 0; b < KB; b++) S[j][b] = am(0);
                U for (int d = 0; d < TD; d++) U for (int b = 0; b < KB; b++) {
                    hm k; simdgroup_load(k, Kp + at + b * 8 * D + d * 8, D, ulong2(0, 0), true);
                    U for (int j = 0; j < QB; j++) simdgroup_multiply_accumulate(S[j][b], q[j][d], k, S[j][b]);
                }
                hm pr[QB][KB]; float corr[QB];
                U for (int j = 0; j < QB; j++) {
                    float2 s[KB]; float m = -1e30f, sum = 0;
                    U for (int b = 0; b < KB; b++) {
                        s[b] = select(float2(-1e30f), reinterpret_cast<thread float2&>(S[j][b].thread_elements()) * scale, ok[b]);
                        m = max(m, max(s[b].x, s[b].y));
                    }
                    m = max(m, simd_shuffle_xor(m, ushort(1))); m = max(m, simd_shuffle_xor(m, ushort(8)));
                    const float nm = max(maxi[j], m), c = fast::exp2(maxi[j] - nm);
                    maxi[j] = nm; corr[j] = c;
                    U for (int b = 0; b < KB; b++) {
                        const float2 e = select(float2(0), fast::exp2(s[b] - nm), ok[b]);
                        sum += e.x + e.y;
                        reinterpret_cast<thread half2&>(pr[j][b].thread_elements()) = half2(e);
                    }
                    sum += simd_shuffle_xor(sum, ushort(1)); sum += simd_shuffle_xor(sum, ushort(8));
                    den[j] = den[j] * c + sum;
                }
#if LAZY
                bool same = true;
                U for (int j = 0; j < QB; j++) same = same && corr[j] == 1;
                if (!simd_all(same)) U for (int d = 0; d < TD; d++) U for (int j = 0; j < QB; j++) reinterpret_cast<thread a2&>(acc[j][d].thread_elements()) *= corr[j];
#else
                U for (int d = 0; d < TD; d++) U for (int j = 0; j < QB; j++) reinterpret_cast<thread a2&>(acc[j][d].thread_elements()) *= corr[j];
#endif
                U for (int d = 0; d < TD; d++) U for (int b = 0; b < KB; b++) {
                    hm v; simdgroup_load(v, Vp + at + b * 8 * D + d * 8, D);
                    U for (int j = 0; j < QB; j++) simdgroup_multiply_accumulate(acc[j][d], pr[j][b], v, acc[j][d]);
                }
            }
        }
    }
    if (good) U for (int j = 0; j < QB; j++) {
        device half* dst = O + ((size_t(t0 + j) * span + qy * W + qx) * a_[7] + head) * D + fc;
        const float r = 1.0f / max(den[j], 1e-20f);
        U for (int d = 0; d < TD; d++) {
            const float2 e = float2(reinterpret_cast<thread a2&>(acc[j][d].thread_elements())) * r;
            dst[d * 8] = half(e.x); dst[d * 8 + 1] = half(e.y);
        }
    }
}
"""

# Per-token kernels: one simdgroup per token (row), 4 channels per thread and step. All sums in fp32.
_ROWS = r"""
#include <metal_stdlib>
using namespace metal;
#define ROW uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]
#define EACH for (int i = lane; i < C / 4; i += 32)

inline float2 mean_rstd(device const float4* x, ushort lane) {                   // LayerNorm statistics
    float s = 0, v = 0;
    EACH s += dot(x[i], float4(1));
    s = simd_sum(s) / C;
    EACH { const float4 e = x[i] - s; v += dot(e, e); }
    return float2(s, rsqrt(simd_sum(v) / C + 1e-6f));
}

// y = LayerNorm(x) * scale1 + shift  (scale1 = 1 + scale)
kernel void adaln(device const float4* X [[buffer(0)]], device half4* Y [[buffer(1)]], device const float4* scale1 [[buffer(2)]],
                  device const float4* shift [[buffer(3)]], ROW) {
    device const float4* x = X + size_t(row) * (C / 4);
    const float2 m = mean_rstd(x, lane);
    device half4* y = Y + size_t(row) * (C / 4);
    EACH y[i] = half4((x[i] - m.x) * m.y * scale1[i] + shift[i]);
}

// x += out * gate, then adaln of the new x: the residual and the next layer's norm in one pass
kernel void residual_adaln(device float4* X [[buffer(0)]], device half4* Y [[buffer(1)]], device const float4* scale1 [[buffer(2)]],
                           device const float4* shift [[buffer(3)]], device const half4* out [[buffer(4)]], device const float4* gate [[buffer(5)]], ROW) {
    device float4* x = X + size_t(row) * (C / 4);
    device const half4* o = out + size_t(row) * (C / 4);
    float s = 0, v = 0;
    EACH { const float4 e = x[i] + float4(o[i]) * gate[i]; x[i] = e; s += dot(e, float4(1)); }
    s = simd_sum(s) / C;
    EACH { const float4 e = x[i] - s; v += dot(e, e); }
    const float r = rsqrt(simd_sum(v) / C + 1e-6f);
    device half4* y = Y + size_t(row) * (C / 4);
    EACH y[i] = half4((x[i] - s) * r * scale1[i] + shift[i]);
}

// x += the first C of `stride` channels of T (if stride); y = x in half precision, for the Neural Engine
kernel void handover(device float4* X [[buffer(0)]], device half4* Y [[buffer(1)]], device const half4* T [[buffer(2)]], constant int& stride [[buffer(3)]], ROW) {
    const size_t r = size_t(row) * (C / 4), t = size_t(row) * (stride / 4);
    if (stride) EACH { const float4 e = X[r + i] + float4(T[t + i]); X[r + i] = e; Y[r + i] = half4(e); }
    else EACH Y[r + i] = half4(X[r + i]);
}
kernel void add(device float4* X [[buffer(0)]], device const half4* T [[buffer(1)]], constant int& stride [[buffer(2)]], ROW) {
    const size_t r = size_t(row) * (C / 4), t = size_t(row) * (stride / 4);
    EACH X[r + i] += float4(T[t + i]);
}

// y = RMSNorm(x) * weight, optionally silu
template <typename T> inline void rms(device const vec<T, 4>* x, device half4* y, device const float4* w, float eps, bool silu, ushort lane) {
    float s = 0;
    EACH { const float4 e = float4(x[i]); s += dot(e, e); }
    const float r = rsqrt(simd_sum(s) / C + eps);
    EACH { float4 e = float4(x[i]) * r * w[i]; if (silu) e = e / (1 + exp(-e)); y[i] = half4(e); }
}
kernel void rms_f(device const float4* X [[buffer(0)]], device half4* Y [[buffer(1)]], device const float4* w [[buffer(2)]], constant float& eps [[buffer(3)]], ROW) {
    rms<float>(X + size_t(row) * (C / 4), Y + size_t(row) * (C / 4), w, eps, false, lane);
}
kernel void rms_h(device const half4* X [[buffer(0)]], device half4* Y [[buffer(1)]], device const float4* w [[buffer(2)]], constant float& eps [[buffer(3)]], ROW) {
    rms<half>(X + size_t(row) * (C / 4), Y + size_t(row) * (C / 4), w, eps, false, lane);
}
kernel void rms_silu(device const half4* X [[buffer(0)]], device half4* Y [[buffer(1)]], device const float4* w [[buffer(2)]], constant float& eps [[buffer(3)]], ROW) {
    rms<half>(X + size_t(row) * (C / 4), Y + size_t(row) * (C / 4), w, eps, true, lane);
}
"""

# One projection of the fused QKV output -> [slot, head, token, D]: RMSNorm (NORM 1: over all heads, 2: per head) and RoPE.
_HEADS = r"""
#include <metal_stdlib>
using namespace metal;
#define N2 (D / 64)                                                  // rotary pairs per thread
kernel void heads(device const half* X [[buffer(0)]], device half* Y [[buffer(1)]], device const float* w [[buffer(2)]],
                  device const float2* rt [[buffer(3)]], device const float2* rs [[buffer(4)]], device const int* slots [[buffer(5)]],
                  device const int* a_ [[buffer(6)]], constant float& eps [[buffer(7)]],
                  uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int span = a_[0], stride = a_[1], offset = a_[2];
    device const half2* x = (device const half2*)(X + size_t(row) * stride + offset);
    const int f = row / span, t = row % span, p0 = lane * N2;
    float r = 1;
#if NORM == 1
    float s = 0;
    for (int h = 0; h < HEADS; h++) for (int j = 0; j < N2; j++) { const float2 e = float2(x[h * (D / 2) + p0 + j]); s += dot(e, e); }
    r = rsqrt(simd_sum(s) / (HEADS * D) + eps);
#endif
    for (int h = 0; h < HEADS; h++) {
        float2 e[N2];
        for (int j = 0; j < N2; j++) e[j] = float2(x[h * (D / 2) + p0 + j]);
#if NORM == 2
        float s = 0;
        for (int j = 0; j < N2; j++) s += dot(e[j], e[j]);
        r = rsqrt(simd_sum(s) / D + eps);
#endif
        device half2* y = (device half2*)(Y + ((size_t(slots[f]) * HEADS + h) * span + t) * D);
        for (int j = 0; j < N2; j++) {
            const int p = p0 + j;
#if NORM == 1
            const int wi = h * D + 2 * p;
#else
            const int wi = 2 * p;
#endif
#if NORM
            e[j] *= r * float2(w[wi], w[wi + 1]);
#endif
#if ROPE
            const float2 cs = p < TP ? rt[f * TP + p] : rs[t * (D / 2 - TP) + p - TP];
            e[j] = float2(e[j].x * cs.x - e[j].y * cs.y, e[j].x * cs.y + e[j].y * cs.x);
#endif
            y[p] = half2(e[j]);
        }
    }
}
"""

_ELEM = r"""
#include <metal_stdlib>
using namespace metal;
kernel void gelu_tanh(device half4* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const float4 e = float4(x[i]);                                   // tanh of a large argument is NaN with fast math: clamp
    x[i] = half4(0.5f * e * (1 + tanh(clamp(0.7978845608028654f * (e + 0.044715f * e * e * e), -15.0f, 15.0f))));
}
// [rows, 2C] gate | up -> [rows, C] silu(gate) * up
kernel void swiglu(device const half4* x [[buffer(0)]], device half4* y [[buffer(1)]], device const int* c4 [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    device const half4* g = x + size_t(p.y) * 2 * c4[0] + p.x;
    const float4 e = float4(g[0]);
    y[size_t(p.y) * c4[0] + p.x] = half4(e / (1 + exp(-e)) * float4(g[c4[0]]));
}
"""


# The LQ projection's two convolutions (4 frames x 3x3, 1-pixel padding), channels last, with fewer multiplications: the input is turned into
# rows, each group of rows goes through one matrix product, the products are added up to the output.
#   stride 1: Winograd F(4x4, 3x3), 36 products per 16 outputs (plain 144, F(2x2) 64). The usual points 0, 1, -1, 2, -2 lose twice as many
#   bits in fp16 as 0, 3/4, -3/4, 3/2, -3/2.
#   stride 2: the odd and the even input rows (columns) are two separate problems, two taps on the odd ones and one on the even ones. Two
#   outputs of the two-tap filter a, b take 3 products: a(u0 - u1), (a + b)u1, b(u2 - u1). In 2D 25 products per 4 outputs instead of 36.
_CONV = r"""
#include <metal_stdlib>
using namespace metal;
inline float4 px(device const half4* X, int t, int y, int x, int H, int W, int C4, int c) {
    return y >= 0 && y < H && x >= 0 && x < W ? float4(X[((size_t(t) * H + y) * W + x) * C4 + c]) : float4(0);
}
template <typename T> inline void in6(thread const T* d, thread T* o) {        // rows of B^T for F(4, 3)
    const T a = d[4] - BA * d[2], b = d[3] - BA * d[1], e = d[4] - BB * d[2], f = d[3] - BB * d[1];
    o[0] = d[0] * BC + d[4] - (BA + BB) * d[2]; o[1] = a + P1 * b; o[2] = a - P1 * b; o[3] = e + P2 * f; o[4] = e - P2 * f; o[5] = d[1] * BC + d[5] - (BA + BB) * d[3];
}
// frames X [KT, H, W, C] -> V [36, tiles, KT * C]
kernel void in44(device const half4* X [[buffer(0)]], device half4* V [[buffer(1)]], device const int* a [[buffer(2)]], uint3 p [[thread_position_in_grid]]) {
    const int H = a[0], W = a[1], C4 = a[2], KT = a[3], TX = (W + 3) / 4, tiles = (H + 3) / 4 * TX, y0 = int(p.y) / TX * 4 - 1, x0 = int(p.y) % TX * 4 - 1;
    float4 e[6][6];
    for (int j = 0; j < 6; j++) { float4 d[6], o[6]; for (int i = 0; i < 6; i++) d[i] = px(X, p.z, y0 + i, x0 + j, H, W, C4, p.x); in6(d, o); for (int i = 0; i < 6; i++) e[i][j] = o[i]; }
    const size_t at = (size_t(p.y) * KT + p.z) * C4 + p.x, S = size_t(tiles) * KT * C4;
    for (int i = 0; i < 6; i++) { float4 o[6]; in6(e[i], o); for (int j = 0; j < 6; j++) V[(i * 6 + j) * S + at] = half4(o[j]); }
}
template <typename T> inline void out4(thread const T* m, thread T* o) {       // rows of A^T, the rows of G^T scaled to match
    const T s = m[1] + m[2], d = m[1] - m[2], u = m[3] + m[4], v = m[3] - m[4];
    o[0] = m[0] + s + u; o[1] = P1 * d + P2 * v; o[2] = P1 * P1 * s + P2 * P2 * u; o[3] = P1 * P1 * P1 * d + P2 * P2 * P2 * v + m[5];
}
// M [36, tiles, C] -> Y [H, W, C] + bias
kernel void out44(device const half4* M [[buffer(0)]], device half4* Y [[buffer(1)]], device const int* a [[buffer(2)]], device const float4* bias [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
    const int H = a[0], W = a[1], C4 = a[2], TX = (W + 3) / 4, tiles = (H + 3) / 4 * TX, y0 = int(p.y) / TX * 4, x0 = int(p.y) % TX * 4;
    const size_t at = size_t(p.y) * C4 + p.x, S = size_t(tiles) * C4;
    float4 e[6][4];
    for (int i = 0; i < 6; i++) { float4 m[6]; for (int j = 0; j < 6; j++) m[j] = float4(M[(i * 6 + j) * S + at]); out4(m, e[i]); }
    for (int x = 0; x < 4 && x0 + x < W; x++) {
        float4 m[6], o[4]; for (int i = 0; i < 6; i++) m[i] = e[i][x]; out4(m, o);
        for (int y = 0; y < 4 && y0 + y < H; y++) Y[(size_t(y0 + y) * W + x0 + x) * C4 + p.x] = half4(o[y] + bias[p.x]);
    }
}
constant int first[5] = {0, 1, 2, 3, 3}, twin[5] = {0, 0, 0, 0, 1};              // which weight a row belongs to, and which of its two rows
inline size_t line(int i, int j, int n, int tile) {                            // place of product (i, j) of a tile: the weights one after the other
    const int a = first[i], b = first[j];
    return size_t(n) * (a * 5 + (a == 3 ? 2 : 1) * b + (b == 3 ? 2 : 1) * twin[i] + twin[j]) + tile;
}
template <typename T> inline void in5(thread const T* d, thread T* o) { o[0] = d[0] - d[2]; o[1] = d[2]; o[2] = d[4] - d[2]; o[3] = d[1]; o[4] = d[3]; }
// frames X [KT, H, W, C] -> V [25 * tiles, KT * C]
kernel void in22(device const half4* X [[buffer(0)]], device half4* V [[buffer(1)]], device const int* a [[buffer(2)]], uint3 p [[thread_position_in_grid]]) {
    const int H = a[0], W = a[1], C4 = a[2], KT = a[3], TX = (W + 3) / 4, tiles = (H + 3) / 4 * TX, y0 = int(p.y) / TX * 4 - 1, x0 = int(p.y) % TX * 4 - 1;
    float4 e[5][5];
    for (int j = 0; j < 5; j++) { float4 d[5], o[5]; for (int i = 0; i < 5; i++) d[i] = px(X, p.z, y0 + i, x0 + j, H, W, C4, p.x); in5(d, o); for (int i = 0; i < 5; i++) e[i][j] = o[i]; }
    for (int i = 0; i < 5; i++) { float4 o[5]; in5(e[i], o); for (int j = 0; j < 5; j++) V[(line(i, j, tiles, p.y) * KT + p.z) * C4 + p.x] = half4(o[j]); }
}
// M [25 * tiles, C] -> Y [H/2, W/2, C] + bias
kernel void out22(device const half4* M [[buffer(0)]], device half4* Y [[buffer(1)]], device const int* a [[buffer(2)]], device const float4* bias [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
    const int H = a[0] / 2, W = a[1] / 2, C4 = a[2], TX = (W + 1) / 2, tiles = (H + 1) / 2 * TX, y0 = int(p.y) / TX * 2, x0 = int(p.y) % TX * 2;
    float4 e[5][2];
    for (int i = 0; i < 5; i++) {
        float4 m[5]; for (int j = 0; j < 5; j++) m[j] = float4(M[line(i, j, tiles, p.y) * C4 + p.x]);
        e[i][0] = m[0] + m[1] + m[3]; e[i][1] = m[1] + m[2] + m[4];
    }
    for (int x = 0; x < 2 && x0 + x < W; x++) {
        if (y0 < H) Y[(size_t(y0) * W + x0 + x) * C4 + p.x] = half4(e[0][x] + e[1][x] + e[3][x] + bias[p.x]);
        if (y0 + 1 < H) Y[(size_t(y0 + 1) * W + x0 + x) * C4 + p.x] = half4(e[1][x] + e[2][x] + e[4][x] + bias[p.x]);
    }
}
"""
P1, P2 = .75, 1.5                                                             # the points of F(4, 3), next to 0 and infinity


def conv_weights(w, stride):
    """[out, in, 3, 3] -> [36, in, out] (stride 1) or [16, in, out] (stride 2) half"""
    if stride == 1:                                                           # the denominators of B^T are moved here
        d = lambda p, q: 1 / (2 * p * p * (p * p - q * q))
        G = [[1 / (P1 * P1 * P2 * P2), 0, 0]] + [[k, s * p * k, p * p * k] for p, q in ((P1, P2), (P2, P1)) for k in [d(p, q)] for s in (1, -1)] + [[0, 0, 1]]
    else: G = [[1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0]]
    G = torch.tensor(G, dtype=torch.float32, device=w.device)
    return torch.stack([torch.einsum("y,oiyx,x->io", a, w.float(), b).to(torch.float16) for a in G for b in G]).contiguous()


def conv(x, w, bias, stride, multiply):
    """generator. x [KT, H, W, C] half (H, W even), w from conv_weights over the KT * C stacked channels -> [H / stride, W / stride, out] half.
    multiply: generator that does the products [(a, b, c)], c = a @ b"""
    KT, H, W, C = x.shape
    n, out = -(-H // 4) * -(-W // 4), w.shape[2]
    lib = _lib(_CONV, P1=f"{P1}f", P2=f"{P2}f", BA=f"{P2 ** 2}f", BB=f"{P1 ** 2}f", BC=f"{(P1 * P2) ** 2}f")
    rows = [n] * 36 if stride == 1 else [n * (1 + (i == 3)) * (1 + (j == 3)) for i in range(4) for j in range(4)]
    v, m = (torch.empty((sum(rows), c), dtype=x.dtype, device=x.device) for c in (KT * C, out))
    (lib.in44 if stride == 1 else lib.in22)(x, v, ints(H, W, C // 4, KT), threads=(C // 4, n, KT))
    yield from multiply(list(zip(v.split(rows), w, m.split(rows))))
    y = torch.empty((H // stride, W // stride, out), dtype=x.dtype, device=x.device)
    (lib.out44 if stride == 1 else lib.out22)(m, y, ints(H, W, out // 4), bias, threads=(out // 4, n))
    return y


@functools.lru_cache(None)
def _lib(src, **defines):
    return torch.mps.compile_shader("".join(f"#define {k} {v}\n" for k, v in defines.items()) + src)


@functools.lru_cache(None)
def ints(*v):
    """small int32 tables on the GPU, made once per distinct content"""
    return torch.tensor(v, dtype=torch.int32, device="mps")


# head size -> query frames per tile, runs of 8 keys per step, rescale only when the maximum moved. Measured on an M2 Pro.
TILES = {128: (1, 1, 0), 64: (2, 1, 1)}


@functools.lru_cache(None)
def tile_shape(H, W, wh, ww, clamped):
    """(rows, columns) of the 8 queries that share their keys: the shape that reads the fewest runs of 8 keys for this window.
    The keys read are the union of the 8 windows, so a narrow window wants narrow tiles."""
    def span(q, w, n):
        a = q - w // 2
        if clamped: a = min(max(a, 0), n - w); return a, a + w
        return max(a, 0), min(a + w, n)
    side = lambda n, w, t: [span(min(a + t - 1, n - 1), w, n)[1] - span(a, w, n)[0] for a in range(0, n, t)]
    cost = lambda r, c: sum(side(H, wh, r)) * sum(-(-x // 8) for x in side(W, ww, c))
    best = min(((2, 4), (4, 2), (1, 8), (8, 1)), key=lambda s: cost(*s))
    return best if cost(*best) < .97 * cost(2, 4) else (2, 4)            # near a tie the compact tile is the faster one


def plain_attention(q, k, v, slots, H, W, window, clamped):
    """window_attention by PyTorch: slow, for very narrow pictures and to check the kernel (calibrate.py)"""
    frames, heads, span, D = q.shape; s = list(slots)
    k, v = (x[s].float().repeat_interleave(heads // x.shape[1], 1).transpose(0, 1).reshape(heads, -1, D) for x in (k, v))
    wh, ww = (min(H, window[0]), min(W, window[1])) if clamped else window

    def see(n, w):
        a, p = torch.arange(n, device=q.device) - w // 2, torch.arange(n, device=q.device); a = a.clamp(0, n - w) if clamped else a
        return (p[None] >= a[:, None]) & (p[None] < a[:, None] + w)
    m = (see(H, wh)[:, None, :, None] & see(W, ww)[None, :, None, :]).reshape(span, span).repeat(1, len(s))
    out = torch.stack([F.scaled_dot_product_attention(x.float(), k, v, attn_mask=m) for x in q])
    return out.permute(0, 2, 1, 3).reshape(frames * span, -1).to(q.dtype).contiguous()


def window_attention(q, k, v, slots, H, W, window, clamped):
    """q [frames, heads, H*W, D] half over the planes `slots` of k, v [slot, kv_heads, H*W, D] half. clamped: the window
    is pushed inside the frame (transformer); otherwise it is cut off at the border (decoder). Returns [frames * H*W, heads * D]."""
    frames, heads, span, D = q.shape
    if W < 8: return plain_attention(q, k, v, slots, H, W, window, clamped)
    assert span == H * W and D in (64, 128) and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    wh, ww = (min(H, window[0]), min(W, window[1])) if clamped else window
    qb, kb, lazy = TILES[D]
    if frames % qb: qb = 1
    if W < 8 * kb: kb = 1
    out = torch.empty((frames * span, heads * D), dtype=q.dtype, device=q.device)
    tr, tc = tile_shape(H, W, wh, ww, bool(clamped))
    _lib(_ATTN, D=D, QB=qb, KB=kb, LAZY=lazy, TR=tr, TC=tc).window_attention(
        q, k, v, out, ints(*slots), ints(H, W, len(slots), heads // k.shape[1], wh, ww, int(clamped), heads, k.shape[1]),
        D ** -0.5 * LOG2E, threads=(-(-H // tr) * -(-W // tc) * 32, heads, frames // qb), group_size=(32, 1, 1))
    return out


def _rows(x):
    C = x.shape[-1]
    assert C % 128 == 0 and x.is_contiguous()
    n = x.numel() // C
    return _lib(_ROWS, C=C), dict(threads=(n * 32,), group_size=(32,))


def adaln(x, scale1, shift):
    lib, g = _rows(x); y = torch.empty_like(x, dtype=torch.float16)
    lib.adaln(x, y, scale1, shift, **g)
    return y


def residual_adaln(x, out, gate, scale1, shift):
    """x (fp32) += out * gate in place; returns adaln(x) in fp16"""
    assert out.is_contiguous() and out.dtype == torch.float16
    lib, g = _rows(x); y = torch.empty_like(x, dtype=torch.float16)
    lib.residual_adaln(x, y, scale1, shift, out, gate, **g)
    return y


def handover(x, tail=None):
    """x (fp32) += the first channels of tail (fp16), in place; returns x in fp16"""
    assert tail is None or tail.is_contiguous()
    lib, g = _rows(x); y = torch.empty_like(x, dtype=torch.float16)
    lib.handover(x, y, y if tail is None else tail, ints(0 if tail is None else tail.shape[1]), **g)
    return y


def add_(x, tail):
    """x (fp32) += the first channels of tail (fp16)"""
    lib, g = _rows(x); lib.add(x, tail, ints(tail.shape[1]), **g)
    return x


def rms_norm(x, weight, eps, silu=False):
    lib, g = _rows(x); y = torch.empty_like(x, dtype=torch.float16)
    (lib.rms_silu if silu else lib.rms_h if x.dtype == torch.float16 else lib.rms_f)(x, y, weight, eps, **g)
    return y


def split_heads(x, offset, out, slots, heads, weight=None, eps=0.0, norm=0, rope=None):
    """x [tokens, C] half, channels offset .. offset + heads * D -> planes `slots` of out [slot, heads, span, D]"""
    assert x.is_contiguous() and x.dtype == out.dtype == torch.float16
    span, D = out.shape[2:]
    rt, rs = rope if rope is not None else (out, out)
    lib = _lib(_HEADS, D=D, HEADS=heads, NORM=norm, ROPE=int(rope is not None), TP=rope[0].shape[1] if rope is not None else 0)
    n = len(slots) * span
    lib.heads(x, out, weight if weight is not None else out, rt, rs, ints(*slots), ints(span, x.shape[-1], offset), eps, threads=(n * 32,), group_size=(32,))
    return out


def gelu_tanh_(x):
    assert x.is_contiguous()
    _lib(_ELEM).gelu_tanh(x, threads=(x.numel() // 4,))
    return x


def swiglu(x):
    assert x.is_contiguous()
    c = x.shape[-1] // 2; y = torch.empty((*x.shape[:-1], c), dtype=x.dtype, device=x.device)
    _lib(_ELEM).swiglu(x, y, ints(c // 4), threads=(c // 4, y.numel() // c))
    return y
