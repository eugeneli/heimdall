"""hybrid_facefix.Mixer for Apple Silicon: SPAN on boxes that come in steps of 32 pixels, because Apple's GPU backend compiles and keeps
a program for every new picture size."""
import torch, torch.nn.functional as F
import hybrid_facefix as FX


class Mixer(FX.Mixer):
    nan = 0                                                                   # counted on the GPU, for the render's nan_count: a look at every frame would make it wait

    def span(self, S, fs, margin=48, step=32):
        sp = self.sp; h, w = S.shape[:2]; x = S.to(self.dev).permute(2, 0, 1)[None].float() / 255; B = []

        def snap(lo, hi, n):
            lo, hi = max(0, int(lo)), min(n, int(hi) + 1); s = min(n, -(-(hi - lo) // step) * step)
            lo = max(0, min(lo - (s - hi + lo) // 2, n - s)); return lo, lo + s
        for cx, cy, z, *_ in fs: B.append([*snap(cx - z - margin, cx + z + margin, w), *snap(cy - z - margin, cy + z + margin, h)])
        i = 0
        while i < len(B):                                                     # overlapping boxes become one
            j = next((j for j in range(i + 1, len(B)) if B[i][0] < B[j][1] and B[j][0] < B[i][1] and B[i][2] < B[j][3] and B[j][2] < B[i][3]), None)
            if j is None: i += 1; continue
            p, q = B[i], B.pop(j); B[i] = [*snap(min(p[0], q[0]), max(p[1], q[1]) - 1, w), *snap(min(p[2], q[2]), max(p[3], q[3]) - 1, h)]; i = 0
        full = F.interpolate(x, size=(2 * h, 2 * w), mode="bicubic").clamp(0, 1)
        for x0, x1, y0, y1 in B:
            y = sp.m(x[..., y0:y1, x0:x1]).clamp(0, 1).float(); self.nan = self.nan + torch.isnan(y).sum(); full[..., y0 * 2:y1 * 2, x0 * 2:x1 * 2] = y
        if tuple(full.shape[-2:]) != tuple(sp.size): full = F.interpolate(full, size=sp.size, mode="bicubic", antialias=True).clamp(0, 1)
        return full[0] * 2 - 1
