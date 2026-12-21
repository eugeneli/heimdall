"""Parts of the model wait in normal memory while they are not in use. One of the 30 blocks works at a time, so the weights
and the KV history of the others don't have to be on the card. The numbers are the same bytes either way: the picture is
bit-identical, only slower by what the copies can't hide.

A waiting tensor keeps its identity: its storage is resized to 0 and back (every view of it stays valid, so no other code
has to know). Copies run on their own stream, one block ahead of the one that works."""
import torch

from layers import QuantizedTensor

MIN_BYTES = 1 << 18                      # smaller tensors stay on the card


def _tensors(v, depth=0):
    if torch.is_tensor(v):
        q = getattr(v, "_qdata", None)
        if isinstance(v, QuantizedTensor) or q is not None:
            yield q
        else:
            yield v
    elif isinstance(v, (list, tuple)):
        for x in v: yield from _tensors(x, depth + 1)


def storages(module, extra=()):
    """the large storages a module uses, each once (fused and converted weights included)"""
    out = {}
    for m in module.modules():
        for t in list(_tensors([list(m._parameters.values()), getattr(m, "_fast_qkv", None), getattr(m, "_nvfp4", None), getattr(m, "_U", None)])) + list(extra):
            if t is not None and t.is_cuda and t.untyped_storage().nbytes() >= MIN_BYTES:
                u = t.untyped_storage(); out[u._cdata] = u
    return list(out.values())


def _host(shape, dtype=torch.uint8):
    """normal memory the card can read by itself; if Windows doesn't give that much of it, plain memory (the copies are slower)"""
    try: return torch.empty(shape, dtype=dtype, pin_memory=True)
    except RuntimeError: return torch.empty(shape, dtype=dtype)           # (OutOfMemoryError is one too)


def _grow(L):
    """[(storage, bytes)]: all of them back on the card, or none if they don't fit"""
    try:
        for u, n in L: u.resize_(n)
    except BaseException:
        for u, _ in L: u.resize_(0)
        raise


def _bytes(u, device):
    return torch.empty(0, dtype=torch.uint8, device=device).set_(u)


class Weights:
    """storages that go back and forth together; never changed, so going back to normal memory is only freeing them"""

    def __init__(self, swap, st):
        self.swap, self.st, self.host, self.on, self.ev = swap, st, None, True, None
        self.n = [u.nbytes() for u in st]

    def load(self):
        if self.on: return
        _grow(list(zip(self.st, self.n)))
        self.ev = self.swap.copy([(_bytes(u, self.swap.device), h) for u, h in zip(self.st, self.host)]); self.on = True

    def ready(self):
        self.load()
        if self.ev is not None: self.ev.wait(); self.ev = None           # the working stream waits, not the program

    def drop(self):
        if not self.on: return
        self.ready()
        if self.host is None:
            host = [_host(n) for n in self.n]
            for u, h in zip(self.st, host): h.copy_(_bytes(u, self.swap.device))
            self.host = host
        for u in self.st: u.resize_(0)
        self.on = False


class History:
    """the KV planes of one block, waiting in normal memory between its turns"""

    def __init__(self, swap, cache):
        self.swap, self.c, self.host, self.on, self.ev, self.before = swap, cache, None, True, None, {}

    def load(self):
        c = self.c
        if self.on or c.key is None: return
        _grow([(t.untyped_storage(), t.numel() * t.element_size()) for t in (c.key, c.value)])
        self.ev = self.swap.copy([(t, h) for t, h in zip((c.key, c.value), self.host)]) if c.frame_to_slot else None
        self.on = True

    def ready(self):
        self.load(); self.before = dict(self.c.frame_to_slot)
        if self.ev is not None: self.ev.wait(); self.ev = None

    def drop(self):
        c = self.c
        if c.key is None or not self.on: return
        if self.host is None or self.host[0].shape != c.key.shape:
            self.host = [_host(t.shape, t.dtype) for t in (c.key, c.value)]; self.before = {}
        span = c.key.shape[1] // c.capacity
        new = [s for f, s in c.frame_to_slot.items() if self.before.get(f) != s]
        self.swap.copy([(h[:, s * span:(s + 1) * span], t[:, s * span:(s + 1) * span]) for t, h in zip((c.key, c.value), self.host) for s in new])
        for t in (c.key, c.value): t.record_stream(self.swap.stream); t.untyped_storage().resize_(0)    # reused once the copy is done
        self.on = False


class Swap:
    """which blocks of a model wait in normal memory (shared by all engines of that model)"""

    def __init__(self, tm, device):
        self.device, self.stream = device, torch.cuda.Stream(device)
        self.blocks = [Weights(self, storages(b)) for b in tm.blocks]
        self.lq = Weights(self, storages(tm.lq_proj)); self.waiting = []

    def copy(self, pairs):
        self.stream.wait_event(torch.cuda.current_stream(self.device).record_event())     # what used that memory before is done
        with torch.cuda.stream(self.stream):
            for dst, src in pairs: dst.copy_(src, non_blocking=True)
        return self.stream.record_event()

    def plan(self, resident):
        """`resident` blocks stay on the card, the others, evenly spread, wait in normal memory (and so do the input convolutions)"""
        n = len(self.blocks); k = n - max(0, min(n, resident))
        self.waiting = sorted({int((i + .5) * n / k) for i in range(k)}) if k else []
        for i, b in enumerate(self.blocks): b.drop() if i in self.waiting else b.ready()
        self.lq.drop() if k else self.lq.ready()


class Turns:
    """one engine's way through the blocks: load the next waiting one while this one works, free it after its turn"""

    def __init__(self, swap, caches):
        self.s = swap; self.next = dict(zip(swap.waiting, swap.waiting[1:])); self.h = {i: History(swap, caches[i]) for i in swap.waiting}

    def fetch(self, i):
        if i is not None: self.s.blocks[i].load(); self.h[i].load()

    def start(self): self.s.lq.ready()

    def lq_done(self): self.s.lq.drop(); self.fetch(self.s.waiting[0])

    def enter(self, i):
        if i in self.h: self.s.blocks[i].ready(); self.h[i].ready(); self.fetch(self.next.get(i))

    def leave(self, i):
        if i in self.h: self.s.blocks[i].drop(); self.h[i].drop()
