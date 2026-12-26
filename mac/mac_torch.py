"""What the shared code asks torch.cuda for, answered for the Mac's GPU: TORCH is the torch module with another `cuda` in it. Handed to that code
as rt.torch / Engine.torch; torch itself is not changed."""
import contextlib, functools, os, subprocess
from types import SimpleNamespace as NS

import torch

GB = 2 ** 30


@functools.lru_cache(None)
def memory():
    """bytes of memory in this Mac, shared by everything in it"""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


@functools.lru_cache(None)
def name(): return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or "Apple GPU"


def neural(loaded=False):
    """bytes the Neural Engine's models pin (measured; more than their files): those in use on this Mac, or only those loaded so far"""
    import metal_ane as A
    return 0.19 * GB * (A.model.cache_info().currsize if loaded else (A.profile() or {}).get("blocks", 0))


class Cuda:
    Event, synchronize, empty_cache = torch.mps.Event, staticmethod(lambda *a: torch.mps.synchronize()), staticmethod(torch.mps.empty_cache)
    is_available = staticmethod(torch.backends.mps.is_available)
    get_device_name = staticmethod(lambda *a: name())
    get_device_properties = staticmethod(lambda *a: NS(total_memory=memory(), name=name()))
    device = staticmethod(lambda *a: contextlib.nullcontext())
    peak = own = aside = 0                             # own: the most without `aside`, the frames kept from earlier previews (mac_render.Kept)

    def note(self):
        """Metal keeps no record of the most memory in use: called often, this does. With the Neural Engine's models, which PyTorch doesn't know of"""
        n = torch.mps.driver_allocated_memory() + neural(True); self.peak, self.own = max(self.peak, n), max(self.own, n - self.aside); return self.peak

    def max_memory_reserved(self, *a): return self.note()
    def reset_peak_memory_stats(self, *a): self.peak = self.own = 0

    def set_per_process_memory_fraction(self, share, *a):
        """share: of all memory, the Neural Engine's models included. PyTorch counts from what macOS recommends as the most for the GPU"""
        torch.mps.set_per_process_memory_fraction(min(1., max(.05, (share * memory() - neural()) / torch.mps.recommended_max_memory())))


class Torch:
    cuda = Cuda()

    def __getattr__(self, k): return getattr(torch, k)

    @staticmethod
    def empty(*a, pin_memory=False, **k): return torch.empty(*a, **k)            # the GPU reads any memory here


TORCH = Torch()


@contextlib.contextmanager
def out_of_memory():
    """Metal's own error for a full memory is a plain RuntimeError"""
    try: yield
    except RuntimeError as e:
        if "out of memory" in str(e).lower(): raise torch.OutOfMemoryError(str(e)) from None
        raise
