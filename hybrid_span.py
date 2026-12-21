"""SPAN (2xNomosUni multijpg): small, non-generative 2x model, opt-in (--span) stand-in for a missing --external file on small faces."""
import os
from pathlib import Path
MODEL = Path(os.environ.get("SPAN_MODEL", str(Path(__file__).resolve().parent / "models" / "2xNomosUni_span_multijpg.safetensors")))


class Span:
    def __init__(self, torch, dev, size):
        from spandrel import ModelLoader
        self.torch, self.dev, self.size = torch, dev, size
        self.m = ModelLoader(device=dev).load_from_file(str(MODEL)).model.eval()
        with torch.no_grad():                   # spandrel's Conv3XC re-merges its weights on EVERY eval forward (~15 ms a call):
            for mod in self.m.modules():        # merge once, then skip it (same weights, bit-identical output)
                if hasattr(mod, "eval_conv") and hasattr(mod, "update_params"): mod.update_params(); mod.update_params = lambda: None

    def __call__(self, s):
        """s: (h,w,3) uint8 source frame -> (3,H,W) float [-1,1] at output size"""
        F = self.torch.nn.functional; x = s.to(self.dev).permute(2, 0, 1)[None].float() / 255
        y = self.m(x).clamp(0, 1).float()
        if tuple(y.shape[-2:]) != tuple(self.size): y = F.interpolate(y, size=self.size, mode="bicubic", antialias=True).clamp(0, 1)
        assert bool(self.torch.isfinite(y).all()), "SPAN produced NaN"
        return y[0] * 2 - 1
