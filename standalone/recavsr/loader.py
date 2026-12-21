"""Reads the three ReCaVSR files straight onto the graphics card: the transformer (bfloat16 or int8), the decoder and the
embedded prompt. Nothing passes through normal memory twice and nothing is left over: a missing or unknown weight is an error."""
from dataclasses import dataclass

import torch
from safetensors.torch import load_file

import layers

from .dit import CONFIG, ReCaVSRTransformer
from .flashdecoder import FlashDecoder


@dataclass
class ModelSet:
    transformer: ReCaVSRTransformer
    decoder: FlashDecoder
    prompt: torch.Tensor
    device: torch.device


def fill(model, file):
    """moves the weights of `file` (a dict, emptied) into a model that was created without memory"""
    for name, part in model.named_modules():
        name += "." if name else ""
        if isinstance(part, layers.Linear): part.load_from(file, name); continue
        for own, wrap in ((part._parameters, layers.frozen), (part._buffers, lambda t: t)):
            for k, empty in own.items():
                if empty is not None: own[k] = wrap(file.pop(name + k).to(empty.dtype))
    if file: raise ValueError(f"{len(file)} unknown weights, e.g. {next(iter(file))}")
    return model.eval()


def load(transformer, decoder, prompt, device=None):
    device = torch.device(device or f"cuda:{torch.cuda.current_device()}")
    with torch.device("meta"):                               # shapes only, no memory
        t = ReCaVSRTransformer(**CONFIG, dtype=torch.bfloat16, operations=layers)
        d = FlashDecoder(dtype=torch.float32, operations=layers)
    return ModelSet(fill(t, load_file(transformer, str(device))), fill(d, load_file(decoder, str(device))), load_file(prompt)["positive"], device)
