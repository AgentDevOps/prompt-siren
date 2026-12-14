"""Worker-side capture hooks for hidden_states_extract.py (the server's vLLM env, no project imports).

They live in their own module because vLLM pickles the functions given to LLM.apply_model by
name: functions of the __main__ script cannot be found in the workers. The driver puts this folder
on PYTHONPATH.

install_hooks registers a forward hook on every decoder layer that keeps the residual stream
(hidden_states + residual, the stream after the layer) at the wanted token positions; layer 0 also
keeps the embeddings (stored under index -1).
"""

from __future__ import annotations

import re

import torch


def install_hooks(model: torch.nn.Module) -> int:
    """Register the capture hooks once per worker; returns the number of decoder layers."""
    if getattr(model, "_hs_layers", None):
        return len(model._hs_layers)
    layers = []
    for name, module in model.named_modules():
        if type(module).__name__.endswith("DecoderLayer") and "mtp" not in name:
            match = re.search(r"layers\.(\d+)$", name)
            if match:
                layers.append((int(match.group(1)), module))
    layers.sort(key=lambda item: item[0])
    model._hs_layers = [module for _, module in layers]
    model._hs_want = None
    model._hs_store = []

    def make_hook(index: int):
        def hook(module, args, kwargs, output):
            want = model._hs_want
            if want is None:
                return
            # by keyword (qwen) or as the first positional argument (gemma 4)
            positions = kwargs.get("positions", args[0] if args else None)
            if positions is None:
                return
            pos = positions if positions.dim() == 1 else positions[0]
            mask = torch.isin(pos, want)
            if not bool(mask.any()):
                return
            # (hidden, residual) for layers that defer the residual add (qwen); one tensor, the
            # stream itself, for layers that add it inside (e.g. gemma 4)
            hidden, residual = output if isinstance(output, tuple) else (output, None)
            stream = hidden if residual is None else hidden + residual
            picked = pos[mask].cpu()
            model._hs_store.append((index, picked, stream[mask].to(torch.float16).cpu()))
            if index == 0:
                embeds = kwargs.get("hidden_states", args[1] if len(args) > 1 else None)
                residual_in = kwargs.get("residual", args[2] if len(args) > 2 else None)
                if embeds is not None and residual_in is None:
                    model._hs_store.append((-1, picked, embeds[mask].to(torch.float16).cpu()))

        return hook

    for index, module in enumerate(model._hs_layers):
        module.register_forward_hook(make_hook(index), with_kwargs=True)
    return len(model._hs_layers)


def set_want(model: torch.nn.Module, positions: list[int]) -> None:
    """Positions to keep in the next forward pass (use with functools.partial)."""
    device = next(model.parameters()).device
    model._hs_want = torch.tensor(sorted(set(positions)), dtype=torch.long, device=device)
    model._hs_store = []


def collect(model: torch.nn.Module) -> list[tuple[int, list[int], bytes, int]]:
    """(layer index, positions, float16 states as raw bytes, hidden size): plain values, since
    vLLM's result serialization does not keep tensors."""
    store = model._hs_store
    model._hs_want = None
    model._hs_store = []
    return [
        (index, picked.tolist(), values.contiguous().numpy().tobytes(), int(values.shape[-1]))
        for index, picked, values in store
    ]
