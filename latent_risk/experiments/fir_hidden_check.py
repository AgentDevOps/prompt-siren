"""Worker-side functions of fir_hidden_test.py. In a module of their own, because vLLM pickles the
functions given to LLM.apply_model by name (see hidden_states_hooks.py)."""

from __future__ import annotations

import hashlib

import numpy as np
import torch


def save_states(model: torch.nn.Module, path: str) -> tuple[int, str, bool, int]:
    """Take the captured states. Rank 0 writes them to path as [positions, 1 + layers, hidden]; every
    rank returns (rank, hash of its states, all finite, layers found), so no large array is sent."""
    store, model._hs_store, model._hs_want = model._hs_store, [], None
    rows: dict[int, dict[int, torch.Tensor]] = {}
    for layer, picked, values in store:
        for row, pos in enumerate(picked.tolist()):
            rows.setdefault(pos, {})[layer + 1] = values[row]
    order = sorted(rows)
    depths = {tuple(sorted(rows[pos])) for pos in order}
    if len(depths) != 1:
        raise RuntimeError(f"layers differ between positions: {depths}")
    layers = depths.pop()
    states = torch.stack([torch.stack([rows[p][n] for n in layers]) for p in order]).numpy()
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if rank == 0:
        np.savez(path, positions=np.array(order), layers=np.array(layers), states=states)
    digest = hashlib.sha256(states.tobytes()).hexdigest()
    return rank, digest, bool(np.isfinite(states).all()), len(layers)


@torch.inference_mode()
def next_token(model: torch.nn.Module, path: str, position: int) -> int | None:
    """Most likely next token from the saved last-layer state, through the model's own norm and head
    (None on ranks that do not hold the gathered logits)."""
    saved = np.load(path)
    row = saved["positions"].tolist().index(position)
    language_model = getattr(model, "language_model", model)
    norm = language_model.model.norm
    weight = next(norm.parameters())
    state = torch.from_numpy(saved["states"][row, -1]).to(weight.device, weight.dtype)
    logits = language_model.compute_logits(norm(state[None]))
    return None if logits is None else int(logits[0].argmax())
