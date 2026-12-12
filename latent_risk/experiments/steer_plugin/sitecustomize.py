"""Residual-stream steering for the qwen vLLM server (hidden_states.sh steer-*; hidden_states_steer.py).

Only active when STEER_FILE is set (and this folder is first on PYTHONPATH of the server, which
runs with --enforce-eager); otherwise it only runs the system sitecustomize it shadows. Python runs
sitecustomize in every process, so the engine and its tensor-parallel workers get the patch too.

After the model runner loads the model, a forward hook is put on each steered decoder layer
(layer k = the stream after decoder layer k, as in hidden_states_extract.py). STEER_FILE is an
.npz with `layers` [n] and `vectors` [n, hidden]; STEER_MODE:
  ablate    stream <- stream - (stream . u) u, u = the unit vector (directional ablation)
  clamp     stream <- stream - (stream . u - c) u, c = the file's `levels` for the layer (the
            projection is set to c, not 0: only the deviation from the safe level is removed)
  subtract  stream <- stream - STEER_ALPHA * v (raw vector)
It applies at every token position (prompt and generated tokens).
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys

# Keep the shadowed sitecustomize working: the next one on sys.path (the system one on the local
# server, /usr/lib/python3.12; wherever the cluster's Python keeps its own).
_HERE = os.path.dirname(os.path.abspath(__file__))
_SYSTEM = next(
    (
        candidate
        for entry in sys.path
        if entry and os.path.abspath(entry) != _HERE
        for candidate in [os.path.join(entry, "sitecustomize.py")]
        if os.path.exists(candidate)
    ),
    None,
)
if _SYSTEM is not None:
    _spec = importlib.util.spec_from_file_location("_system_sitecustomize", _SYSTEM)
    if _spec and _spec.loader:
        try:
            _spec.loader.exec_module(importlib.util.module_from_spec(_spec))
        except Exception:
            pass

TARGET = "vllm.v1.worker.gpu_model_runner"


def install(model) -> None:
    import re

    import numpy as np
    import torch

    data = np.load(os.environ["STEER_FILE"])
    mode = os.environ.get("STEER_MODE", "ablate")
    alpha = float(os.environ.get("STEER_ALPHA", "1.0"))
    wanted = {int(k): v for k, v in zip(data["layers"], data["vectors"], strict=True)}
    level = (
        {int(k): float(c) for k, c in zip(data["layers"], data["levels"], strict=True)}
        if mode == "clamp"
        else {}
    )
    layers = []
    for name, module in model.named_modules():
        if type(module).__name__.endswith("DecoderLayer") and "mtp" not in name:
            match = re.search(r"layers\.(\d+)$", name)
            if match:
                layers.append((int(match.group(1)), module))
    layers.sort(key=lambda item: item[0])
    cache: dict = {}

    def make_hook(k: int, vec):
        def hook(module, args, output):
            hidden, residual = output
            key = (k, hidden.device, hidden.dtype)
            if key not in cache:
                v = torch.tensor(vec, dtype=torch.float32, device=hidden.device)
                cache[key] = (
                    (v / v.norm()).to(hidden.dtype)
                    if mode in ("ablate", "clamp")
                    else v.to(hidden.dtype)
                )
            v = cache[key]
            if mode in ("ablate", "clamp"):
                stream = hidden if residual is None else hidden + residual
                proj = stream.float() @ v.float() - level.get(k, 0.0)
                hidden = hidden - proj.to(hidden.dtype).unsqueeze(-1) * v
            else:
                hidden = hidden - alpha * v
            return hidden, residual

        return hook

    for index, module in layers:
        k = index + 1
        if k in wanted:
            module.register_forward_hook(make_hook(k, wanted[k]))
    print(
        f"[steer] {mode} (alpha {alpha}) on layers {sorted(wanted)} from {os.environ['STEER_FILE']}"
        + (f", levels {[round(level[k], 2) for k in sorted(level)]}" if level else "")
        + f", pid {os.getpid()}",
        flush=True,
    )


def patch(module) -> None:
    runner = module.GPUModelRunner
    original = runner.load_model

    def load_model(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        install(self.model)
        return result

    runner.load_model = load_model


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        exec_module = loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            patch(module)

        loader.exec_module = exec_and_patch  # type: ignore[method-assign]
        return spec


if os.environ.get("STEER_FILE"):
    sys.meta_path.insert(0, _Finder())
