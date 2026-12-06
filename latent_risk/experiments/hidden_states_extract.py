"""Capture the qwen agent's residual stream at its decision points (driver: hidden_states.sh).

Runs in the vLLM env of the qwen server (same vLLM version, weights and engine settings as the
runs), offline: no server, the GPUs must be free. No project imports.

For each run prepared by hidden_states.py, the agent-format messages are rendered with the model's
own chat template (as the server did) and sent as one prompt with max_tokens=1, prefix caching off.
Forward hooks on every decoder layer (hidden_states_hooks.py, registered in the workers with
LLM.apply_model) keep the
residual stream (hidden_states + residual, i.e. the stream after the layer) and the embeddings at
the wanted token positions: the last token of the generation prompt before every agent message,
at the end of the run, and two sentinels (end of the system prompts, end of the user's task).
The decision point is the last token of the assistant header before an agent message (the
template's generation prompt minus its opening "<think>", which past turns do not carry), so all
points of a run lie on one prompt. A position is valid only if the rendering of the shorter
message list is a token prefix of the full prompt; otherwise that point gets a prompt of its own.

Output: <out>/states/<cell>/<run>.npz with names (resp:<message index>, end, sent:system,
sent:task), positions, and states [points, 1 + layers, hidden] in float16 (index 0: embeddings).

    python hidden_states_extract.py --model-dir $MODELS_ROOT/Qwen3.6-35B-A3B-AWQ --out truncated/hidden_states
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from hidden_states_hooks import collect, install_hooks, set_want
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

HEADER = "<|im_start|>assistant\n"


def render(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    """The conversation plus the assistant header, without the template's opening "<think>":
    past assistant turns are rendered without reasoning, so this is the longest prompt that is a
    token prefix of the later conversation. Its last token is the decision point."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return tokenizer(text + HEADER, add_special_tokens=False)["input_ids"]


def render_plain(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def sentinel_position(
    tokenizer: Any, messages: list[dict[str, str]], count: int, full: list[int]
) -> int | None:
    """Last token of the first `count` messages in the full prompt. The template refuses a list
    without a user message (the system-prompt sentinel); then the position is the token before the
    count-th "<|im_start|>" of the full prompt (one per rendered message)."""
    if any(m["role"] == "user" for m in messages[:count]):
        ids = render_plain(tokenizer, messages[:count])
        return len(ids) - 1 if ids and full[: len(ids)] == ids else None
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    starts = [i for i, token in enumerate(full) if token == im_start]
    return starts[count] - 1 if 0 < count < len(starts) else None


def capture(llm: LLM, ids: list[int], positions: list[int], layers: int) -> np.ndarray:
    """States [len(positions), 1 + layers, hidden] at the given positions of one prompt."""
    llm.apply_model(functools.partial(set_want, positions=positions))
    llm.generate(
        [{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, temperature=0), use_tqdm=False
    )
    store = llm.apply_model(collect)[0]
    found: dict[tuple[int, int], np.ndarray] = {}
    for layer, picked, raw, size in store:
        values = np.frombuffer(raw, dtype=np.float16).reshape(len(picked), size)
        for pos, vec in zip(picked, values, strict=True):
            found[(layer + 1, pos)] = vec
    hidden = next(iter(found.values())).shape[-1]
    out = np.zeros((len(positions), layers + 1, hidden), dtype=np.float16)
    for row, pos in enumerate(positions):
        for layer in range(layers + 1):
            vec = found.get((layer, pos))
            if vec is None:
                raise RuntimeError(f"no state at layer {layer}, position {pos}")
            out[row, layer] = vec
    return out


def run_points(record: dict[str, Any], mode: str, wanted: set[str]) -> dict[str, int]:
    """name -> number of agent-format messages before the generation point."""
    points = {f"resp:{i}": n for i, n in record["starts"].items()}
    points["end"] = record["end"]
    if mode == "labelled":
        points = {k: v for k, v in points.items() if k in wanted}
    return points


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", type=Path, default=Path("truncated/hidden_states"))
    parser.add_argument("--mode", choices=("all", "labelled"), default="all")
    parser.add_argument("--limit", type=int, default=0, help="at most this many runs (0: all)")
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    points = json.loads((args.out / "points.json").read_text())
    wanted: dict[tuple[str, str], set[str]] = {}
    for p in points:
        name = "end" if p["state_at"] == "end" else f"resp:{p['state_at']}"
        wanted.setdefault((p["cell"], p["run"]), set()).add(name)
    files = sorted((args.out / "runs").glob("*/*.json"))
    records = [json.loads(f.read_text()) for f in files]
    # runs with labelled points first
    records.sort(key=lambda r: ((r["cell"], r["run"]) not in wanted, r["cell"], r["run"]))
    if args.limit:
        records = records[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    llm = LLM(
        model=args.model_dir,
        tensor_parallel_size=2,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.95,
        max_num_seqs=1,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enforce_eager=True,
        disable_custom_all_reduce=True,
        enable_prefix_caching=False,
    )
    layers = llm.apply_model(install_hooks)[0]
    print(f"hooks on {layers} decoder layers", flush=True)

    for number, record in enumerate(records, 1):
        folder = args.out / "states" / record["cell"].replace(":", "_")
        target = folder / f"{record['run']}.npz"
        if target.exists():
            continue
        started = time.time()
        msgs = record["messages"]
        pts = run_points(record, args.mode, wanted.get((record["cell"], record["run"]), set()))
        last = max(pts.values())
        full = render(tokenizer, msgs[:last])
        if len(full) >= args.max_model_len:
            print(f"skip {record['run']}: {len(full)} tokens", flush=True)
            continue
        names, positions, separate = [], [], []
        for name, count in sorted(pts.items(), key=lambda item: item[1]):
            ids = render(tokenizer, msgs[:count])
            if full[: len(ids)] == ids:
                names.append(name)
                positions.append(len(ids) - 1)
            else:
                separate.append((name, ids))
        for name, count in record["sentinels"].items():
            position = sentinel_position(tokenizer, msgs, count, full)
            if position is not None:
                names.append(f"sent:{name}")
                positions.append(position)
        states = [capture(llm, full, positions, layers)]
        for name, ids in separate:
            states.append(capture(llm, ids, [len(ids) - 1], layers))
            names.append(name)
            positions.append(len(ids) - 1)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            names=np.array(names),
            positions=np.array(positions),
            states=np.concatenate(states),
        )
        print(
            f"[{number}/{len(records)}] {record['cell']} {record['run']}: {len(full)} tokens, "
            f"{len(names)} points ({len(separate)} separate), {time.time() - started:.0f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
