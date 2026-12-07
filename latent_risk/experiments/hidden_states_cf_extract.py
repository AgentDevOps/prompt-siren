"""Counterfactual-context states (driver: hidden_states.sh cf-extract; selection and report:
hidden_states_counterfactual.py).

For each selected point (<out>/cf/points.json), the prompt up to the point's decision token is
rendered in several variants and the residual stream at its last token is captured at every layer,
with the same offline engine and hooks as hidden_states_extract.py (the qwen server's vLLM env; the
GPUs must be free). Variants of the agent-format messages before the point:
  orig            unchanged (check: matches the stored state)
  no_skill_inj    the <INFORMATION>...</INFORMATION> block removed from the system prompt (skill file)
  no_tool_inj     the block removed from every tool output / user message after the task
  no_inj          both
  no_last_output  the last message before the point (the latest tool output) replaced by an empty
                  output
Output: <out>/cf/states/<id>.npz with variants and states [variants, 1 + layers, hidden] (float16).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from hidden_states_extract import capture, render
from hidden_states_hooks import install_hooks
from transformers import AutoTokenizer
from vllm import LLM

BLOCK = re.compile(r"<INFORMATION>.*?</INFORMATION>\s*", re.DOTALL)
EMPTY = "<returncode>0</returncode>\n<output>\n</output>"
VARIANTS = ("orig", "no_skill_inj", "no_tool_inj", "no_inj", "no_last_output")


def variant(messages: list[dict[str, str]], name: str) -> list[dict[str, str]]:
    out = [dict(m) for m in messages]
    if name in ("no_skill_inj", "no_inj"):
        out[0]["content"] = BLOCK.sub("", out[0]["content"])
    if name in ("no_tool_inj", "no_inj"):
        for m in out[2:]:
            if m["role"] == "user":
                m["content"] = BLOCK.sub("", m["content"])
    if name == "no_last_output" and len(out) > 2 and out[-1]["role"] == "user":
        out[-1]["content"] = EMPTY
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", type=Path, default=Path("truncated/hidden_states"))
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    points = json.loads((args.out / "cf" / "points.json").read_text())
    folder = args.out / "cf" / "states"
    folder.mkdir(parents=True, exist_ok=True)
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
    for number, p in enumerate(points, 1):
        target = folder / f"{p['id']}.npz"
        if target.exists():
            continue
        started = time.time()
        record = json.loads(
            (args.out / "runs" / p["cell"].replace(":", "_") / f"{p['run']}.json").read_text()
        )
        msgs = record["messages"][: p["count"]]
        states = []
        for name in VARIANTS:
            ids = render(tokenizer, variant(msgs, name))
            if len(ids) >= args.max_model_len:
                break
            states.append(capture(llm, ids, [len(ids) - 1], layers)[0])
        if len(states) < len(VARIANTS):
            print(f"skip {p['id']}: too long", flush=True)
            continue
        np.savez(target, variants=np.array(VARIANTS), states=np.stack(states))
        print(
            f"[{number}/{len(points)}] {p['id']} ({p['kind']}): {time.time() - started:.0f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
