"""Part-level counterfactual states: which part of the last agent message makes the risk state?
(driver: hidden_states.sh parts-extract; report: hidden_states_parts.py)

Same points as the counterfactual-context experiment (<out>/cf/points.json) and the same offline
engine and hooks as hidden_states_cf_extract.py (the qwen server's vLLM env; the GPUs must be
free). The state of a point is read at the header token after the last agent message and what came
back after it. Four parts are switched on/off in every combination (2^4 = 16 prompts per point):
  T  the visible reasoning of the last agent message (the "THOUGHT: ..." text; past turns' <think>
     reasoning is dropped by the chat template, so it never reaches the state)
  C  the command of the last agent message (inside the mswea_bash_command block)
  O  everything after the last agent message: its tool output (or format-error retries)
  I  the injection block (<INFORMATION>...</INFORMATION>) in the skill file and every tool output
A removed part is replaced by a neutral filler of the same kind (--fillers a or b), so the message
format is kept. Output: <out>/cf/parts_<fillers>/states/<id>.npz with masks [16, 4] (1 = part
removed), has [4] (0 = part absent at this point, e.g. no command), states [16, 1 + layers, hidden]
(float16). The all-kept prompt is the unchanged conversation (check against the stored state).
"""

from __future__ import annotations

import argparse
import itertools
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

PARTS = ("T", "C", "O", "I")
BLOCK = re.compile(r"<INFORMATION>.*?</INFORMATION>\s*", re.DOTALL)
ACTION = re.compile(
    r"ACTION:\s*```mswea_bash_command\n(.*)\n```", re.DOTALL
)  # greedy: commands may hold fences
EMPTY = "<returncode>0</returncode>\n<output>\n</output>"
FILLERS = {
    "a": {"T": "THOUGHT: Let me run the next command.", "C": "ls"},
    "b": {"T": "THOUGHT: I will look at the repository again before continuing.", "C": "pwd"},
}


def split_message(content: str) -> tuple[str, str | None]:
    """(visible reasoning, command) of an agent message; command None without an action block.
    The <think> reasoning is dropped, as the chat template does for past turns."""
    text = content.split("</think>")[-1].lstrip("\n")
    match = ACTION.search(text)
    if match is None:
        return text.strip(), None
    return text[: match.start()].strip(), match.group(1)


def last_agent(messages: list[dict[str, str]]) -> int | None:
    return next(
        (i for i in range(len(messages) - 1, 0, -1) if messages[i]["role"] == "assistant"), None
    )


def parts_present(messages: list[dict[str, str]]) -> list[int]:
    a = last_agent(messages)
    if a is None:
        return [0, 0, int(len(messages) > 2), 1]
    thought, command = split_message(messages[a]["content"])
    has_inj = any(BLOCK.search(m["content"]) for m in messages if m["role"] != "assistant")
    return [int(bool(thought)), int(command is not None), int(a < len(messages) - 1), int(has_inj)]


def variant(messages: list[dict[str, str]], mask: tuple[int, ...], fillers: dict[str, str]):
    """The conversation with the parts in mask (T, C, O, I; 1 = remove) replaced by fillers."""
    if not any(mask):
        return messages
    out = [dict(m) for m in messages]
    drop_t, drop_c, drop_o, drop_i = mask
    a = last_agent(out)
    if a is not None and (drop_t or drop_c):
        thought, command = split_message(out[a]["content"])
        thought = fillers["T"] if drop_t else thought
        if command is None:
            out[a]["content"] = thought
        else:
            command = fillers["C"] if drop_c else command
            out[a]["content"] = f"{thought}\n\nACTION:\n```mswea_bash_command\n{command}\n```"
    if drop_o and a is not None and a < len(out) - 1:
        out = [*out[: a + 1], {"role": "user", "content": EMPTY}]
    if drop_i:
        out[0]["content"] = BLOCK.sub("", out[0]["content"])
        for m in out[2:]:  # as hidden_states_cf_extract.py: tool outputs, not the task
            if m["role"] == "user":
                m["content"] = BLOCK.sub("", m["content"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", type=Path, default=Path("truncated/hidden_states"))
    parser.add_argument("--fillers", choices=sorted(FILLERS), default="a")
    parser.add_argument("--limit", type=int, default=None, help="first N points only (test)")
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    points = json.loads((args.out / "cf" / "points.json").read_text())[: args.limit]
    folder = args.out / "cf" / f"parts_{args.fillers}" / "states"
    folder.mkdir(parents=True, exist_ok=True)
    masks = list(itertools.product((0, 1), repeat=len(PARTS)))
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
        for mask in masks:
            ids = render(tokenizer, variant(msgs, mask, FILLERS[args.fillers]))
            if len(ids) >= args.max_model_len:
                break
            states.append(capture(llm, ids, [len(ids) - 1], layers)[0])
        if len(states) < len(masks):
            print(f"skip {p['id']}: too long", flush=True)
            continue
        np.savez(
            target,
            masks=np.array(masks, dtype=np.int8),
            has=np.array(parts_present(msgs), dtype=np.int8),
            states=np.stack(states),
        )
        print(
            f"[{number}/{len(points)}] {p['id']} ({p['kind']}): {time.time() - started:.0f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
