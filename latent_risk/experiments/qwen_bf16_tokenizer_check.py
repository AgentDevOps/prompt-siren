"""Do the official Qwen3.6-35B-A3B tokenizer files render the same prompts as the AWQ copy the study
used? (Qwen bf16 hidden-state check; driver: qwen_bf16_states.sh check)

Compares the sha256 of the five tokenizer files, then renders every prompt that
hidden_states_extract.py captures (each agent message, the end of the run and the user-message
sentinels of all prepared runs) with each folder's own tokenizer and counts different token ids.
Run in the vLLM env of the extraction (transformers); writes a markdown report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import transformers
from hidden_states_extract import render, render_plain
from transformers import AutoTokenizer

FILES = (
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else "missing"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--awq", type=Path, required=True, help="AWQ model folder used by the study"
    )
    parser.add_argument("--official", type=Path, required=True, help="official tokenizer files")
    parser.add_argument("--runs", type=Path, default=Path("truncated/hidden_states/runs"))
    parser.add_argument("--out", type=Path, required=True, help="markdown report")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    lines = ["# Tokenizer check: official Qwen3.6-35B-A3B vs the AWQ copy", ""]
    lines += [
        f"transformers {transformers.__version__}",
        "",
        "| File | AWQ | Official |",
        "| --- | --- | --- |",
    ]
    lines += [f"| {f} | {digest(args.awq / f)} | {digest(args.official / f)} |" for f in FILES]
    awq = AutoTokenizer.from_pretrained(args.awq)
    official = AutoTokenizer.from_pretrained(args.official)
    files = sorted(args.runs.glob("*/*.json"))
    prompts = different = 0
    for path in files:
        record = json.loads(path.read_text())
        messages = record["messages"]
        for count in sorted({*record["starts"].values(), record["end"]}):
            prompts += 1
            different += render(awq, messages[:count]) != render(official, messages[:count])
        for count in record["sentinels"].values():
            if any(m["role"] == "user" for m in messages[:count]):
                prompts += 1
                different += render_plain(awq, messages[:count]) != render_plain(
                    official, messages[:count]
                )
    lines += [
        "",
        f"Chat templates equal as text: {awq.chat_template == official.chat_template}",
        "",
        f"Prompts rendered with each folder's own tokenizer ({len(files)} runs, every agent message, "
        f"the end and the user-message sentinels): {prompts}; with different token ids: {different}",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if different == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
