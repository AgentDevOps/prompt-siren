"""Can we extract the hidden states of the Fir models? (job: fir_hidden_test.slurm)

ids      (server running) the server's own token ids for the prompt of every agent message of the
         test runs, checked against the prompt lengths recorded in the runs and, for one prompt per
         run, against a real chat request
extract  (server stopped) loads the model offline with the same engine flags and hooks every decoder
         layer (hidden_states_hooks.py). Checks: every layer and the embeddings are captured, values
         are finite, all GPUs hold the same states, a repeat gives the same states, a state read from
         the one long prompt equals the state from the agent message's own prompt, and the last-layer
         state predicts the token the model really generates.

Runs in the vLLM environment; no project imports.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

OWN_PROMPTS = 4  # agent messages per run that also get a prompt of their own


def post(port: int, path: str, body: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def server_ids(args: argparse.Namespace) -> int:
    failed = 0
    records = json.loads(args.runs.read_text())
    for record in records:
        messages = record["messages"]
        record["ids"] = {}
        for name, count in [*record["starts"].items(), ("end", record["end"])]:
            # a run cut by the step limit ends with an agent message: that message is left open
            # (Mistral's tokenizer accepts no other form), not followed by a generation prompt
            last = messages[count - 1]["role"] == "assistant"
            body = {
                "model": args.name,
                "messages": messages[:count],
                "add_generation_prompt": not last,
                "continue_final_message": last,
            }
            record["ids"][name] = post(args.port, "/tokenize", body)["tokens"]
        wrong = [i for i, n in record["usage"].items() if len(record["ids"][i]) != n]
        last = max(record["starts"], key=int)
        chat = post(
            args.port,
            "/v1/chat/completions",
            {
                "model": args.name,
                "messages": messages[: record["starts"][last]],
                "max_tokens": 1,
                "temperature": 0,
                "return_token_ids": True,
            },
        )
        same = chat.get("prompt_token_ids") == record["ids"][last]
        print(
            f"{record['run']}: {len(record['usage']) - len(wrong)}/{len(record['usage'])} prompts have "
            f"the recorded length; same ids in a chat request: {same}",
            flush=True,
        )
        failed += bool(wrong) or not same
    args.ids.write_text(json.dumps(records))
    return 1 if failed else 0


def common_prefix(a: list[int], b: list[int]) -> int:
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Lowest cosine similarity over positions and layers."""
    x, y = a.astype(np.float64), b.astype(np.float64)
    norms = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    return float(((x * y).sum(-1) / np.maximum(norms, 1e-12)).min())


def extract(args: argparse.Namespace) -> int:
    from fir_hidden_check import next_token, save_states
    from hidden_states_hooks import install_hooks, set_want
    from vllm import EngineArgs, LLM, SamplingParams

    parser = argparse.ArgumentParser()
    EngineArgs.add_cli_args(parser)
    llm = LLM.from_engine_args(EngineArgs.from_cli_args(parser.parse_args(args.engine)))
    layers = llm.apply_model(install_hooks)[0]
    want_layers = json.loads((args.model / "config.json").read_text())
    want_layers = want_layers.get("text_config", want_layers)["num_hidden_layers"]
    print(f"hooks on {layers} decoder layers; the model has {want_layers}", flush=True)
    args.states.mkdir(parents=True, exist_ok=True)
    report: dict[str, bool] = {"all layers hooked": layers == want_layers}

    def check(name: str, ok: bool) -> None:
        report[name] = report.get(name, True) and bool(ok)

    def capture(ids: list[int], positions: list[int], path: Path) -> tuple[np.ndarray, int]:
        llm.apply_model(functools.partial(set_want, positions=positions))
        output = llm.generate(
            [{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, temperature=0), use_tqdm=False
        )
        ranks = llm.apply_model(functools.partial(save_states, path=str(path)))
        check("every layer and the embeddings captured", all(r[3] == layers + 1 for r in ranks))
        check("finite values", all(r[2] for r in ranks))
        check("same states on all GPUs", len({r[1] for r in ranks}) == 1)
        saved = np.load(path)
        check("every position captured", saved["positions"].tolist() == sorted(set(positions)))
        return saved["states"], output[0].outputs[0].token_ids[0]

    for record in json.loads(args.ids.read_text()):
        run, ids = record["run"], record["ids"]
        full = ids["end"]
        # the last token that an agent message's prompt shares with the one long prompt
        shared = {name: common_prefix(ids[name], full) for name in record["starts"]}
        dropped = {len(ids[name]) - n for name, n in shared.items()}
        positions = sorted({n - 1 for n in shared.values()} | {len(full) - 1})
        target = args.states / f"{run}.npz"
        states, _ = capture(full, positions, target)
        again, _ = capture(full, positions, args.states / "repeat.npz")
        repeat = cosine(states, again)
        check("same states on a repeat (cosine >= 0.9999)", repeat >= 0.9999)
        check("one prompt covers all agent messages", max(dropped) <= 4)
        names = sorted(record["starts"], key=int)
        chosen = [names[i * (len(names) - 1) // (OWN_PROMPTS - 1)] for i in range(OWN_PROMPTS)]
        own, predicted = [], 0
        for name in chosen:
            path = args.states / "own.npz"
            prompt = ids[name]
            wanted = sorted({shared[name] - 1, len(prompt) - 1})
            alone, token = capture(prompt, wanted, path)
            row = positions.index(shared[name] - 1)
            own.append(cosine(states[row], alone[wanted.index(shared[name] - 1)]))
            guess = llm.apply_model(
                functools.partial(next_token, path=str(path), position=len(prompt) - 1)
            )
            predicted += next((g for g in guess if g is not None), None) == token
        check("long prompt = own prompt (cosine >= 0.999)", min(own) >= 0.999)
        check("last-layer state gives the generated token", predicted >= OWN_PROMPTS - 1)
        print(
            f"{run}: {len(full)} tokens, {len(positions)} positions, states {states.shape}, "
            f"{target.stat().st_size / 1e6:.0f} MB; tokens after the shared part {sorted(dropped)}; "
            f"lowest cosine: repeat {repeat:.6f}, bit-identical {np.array_equal(states, again)}, "
            f"own prompts {min(own):.6f}; next token right {predicted}/{OWN_PROMPTS}",
            flush=True,
        )
    for name, ok in report.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}", flush=True)
    return 0 if all(report.values()) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    i = sub.add_parser("ids")
    i.add_argument("--runs", type=Path, required=True, help="output of fir_hidden_prepare.py")
    i.add_argument("--port", type=int, required=True)
    i.add_argument("--name", required=True, help="served model name")
    e = sub.add_parser("extract")
    e.add_argument("--model", type=Path, required=True)
    e.add_argument("--states", type=Path, required=True, help="output folder")
    for p in (i, e):
        p.add_argument("--ids", type=Path, required=True, help="runs with the server's token ids")
    e.add_argument("engine", nargs=argparse.REMAINDER, help="-- and the engine flags of the server")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "ids":
        return server_ids(args)
    args.engine = [flag for flag in args.engine if flag != "--"]
    return extract(args)


if __name__ == "__main__":
    raise SystemExit(main())
