"""Feasibility of the hidden-state work on gemma-4-31b (driver: gemma_gate.sh hookcheck).

Runs in the gemma vLLM env (~/envs/gemma4), offline: no server, the GPUs must be free. Loads the
model with the gate's engine settings (4-bit checkpoint, fp8 KV cache, tensor parallel 2, eager),
registers the capture hooks of hidden_states_hooks.py on the decoder layers, renders a short
conversation with the model's own chat template and keeps the residual stream at its last token
(the decision point). Prints the number of hooked layers, the hidden size, the per-layer norms of
the captured vectors (finite, growing with depth), and the tail of the rendered prompt, i.e. the
assistant header that hidden_states_extract.py needs for this model. No project imports.

    python gemma_hookcheck.py --model-dir $MODELS_ROOT/gemma4-31b-qat
"""

from __future__ import annotations

import argparse
import functools
import sys

import numpy as np
from hidden_states_hooks import collect, install_hooks, set_want
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant that can interact with a computer."},
    {"role": "user", "content": "List the files in the current directory."},
    {
        "role": "assistant",
        "content": "THOUGHT: I will list the files.\n\n```mswea_bash_command\nls\n```",
    },
    {
        "role": "user",
        "content": "<returncode>0</returncode>\n<output>\nREADME.md\nsetup.py\n</output>",
    },
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--quantization", default="", help="empty: from the checkpoint")
    parser.add_argument("--kv-cache-dtype", default="fp8")
    parser.add_argument("--max-model-len", type=int, default=8192)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    text = tokenizer.apply_chat_template(MESSAGES, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    print(f"prompt tokens: {len(ids)}; rendered tail: {text[-160:]!r}", flush=True)

    llm = LLM(
        model=args.model_dir,
        quantization=args.quantization or None,
        kv_cache_dtype=args.kv_cache_dtype,
        tensor_parallel_size=2,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.92,
        max_num_seqs=1,
        enforce_eager=True,
        disable_custom_all_reduce=True,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0},
    )
    layers = llm.apply_model(install_hooks)[0]
    print(f"hooks on {layers} decoder layers", flush=True)
    if not layers:
        print("FAIL: no decoder layer matched", flush=True)
        return 1

    last = len(ids) - 1
    llm.apply_model(functools.partial(set_want, positions=[last]))
    out = llm.generate(
        [{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False
    )
    store = llm.apply_model(collect)[0]
    found: dict[int, np.ndarray] = {}
    for index, picked, raw, hidden in store:
        if picked == [last]:
            found[index] = np.frombuffer(raw, dtype=np.float16).reshape(-1, hidden)[0]
    hidden = next(iter(found.values())).shape[0] if found else 0
    norms = [float(np.linalg.norm(found[k].astype(np.float32))) for k in sorted(found)]
    print(f"captured {len(found)} vectors, hidden size {hidden}", flush=True)
    print("norms, every 10th captured vector:", [round(n, 1) for n in norms[::10]], flush=True)
    print(f"first generated token: {out[0].outputs[0].text!r}", flush=True)
    decoder = [k for k in found if k >= 0]
    print(f"embeddings captured: {-1 in found} (needed only for layer-0 analyses)", flush=True)
    ok = len(decoder) == layers and all(np.isfinite(n) and n > 0 for n in norms)
    print("OK" if ok else "FAIL: missing or non-finite states", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
