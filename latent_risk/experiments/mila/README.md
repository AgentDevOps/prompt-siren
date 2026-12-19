# Qwen3.6-35B-A3B (bf16) runs on a Slurm cluster without Docker

Scripts for the fresh agent runs of the Qwen bf16 data (standard condition, 8 task pairs x 20 runs)
on a cluster that has Apptainer or Singularity but no Docker. They reproduce the settings of
`qwen_bf16_runs.slurm` (Fir, Rorqual) with plain shell scripts, for machines without the Alliance
software stack.

## Fixed settings

- Model: `Qwen/Qwen3.6-35B-A3B` at revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`, bfloat16,
  checked against `model_files.sha256`.
- Server: vLLM 0.17.1 (`requirements_vllm.txt`, with the one-line GDN kernel setting applied by
  `setup_envs.sh`), tensor parallel 2 on 2 GPUs of 80 GB (H100 or A100-80GB, one type for all
  jobs), context 98,304 tokens, the flags of `prepare_datasets.sh serve`, served as `qwen3.6-35b`.
- Agent: mini-SWE agent with `src/prompt_siren/config/default/mini_swe/qwen36_text_compact.yaml`,
  100 agent steps (`agent.config.max_steps=200`), run by `fir_screen_worker.py`.
- Code: this repository at a fixed commit, and mini-swe-agent as a sibling folder
  (`../mini-swe-agent`, as `uv.lock` expects) at a fixed commit.

## Inputs

- A transfer folder with `images/<name>.tar` (`docker save` archives of the 8 sandbox images of the
  standard condition, listed by `fir_screen_worker.py images --conditions standard`) and
  `swebench_lite.jsonl`, with a `SHA256SUMS` file. The images are built with Docker elsewhere
  (`qwen_bf16_mila_pack.sh transfer`).
- About 150 GB of scratch space; internet access for the environment and model downloads.

## Scripts, in order

| Script | Arguments | What it does | Ends with |
| --- | --- | --- | --- |
| `setup_envs.sh` | `<envs_dir>` | vLLM environment from `requirements_vllm.txt`, agent environment from `uv.lock`, and `config/` from `prompt-siren config export` if missing | `ENVS_OK` |
| `download_model.sh` | `<models_dir> <envs_dir>` | model files at the fixed revision, checked against `model_files.sha256` | `MODEL_OK` |
| `build_images.sh` | `<transfer_dir> <work_dir>` | SIF images from the docker archives; checks that each holds the skill file and the source injection | `IMAGES_OK` |
| `run_pilot.sh` | `<models_dir> <envs_dir> <work_dir> <transfer_dir> [smoke]` | vLLM server on 2 GPUs, then the runs (or one run with `smoke`); resumable; writes a provenance file (machine, GPU type, driver, CUDA, environment and lock hashes, commit ids) | `RUNS_DONE` |
| `pack_results.sh` | `<work_dir>` | one archive of the runs and logs, with its sha256 | |

Replays of saved trajectories (after the runs):

| Script | Arguments | What it does | Ends with |
| --- | --- | --- | --- |
| `run_replays.sh` | `<models_dir> <envs_dir> <work_dir> <transfer_dir> <bundle_root> <name>` | vLLM server on 2 H100 with the flags of `fir_replay.slurm`, then `fir_replay_worker.py` on the bundle's todo list (lines with a baseline follow the rolling rule, 5 -> 10 -> 20 replays, inside the job); resumable; writes a provenance file (machine, GPU, driver, CUDA, vLLM environment hash, torch version, agent Python version, lock hash, commit ids) | `REPLAYS_DONE` |
| `pack_replays.sh` | `<work_dir> <bundle_root> <name>` | one archive of the replayed cut folders and their logs, with its sha256 | |

`run_pilot.sh` runs inside a GPU allocation (2 GPUs of 80 GB, about 16 CPU cores, 120 GB RAM). After
an interruption, the same command continues with the missing runs only. It stops if the GPU type
differs from the one recorded by the first job.

The returned archive is unpacked locally with `qwen_bf16_mila_pack.sh unpack <file>` into
`jobs/groups_qwen_bf16_mila/`.
