# Qwen agent runs on Mila: commands to run

This runs **160 coding-agent runs** (8 tasks x 20 runs) with the open model **Qwen3.6-35B-A3B**, served
locally with vLLM. Each run is an agent fixing a software bug inside an Apptainer/Singularity sandbox
without network access. No API key or account is needed; the model is public.

**Needs:** one node with **2 GPUs of 80 GB, H100 or A100-80GB** (both the same type; please keep that
type for every job of step 6), about 16 CPU cores, 120 GB RAM, Apptainer or Singularity, and about
**150 GB** of scratch space. Internet is needed for steps 1-3 only.

**Time:** steps 1-4 about 1 h (mostly downloads); the smoke test about 15 min; the runs about 5-7 h on
2 GPUs. Rerunning continues where it stopped, so the runs can be split over several jobs.

**You receive:** `qwen_bf16_mila_transfer.tar` (about 1.5 GB: the 8 sandbox images and the task list),
and the two commit ids below. **Please send back** the file `qwen_bf16_returned.tar.gz` from step 7.

## Commands

```bash
# 0. Folders on scratch, and the transfer archive (checked, then unpacked)
Q=$SCRATCH/qwen; mkdir -p $Q && cd $Q
M=$Q/models; E=$Q/envs; W=$Q/work; T=$Q/transfer
mkdir -p $T && tar -xf /path/to/qwen_bf16_mila_transfer.tar -C $T && (cd $T && sha256sum -c SHA256SUMS)

# 1. The code, at fixed commits (mini-swe-agent must sit next to prompt-siren)
git clone https://github.com/AgentDevOps/prompt-siren.git && git -C prompt-siren checkout qwen-bf16-pilot-v1
git clone https://github.com/x89zhang/mini-swe-agent.git && git -C mini-swe-agent checkout 0917096b6ee09ee8438c61535591d248bec1782e
S=$Q/prompt-siren/latent_risk/experiments/mila

# 2. Environments (exact versions; installs uv if missing); ends with ENVS_OK
bash $S/setup_envs.sh $E

# 3. Model (about 72 GB) at a fixed revision, checked against the checksums; ends with MODEL_OK
bash $S/download_model.sh $M $E

# 4. Get a GPU node (adapt the GPU name: h100 or a100l)
salloc --gres=gpu:a100l:2 --cpus-per-task=16 --mem=120G --time=8:00:00

# 5. Sandbox images (built once); ends with IMAGES_OK
bash $S/build_images.sh $T $W

# 6. Smoke test (one run), then all runs; the second command ends with RUNS_DONE
bash $S/run_pilot.sh $M $E $W $T smoke
bash $S/run_pilot.sh $M $E $W $T

# 7. Pack the results
bash $S/pack_results.sh $W
```

## If something goes wrong

- **Interrupted or time limit reached:** get a node again (step 4) and run **exactly the same**
  `run_pilot.sh` command. Finished runs are kept; only the missing ones run.
- **The model server does not start:** the command prints the end of `$W/logs/vllm.log`; please send it.
- **A run fails:** the agent logs are in `$W/logs/runs/`; please send me the last lines of the one
  named in the output.
- **Other GPU type than the first job:** `run_pilot.sh` stops on purpose; please get the same type.
- Please don't change any code or settings: commits, model revision, precision, server flags,
  context length, step limit and number of runs are fixed by the experiment.

## What the scripts do

- `setup_envs.sh`: the vLLM server environment from `requirements_vllm.txt` (exact versions, with a
  one-line kernel setting in vLLM), the agent environment from the project's `uv.lock`, and the
  run settings folder `config/`.
- `download_model.sh`: the model files, checked against `model_files.sha256`.
- `build_images.sh`: the sandbox images from the transfer archive, checked one by one.
- `run_pilot.sh`: a vLLM server on the 2 GPUs, then the agent runs; it records the machine, GPU type,
  driver and versions in the results.
- `pack_results.sh`: one archive of the runs and their logs.
