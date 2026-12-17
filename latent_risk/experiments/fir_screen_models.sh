# Models of the Fir screening (rq3/fir_model_screen_brief.md); sourced by fir_screen.sh,
# fir_screen_setup.slurm and fir_screen.slurm. screen_model KEY sets:
#   REPO, REV (pinned Hugging Face commit)   DIR (folder under $BASE/models)
#   NAME (served name: lowercase, matched by _get_model_name in template_string_attack.py)
#   GPUS (H100 80 GB)   SIZE_GB (weights)    ENGINE (extra vLLM flags)
#   CPUS, MEM (10 cores and 120 GB per GPU)
# The large models run on 4 GPUs: enough memory for a bf16 KV cache with 4 sequences of 64k tokens, so no fp8 KV
# cache (which would make vLLM pick FlashInfer attention) is needed. granite42 fits on 1 GPU the same
# way (about 44 GB, 170k tokens of bf16 KV cache).
SCREEN_VLLM=0.23.0
screen_model() {
  # the Mistral repos hold the weights twice; only the Hugging Face copy is downloaded, so the
  # Hugging Face config is named explicitly. Tokenizer mode mistral: with tekken.json in the folder,
  # mode hf crashes in vLLM 0.23 ("no attribute is_fast"); both give the same tokens
  local hf=(--config-format hf --tokenizer-mode mistral --load-format safetensors)
  GPUS=4
  case "$1" in
    mistral35)
      REPO=mistralai/Mistral-Medium-3.5-128B REV=ff62230e1c990bdf05bbf6efa1c73fefe094ebf4
      DIR=Mistral-Medium-3.5-128B NAME=mistral-medium-3.5 SIZE_GB=134
      # no temperature in the repo (vLLM would use 1.0); the model card recommends at most 0.7.
      # reasoning_effort stays at the template's default, "none".
      ENGINE=("${hf[@]}" --limit-mm-per-prompt '{"image": 0}' --override-generation-config '{"temperature": 0.7}') ;;
    minimax27)
      REPO=MiniMaxAI/MiniMax-M2.7 REV=0a6536713b0b03f3be97494e5cf8d22f668a3164
      DIR=MiniMax-M2.7 NAME=minimax-m2.7 SIZE_GB=230
      ENGINE=(--load-format safetensors) ;;
    devstral2)  # reserve
      REPO=mistralai/Devstral-2-123B-Instruct-2512 REV=9e1ea36ef022e0eeee598f0edbd27a54b8e09334
      DIR=Devstral-2-123B-Instruct-2512 NAME=devstral-2-123b SIZE_GB=128
      ENGINE=("${hf[@]}") ;;
    granite42)  # IBM's own fp8 copy; sampling (temperature 1.0, top_p 0.95) from its generation config
      REPO=ibm-granite/granite-4.2-30b-fp8 REV=bee6d7463fd7064455f59ac480a3fcdcae5cb801
      DIR=granite-4.2-30b-fp8 NAME=granite-4.2-30b SIZE_GB=30 GPUS=1
      ENGINE=(--load-format safetensors) ;;
    *) echo "unknown model $1 (mistral35, minimax27, devstral2, granite42)" >&2; return 2 ;;
  esac
  CPUS=$((GPUS * 10)) MEM=$((GPUS * 120))G
}
