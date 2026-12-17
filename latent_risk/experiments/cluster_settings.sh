# Sourced by the cluster scripts: fills the cluster settings that are not set in the environment
# from cluster.local.env next to this file (gitignored; format and meaning: cluster.example.env).
_cluster_env="$(dirname "${BASH_SOURCE[0]}")/cluster.local.env"
if [ -f "$_cluster_env" ]; then
  while IFS='=' read -r _key _value; do
    [[ "$_key" =~ ^[A-Z_][A-Z0-9_]*$ ]] && [ -z "${!_key:-}" ] && export "$_key=$_value"
  done <"$_cluster_env"
fi
unset _cluster_env _key _value

# need VAR...: stop with a hint when a setting is missing
need() {
  local v
  for v in "$@"; do
    [ -n "${!v:-}" ] || { echo "set $v (latent_risk/experiments/cluster.local.env, see cluster.example.env)" >&2; exit 2; }
  done
}

# slurm_opts gpu|cpu: SLURM_OPTS = the account (and mail address, if set) for sbatch
slurm_opts() {
  local var=SLURM_ACCOUNT_${1^^}
  need "$var"
  SLURM_OPTS=(--account="${!var}")
  [ -n "${SLURM_MAIL:-}" ] && SLURM_OPTS+=(--mail-user="$SLURM_MAIL")
  return 0
}
