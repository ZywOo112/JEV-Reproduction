#!/usr/bin/env bash
#SBATCH --job-name=jev-reproduce
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the repository root}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export JEV_CHECKPOINT_TMPDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"

phase="${1:?Specify train or evaluate}"
shift
case "$phase" in
  train) script=scripts/train/train_decision.py ;;
  evaluate) script=scripts/eval/evaluate_openjev.py ;;
  *) printf 'Unknown phase: %s\n' "$phase" >&2; exit 2 ;;
esac
exec "${JEV_PYTHON:-python}" -B "$script" "$@"
