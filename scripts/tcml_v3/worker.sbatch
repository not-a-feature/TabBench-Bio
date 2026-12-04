#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G

set -euo pipefail

STAGE="${1:?Usage: worker.sbatch <prepare|smoke|cpu|gpu|finalize>}"
REPO_ROOT="${REPO_ROOT:-$(pwd)}"
RUN_ROOT="${RUN_ROOT:?Set RUN_ROOT to the v3.0 run root}"
VENV_ROOT="${VENV_ROOT:-$RUN_ROOT/.venvs}"
THREADS="${SLURM_CPUS_PER_TASK:-16}"

STANDARD_PY="$VENV_ROOT/standard/bin/python"
if [[ ! -x "$STANDARD_PY" ]]; then
    echo "Missing standard v3.0 interpreter: $STANDARD_PY" >&2
    exit 1
fi

exec "$STANDARD_PY" "$REPO_ROOT/scripts/tcml_v3/run.py" \
    "$STAGE" \
    --run-root "$RUN_ROOT" \
    --venv-root "$VENV_ROOT" \
    --threads "$THREADS" \
    --job-offset "${JOB_OFFSET:-0}"
