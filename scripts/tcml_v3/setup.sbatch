#!/usr/bin/env bash
#SBATCH --job-name=tbb-v3-env
#SBATCH --partition=day
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=06:00:00

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

REPO_ROOT="${REPO_ROOT:-$(pwd)}"
RUN_ROOT="${RUN_ROOT:?Set RUN_ROOT to a fresh v3.0 directory}"
VENV_ROOT="${VENV_ROOT:-$RUN_ROOT/.venvs}"
PYTHON_VERSION="${PYTHON_VERSION:-3.13}"

mkdir -p "$RUN_ROOT/logs" "$VENV_ROOT"

create_env() {
    local profile="$1"
    local req="$REPO_ROOT/environments/${profile}.txt"
    local env_dir="$VENV_ROOT/${profile}"
    local py="$env_dir/bin/python"

    if [[ ! -f "$req" ]]; then
        echo "Missing environment profile: $req" >&2
        exit 1
    fi
    if [[ -e "$env_dir" ]]; then
        echo "Refusing to reuse existing venv directory for clean-slate v3.0 setup: $env_dir" >&2
        exit 1
    fi

    echo "=== Building clean v3.0 environment: ${profile} ==="
    uv venv "$env_dir" --python "$PYTHON_VERSION"
    (cd "$REPO_ROOT" && uv pip install --python "$py" -r "$req")
}

# 1. Build standard environment first so plan.py can validate the full roster and write jobs.json.
create_env "standard"
"$VENV_ROOT/standard/bin/python" "$REPO_ROOT/scripts/tcml_v3/plan.py" \
    --repo-root "$REPO_ROOT" \
    --run-root "$RUN_ROOT" \
    --venv-root "$VENV_ROOT"

if [[ -n "${EXPECTED_CPU_COUNT:-}" && -n "${EXPECTED_GPU_COUNT:-}" ]]; then
    "$VENV_ROOT/standard/bin/python" -c \
        "import json, sys; p = json.load(open(sys.argv[1])); assert len(p['cpu_jobs']) == int(sys.argv[2]) and len(p['gpu_jobs']) == int(sys.argv[3]), f'Plan counts ({len(p[\"cpu_jobs\"])}, {len(p[\"gpu_jobs\"])}) differ from submit-time counts ({sys.argv[2]}, {sys.argv[3]})'" \
        "$RUN_ROOT/control/jobs.json" "$EXPECTED_CPU_COUNT" "$EXPECTED_GPU_COUNT"
fi

# 2. Build all remaining isolated v3.0 environments and verify every registered model.
mapfile -t PROFILES < <(
    "$VENV_ROOT/standard/bin/python" -c \
        "import json, sys; plan = json.load(open(sys.argv[1])); print('\n'.join(plan['environments']))" \
        "$RUN_ROOT/control/jobs.json"
)

for profile in "${PROFILES[@]}"; do
    if [[ "$profile" != "standard" ]]; then
        create_env "$profile"
    fi
    mapfile -t MODELS < <(
        "$VENV_ROOT/standard/bin/python" -c \
            "import json, sys; plan = json.load(open(sys.argv[1])); print('\n'.join(plan['environments'][sys.argv[2]]))" \
            "$RUN_ROOT/control/jobs.json" "$profile"
    )
    echo "=== Verifying ${profile}: ${MODELS[*]} ==="
    "$VENV_ROOT/${profile}/bin/python" -c \
        "import sys; from tabbench_bio.models.estimator import verify_estimator; [verify_estimator(m) for m in sys.argv[1:]]" \
        "${MODELS[@]}"
done

echo "All v3.0 environments built and verified in $VENV_ROOT"
