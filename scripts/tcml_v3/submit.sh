#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ROOT="$REPO_ROOT/runs/v3_clean"
VENV_ROOT=""
MAX_CPU_CONCURRENT=16
MAX_GPU_CONCURRENT=8
ARRAY_CHUNK_SIZE=1000
DRY_RUN=0
RESUME=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-root)
            RUN_ROOT="$2"
            shift 2
            ;;
        --venv-root)
            VENV_ROOT="$2"
            shift 2
            ;;
        --max-cpu-concurrent)
            MAX_CPU_CONCURRENT="$2"
            shift 2
            ;;
        --max-gpu-concurrent)
            MAX_GPU_CONCURRENT="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --resume)
            RESUME=1
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

LOG_DIR="$RUN_ROOT/logs"

if [[ "$RESUME" -eq 1 ]]; then
    if [[ ! -f "$RUN_ROOT/control/jobs.json" || ! -f "$RUN_ROOT/results/split_manifest.json" || ! -f "$RUN_ROOT/control/smoke.ok" ]]; then
        echo "--resume requires existing control/jobs.json, results/split_manifest.json, and control/smoke.ok under $RUN_ROOT" >&2
        exit 1
    fi
    read -r CPU_COUNT GPU_COUNT SAVED_VENV_ROOT < <(
        python3 -c \
            "import json, sys; p = json.load(open(sys.argv[1])); print(len(p['cpu_jobs']), len(p['gpu_jobs']), p['venv_root'])" \
            "$RUN_ROOT/control/jobs.json"
    )
    if [[ -n "$VENV_ROOT" && "$VENV_ROOT" != "$SAVED_VENV_ROOT" ]]; then
        echo "--resume --venv-root ($VENV_ROOT) does not match saved plan venv_root ($SAVED_VENV_ROOT)" >&2
        exit 1
    fi
    VENV_ROOT="$SAVED_VENV_ROOT"
else
    VENV_ROOT="${VENV_ROOT:-$RUN_ROOT/.venvs}"
    read -r CPU_COUNT GPU_COUNT < <(python3 "$REPO_ROOT/scripts/tcml_v3/plan.py" --repo-root "$REPO_ROOT" --count-only)
    if [[ "$CPU_COUNT" -le 0 || "$GPU_COUNT" -le 0 ]]; then
        echo "Unexpected job counts: cpu=$CPU_COUNT gpu=$GPU_COUNT" >&2
        exit 1
    fi
    if [[ -e "$RUN_ROOT" ]]; then
        echo "Refusing to start a clean-slate v3.0 run in an existing directory: $RUN_ROOT" >&2
        echo "Choose a new --run-root, or pass --resume to continue an existing v3.0 run." >&2
        exit 1
    fi
    if [[ "$DRY_RUN" -eq 0 ]]; then
        mkdir -p "$(dirname "$RUN_ROOT")"
        mkdir "$RUN_ROOT"
        mkdir -p "$LOG_DIR"
    fi
fi

if [[ "$CPU_COUNT" -le 0 || "$GPU_COUNT" -le 0 ]]; then
    echo "Unexpected job counts: cpu=$CPU_COUNT gpu=$GPU_COUNT" >&2
    exit 1
fi

EXPORT_VARS="ALL,REPO_ROOT=$REPO_ROOT,RUN_ROOT=$RUN_ROOT,VENV_ROOT=$VENV_ROOT,EXPECTED_CPU_COUNT=$CPU_COUNT,EXPECTED_GPU_COUNT=$GPU_COUNT"

submit() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] sbatch %s\n' "$*" >&2
        echo "DRY_$RANDOM"
    else
        mkdir -p "$LOG_DIR"
        sbatch --parsable "$@"
    fi
}

submit_chunked_array() {
    local stage="$1"
    local total="$2"
    local max_conc="$3"
    local base_dep="$4"
    shift 4
    local extra_args=("$@")
    local ids=()
    local prev_id=""
    local offset=0
    local chunk_idx=0
    while [[ "$offset" -lt "$total" ]]; do
        local remaining=$((total - offset))
        local count="$ARRAY_CHUNK_SIZE"
        if [[ "$remaining" -lt "$count" ]]; then
            count="$remaining"
        fi
        local max_idx=$((count - 1))
        local job_name="tbb-v3-${stage}"
        if [[ "$total" -gt "$ARRAY_CHUNK_SIZE" ]]; then
            job_name="tbb-v3-${stage}-${chunk_idx}"
        fi
        local dep_args=()
        local dep_spec=""
        if [[ -n "$base_dep" && -n "$prev_id" ]]; then
            dep_spec="${base_dep},afterany:${prev_id}"
        elif [[ -n "$base_dep" ]]; then
            dep_spec="$base_dep"
        elif [[ -n "$prev_id" ]]; then
            dep_spec="afterany:${prev_id}"
        fi
        if [[ -n "$dep_spec" ]]; then
            dep_args=(--dependency="$dep_spec" --kill-on-invalid-dep=yes)
        fi
        local job_id
        job_id=$(submit \
            --job-name="$job_name" \
            ${dep_args[@]+"${dep_args[@]}"} \
            ${extra_args[@]+"${extra_args[@]}"} \
            --array="0-${max_idx}%${max_conc}" \
            --export="${EXPORT_VARS},JOB_OFFSET=${offset}" \
            --output="$LOG_DIR/${job_name}-%A_%a.out" \
            "$REPO_ROOT/scripts/tcml_v3/worker.sbatch" "$stage") || return 1
        if [[ -z "$job_id" ]]; then
            echo "Empty SLURM job ID returned for ${job_name}" >&2
            return 1
        fi
        ids+=("$job_id")
        prev_id="$job_id"
        offset=$((offset + count))
        chunk_idx=$((chunk_idx + 1))
    done
    local IFS=":"
    echo "${ids[*]}"
}

BASE_WORKER_DEP=""

if [[ "$RESUME" -eq 0 ]]; then
    ENV_JOB=$(submit \
        --job-name=tbb-v3-env \
        --partition=day \
        --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=06:00:00 \
        --export="$EXPORT_VARS" \
        --output="$LOG_DIR/tbb-v3-env-%j.out" \
        "$REPO_ROOT/scripts/tcml_v3/setup.sbatch")

    PREP_JOB=$(submit \
        --job-name=tbb-v3-prep \
        --dependency="afterok:${ENV_JOB}" \
        --kill-on-invalid-dep=yes \
        --partition=day \
        --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=06:00:00 \
        --export="$EXPORT_VARS" \
        --output="$LOG_DIR/tbb-v3-prep-%j.out" \
        "$REPO_ROOT/scripts/tcml_v3/worker.sbatch" prepare)

    SMOKE_JOB=$(submit \
        --job-name=tbb-v3-smoke \
        --dependency="afterok:${PREP_JOB}" \
        --kill-on-invalid-dep=yes \
        --partition=day \
        --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=01:00:00 \
        --export="$EXPORT_VARS" \
        --output="$LOG_DIR/tbb-v3-smoke-%j.out" \
        "$REPO_ROOT/scripts/tcml_v3/worker.sbatch" smoke)

    BASE_WORKER_DEP="afterok:${SMOKE_JOB}"
fi

CPU_JOBS=$(submit_chunked_array \
    cpu "$CPU_COUNT" "$MAX_CPU_CONCURRENT" "$BASE_WORKER_DEP" \
    --partition=day \
    --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=24:00:00)

GPU_JOBS=$(submit_chunked_array \
    gpu "$GPU_COUNT" "$MAX_GPU_CONCURRENT" "$BASE_WORKER_DEP" \
    --partition=L40Sday --account=l40s --gres=gpu:L40S:1 \
    --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=24:00:00)

FINALIZE_JOB=$(submit \
    --job-name=tbb-v3-finalize \
    --dependency="afterok:${CPU_JOBS}:${GPU_JOBS}" \
    --kill-on-invalid-dep=yes \
    --partition=day \
    --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=04:00:00 \
    --export="$EXPORT_VARS" \
    --output="$LOG_DIR/tbb-v3-finalize-%j.out" \
    "$REPO_ROOT/scripts/tcml_v3/worker.sbatch" finalize)

echo "Submitted TabBench-Bio v3.0 pipeline (resume=$RESUME):"
echo "  RUN_ROOT:      $RUN_ROOT"
echo "  VENV_ROOT:     $VENV_ROOT"
if [[ "$RESUME" -eq 0 ]]; then
    echo "  tbb-v3-env:    $ENV_JOB"
    echo "  tbb-v3-prep:   $PREP_JOB"
    echo "  tbb-v3-smoke:  $SMOKE_JOB"
fi
echo "  tbb-v3-cpu:    $CPU_JOBS ($CPU_COUNT jobs)"
echo "  tbb-v3-gpu:    $GPU_JOBS ($GPU_COUNT jobs)"
echo "  tbb-v3-final:  $FINALIZE_JOB"
