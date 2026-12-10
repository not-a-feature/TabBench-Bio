"""Stage runner for clean-slate TabBench-Bio v3.0 SLURM jobs on TCML."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from tabbench_bio.benchmark import TabBenchBio
from tabbench_bio.bio import get_spec, is_bio_dataset
from tabbench_bio.config import load_config
from tabbench_bio.exclusions import materialize_dummy_skips, materialize_exclusions
from tabbench_bio.result_store import ResultRepository, consolidate_results
from tabbench_bio.seeds import get_seeds


def _venv_python(venv_root: Path, profile: str) -> Path:
    executable = (
        venv_root / profile / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    )
    assert executable.is_file(), f"Missing v3.0 interpreter for profile {profile!r}: {executable}"
    return executable


def _worker_env(
    *,
    python: Path,
    device: str,
    threads: int,
    writer_id: str,
    read_writers: tuple[str, ...] | None = None,
) -> dict[str, str]:
    assert device in ("cpu", "gpu"), f"Invalid device: {device!r}"
    assert threads >= 1, f"threads must be >= 1, got {threads}"
    env = dict(os.environ)
    env["VIRTUAL_ENV"] = str(python.parent.parent)
    env["PATH"] = str(python.parent) + os.pathsep + env["PATH"]
    if "PYTHONHOME" in env:
        del env["PYTHONHOME"]
    for key in (
        "TABBENCH_BIO_RESOURCE_TIER",
        "TABBENCH_RESOURCE_PROFILE",
        "TABBENCH_MODEL_HARDWARE",
    ):
        if key in env:
            del env[key]
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["TABBENCH_FORCE_CPU"] = "1"
    else:
        visible = env["CUDA_VISIBLE_DEVICES"] if "CUDA_VISIBLE_DEVICES" in env else ""
        assert visible.strip(), "GPU stage requires CUDA_VISIBLE_DEVICES from SLURM"
        env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[0]
        if "TABBENCH_FORCE_CPU" in env:
            del env["TABBENCH_FORCE_CPU"]
        env["TABBENCH_STRICT_HARDWARE"] = "1"
    for key in (
        "TABBENCH_MODEL_CPUS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        env[key] = str(threads)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env["TABBENCH_WRITER_ID"] = writer_id
    if read_writers is None:
        if "TABBENCH_READ_WRITERS" in env:
            del env["TABBENCH_READ_WRITERS"]
    else:
        env["TABBENCH_READ_WRITERS"] = ",".join(read_writers)
    return env


def _load_plan(run_root: Path) -> dict:
    jobs_path = run_root / "control/jobs.json"
    assert jobs_path.is_file(), f"Missing job plan (run setup.sbatch / plan.py first): {jobs_path}"
    return json.loads(jobs_path.read_text(encoding="utf-8"))


def cmd_prepare(plan: dict, threads: int) -> None:
    venv_root = Path(plan["venv_root"])
    standard_py = _venv_python(venv_root, "standard")
    freeze_cell_name = plan["freeze_cell"]
    freeze_cell = next(cell for cell in plan["cells"] if cell["cell"] == freeze_cell_name)
    env = _worker_env(
        python=standard_py,
        device="cpu",
        threads=threads,
        writer_id="tbb-v3-prep",
        read_writers=("tbb-v3-prep",),
    )
    # Prepare cache and run DUMMY on the capped full-sample cell (covers every enabled dataset).
    subprocess.run(
        [
            str(standard_py),
            "-m",
            "tabbench_bio.cli",
            "run",
            "--config",
            freeze_cell["config_path"],
            "--step",
            "prepare",
            "--cache-dir",
            plan["cache_dir"],
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            str(standard_py),
            "-m",
            "tabbench_bio.cli",
            "run",
            "--config",
            freeze_cell["config_path"],
            "--step",
            "predictions",
            "--model",
            "DUMMY",
            "--cache-dir",
            plan["cache_dir"],
        ],
        env=env,
        check=True,
    )
    if not (Path(plan["results_dir"]) / "split_manifest.json").is_file():
        subprocess.run(
            [
                str(standard_py),
                "-m",
                "tabbench_bio.cli",
                "results",
                "freeze-splits",
                "--results-dir",
                plan["results_dir"],
                "--folds",
                str(plan["cv_folds"]),
            ],
            env=env,
            check=True,
        )
    # Warm the freeze cell's _frozen_<digest> cache so parallel workers never race on index.json.
    subprocess.run(
        [
            str(standard_py),
            "-m",
            "tabbench_bio.cli",
            "run",
            "--config",
            freeze_cell["config_path"],
            "--step",
            "prepare",
            "--cache-dir",
            plan["cache_dir"],
        ],
        env=env,
        check=True,
    )
    # Pre-populate DUMMY on all remaining cells under one writer so parallel workers skip it.
    for cell in plan["cells"]:
        if cell["cell"] == freeze_cell_name:
            continue
        subprocess.run(
            [
                str(standard_py),
                "-m",
                "tabbench_bio.cli",
                "run",
                "--config",
                cell["config_path"],
                "--step",
                "predictions",
                "--model",
                "DUMMY",
                "--cache-dir",
                plan["cache_dir"],
            ],
            env=env,
            check=True,
        )
    _materialize_prepare_skips(plan)
    _mark_fully_skipped_jobs_done(plan)


def _ordered_cell_keys(cfg: dict) -> list[str]:
    datasets = [*cfg["datasets_classification"], *cfg["datasets_regression"]]
    datasets.sort(
        key=lambda name: (
            not (is_bio_dataset(name) and get_spec(name).data_type == "Gene Expression")
        )
    )
    return [TabBenchBio.get_key(name, 0) for name in datasets]


def _materialize_prepare_skips(plan: dict) -> None:
    """Persist peer exclusion and DUMMY-gated skip records under the prepare writer."""
    prev_writer = os.environ["TABBENCH_WRITER_ID"] if "TABBENCH_WRITER_ID" in os.environ else None
    prev_read = (
        os.environ["TABBENCH_READ_WRITERS"] if "TABBENCH_READ_WRITERS" in os.environ else None
    )
    os.environ["TABBENCH_WRITER_ID"] = "tbb-v3-prep"
    os.environ["TABBENCH_READ_WRITERS"] = "tbb-v3-prep"
    try:
        for cell in plan["cells"]:
            cfg = load_config(cell["config_path"])
            repo = ResultRepository(cfg["output_dir"], cfg)
            seeds = get_seeds(cfg)
            keys = _ordered_cell_keys(cfg)
            materialize_exclusions(repo, seeds, cfg["models"], keys)
            materialize_dummy_skips(repo, seeds, cfg["models"], keys)
    finally:
        if prev_writer is None:
            del os.environ["TABBENCH_WRITER_ID"]
        else:
            os.environ["TABBENCH_WRITER_ID"] = prev_writer
        if prev_read is None:
            del os.environ["TABBENCH_READ_WRITERS"]
        else:
            os.environ["TABBENCH_READ_WRITERS"] = prev_read


def _mark_fully_skipped_jobs_done(plan: dict) -> None:
    """Pre-mark worker jobs whose owned (seed, dataset) units are already all terminal skips."""
    results_dir = Path(plan["results_dir"])
    done_dir = Path(plan["run_root"]) / "control/done"
    cv_folds = int(plan["cv_folds"])
    cell_info: dict[str, tuple[list[str], ResultRepository]] = {}
    for cell in plan["cells"]:
        cfg = json.loads(Path(cell["config_path"]).read_text(encoding="utf-8"))
        keys = _ordered_cell_keys(cfg)
        repo = ResultRepository.from_root(results_dir, cell=cell["cell"])
        cell_info[cell["cell"]] = (keys, repo)
    marked = 0
    for job in (*plan["cpu_jobs"], *plan["gpu_jobs"]):
        keys, repo = cell_info[job["cell"]]
        seeds = list(range(cv_folds)) if job["seed_index"] is None else [int(job["seed_index"])]
        if not keys:
            continue
        num_shards = int(job["num_shards"])
        shard_index = int(job["shard_index"])
        owned_keys = [key for idx, key in enumerate(keys) if idx % num_shards == shard_index]
        all_skipped = True
        for seed in seeds:
            for key in owned_keys:
                attempt = repo.current(seed, key, job["model"])
                if attempt is None or attempt.status != "skip":
                    all_skipped = False
                    break
            if not all_skipped:
                break
        if all_skipped:
            done_dir.mkdir(parents=True, exist_ok=True)
            (done_dir / f"{job['job_id']}.done").write_text("ok\n", encoding="utf-8")
            marked += 1
    if marked:
        print(f"[prepare] Pre-marked {marked} fully-skipped worker job(s) as done", flush=True)


def cmd_smoke(plan: dict, threads: int) -> None:
    results_dir = Path(plan["results_dir"])
    manifest = results_dir / "split_manifest.json"
    assert manifest.is_file(), f"Missing frozen split manifest: {manifest}"
    venv_root = Path(plan["venv_root"])
    for profile, base_models in plan["environments"].items():
        py = _venv_python(venv_root, profile)
        env = _worker_env(
            python=py,
            device="cpu",
            threads=threads,
            writer_id="tbb-v3-smoke",
        )
        subprocess.run(
            [
                str(py),
                "-c",
                "import sys; from tabbench_bio.models.estimator import verify_estimator; "
                "[verify_estimator(m) for m in sys.argv[1:]]",
                *base_models,
            ],
            env=env,
            check=True,
        )
    ref_cell = next(cell for cell in plan["cells"] if cell["cell"] == "cap_10000_n100")
    ref_cfg = json.loads(Path(ref_cell["config_path"]).read_text(encoding="utf-8"))
    prep_frame = ResultRepository.from_root(results_dir).current_frame()
    passing_dummy = set(
        prep_frame[
            (prep_frame["cell"] == "cap_10000_n100")
            & (prep_frame["seed"] == 0)
            & (prep_frame["model"] == "DUMMY")
            & (prep_frame["status"] == "pass")
        ]["dataset"]
    )
    first_dataset = next(
        (ds for ds in ref_cfg["datasets_classification"] if f"{ds}_0" in passing_dummy),
        None,
    )
    assert first_dataset is not None, (
        "No passing DUMMY classification dataset in cap_10000_n100 seed 0 for smoke verification"
    )
    standard_py = _venv_python(venv_root, "standard")
    env = _worker_env(
        python=standard_py,
        device="cpu",
        threads=threads,
        writer_id="tbb-v3-smoke",
        read_writers=("tbb-v3-prep", "tbb-v3-smoke"),
    )
    subprocess.run(
        [
            str(standard_py),
            "-m",
            "tabbench_bio.cli",
            "run",
            "--config",
            ref_cell["config_path"],
            "--step",
            "predictions",
            "--model",
            "RF",
            "--include-dataset",
            first_dataset,
            "--seed-index",
            "0",
            "--cache-dir",
            plan["cache_dir"],
        ],
        env=env,
        check=True,
    )
    frame = ResultRepository.from_root(results_dir).current_frame()
    matched = frame[
        (frame["cell"] == "cap_10000_n100")
        & (frame["seed"] == 0)
        & (frame["dataset"] == f"{first_dataset}_0")
        & (frame["model"] == "RF")
    ]
    assert len(matched) == 1 and matched.iloc[0]["status"] == "pass", (
        f"Smoke RF check did not record status=='pass': {matched.to_dict('records')}"
    )
    # Publish prepare + smoke results to the lock-free canonical database so parallel
    # workers only read results.sqlite plus their own writer bundle.
    consolidate_results(results_dir)
    smoke_marker = Path(plan["run_root"]) / "control/smoke.ok"
    smoke_marker.write_text("ok\n", encoding="utf-8")


def cmd_worker(plan: dict, stage: str, job_index: int, threads: int) -> None:
    results_dir = Path(plan["results_dir"])
    assert (results_dir / "split_manifest.json").is_file(), "Run prepare stage before workers"
    assert (Path(plan["run_root"]) / "control/smoke.ok").is_file(), (
        "Run smoke stage before launching workers"
    )
    jobs = plan["cpu_jobs"] if stage == "cpu" else plan["gpu_jobs"]
    assert 0 <= job_index < len(jobs), (
        f"{stage} job index {job_index} out of range (0..{len(jobs) - 1})"
    )
    job = jobs[job_index]
    done_dir = Path(plan["run_root"]) / "control/done"
    done_marker = done_dir / f"{job['job_id']}.done"
    if done_marker.is_file():
        print(f"[{job['job_id']}] already completed ({done_marker}); skipping", flush=True)
        return
    py = _venv_python(Path(plan["venv_root"]), job["environment"])
    job_writer = f"tbb-v3-{job['job_id']}"
    env = _worker_env(
        python=py,
        device=job["device"],
        threads=threads,
        writer_id=job_writer,
        read_writers=(job_writer,),
    )
    command = [
        str(py),
        "-m",
        "tabbench_bio.cli",
        "run",
        "--config",
        job["config_path"],
        "--step",
        "predictions",
        "--model",
        job["model"],
        "--cache-dir",
        plan["cache_dir"],
    ]
    if job["seed_index"] is not None:
        command.extend(["--seed-index", str(job["seed_index"])])
    if job["num_shards"] > 1:
        command.extend(
            ["--num-shards", str(job["num_shards"]), "--shard-index", str(job["shard_index"])]
        )
    print(
        f"[{job['job_id']}] {job['cell']} / {job['model']} "
        f"(env={job['environment']}, device={job['device']}, "
        f"seed={job['seed_index']}, shard={job['shard_index']}/{job['num_shards']})",
        flush=True,
    )
    subprocess.run(command, env=env, check=True)
    done_dir.mkdir(parents=True, exist_ok=True)
    done_marker.write_text("ok\n", encoding="utf-8")


def cmd_finalize(plan: dict, threads: int) -> None:
    standard_py = _venv_python(Path(plan["venv_root"]), "standard")
    env = _worker_env(
        python=standard_py,
        device="cpu",
        threads=threads,
        writer_id="tbb-v3-finalize",
    )
    subprocess.run(
        [
            str(standard_py),
            "-m",
            "tabbench_bio.cli",
            "results",
            "consolidate",
            "--results-dir",
            plan["results_dir"],
        ],
        env=env,
        check=True,
    )
    database = Path(plan["results_dir"]) / "results.sqlite"
    assert database.is_file(), f"Consolidation did not produce {database}"
    subprocess.run(
        [
            str(standard_py),
            "-m",
            "tabbench_bio.cli",
            "doctor",
            "--cache-dir",
            plan["cache_dir"],
            "--results",
            str(database),
            "--expected-cpus",
            "16",
            "--expected-memory-gib",
            "80",
            "--require-resource-metadata",
        ],
        env=env,
        check=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run one TCML v3.0 pipeline stage.")
    parser.add_argument("stage", choices=("prepare", "smoke", "cpu", "gpu", "finalize"))
    parser.add_argument("--run-root", required=True, help="Clean-slate v3.0 run root.")
    parser.add_argument(
        "--venv-root", default=None, help="Fresh v3.0 venv root (unused; read from plan)."
    )
    parser.add_argument("--threads", type=int, default=16, help="Model thread budget.")
    parser.add_argument("--job-index", type=int, default=None, help="Array task index for cpu/gpu.")
    parser.add_argument(
        "--job-offset",
        type=int,
        default=0,
        help="Offset added to SLURM_ARRAY_TASK_ID for chunked arrays.",
    )
    args = parser.parse_args(argv)

    run_root = Path(args.run_root).resolve()
    plan = _load_plan(run_root)

    if args.stage == "prepare":
        cmd_prepare(plan, args.threads)
    elif args.stage == "smoke":
        cmd_smoke(plan, args.threads)
    elif args.stage in ("cpu", "gpu"):
        if args.job_index is not None:
            index = args.job_index
        else:
            assert "SLURM_ARRAY_TASK_ID" in os.environ, (
                "Pass --job-index or run inside a SLURM job array"
            )
            index = int(os.environ["SLURM_ARRAY_TASK_ID"]) + args.job_offset
        cmd_worker(plan, args.stage, index, args.threads)
    else:
        cmd_finalize(plan, args.threads)


if __name__ == "__main__":
    main(sys.argv[1:])
