"""Native fixed-grid selection and full-data refit tests (no AutoGluon required)."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tabbench_bio import predictions, time_budget
from tabbench_bio.dataset import TaskType
from tabbench_bio.models import baselines, tuned
from tabbench_bio.models.estimator import EstimatorModel
from tabbench_bio.models.tuned import TunedModel
from tabbench_bio.result_store import ResultRepository
from tabbench_bio.time_budget import UnitTimeoutError
from tabbench_bio.tuning import selection_split, tuning_specs

SPEC = tuning_specs(
    json.loads((Path(__file__).parents[1] / "configs/models/rf_tuned.json").read_text())
)["RF-TUNED"]


def make_model(task, spec, *, time_limit=180):
    return TunedModel(
        model_key=f"{spec['base_model']}-TUNED",
        tuning=spec,
        nan_policy="median",
        task_type=task,
        time_limit=time_limit,
        num_cpus=2,
        device="cpu",
        random_state=42,
    )


@pytest.mark.parametrize("classes", [2, 3, None])
@pytest.mark.parametrize(
    "parent,counts",
    [
        ("RF", {True: 8, False: 9}),
        ("XT", {True: 13, False: 13}),
        ("LR", {True: 7, False: 7}),
    ],
)
def test_real_selection_refit_and_held_out_predictions(classes, parent, counts):
    count = counts[bool(classes)]
    rng = np.random.default_rng(17)
    frame = pd.DataFrame(rng.normal(size=(120, 4)), columns=list("abcd"))
    frame["target"] = np.arange(120) % classes if classes else 20 + 5 * frame["a"]
    task = TaskType.Classification if classes else TaskType.Regression
    roster = Path(__file__).parents[1] / f"configs/models/{parent.lower()}_tuned.json"
    spec = tuning_specs(json.loads(roster.read_text()))[f"{parent}-TUNED"]
    assert spec["protocol"] == "holdout-grid-v2"
    model = make_model(task, spec)
    groups = pd.Series(np.repeat(np.arange(30), 4), index=frame.index)
    model.fit(frame.iloc[:100], groups=groups.iloc[:100])
    assert model.time_limit == 180
    audit = model.get_fit_stats()["tuning"]
    assert audit["status"] == "completed" and audit["candidates_completed"] == count
    assert not audit["search_truncated"]
    scores = [c["validation_score"] for c in audit["candidates"]]
    expected_winner = scores.index(max(scores)) if classes else scores.index(min(scores))
    assert audit["selected_candidate"] == expected_winner
    assert audit["score_direction"] == ("higher_is_better" if classes else "lower_is_better")
    assert set(audit["split"]["train_row_ids"]).isdisjoint(audit["split"]["validation_row_ids"])
    assert set(audit["split"]["train_row_ids"]) | set(audit["split"]["validation_row_ids"]) == set(
        map(str, range(100))
    )
    assert audit["split"]["grouped"] is True
    assert model.get_fit_stats()["n_models_trained"] == count + 1
    prediction = model.predict(frame.iloc[100:].drop(columns="target"))
    assert np.isfinite(prediction).all()
    if classes:
        probabilities = model.predict_proba(frame.iloc[100:].drop(columns="target"))
        assert probabilities.shape == (20, classes)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    else:
        assert prediction.mean() > 10, "Regression predictions lost their target scale"


def test_candidate_error_remains_a_failed_unit():
    spec = {**SPEC, "grid": [{"n_estimators": [-1]}, {}]}
    model = make_model(TaskType.Classification, spec)
    frame = pd.DataFrame({"a": range(60), "target": [0, 1] * 30})
    with pytest.raises(Exception):
        model.fit(frame)
    assert model.tuning_record["status"] == "failed"
    assert model.time_limit == 180
    assert model.tuning_record["candidates"][0]["status"] == "failed"
    assert model.tuning_record["selected_candidate"] is None


@pytest.mark.parametrize("classes", [2, 3, None])
def test_mlp_selection_refit_on_cpu(classes):
    """Exercise standalone MLP selection and fresh refitting without a GPU dependency."""
    pytest.importorskip("torch")
    roster = Path(__file__).parents[1] / "configs/models/mlp_tuned.json"
    spec = tuning_specs(json.loads(roster.read_text()))["NN_TORCH-TUNED"]
    assert spec["protocol"] == "holdout-grid-v2"
    spec = {
        **spec,
        "grid": [
            {"num_epochs": [5]},
            {
                "num_layers": [2],
                "hidden_size": [32],
                "learning_rate": [0.001],
                "dropout_prob": [0.2],
                "num_epochs": [5],
            },
        ],
    }
    rng = np.random.default_rng(71)
    frame = pd.DataFrame(rng.normal(size=(120, 4)), columns=list("abcd"))
    frame["target"] = np.arange(120) % classes if classes else 20 + 5 * frame["a"]
    task = TaskType.Classification if classes else TaskType.Regression
    model = make_model(task, spec)
    model.fit(frame.iloc[:100])
    audit = model.tuning_record
    assert audit["status"] == "completed" and audit["candidates_completed"] == 2
    assert model.time_limit == 180
    assert model.model is not None
    assert model.model.estimator.fit_device_ == "cpu"
    assert next(model.model.estimator.network_.parameters()).device.type == "cpu"
    prediction = model.predict(frame.iloc[100:].drop(columns="target"))
    assert np.isfinite(prediction).all()
    if classes:
        probabilities = model.predict_proba(frame.iloc[100:].drop(columns="target"))
        assert probabilities.shape == (20, classes)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    else:
        assert prediction.mean() > 10


def test_budget_truncation_and_inner_only_imputation(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(tuned, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(time_budget, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    original_fit = EstimatorModel.fit
    captured = []

    def fit(self, data_train, *, groups=None):
        captured.append(data_train.copy())
        result = original_fit(self, data_train, groups=groups)
        # Candidate 0 finishes right at the 144s search boundary; 36s remain for refit.
        clock[0] = 144.0
        return result

    monkeypatch.setattr(EstimatorModel, "fit", fit)
    frame = pd.DataFrame(
        {"a": np.arange(100, dtype=float), "b": np.arange(100), "target": [0, 1] * 50}
    )
    train, valid = selection_split(frame, None, SPEC, True)
    frame.loc[valid, "a"] = 1e9
    frame.loc[train[:4], "a"] = np.nan
    expected_fill = frame.iloc[train]["a"].median()
    model = make_model(TaskType.Classification, SPEC)
    model.fit(frame)
    assert model.time_limit == 180
    assert captured[0].loc[train[:4], "a"].eq(expected_fill).all()
    # Second fit is the full-data refit using all 100 rows.
    assert len(captured) == 2
    assert len(captured[1]) == 100
    audit = model.tuning_record
    assert audit["candidates_completed"] == 1 and audit["search_truncated"]
    assert audit["selected_candidate"] == 0 and audit["status"] == "completed"


@pytest.mark.parametrize("invalid", [False, True])
def test_pipeline_persists_audit_and_keeps_variant_separate(
    tmp_path, monkeypatch, debug_config, invalid
):
    monkeypatch.setenv("TABBENCH_MODEL_CPUS", "2")
    frame = pd.DataFrame({"a": np.arange(120), "b": np.sin(np.arange(120)), "target": [0, 1] * 60})

    class Benchmark:
        _key_list = ["toy_0"]
        _task_type_list = [TaskType.Classification]

        def __len__(self):
            return 1

        def __iter__(self):
            yield frame.iloc[:100], frame.iloc[100:], "toy_0", TaskType.Classification

        def training_groups(self, key, training):
            return None

    monkeypatch.setattr(predictions, "configure_benchmark", lambda config: Benchmark())
    spec = {
        **SPEC,
        "grid": [{"n_estimators": [-1]}, {"n_estimators": [5]}]
        if invalid
        else [{"n_estimators": [5]}, {"n_estimators": [5], "max_depth": [2]}],
    }
    cell = tmp_path / "run" / "cap_10000_n100"
    debug_config.update(
        output_dir=str(cell),
        models=["RF", "RF-TUNED"],
        model_tuning={"RF-TUNED": spec},
        autogluon_time_limit=180,
    )
    predictions.compute_predictions(debug_config)
    repository = ResultRepository.from_root(cell.parent)
    attempts = {a.model: a for a in repository.current_attempts()}
    assert set(attempts) == {"DUMMY", "RF", "RF-TUNED"}
    assert attempts["RF"].status == "pass"
    attempt = attempts["RF-TUNED"]
    assert attempt.status == ("fail" if invalid else "pass"), attempt.record["error"]
    audit = attempt.record["tuning"]
    assert audit["status"] == ("failed" if invalid else "completed")
    assert audit["specification"] == spec
    if invalid:
        assert audit["candidates"][0]["error"]
    else:
        assert audit["candidates_completed"] == 2
        assert attempt.record["n_models_trained"] == 3
        predictions.compute_predictions(debug_config)
        assert len(ResultRepository.from_root(cell.parent).attempts()) == 3


@pytest.mark.parametrize("first_candidate", [False, True])
@pytest.mark.parametrize("failure", ["search_timeout", "fit_error"])
def test_candidate_failure_propagation(monkeypatch, first_candidate, failure):
    spec = {**SPEC, "grid": [{"n_estimators": [5, 6, 7]}]}
    model = make_model(TaskType.Classification, spec)
    frame = pd.DataFrame({"a": range(100), "target": [0, 1] * 50})
    original_factory = baselines.create_rf
    calls = []
    error_type = UnitTimeoutError if failure == "search_timeout" else ValueError
    error = error_type("injected candidate failure")
    failed_index = 0 if first_candidate else 1

    def factory(task, *, num_cpus, device, random_state, params, time_limit):
        est = original_factory(
            task,
            num_cpus=num_cpus,
            device=device,
            random_state=random_state,
            params=params,
            time_limit=time_limit,
        )
        orig_fit = est.fit

        def wrapped_fit(X, y):
            calls.append(params["n_estimators"])
            if len(calls) == failed_index + 1:
                raise error
            return orig_fit(X, y)

        est.fit = wrapped_fit
        return est

    model.factory = factory
    recover = failure == "search_timeout" and not first_candidate
    if recover:
        model.fit(frame)
        assert model.tuning_record["selected_candidate"] == 0
        assert model.tuning_record["status"] == "completed"
        assert np.isfinite(model.predict(frame.drop(columns="target"))).all()
        assert 7 not in calls  # Search stops; the untouched candidate is never fitted.
    else:
        with pytest.raises(error_type) as caught:
            model.fit(frame)
        assert caught.value is error
        assert model.tuning_record["status"] == "failed"
        assert model.tuning_record["selected_candidate"] is None
    audit = model.tuning_record
    assert audit["candidates_completed"] == failed_index
    assert audit["search_truncated"]
    expected_status = "time_limit" if failure == "search_timeout" else "failed"
    assert audit["candidates"][failed_index]["status"] == expected_status
    assert model.time_limit == 180
