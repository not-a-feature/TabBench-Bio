import pytest

from tabbench_bio import predictions


def test_missing_autogluon_only_blocks_autogluon_reference(monkeypatch):
    cause = ImportError("missing autogluon")

    def fail_import():
        raise ImportError("Running the AUTOGLUON reference requires autogluon") from cause

    monkeypatch.setattr(predictions, "_load_autogluon_model", fail_import)
    monkeypatch.setattr(predictions, "ResultRepository", lambda *a: pytest.fail("Wrote results"))
    with pytest.raises(ImportError, match="AUTOGLUON") as error:
        predictions.compute_predictions({"subsample": None, "models": ["AUTOGLUON"]})
    assert error.value.__cause__ is cause
    assert callable(predictions.prepare_splits)


def test_peer_models_never_import_autogluon(monkeypatch, tmp_path):
    class StopAtRepoError(RuntimeError):
        pass

    monkeypatch.setattr(
        predictions,
        "_load_autogluon_model",
        lambda: pytest.fail("Peer models must not load AutoGluon"),
    )
    monkeypatch.setattr(predictions, "check_reference_hardware", lambda **kw: {})

    def stop_repo(*args, **kwargs):
        raise StopAtRepoError("reached repository without loading AutoGluon")

    monkeypatch.setattr(predictions, "ResultRepository", stop_repo)
    with pytest.raises(StopAtRepoError):
        predictions.compute_predictions(
            {"subsample": None, "models": ["RF"], "output_dir": str(tmp_path)}
        )


def test_legacy_model_subsampling_is_rejected_before_writing(monkeypatch):
    monkeypatch.setattr(predictions, "ResultRepository", lambda *a: pytest.fail("Wrote results"))
    with pytest.raises(AssertionError, match="Per-model subsampling"):
        predictions.compute_predictions({"subsample": {"combinations": {}}})
