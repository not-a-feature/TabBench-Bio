import numpy as np
import pandas as pd

from tabbench_bio.dataset import TaskType
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory


def test_knn_fits_binary_fingerprints_and_preserves_labels():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.integers(0, 2, size=(80, 16)).astype(float))
    frame.columns = [f"bit_{i}" for i in frame.columns]
    frame.loc[0, "bit_0"] = np.nan
    frame["target"] = np.tile(["inactive", "active"], 40)
    model = EstimatorModel(
        estimator_factory("KNN"),
        TaskType.Classification,
        num_cpus=2,
        device="cpu",
        random_state=42,
    )
    model.fit(frame.iloc[:60])
    test = frame.iloc[60:]
    probabilities = model.predict_proba(test)
    assert list(probabilities.columns) == ["active", "inactive"]
    assert probabilities.shape == (20, 2)
    assert probabilities.index.equals(test.index)
    assert np.isfinite(probabilities).all().all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    predictions = model.predict(test)
    pd.testing.assert_series_equal(predictions, probabilities.idxmax(axis=1).rename("target"))
