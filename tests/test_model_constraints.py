from tabbench_bio.model_registry import REGULAR_MAX_FEATURES


def test_regular_feature_limits_match_the_benchmarked_adapters():
    assert REGULAR_MAX_FEATURES == {
        "LIGHTPFN": 500,
        "LIGHTPFN-2": 500,
        "KUMO-TABULAR-MEDIUM": 500,
        "KUMO-TABULAR-LARGE": 500,
        "SELDON": 500,
        "SELDON-MINI": 500,
        "TABPFN-V3.5": 20_000,
        "TABPFN-V4-API": 23_000,
    }
