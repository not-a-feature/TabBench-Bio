import signal

import pytest

from tabbench_bio.predictions import UnitTimeoutError, _time_budget

pytestmark = pytest.mark.skipif(
    not hasattr(signal, "SIGALRM"), reason="POSIX alarm signals are required"
)


def test_time_budget_converts_native_keyboard_interrupt_after_alarm():
    with pytest.raises(UnitTimeoutError, match="exceeded the 60s"):
        with _time_budget(60):
            try:
                signal.raise_signal(signal.SIGALRM)
            except UnitTimeoutError:
                raise KeyboardInterrupt


def test_time_budget_preserves_genuine_keyboard_interrupt():
    with pytest.raises(KeyboardInterrupt):
        with _time_budget(60):
            raise KeyboardInterrupt


def test_time_budget_rejects_success_after_backend_catches_alarm():
    with pytest.raises(UnitTimeoutError, match="exceeded the 60s"):
        with _time_budget(60):
            try:
                signal.raise_signal(signal.SIGALRM)
            except UnitTimeoutError:
                pass


def test_time_budget_rejects_success_after_unobserved_deadline(monkeypatch):
    tick = iter((0.0, 61.0))
    monkeypatch.setattr("tabbench_bio.predictions.time.monotonic", lambda: next(tick))
    with pytest.raises(UnitTimeoutError, match="exceeded the 60s"):
        with _time_budget(60):
            pass


def test_time_budget_keeps_classification_when_backend_wraps_timeout():
    with pytest.raises(UnitTimeoutError, match="exceeded the 60s"):
        with _time_budget(60):
            try:
                signal.raise_signal(signal.SIGALRM)
            except UnitTimeoutError as timeout:
                raise RuntimeError("Backend prediction failed") from timeout
