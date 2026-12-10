"""Errors that leave external benchmark work pending or record model limits."""


class ExternalServiceUnavailableError(RuntimeError):
    """The provider cannot accept work with the current network, credentials or quota."""


class ModelLimitError(ValueError):
    """Input exceeds an estimator's declared or server-enforced size or class limit."""

    def __init__(self, message: str, *, reason: str = "model_limit") -> None:
        assert reason in ("model_limit", "class_limit"), f"Invalid limit reason: {reason!r}"
        super().__init__(message)
        self.reason = reason
