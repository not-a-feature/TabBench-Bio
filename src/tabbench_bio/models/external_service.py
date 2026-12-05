"""Errors that leave external benchmark work pending."""


class ExternalServiceUnavailableError(RuntimeError):
    """The provider cannot accept work with the current network, credentials or quota."""
