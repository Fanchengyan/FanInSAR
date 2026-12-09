"""Lightweight package-wide plotting options."""

from __future__ import annotations

from typing import Self

from faninsar.logging import setup_logger

logger = setup_logger(__name__)
_options = {"notebook_ipympl": True}


class _OptionsContext:
    """Restore the previous options after a scoped override."""

    def __init__(self, previous: bool) -> None:
        self._previous = previous

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        _options["notebook_ipympl"] = self._previous


def set_options(*, notebook_ipympl: bool) -> _OptionsContext:
    """Set notebook plotting behavior, optionally within a context.

    Parameters
    ----------
    notebook_ipympl : bool
        Enable figure-local notebook widgets for owned plots.

    Returns
    -------
    context manager
        Restores the previous value when used in a ``with`` statement.

    Raises
    ------
    TypeError
        If the option is not a boolean.

    """
    if not isinstance(notebook_ipympl, bool):
        logger.error("notebook_ipympl must be a bool, got %r", notebook_ipympl)
        message = "notebook_ipympl must be a bool"
        raise TypeError(message)
    previous = _options["notebook_ipympl"]
    _options["notebook_ipympl"] = notebook_ipympl
    return _OptionsContext(previous)


def notebook_ipympl_enabled() -> bool:
    """Return the current notebook widget option."""
    return _options["notebook_ipympl"]
