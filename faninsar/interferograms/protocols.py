"""Protocols for explicit interferogram readers.

The reader boundary deliberately contains one operation. Canonical
products and external formats can therefore share dispatch without sharing
their storage or scientific interpretation code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from pathlib import Path

    from .readers._indexed import InterferogramDataset


@runtime_checkable
class InterferogramReader(Protocol):
    """Read interferograms from a path or reader-specific source."""

    def read(self, path: str | Path) -> InterferogramDataset:
        """Read and return an interferogram dataset."""


__all__ = ["InterferogramReader"]
