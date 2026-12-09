"""FanInSAR's small science-oriented public surface.

This module is the sole root API definition.  Keep the whitelist intentionally
small: workflow implementations and persistence/runtime details belong to
their owning subpackages.
"""

from __future__ import annotations

from typing import Any

from faninsar._options import set_options
from faninsar.core.acquisition import Acquisition, Acquisitions
from faninsar.core.baseline import Baselines
from faninsar.core.pair import Pair, Pairs
from faninsar.core.sar_property import Frequency, Wavelength
from faninsar.core.sar_tools import Look, Looks
from faninsar.core.variable_role import VariableRole

# Defined before the grouped facades: dataset modules may read the package
# version while ``faninsar`` itself is still initializing.
__version__ = "0.1.dev0"

# Import grouped facades only after core values exist. Dataset modules use
# these values in their type-level imports during package initialization.
from faninsar import data, interferograms, remote, stack  # isort: skip
from faninsar.data.datasets import IFGDataset
from faninsar.interferograms import InterferogramDataset, SceneDataset

# Hard cap: the root surface is deliberately limited to the stable scientific
# values and grouped workflow facades below.
__all__ = [
    "Acquisition",
    "Acquisitions",
    "Baselines",
    "DatasetPlot",
    "Frequency",
    "IFGDataset",
    "InterferogramDataset",
    "Look",
    "Looks",
    "Pair",
    "Pairs",
    "SceneDataset",
    "VariableRole",
    "Wavelength",
    "data",
    "interferograms",
    "remote",
    "set_options",
    "stack",
]


def __getattr__(name: str) -> Any:
    """Load the public viewer only when requested."""
    if name == "DatasetPlot":
        from faninsar.plotting.viewer.matplotlib import DatasetPlot

        return DatasetPlot
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
