"""Indexed xarray datasets over committed scene and interferogram products.

The public :attr:`Stack.scenes` and :attr:`Stack.interferograms` views compose a
real :class:`xarray.Dataset`: acquisition dates or canonical pairs live on
dimensions, scientific quantities are data variables, and mission-native burst
organization uses complete physical burst IDs.  The existing collection
classes remain private providers that own complete product semantics; this
module only binds their lazy layers into one indexed view.

Values are read through a dedicated backend array.  Building the dataset,
rendering it, and slicing it never read a sample: a backend ``__getitem__``
maps the requested observation and pixel window onto bounded
:meth:`~faninsar.network.layers.ProductLayer.read` calls when xarray actually
computes the selection.
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Self,
    cast,
    overload,
)

import numpy as np
import pandas as pd
import xarray as xr

from faninsar.core.sar_tools import coerce_looks
from faninsar.core.variable_role import VariableRole, validate_variable_role
from faninsar.logging import setup_logger
from faninsar.network.products import AssetKind
from faninsar.network.readers._product_indexes import (
    BoundLooks,
    BoundPairs,
    canonical_pair_positions,
    decode_product_indexes,
)
from faninsar.network.registry import ReaderRegistry
