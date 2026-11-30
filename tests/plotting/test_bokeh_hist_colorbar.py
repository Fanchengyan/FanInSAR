"""Tests for the optional Bokeh histogram legend."""

import numpy as np
import pytest

bokeh = pytest.importorskip("bokeh")

from bokeh.embed import file_html
from bokeh.models import LinearColorMapper
from bokeh.resources import INLINE

from faninsar.plotting import BokehHistColorbar


def test_standalone_numeric_mask_overflow_and_palette_update():
    mapper = LinearColorMapper(palette=["#000000", "#ffffff"], low=0, high=1)
    legend = BokehHistColorbar(mapper=mapper, bins=2)
    legend.update(
        np.array([-10, 0, 0.5, 1, 10, np.nan]),
        valid_mask=[1, 1, 1, 1, 1, 1],
        low=0,
        high=1,
        clipped_low=True,
        clipped_high=True,
        label="mm",
    )
    assert legend.mapper is mapper
    assert list(legend.source.data["top"]) == [2, 3]
    assert legend.figure.xaxis.major_label_overrides[0.0] == "≤ 0"
    assert legend.figure.xaxis.major_label_overrides[1.0] == "≥ 1"
    assert legend.figure.xaxis.major_label_overrides[0.5] == "0.5"
    mapper.palette = ["#ff0000", "#0000ff"]
    assert legend.figure.renderers[0].glyph.fill_color.transform is mapper
    assert legend.figure.renderers[1].glyph.fill_color.transform is mapper
    assert "Displayed supported pixels" in file_html(legend.figure, INLINE, "legend")


def test_categories_preserve_large_and_colliding_ids_and_mask():
    ids = np.array([1, 257, 2**63 + 1, 257], dtype=np.uint64)
    legend = BokehHistColorbar()
    legend.update(ids, valid_mask=[1, 1, 1, 0], categorical=True)
    assert legend.source.data["label"] == ["1", "257", str(2**63 + 1)]
    assert list(legend.source.data["top"]) == [1, 1, 1]
    assert list(legend.source.data["color"]) == [1, 1, 1]
    assert legend.mapper.low == -0.5 and legend.mapper.high == 255.5
    assert len(set(legend.source.data["left"])) == 3


def test_empty_constant_and_invalid_input():
    legend = BokehHistColorbar(np.ma.array([1, 2], mask=[False, True]))
    assert sum(legend.source.data["top"]) == 1
    legend.update([np.nan, np.inf])
    assert sum(legend.source.data["top"]) == 0
    legend.update([False, True], categorical=True, binary=True)
    assert list(legend.source.data["color"]) == [0, 255]
    with pytest.raises(ValueError, match="valid_mask"):
        legend.update([1, 2], valid_mask=[True])
    with pytest.raises(ValueError, match="integer IDs"):
        legend.update([1.5], categorical=True)


def test_shared_mapper_limits_and_phase_ticks():
    mapper = LinearColorMapper(palette=["#000000", "#ffffff"], low=-np.pi, high=np.pi)
    legend = BokehHistColorbar(mapper=mapper, width=300)
    assert (mapper.low, mapper.high) == (-np.pi, np.pi)
    assert legend.figure.xaxis.major_label_overrides[0.5] == "0"
    assert len(legend.figure.xaxis.major_label_overrides) == 3
    legend.update([0, 1], binary=True)
    assert list(legend.source.data["color"]) == [0, 255]


def test_qualified_faninsar_palette():
    legend = BokehHistColorbar([1, 2], cmap="SCM:batlow")
    assert len(legend.mapper.palette) == 256
