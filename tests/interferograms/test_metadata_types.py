"""Tests for product metadata type labels and index round trips."""

from pathlib import Path

import pytest

from faninsar.interferograms.readers.interferogram import (
    _index_to_records,
    _load_index_parquet,
)
from faninsar.interferograms.readers.metadata import (
    build_geometry_metadata,
    build_interferograms_index,
    build_item_metadata,
)


def test_new_product_metadata_types() -> None:
    """New metadata identifies each product by its current domain name."""
    geometry = build_geometry_metadata(
        crs="EPSG:4326",
        width=1,
        height=1,
        transform=(1, 0, 0, 0, -1, 0),
        bounds=(0, 0, 1, 1),
        resolution=(1, 1),
        assets={},
    )
    item = build_item_metadata(
        pair_name="20240101_20240113",
        reference_date="20240101",
        secondary_date="20240113",
        grid={},
        assets={},
    )
    index = build_interferograms_index(
        pair_count=1,
        pairs=[item["pair_name"]],
        assets_by_pair={item["pair_name"]: []},
        common_grid=True,
    )
    assert geometry["type"] == "GeometryAssets"
    assert item["type"] == "InterferogramItem"
    assert index["type"] == "InterferogramIndex"


@pytest.mark.parametrize(
    "type_label", ["InterferogramIndex", "NetworkInterferogramIndex"]
)
def test_parquet_preserves_index_type(tmp_path: Path, type_label: str) -> None:
    """Parquet round trips retain both current and legacy descriptive labels."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    index = build_interferograms_index(
        pair_count=1,
        pairs=["20240101_20240113"],
        assets_by_pair={"20240101_20240113": ["phase"]},
        common_grid=True,
    )
    index["type"] = type_label
    path = tmp_path / "index.parquet"
    pq.write_table(pa.Table.from_pylist(_index_to_records(index)), path)
    loaded = _load_index_parquet(path)
    assert loaded["type"] == type_label
    assert loaded["pairs"] == index["pairs"]
    assert loaded["assets_by_pair"] == index["assets_by_pair"]
