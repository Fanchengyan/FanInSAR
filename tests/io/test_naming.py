"""Literal filename-stem contract for the shared raster naming helper."""

from __future__ import annotations

import pytest

from faninsar.io.naming import cog_filename, date_token, raster_stem, zarr_name


def test_pair_token_and_proposal_stems_are_literal() -> None:
    """Zarr and COG share one stem; the pair token uses a hyphen."""
    token = date_token(pair=("20170110", "20170122"))
    assert token == "20170110-20170122"
    assert (
        zarr_name(
            label="complex",
            token=token,
            domain="radar",
            looks=(4, 2),
        )
        == "complex_ml4x2_20170110-20170122_radar.zarr"
    )
    assert (
        cog_filename(
            label="complex",
            token=token,
            domain="radar",
            looks=(4, 2),
        )
        == "complex_ml4x2_20170110-20170122_radar.cog.tif"
    )


def test_unit_looks_omit_the_marker_and_keep_domain_last() -> None:
    """``(1, 1)`` looks are omitted; the coordinate domain is the last segment."""
    assert raster_stem(label="latitude", token="20170110", domain="geo") == (
        "latitude_20170110_geo"
    )


def test_recorded_burst_unit_stays_opaque() -> None:
    """A persisted unit id is copied into the stem, not rewritten."""
    assert (
        zarr_name(
            label="complex",
            token="20170110-20170122",
            domain="radar",
            looks=(4, 2),
            unit="f0_IW1_b0",
        )
        == "complex_ml4x2_20170110-20170122_f0_IW1_b0_radar.zarr"
    )


def test_unsafe_or_ambiguous_tokens_are_rejected() -> None:
    """Path components and supplying both date and pair are invalid."""
    with pytest.raises(ValueError, match="safe filename component"):
        zarr_name(label="complex/../x", token="20170110", domain="radar")
    with pytest.raises(ValueError, match="exactly one"):
        date_token(date="20170110", pair=("20170110", "20170122"))
