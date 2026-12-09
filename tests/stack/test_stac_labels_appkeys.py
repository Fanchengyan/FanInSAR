"""Public STAC labels and aiohttp application key regressions."""

# ruff: noqa: INP001

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
from aiohttp.web import NotAppKeyWarning

from faninsar.stack import _stac_derived
from tests.stack.test_stac_radar import (
    SIZE,
    _add_assets,
    _item_for_asset,
    _running_service,
    _workspace,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_source_keys_are_readable_and_escape_separators() -> None:
    """Scene units and pathological names remain distinct and readable."""
    assert _stac_derived._encoded_key("IW1_b0", "amplitude") == "IW1_b0.amplitude"
    assert _stac_derived._encoded_key("IW1_b1", "slc_iq") == "IW1_b1.slc_iq"
    assert _stac_derived._encoded_key("IW1.b0", "slc_iq") == "IW1%2Eb0.slc_iq"
    assert _stac_derived._encoded_key("IW1%2Eb0", "slc_iq") == "IW1%252Eb0.slc_iq"
    assert _stac_derived._encoded_key("complex", "complex_iq", True) == (
        "complex.complex_iq.lazy_geo"
    )


def test_service_publishes_readable_ifg_names_without_app_key_warnings(
    tmp_path: Path,
) -> None:
    """An actual service publishes stable source hrefs and readable I/Q labels."""
    _, _, ifg = _workspace(tmp_path)
    _add_assets(
        ifg,
        {
            "valid_mask": np.ones((SIZE, SIZE), dtype=bool),
            "complex": np.ones((SIZE, SIZE), dtype=np.complex64),
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", NotAppKeyWarning)
        with _running_service(tmp_path) as service:
            item, native = _item_for_asset(service.base_url, "complex")
            assets = item["assets"]
            assert assets["complex"] == native
            label = item["properties"]["title"]
            assert assets["complex.amplitude"]["title"] == (
                f"{label} · Interferogram amplitude (complex)"
            )
            assert assets["complex.wrapped_phase"]["title"] == (
                f"{label} · Wrapped phase (radians) (complex)"
            )
            iq = assets["complex.complex_iq"]
            assert iq["title"] == f"{label} · Complex I/Q (real, imaginary) (complex)"
            assert iq["faninsar:source_asset"] == "complex"
            assert "/derived/" in iq["href"]


def test_derived_collision_does_not_replace_native_asset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A colliding native key survives when a source is advertised."""
    source = SimpleNamespace(
        source_key="IW1_b0", variable="amplitude", grid_domain="radar"
    )
    view = SimpleNamespace(source=source, context=None, identity="identity")
    monkeypatch.setattr(_stac_derived, "inventory", lambda *_args: (view,))
    original = {"href": "native.zarr"}
    item = {"assets": {"IW1_b0.amplitude": original}}
    record = SimpleNamespace(public_id="scene", item={"assets": {}})
    _stac_derived.augment_item(record, item, "generation", "http://example", None, None)
    assert item["assets"]["IW1_b0.amplitude"] is original
    assert item["assets"]["IW1_b0.amplitude_1"]["href"] == (
        "http://example/derived/scene/identity/"
    )


def test_scene_units_receive_distinct_keys_and_titles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A multi-unit Item identifies the source of each advertised view."""
    views = tuple(
        SimpleNamespace(
            source=SimpleNamespace(
                source_key=tag, variable="slc_iq", grid_domain="radar"
            ),
            context=None,
            identity=tag,
        )
        for tag in ("IW1_b0", "IW1_b1")
    )
    monkeypatch.setattr(_stac_derived, "inventory", lambda *_args: views)
    native = {tag: {"href": f"{tag}.zarr"} for tag in ("IW1_b0", "IW1_b1")}
    item = {"assets": dict(native)}
    record = SimpleNamespace(public_id="scene", item={"assets": native})
    _stac_derived.augment_item(record, item, "generation", "http://example", None, None)
    for tag, original in native.items():
        assert item["assets"][tag] == original
        asset = item["assets"][f"{tag}.slc_iq"]
        assert asset["title"] == f"SLC I/Q (real, imaginary) ({tag})"
        assert asset["faninsar:source_asset"] == tag
        assert asset["href"] == f"http://example/derived/scene/{tag}/"
