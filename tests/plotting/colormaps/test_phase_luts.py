"""Verify the shipped centered phase lookup tables and public registry."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from faninsar.plotting.colormaps import Cmaps, ColormapLoader, cmaps
from faninsar.plotting.colormaps.picker import catalog, resolve_palette

TABLE_HASHES = {
    "coronaO": "f3ca70906a08c038f3500c07716ae103c1ebdc9903dbed53ab12ce8bc3ed5277",
    "coronaDeepO": "a9515bf1913455a3377d66f1c7fbb4471271813c976df8e00a53da4f63750e97",
    "nacreO": "acfcd68c6747f0ebb9c0ed404358a12a0002b2a49c5d1cc858b332e38ce1fdb6",
    "nacreDeepO": "b478bfc5c591bd685601f642de0bfde63bad955ea9d5ef60e7748771937ec6e7",
}
DATA_DIR = Path(__file__).parents[3] / "faninsar/plotting/colormaps/builtin"


@pytest.mark.parametrize("name", TABLE_HASHES)
def test_phase_lut_public_resolution(name: str) -> None:
    """Discovery and both directions preserve every approved RGB sample."""
    source = DATA_DIR / name / f"{name}.txt"
    expected = np.loadtxt(source)
    assert expected.shape == (256, 3)
    assert (
        hashlib.sha256(expected.astype("<f8").tobytes()).hexdigest()
        == TABLE_HASHES[name]
    )
    assert name in cmaps.names and f"{name}_r" in cmaps.__all__
    assert name in dir(cmaps)
    assert any(
        entry.name == name for entry in catalog(family="builtin", category="cyclic")
    )
    cmap = resolve_palette("builtin", name)
    assert cmap is getattr(cmaps, name)
    assert cmap.N == 256
    positions = np.linspace(0, 1, 256)
    np.testing.assert_allclose(cmap(positions)[:, :3], expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        getattr(cmaps, f"{name}_r")(positions)[:, :3],
        expected[::-1],
        atol=1e-14,
        rtol=0,
    )
    np.testing.assert_allclose(
        resolve_palette("builtin", name, reverse=True)(positions)[:, :3],
        expected[::-1],
        atol=1e-14,
        rtol=0,
    )
    fresh = Cmaps()
    assert name in fresh.names
    np.testing.assert_allclose(
        getattr(fresh, name)(positions)[:, :3], expected, atol=1e-14, rtol=0
    )


def test_phase_lut_discovery_is_lazy() -> None:
    """Listing names does not read or construct the lookup tables."""
    loader = ColormapLoader(DATA_DIR)
    assert set(loader.names) == set(TABLE_HASHES)
    assert not loader._cache
    assert loader.coronaO is loader.coronaO
    assert set(loader._cache) == {"coronaO"}
