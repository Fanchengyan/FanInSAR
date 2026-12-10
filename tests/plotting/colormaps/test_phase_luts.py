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
    "nacreO": "0d84b62d51a4b97bea17dbd756f0d3e23659a925afec50daabc42ea322238bda",
    "nacreDeepO": "97f6cfe47b1c45751fce33b90b4c4e8e5d06849697a5cec1b8426fe02b37edda",
}
DATA_DIR = Path(__file__).parents[3] / "faninsar/plotting/colormaps/builtin"


@pytest.mark.parametrize("name", TABLE_HASHES)
def test_phase_lut_hue_direction(name: str) -> None:
    """Negative quadrature is blue-cyan and positive quadrature is red."""
    colors = np.loadtxt(DATA_DIR / name / f"{name}.txt")
    negative, positive = colors[[64, 192]]
    assert negative[2] > negative[0]
    assert positive[0] > positive[2]


@pytest.mark.parametrize(
    ("name", "peak", "opposite"),
    [
        (
            "nacreO",
            (0.747766426, 0.959517396, 0.515422156),
            (0.822680958, 0.443762561, 0.960173346),
        ),
        (
            "nacreDeepO",
            (0.786269779, 0.944631329, 0.429408960),
            (0.617227269, 0.312630236, 0.832782424),
        ),
    ],
)
def test_nacre_fixed_reflection_samples(
    name: str, peak: tuple[float, ...], opposite: tuple[float, ...]
) -> None:
    """Reflection retains the original peak and opposite cyclic sample."""
    colors = np.loadtxt(DATA_DIR / name / f"{name}.txt")
    np.testing.assert_array_equal(colors[127], peak)
    np.testing.assert_array_equal(colors[255], opposite)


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
