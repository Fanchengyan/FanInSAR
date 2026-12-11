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
OPAL_HASHES = {
    "opalO": "43f9dde4c45e0909fc40c2b5218adc8e44ddb18ba5ef11bc5467d7866247925b",
    "opalLCO": "9ca3d154de98fbb2a979375bfc66465884216b9b11d41aef5b81e8bc29d306ac",
    "opalDO": "fef3c66a6e22729e34c36ed256b91fe6c4b6746d02499d6fe937fbd513436640",
    "opalLCDO": "81d31fb7f74fe9d23682442bda1e1f957f4316939f4b7112dac6b1aed1559a69",
}
DATA_DIR = Path(__file__).parents[3] / "faninsar/plotting/colormaps/builtin"
BASE_FILE_HASHES = {
    "opalO": "c8c7129af779aaf993acdd62aafa1536b960356f25650d25952cefdafc0aa562",
    "opalLCO": "18480a2d257bddeff8dcd6740bd56c3e442898a860af8ed8719569dad4d1dea3",
}


@pytest.mark.parametrize("name", BASE_FILE_HASHES)
def test_opal_base_file_identity(name: str) -> None:
    """The shipped base table is the exact approved candidate file."""
    assert (
        hashlib.sha256((DATA_DIR / name / f"{name}.txt").read_bytes()).hexdigest()
        == (BASE_FILE_HASHES[name])
    )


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
    assert set(loader.names) == set(TABLE_HASHES) | set(OPAL_HASHES)
    assert not loader._cache
    assert loader.coronaO is loader.coronaO
    assert set(loader._cache) == {"coronaO"}


@pytest.mark.parametrize(
    "name",
    OPAL_HASHES,
)
def test_opal_registry_and_samples(name: str) -> None:
    """Each qualified cyclic map and reverse preserves the source RGB samples."""
    expected = np.loadtxt(DATA_DIR / name / f"{name}.txt")
    assert expected.shape == (256, 3)
    assert (
        hashlib.sha256(expected.astype("<f8").tobytes()).hexdigest()
        == OPAL_HASHES[name]
    )
    assert np.isfinite(expected).all() and ((0 <= expected) & (expected <= 1)).all()
    assert expected[64, 2] > expected[64, 0]
    assert expected[192, 0] > expected[192, 2]
    assert np.linalg.norm(expected[0] - expected[-1]) < 0.03
    positions = np.linspace(0, 1, 256)
    assert name in cmaps.names and name in dir(cmaps)
    assert f"{name}_r" in cmaps.__all__
    assert any(
        entry.name == name for entry in catalog(family="builtin", category="cyclic")
    )
    fresh = Cmaps()
    for loader in (cmaps, fresh):
        assert getattr(loader, name).name == name
        assert getattr(loader, f"{name}_r").name == f"{name}_r"
        np.testing.assert_allclose(
            getattr(loader, name)(positions)[:, :3], expected, atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            getattr(loader, f"{name}_r")(positions)[:, :3],
            expected[::-1],
            atol=1e-14,
            rtol=0,
        )
    np.testing.assert_allclose(
        resolve_palette("builtin", name)(positions)[:, :3], expected, atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        resolve_palette("builtin", name, reverse=True)(positions)[:, :3],
        expected[::-1],
        atol=1e-14,
        rtol=0,
    )
    np.testing.assert_allclose(
        resolve_palette("builtin", f"{name}_r")(positions)[:, :3],
        expected[::-1],
        atol=1e-14,
        rtol=0,
    )


def _srgb_to_lab(colors: np.ndarray) -> np.ndarray:
    """Convert sRGB to CIELAB with the fitting tool's D65 convention."""
    linear = np.where(
        colors <= 0.04045, colors / 12.92, ((colors + 0.055) / 1.055) ** 2.4
    )
    xyz_to_rgb = np.array(
        [
            [3.2406, -1.5372, -0.4986],
            [-0.9689, 1.8758, 0.0415],
            [0.0557, -0.2040, 1.0570],
        ]
    )
    xyz = linear @ np.linalg.inv(xyz_to_rgb).T
    xyz /= [0.95047, 1.0, 1.08883]
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.column_stack(
        (116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2]))
    )


@pytest.mark.parametrize(
    ("name", "original"), [("opalO", "coronaO"), ("opalLCO", "nacreO")]
)
def test_opal_base_lightness_peak_and_distinct_design(name: str, original: str) -> None:
    """Base designs retain the centered lightness peak and differ from the source."""
    colors = np.loadtxt(DATA_DIR / name / f"{name}.txt")
    baseline = np.loadtxt(DATA_DIR / original / f"{original}.txt")
    assert np.argmax(_srgb_to_lab(colors)[:, 0]) == 127
    assert not np.array_equal(colors, baseline)


@pytest.mark.parametrize(
    ("name", "original"), [("opalDO", "coronaDeepO"), ("opalLCDO", "nacreDeepO")]
)
def test_opal_deep_preserves_lightness_and_hue(name: str, original: str) -> None:
    """Chromatic fitting retains the original deep profile and hue direction."""
    fitted = _srgb_to_lab(np.loadtxt(DATA_DIR / name / f"{name}.txt"))
    baseline = _srgb_to_lab(np.loadtxt(DATA_DIR / original / f"{original}.txt"))
    np.testing.assert_allclose(fitted[:, 0], baseline[:, 0], atol=2e-5, rtol=0)
    hue_difference = np.angle(
        (fitted[:, 1] + 1j * fitted[:, 2]) / (baseline[:, 1] + 1j * baseline[:, 2])
    )
    assert np.max(np.abs(hue_difference)) < 2e-5
    fitted_chroma = np.linalg.norm(fitted[:, 1:], axis=1)
    baseline_chroma = np.linalg.norm(baseline[:, 1:], axis=1)
    new_steps = np.abs(np.roll(fitted_chroma, -1) - fitted_chroma)
    old_steps = np.abs(np.roll(baseline_chroma, -1) - baseline_chroma)
    assert np.std(new_steps) / np.mean(new_steps) < np.std(old_steps) / np.mean(
        old_steps
    )
