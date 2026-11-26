"""Regression tests for catalog resolution and shipped ColorCET data."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import to_rgba_array

from faninsar.plotting.colormaps.colorcet.colormaps import ColorcetColormaps
from faninsar.plotting.colormaps.picker import catalog, resolve_palette, sample_palette


def test_catalog_palettes_and_reversals_resolve() -> None:
    """Every advertised palette can be sampled in both directions."""
    for entry in catalog():
        size = resolve_palette(entry.family, entry.name).N
        samples = sample_palette(entry.family, entry.name, size=size)
        reverse = sample_palette(entry.family, entry.name, reverse=True, size=size)
        np.testing.assert_allclose(
            to_rgba_array(reverse),
            to_rgba_array(samples[::-1]),
            atol=1 / 255 + 1e-12,
            err_msg=f"{entry.family}:{entry.name}",
        )


def test_colorcet_names_match_shipped_data_and_aliases() -> None:
    """All discovered names reproduce the RGB data in their source files."""
    loader = ColorcetColormaps()
    assert not loader._cache
    names = loader.names
    assert not loader._cache
    for name in names:
        source = loader.data_dir / f"{name}.csv"
        first_line = source.read_text().splitlines()[0].strip()
        if "," not in first_line:
            source = loader.data_dir / first_line
        expected = np.loadtxt(source, delimiter=",")
        cmap = getattr(loader, name)
        np.testing.assert_allclose(
            cmap(np.linspace(0, 1, 256))[:, :3], expected, atol=1e-12
        )
        reverse = getattr(loader, f"{name}_r")
        np.testing.assert_allclose(
            reverse(np.linspace(0, 1, 256))[:, :3], expected[::-1], atol=1e-12
        )
        assert getattr(loader, name) is cmap
