"""Retirement of the Network class and legacy error exports."""

from __future__ import annotations

import importlib.util

import faninsar
from faninsar import interferograms


def test_retired_network_is_not_importable() -> None:
    """The legacy runtime and its public class are absent."""
    assert importlib.util.find_spec("faninsar.interferograms._legacy_network") is None
    assert not hasattr(interferograms, "Network")
    assert not hasattr(faninsar, "Network")


def test_network_public_surface_excludes_retired_aliases() -> None:
    """Retired manifest/generation/revision names are not exported."""
    import faninsar.interferograms as public

    retired = {
        "LegacyNetworkLayoutError",
        "NetworkCurrentError",
        "NetworkGenerationError",
        "NetworkManifestError",
        "UnknownNetworkIndexTypeError",
    }
    assert retired.isdisjoint(public.__all__)
    assert all(not hasattr(public, name) for name in retired)


def test_collapsed_network_errors_are_not_exported() -> None:
    """Collapsed custom error names are no longer importable from the package."""
    import faninsar.interferograms as public

    collapsed = {
        "IncompleteNetworkProductError",
        "NetworkAnalysisError",
        "NetworkConstructionError",
        "NetworkPathError",
    }
    assert collapsed.isdisjoint(public.__all__)
    assert all(not hasattr(public, name) for name in collapsed)


def test_internal_collection_types_are_not_facade_exports() -> None:
    """The Dataset API is the public analysis boundary."""
    from faninsar.interferograms import readers

    for name in ("InterferogramCollection", "StackInterferogramCollection"):
        assert not hasattr(interferograms, name)
        assert not hasattr(readers, name)
