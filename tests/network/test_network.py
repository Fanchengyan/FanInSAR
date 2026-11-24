"""Retirement of the Network class and legacy error exports."""

from __future__ import annotations

import importlib.util

import faninsar
from faninsar import network


def test_retired_network_is_not_importable() -> None:
    """The legacy runtime and its public class are absent."""
    assert importlib.util.find_spec("faninsar.network._legacy_network") is None
    assert not hasattr(network, "Network")
    assert not hasattr(faninsar, "Network")


def test_network_public_surface_excludes_retired_aliases() -> None:
    """Retired manifest/generation/revision names are not exported."""
    import faninsar.network as public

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
    import faninsar.network as public

    collapsed = {
        "IncompleteNetworkProductError",
        "NetworkAnalysisError",
        "NetworkConstructionError",
        "NetworkPathError",
    }
    assert collapsed.isdisjoint(public.__all__)
    assert all(not hasattr(public, name) for name in collapsed)
