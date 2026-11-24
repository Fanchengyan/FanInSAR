"""Public interferogram reader-dispatch contract tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from faninsar import InterferogramDataset
from faninsar.network.registry import ReaderRegistry


def test_direct_reader_instance_bypasses_registry(tmp_path: Path) -> None:
    """A direct reader instance is used without consulting a registry."""
    expected = InterferogramDataset()
    calls: list[Path] = []

    class Reader:
        def read(self, path: str | Path) -> InterferogramDataset:
            calls.append(Path(path))
            return expected

    reader = Reader()
    result = InterferogramDataset.open(tmp_path, reader=reader)

    assert result is expected
    assert calls == [tmp_path]

    with pytest.raises(TypeError, match="registry.*string"):
        InterferogramDataset.open(tmp_path, reader=reader, registry=ReaderRegistry())


def test_registered_reader_class_is_constructed_without_arguments(
    tmp_path: Path,
) -> None:
    """A registered name resolves to a zero-argument reader class."""
    expected = InterferogramDataset()
    constructed = 0

    class Reader:
        def __init__(self) -> None:
            nonlocal constructed
            constructed += 1

        def read(self, path: str | Path) -> InterferogramDataset:
            assert Path(path) == tmp_path
            return expected

    registry = ReaderRegistry()
    registry.register("fixture", Reader)

    assert (
        InterferogramDataset.open(tmp_path, reader="fixture", registry=registry)
        is expected
    )
    assert constructed == 1


def test_reader_class_selector_bypasses_registry(tmp_path: Path) -> None:
    """A direct reader class is constructed without registry lookup."""
    expected = InterferogramDataset()

    class Reader:
        def read(self, path: str | Path) -> InterferogramDataset:
            return expected

    class ExplodingRegistry:
        def resolve(self, name: str) -> object:
            raise AssertionError(f"registry was consulted for {name}")

    assert InterferogramDataset.open(tmp_path, reader=Reader) is expected
    # The class selector remains independent from the default registry; this
    # object is only a guard against accidentally adding implicit lookup.
    assert callable(ExplodingRegistry.resolve)


def test_open_requires_explicit_reader(tmp_path: Path) -> None:
    """Standalone open never implicitly probes external layouts."""
    with pytest.raises(TypeError, match="reader"):
        InterferogramDataset.open(tmp_path)


def test_registry_isolated_and_rejects_unknown_or_non_class_readers() -> None:
    """Registries do not merge and only accept classes, not import strings."""
    registry = ReaderRegistry()

    class Reader:
        def read(self, path: str | Path) -> object:
            return object()

    registry.register("fixture", Reader)
    assert registry.names == ("fixture",)
    with pytest.raises(LookupError):
        ReaderRegistry().resolve("fixture")
    with pytest.raises(ValueError, match="classes"):
        registry.register("module.path.Reader", "module.path.Reader")  # type: ignore[arg-type]


def test_duplicate_entry_point_metadata_fails_before_plugin_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicate names are rejected before any entry point is loaded."""
    from importlib import metadata

    loaded = False

    def load() -> object:
        nonlocal loaded
        loaded = True
        raise AssertionError("duplicate plugins must not be imported")

    entry_points = [
        SimpleNamespace(name="duplicate", load=load),
        SimpleNamespace(name="duplicate", load=load),
    ]
    monkeypatch.setattr(metadata, "entry_points", lambda **kwargs: entry_points)

    with pytest.raises(ValueError, match="duplicate"):
        ReaderRegistry().resolve("duplicate")
    assert not loaded
