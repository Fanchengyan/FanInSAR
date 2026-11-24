"""Public Stack plan persistence and validation tests."""

# ruff: noqa: INP001, PT011, ARG001, ARG005, TRY003, EM101

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import TYPE_CHECKING

import pytest

from faninsar import Pairs
from faninsar.stack.identity import save_stack_identity
from faninsar.stack.session import Stack
from tests.stack.test_reopen import _stack

if TYPE_CHECKING:
    from pathlib import Path


def test_plan_reopen_clipping_and_rejected_updates(tmp_path: Path) -> None:
    """Plans survive reopen, clip old edges, and reject invalid transactions."""
    stack = _stack(tmp_path, dates=("20240101", "20240113", "20240125"))
    save_stack_identity(stack)
    stack.set_plan(dates=["20240113", "20240125"])
    assert stack.dates == ("20240113", "20240125")
    assert list(stack.pairs.to_names()) == ["20240113_20240125"]
    assert stack.reference == "20240101"
    reopened = Stack.open(stack.config.work_dir)
    assert reopened.dates == stack.dates
    assert list(reopened.pairs.to_names()) == list(stack.pairs.to_names())
    before = (stack.config.work_dir / "plan.json").read_bytes()
    for kwargs in (
        {"dates": ["20240113", "20240113"]},
        {"dates": ["20241231"]},
        {"pairs": Pairs.from_names(["20240113_20240113"])},
        {"pairs": Pairs.from_names(["20240113_20240125"] * 2)},
        {"pairs": Pairs.from_names(["20240101_20240113"])},
    ):
        with pytest.raises(ValueError):
            stack.set_plan(**kwargs)
        assert (stack.config.work_dir / "plan.json").read_bytes() == before


def test_plan_publication_failure_leaves_old_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed publication leaves both the live and durable plans intact."""
    stack = _stack(tmp_path)
    stack.set_plan(dates=["20240113"])
    before = (stack.config.work_dir / "plan.json").read_bytes()

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("injected failure")

    monkeypatch.setattr("faninsar.stack.identity._write_stack_document", fail)
    with pytest.raises(OSError, match="injected"):
        stack.set_plan(dates=["20240101"])
    assert stack.dates == ("20240113",)
    assert (stack.config.work_dir / "plan.json").read_bytes() == before


def test_concurrent_plan_writer_cannot_publish_partial_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A competing writer fails without disturbing the first publication."""
    from faninsar.stack import identity

    stack = _stack(tmp_path)
    stack.set_plan(dates=["20240101"])
    entered, release = Event(), Event()
    original = identity._write_stack_document

    def blocked(*args: object, **kwargs: object) -> object:
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(identity, "_write_stack_document", blocked)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(stack.set_plan, dates=["20240113"])
        assert entered.wait(10)
        assert stack.dates == ("20240101",)
        with pytest.raises(RuntimeError, match="another preparation writer"):
            stack.set_plan(dates=["20240101"])
        release.set()
        first.result()
    assert stack.dates == ("20240113",)


def test_per_call_formation_outside_plan_preserves_default(tmp_path: Path) -> None:
    """An explicit compatible Pair can form outside the active graph."""
    stack = _stack(tmp_path, dates=("20240101", "20240113", "20240125"))
    stack.prepare_data()
    stack.set_plan(dates=["20240101", "20240113"])
    before = (stack.dates, list(stack.pairs.to_names()))
    result = stack.form_interferograms(
        pairs="20240101_20240125", multilook=(1, 1), phase_filter=None
    )
    assert result.pairs.names.tolist() == ["20240101_20240125"]
    assert "looks" not in result.dims
    assert result["complex"].sizes["pairs"] == 1
    vector = stack.form_interferograms(
        pairs=["20240101_20240125"], multilook=[(1, 1)], phase_filter=None
    )
    assert vector.sizes["looks"] == 1
    assert vector.sel(looks=(1, 1)).pairs.names.tolist() == ["20240101_20240125"]
    assert (stack.dates, list(stack.pairs.to_names())) == before
    assert (
        stack.config.work_dir / "ifg" / "ml_1x1" / "20240101_20240125" / "item.json"
    ).is_file()
    reopened = Stack.open(stack.config.work_dir)
    assert (reopened.dates, list(reopened.pairs.to_names())) == before


def test_coregistration_defaults_and_override_do_not_change_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Coregistration selects planned dates unless a call supplies its own."""
    stack = _stack(tmp_path, dates=("20240101", "20240113", "20240125"))
    stack.prepare_data()
    stack.set_plan(dates=["20240101", "20240113"])
    captured: list[list[str]] = []
    monkeypatch.setattr(stack, "_require_scene_merge_kernel", lambda: None)
    monkeypatch.setattr(
        stack,
        "_publish_merged_scenes",
        lambda dates, polygons, overwrite: captured.append(list(dates)),
    )
    stack.coregister_scenes(merge=True)
    stack.coregister_scenes(dates=["20240125"], merge=True)
    assert captured == [["20240113"], ["20240125"]]
    assert stack.dates == ("20240101", "20240113")
    with pytest.raises(ValueError, match="unique and available"):
        stack.coregister_scenes(dates=["20241231"])
    assert stack.dates == ("20240101", "20240113")
