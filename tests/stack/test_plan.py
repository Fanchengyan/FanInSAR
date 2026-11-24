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
        {"pairs": ["20240125_20240113"]},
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
    stack.form_interferograms(
        pairs="20240101_20240113", multilook=(1, 1), phase_filter=None
    )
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
    multi = stack.form_interferograms(
        pairs="20240101_20240125", multilook=[(1, 1), (2, 2)], phase_filter=None
    )
    assert multi.sizes["looks"] == 2
    assert multi.sel(looks=(2, 2))["complex"].sizes["y"] == 1
    assert (stack.dates, list(stack.pairs.to_names())) == before
    assert tuple(stack.config.multilook) == (1, 1)
    assert (
        stack.config.work_dir / "ifg" / "ml_1x1" / "20240101_20240125" / "item.json"
    ).is_file()
    reopened = Stack.open(stack.config.work_dir)
    assert (reopened.dates, list(reopened.pairs.to_names())) == before
    assert reopened.interferograms.default.pairs.names.tolist() == ["20240101_20240113"]
    inventory = reopened.interferograms.sel(looks=[(1, 1), (2, 2)])
    assert inventory.pairs.names.tolist() == ["20240101_20240113"]
    assert inventory.available("complex").values.tolist() == [[True], [False]]
    assert inventory.sel(looks=(2, 2)).pairs.names.tolist() == []
    stores = reopened._pair_artifact_stores(looks=(1, 1))
    assert [store.pair for store in stores] == [("20240101", "20240113")]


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


def test_burst_formation_rejects_missing_identity_before_publication(
    tmp_path: Path,
) -> None:
    """Missing physical identity fails before any IFG product is written."""
    from faninsar.processing.errors import InvalidProcessingStateError

    stack = _stack(tmp_path)
    stack.prepare_data()
    with pytest.raises(InvalidProcessingStateError, match="physical burst identity"):
        stack.form_interferograms(multilook=(1, 1), merge=False, phase_filter=None)
    assert not (stack.config.work_dir / "ifg" / "bursts").exists()


def test_burst_formation_returns_physical_products(tmp_path: Path) -> None:
    """Burst results retain the identities committed by both input scenes."""
    import numpy as np

    from faninsar.io.storage.scene_store import write_scene

    stack = _stack(tmp_path)
    stack.prepare_data()
    stack._sensor_registry_key = "sentinel1"
    payload = np.ones((2, 2), dtype=np.complex64)
    units = [
        {
            "tag": "f0_IW1_b0",
            "burst_id": "IW1-anx1000000",
            "payload": payload,
            "row_origin": 0,
            "col_origin": 0,
        }
    ]
    ref = write_scene(
        stack.config.work_dir / "coreg" / "20240101",
        date_id="20240101",
        reference_id="20240101",
        domain="radar",
        units=units,
        grid_shape=(2, 2),
        overwrite=True,
    )
    write_scene(
        stack.config.work_dir / "coreg" / "20240113",
        date_id="20240113",
        reference_id="20240101",
        domain="radar",
        units=units,
        grid_shape=(2, 2),
        inputs={"reference": ref.write_id},
        overwrite=True,
    )
    result = stack.form_interferograms(multilook=(1, 1), merge=False, phase_filter=None)
    assert result.pairs.names.tolist() == ["20240101_20240113"]
    assert result.coords["bursts"].values.tolist() == ["IW1-anx1000000"]


@pytest.mark.parametrize("pair_input", ["default", "literal", "typed"])
def test_formation_rejects_replaced_reference_before_any_write(
    tmp_path: Path, pair_input: str
) -> None:
    """All secondaries must bind the currently committed Reference."""
    import numpy as np

    from faninsar.core.pair import Pair
    from faninsar.processing.errors import InvalidProcessingStateError
    from tests.support.scene_stores import write_test_scene

    stack = _stack(tmp_path, dates=("20240101", "20240113", "20240125"))
    stack.prepare_data()
    stack.set_plan(dates=["20240113", "20240125"])
    old = stack.form_interferograms(multilook=(1, 1), phase_filter=None)
    assert old.pairs.names.tolist() == ["20240113_20240125"]
    marker = (
        stack.config.work_dir / "ifg" / "ml_1x1" / "20240113_20240125" / "item.json"
    )
    before = {
        path.relative_to(marker.parent): path.read_bytes()
        for path in marker.parent.rglob("*")
        if path.is_file()
    }
    plan_before = (stack.config.work_dir / "plan.json").read_bytes()
    write_test_scene(
        stack.config.work_dir,
        date_id="20240101",
        reference_id="20240101",
        payload=np.full((2, 2), 3 + 1j, dtype=np.complex64),
    )
    selection = {
        "default": None,
        "literal": "20240113_20240125",
        "typed": Pair.from_name("20240113_20240125"),
    }[pair_input]
    with pytest.raises(InvalidProcessingStateError, match="another Reference"):
        stack.form_interferograms(
            pairs=selection,
            multilook=[(1, 1), (2, 2)],
            overwrite=True,
            phase_filter=None,
        )
    after = {
        path.relative_to(marker.parent): path.read_bytes()
        for path in marker.parent.rglob("*")
        if path.is_file()
    }
    assert after == before
    assert not (stack.config.work_dir / "ifg" / "ml_2x2").exists()
    assert (stack.config.work_dir / "plan.json").read_bytes() == plan_before


def test_later_stale_pair_prevents_earlier_pair_publication(tmp_path: Path) -> None:
    """An invalid later pair must be discovered before any requested write."""
    import numpy as np

    from faninsar.io.storage.scene_store import write_scene
    from faninsar.processing.errors import InvalidProcessingStateError

    stack = _stack(tmp_path, dates=("20240101", "20240113", "20240125"))
    stack.prepare_data()
    stack.set_plan(dates=["20240101", "20240113"])
    write_scene(
        stack.config.work_dir / "coreg" / "20240125",
        date_id="20240125",
        reference_id="20240101",
        domain="radar",
        grid_shape=(2, 2),
        units=[
            {
                "tag": "f0_IW1_b0",
                "payload": np.ones((2, 2), np.complex64),
                "row_origin": 0,
                "col_origin": 0,
            }
        ],
        inputs={"reference": "foreign-reference"},
        overwrite=True,
    )
    before = (stack.config.work_dir / "plan.json").read_bytes()
    with pytest.raises(InvalidProcessingStateError, match="another Reference"):
        stack.form_interferograms(
            pairs=Pairs.from_names(["20240101_20240113", "20240113_20240125"]),
            multilook=[(1, 1), (2, 2)],
            phase_filter=None,
        )
    assert not (stack.config.work_dir / "ifg").exists()
    assert (stack.config.work_dir / "plan.json").read_bytes() == before
