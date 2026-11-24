"""Pair-order and plan-snapshot regressions for indexed Stack views.

PROPOSAL-0094 caches the planned ``Pairs`` snapshot per view. The cache must
keep the Stack's configured pair order (the pre-indexed
``Pairs.from_names(_iter_pair_dates(...))`` order) and must still rebuild that
snapshot at most once per view.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from faninsar import Pairs
from tests.support.local_stack import LocalStack

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    import pytest

DATES = ("20240101", "20240113", "20240125")
PLANNED = ("20240101_20240113", "20240113_20240125", "20240101_20240125")


def _stack(tmp_path: Path) -> LocalStack:
    """Build a three-date Stack with an explicitly ordered triangle network."""
    paths = []
    for date_id in DATES:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{date_id}T000000.SAFE"
        path.mkdir()
        paths.append(path)
    return LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "out",
        pairs=Pairs.from_names(list(PLANNED)),
        multilook=(1, 1),
    )


def test_default_plan_preserves_configured_pair_order(tmp_path: Path) -> None:
    """A default view reports the Stack's configured order, not a sorted one."""
    stack = _stack(tmp_path)
    provider = stack._interferogram_provider()

    assert provider.pairs.to_names().tolist() == list(PLANNED)

    # Repeated reads stay ordered, and mutating one result must not leak into
    # the view's cached plan snapshot.
    again = provider.pairs
    assert again.to_names().tolist() == list(PLANNED)
    again.sort(inplace=True)
    assert provider.pairs.to_names().tolist() == list(PLANNED)


def test_default_plan_rebuilds_pair_names_at_most_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Membership checks reuse the cached plan instead of reparsing per Pair."""
    stack = _stack(tmp_path)
    provider = stack._interferogram_provider()

    calls: list[int] = []
    original = Pairs.from_names.__func__

    def _counting(
        cls: type[Pairs],
        names: Iterable[str],
        *args: Any,
        **kwargs: Any,
    ) -> Pairs:
        calls.append(1)
        return original(cls, names, *args, **kwargs)

    monkeypatch.setattr(Pairs, "from_names", classmethod(_counting))

    assert provider.pairs.to_names().tolist() == list(PLANNED)
    assert provider._has_selected_pair(PLANNED[1])
    assert not provider._has_selected_pair("20240101_20990101")
    assert provider._has_selected_pair(PLANNED[0])
    assert len(calls) <= 1, (
        f"default view rebuilt the planned Pair names {len(calls)} times"
    )
