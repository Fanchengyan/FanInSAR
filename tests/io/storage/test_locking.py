"""Cross-platform target-lock compatibility."""

from __future__ import annotations

import errno
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from faninsar.io.storage import _locking

if TYPE_CHECKING:
    from pathlib import Path


def test_product_import_without_fcntl(tmp_path: Path) -> None:
    """Importing the public product writer does not require Unix fcntl."""
    source = """
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'fcntl':
        raise ImportError('fcntl unavailable')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from faninsar.io.storage.product import ProductWriter
assert ProductWriter
"""
    env = dict(os.environ, MPLCONFIGDIR=str(tmp_path / "mpl"))
    completed = subprocess.run(
        [sys.executable, "-c", source],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr


def test_windows_lock_retries_and_unlocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows lock contention is retried until the competing process exits."""
    calls = []

    def locking(descriptor: int, operation: int, size: int) -> None:
        calls.append((descriptor, operation, size))
        if len(calls) == 1:
            raise OSError(errno.EACCES, "locked")

    native = SimpleNamespace(LK_NBLCK=1, LK_UNLCK=2, locking=locking)
    monkeypatch.setitem(sys.modules, "msvcrt", native)
    monkeypatch.setattr(_locking, "_WINDOWS", True)
    monkeypatch.setattr(_locking.time, "sleep", lambda _: None)
    path = tmp_path / "lock"
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        _locking._acquire(descriptor)
        _locking._release(descriptor)
    finally:
        os.close(descriptor)
    assert [operation for _, operation, _ in calls] == [1, 1, 2]


def _hold_target(target: Path, entered: object, release: object) -> None:
    """Hold a target lock in a separate process."""
    with _locking.target_lock(target):
        entered.set()
        release.wait(30)


@pytest.mark.skipif(os.name != "nt", reason="Windows case-insensitive lock identity")
def test_windows_case_variants_share_process_lock(tmp_path: Path) -> None:
    """Case aliases of a Windows target serialize across native processes."""
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    first_entered, second_entered = context.Event(), context.Event()
    first_release, second_release = context.Event(), context.Event()
    first = context.Process(
        target=_hold_target, args=(tmp_path / "Product", first_entered, first_release)
    )
    second = context.Process(
        target=_hold_target, args=(tmp_path / "product", second_entered, second_release)
    )
    try:
        first.start()
        assert first_entered.wait(30)
        second.start()
        assert not second_entered.wait(1)
        first_release.set()
        assert second_entered.wait(30)
        second_release.set()
        first.join(30)
        second.join(30)
        assert first.exitcode == second.exitcode == 0
    finally:
        for process in (first, second):
            if process.is_alive():
                process.kill()
                process.join()


def test_windows_handle_checks_reject_reparse_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The native handle's metadata is checked before publishing a lock."""
    path = tmp_path / "lock"
    monkeypatch.setattr(_locking, "_WINDOWS", True)
    monkeypatch.setattr(
        _locking,
        "open_private_file",
        lambda p: os.open(p, os.O_CREAT | os.O_RDWR, 0o600),
    )
    monkeypatch.setattr(_locking, "_acquire", lambda _, **_kwargs: None)
    monkeypatch.setattr(_locking, "_release", lambda _: None)
    monkeypatch.setattr(_locking, "_windows_file_info", lambda _: (0x400, 1))
    with pytest.raises(OSError, match="untrusted lock"), _locking.file_lock(path):
        pytest.fail("a reparse point must not be accepted")


def _measure_target_overlap(
    target: Path, start: object, active: object, maximum: object
) -> None:
    """Record concurrent entries in three separate target writers."""
    import time

    start.wait(30)
    with _locking.target_lock(target):
        with active.get_lock():
            active.value += 1
            maximum.value = max(maximum.value, active.value)
        time.sleep(0.2)
        with active.get_lock():
            active.value -= 1


def test_three_processes_remain_serialized_after_lock_cleanup(tmp_path: Path) -> None:
    """Waiters that opened an unlinked inode retry against the current lock."""
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    start = context.Event()
    active = context.Value("i", 0)
    maximum = context.Value("i", 0)
    target = tmp_path / "target"
    processes = [
        context.Process(
            target=_measure_target_overlap, args=(target, start, active, maximum)
        )
        for _ in range(3)
    ]
    try:
        for process in processes:
            process.start()
        start.set()
        for process in processes:
            process.join(30)
        assert [process.exitcode for process in processes] == [0, 0, 0]
        assert maximum.value == 1
        assert list(tmp_path.iterdir()) == []
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join()


@pytest.mark.skipif(os.name == "nt", reason="POSIX target-lock replacement")
def test_lock_cleanup_preserves_replaced_entry(tmp_path: Path) -> None:
    """Cleanup leaves another owner's replacement directory entry untouched."""
    target = tmp_path / "target"
    with _locking.target_lock(target):
        path = next(tmp_path.iterdir())
        path.unlink()
        path.write_text("replacement", encoding="utf-8")
    assert path.read_text(encoding="utf-8") == "replacement"


def test_file_lock_nonblocking_and_exception_release(tmp_path: Path) -> None:
    """A competing lease fails immediately and exceptions release the lease."""
    path = tmp_path / "lease"
    with (
        _locking.file_lock(path),
        pytest.raises(BlockingIOError),
        _locking.file_lock(path, blocking=False),
    ):
        pass

    def fail_inside_lock() -> None:
        with _locking.file_lock(path):
            message = "failure"
            raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="failure"):
        fail_inside_lock()
    with _locking.file_lock(path, blocking=False):
        pass
