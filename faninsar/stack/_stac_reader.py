"""Lifetime-scoped metadata recovery for opened managed Stack readers."""

from __future__ import annotations

import threading
import time
import weakref
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

from faninsar.logging import setup_logger

logger = setup_logger(__name__)
_INTERVAL = 60.0
_registry_lock = threading.RLock()
_readers: dict[Path, _Reader] = {}


class _Reader:
    """One reconciliation worker shared by all open readers of a root."""

    def __init__(self, root: Path) -> None:
        from faninsar.stack._stac_service import _MetadataWatch

        self.root = root
        self.watch = _MetadataWatch.start(root)
        self.stop_event = threading.Event()
        self.wakeup = threading.Event()
        self.lock = threading.RLock()
        self.count = 0
        self.scanning = False
        self.index: Any = None
        self.revision: int | None = None
        self.thread = threading.Thread(
            target=self._run, name="faninsar-stac-reader", daemon=True
        )

    def baseline(self) -> None:
        """Fence this newly opened session against canonical metadata."""
        from faninsar.io.stac import live

        with self.lock:
            self.scanning = True
        try:
            try:
                result = live.reconcile_if_initialized(self.root, strict_fallback=True)
            except Exception:
                logger.exception("STAC reader baseline failed for %s", self.root)
                return
            if result is not None:
                with self.lock:
                    index, revision = result
                    if revision is None:
                        self.revision = None
                    elif self.revision is None or revision >= self.revision:
                        self.index, self.revision = index, revision
        finally:
            with self.lock:
                self.scanning = False

    def _run(self) -> None:
        from faninsar.io.stac import live
        from faninsar.stack import _stac_service

        deadline = time.monotonic() + _INTERVAL
        retry = 1.0
        last_change = 0.0
        signal = self.watch.changed if self.watch is not None else self.wakeup
        while not self.stop_event.is_set():
            hinted = signal.wait(max(0.0, deadline - time.monotonic()))
            signal.clear()
            if hinted:
                self.stop_event.wait(0.15)
            if self.stop_event.is_set():
                break
            with _stac_service._SERVICE_REGISTRY_LOCK:
                serving = any(
                    entry.work_dir == self.root
                    and _stac_service._live_service(entry) is not None
                    for entry in _stac_service._SERVICE_REGISTRY.values()
                )
            if serving:
                # The HTTP runtime already owns the authoritative periodic pass.
                deadline = time.monotonic() + _INTERVAL
                continue
            try:
                with self.lock:
                    previous, old_revision = self.index, self.revision
                if hinted and previous is not None and old_revision is not None:
                    index, revision = live.read_changes(
                        self.root, previous, old_revision, fallback=False
                    )
                    if revision is not None and revision != old_revision:
                        with self.lock:
                            self.index, self.revision = index, revision
                        last_change = time.monotonic()
                        if last_change < deadline:
                            continue
                    if (
                        revision is not None
                        and time.monotonic() < deadline
                        and time.monotonic() - last_change < 2.0
                        and self.watch is not None
                        and not self.watch.failed
                    ):
                        continue
                started = time.monotonic()
                if started >= deadline:
                    deadline = started + _INTERVAL
                with self.lock:
                    self.scanning = True
                try:
                    index, revision = live.reconcile(self.root, strict_fallback=True)
                finally:
                    with self.lock:
                        self.scanning = False
                with self.lock:
                    if revision is None:
                        if self.index is previous and self.revision == old_revision:
                            self.index = index
                        self.revision = None
                    elif self.revision is None or revision >= self.revision:
                        self.index, self.revision = index, revision
                if revision is None:
                    deadline = min(deadline, time.monotonic() + retry)
                    retry = min(retry * 2, 60.0)
                else:
                    retry = 1.0
            except Exception:
                logger.exception("STAC reader reconciliation failed for %s", self.root)
                with self.lock:
                    self.revision = None
                deadline = min(deadline, time.monotonic() + retry)
                retry = min(retry * 2, 60.0)

    def stop(self) -> None:
        """Stop workers after the final reader lease is released."""
        self.stop_event.set()
        self.wakeup.set()
        if self.watch is not None:
            self.watch.stop()
        if self.thread.is_alive():
            self.thread.join(10.0)


def _release(root: Path, reader: _Reader) -> None:
    """Release one Stack lease without retaining that Stack."""
    with _registry_lock:
        reader.count -= 1
        if reader.count:
            return
        if _readers.get(root) is reader:
            del _readers[root]
    reader.stop()


def attach(stack: Any, root: Path) -> None:
    """Fence a managed open and attach a deduplicated, GC-safe reader lease."""
    root = root.expanduser().resolve()
    with _registry_lock:
        reader = _readers.get(root)
        created = reader is None
        if created:
            reader = _Reader(root)
        assert reader is not None
        try:
            reader.baseline()
        except BaseException:
            if created:
                reader.stop()
            raise
        if created:
            _readers[root] = reader
            reader.thread.start()
        reader.count += 1
    finalizer = weakref.finalize(stack, _release, root, reader)
    previous_close = stack._close

    def close() -> None:
        try:
            if previous_close is not None:
                previous_close()
        finally:
            finalizer()

    stack.set_close(close)


def current(root: Path) -> tuple[Any, int] | None:
    """Return a watched session baseline for same-process service startup."""
    from faninsar.io.stac import live

    root = root.expanduser().resolve()
    with _registry_lock:
        reader = _readers.get(root)
        if (
            reader is None
            or reader.watch is None
            or reader.watch.failed
            or reader.watch.changed.is_set()
        ):
            return None
        with reader.lock:
            if reader.scanning or reader.index is None or reader.revision is None:
                return None
            index, revision = live.read_changes(
                root, reader.index, reader.revision, fallback=False
            )
            if revision is None:
                return None
            reader.index, reader.revision = index, revision
            return index, revision
