"""Host-local process locks for canonical product targets."""

from __future__ import annotations

import fcntl
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from collections.abc import Iterator


logger = setup_logger(__name__)


@contextmanager
def target_lock(target: Path) -> Iterator[None]:
    """Serialize writers and recovery for a canonical target across processes."""
    directory = Path.home() / ".cache" / "faninsar" / "product-locks"
    for current in (directory.parent, directory):
        if current.is_symlink():
            message = f"untrusted product lock directory: {current}"
            logger.error(message)
            raise OSError(message)
        current.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not current.is_dir() or current.stat().st_uid != os.getuid():
            message = f"untrusted product lock directory: {current}"
            logger.error(message)
            raise OSError(message)
        current.chmod(0o700)
    key = hashlib.sha256(os.fsencode(str(target.resolve()))).hexdigest()
    descriptor = os.open(directory / key, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)
