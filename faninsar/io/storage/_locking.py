"""Process locks for canonical product targets."""

from __future__ import annotations

import fcntl
import hashlib
import os
import stat
from contextlib import contextmanager
from typing import TYPE_CHECKING

from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

logger = setup_logger(__name__)


@contextmanager
def target_lock(target: Path) -> Iterator[None]:
    """Serialize target writers using a persistent, private sibling lock.

    Lock files are never removed: unlinking a lock while another process is
    waiting would allow two processes to hold locks on different inodes.
    """
    parent = target.parent.resolve()
    key = hashlib.sha256(os.fsencode(target.name)).hexdigest()
    lock_path = parent / f".faninsar-lock-{key}"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        opened = os.fstat(descriptor)
        current = lock_path.lstat()
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_uid != os.getuid()
            or opened.st_nlink != 1
            or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)
        ):
            message = f"untrusted product lock file: {lock_path}"
            logger.error(message)
            raise OSError(message)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)
