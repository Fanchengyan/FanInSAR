"""Cross-process locks for canonical product targets and publication."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, ClassVar

from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

logger = setup_logger(__name__)
_REPARSE_POINT = 0x400
_WINDOWS = os.name == "nt"


def is_reparse_point(info: os.stat_result) -> bool:
    """Return whether a Windows entry is a reparse point."""
    return bool(getattr(info, "st_file_attributes", 0) & _REPARSE_POINT)


def owned_by_current_user(info: os.stat_result) -> bool:
    """Check POSIX ownership; on Windows access is controlled by inherited ACLs."""
    return not hasattr(os, "getuid") or info.st_uid == os.getuid()


def open_private_file(path: Path) -> int:
    """Open a persistent regular file without following the final link."""
    if _WINDOWS:  # Windows native boundary
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        create.restype = wintypes.HANDLE
        # OPEN_REPARSE_POINT opens a link itself, and omitting FILE_SHARE_DELETE
        # prevents replacement of the lock inode while this handle remains open.
        handle = create(str(path), 0xC0000000, 3, None, 4, 0x00200080, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)
        except BaseException:
            kernel.CloseHandle(wintypes.HANDLE(handle))
            raise
    return os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)


def _windows_file_info(descriptor: int) -> tuple[int, int]:
    """Return reparse attributes and hard-link count from a Windows handle."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class FileInformation(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, object]]] = [
            ("attributes", wintypes.DWORD),
            ("creation", wintypes.FILETIME),
            ("access", wintypes.FILETIME),
            ("write", wintypes.FILETIME),
            ("volume", wintypes.DWORD),
            ("size_high", wintypes.DWORD),
            ("size_low", wintypes.DWORD),
            ("links", wintypes.DWORD),
            ("index_high", wintypes.DWORD),
            ("index_low", wintypes.DWORD),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel.GetFileInformationByHandle
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(FileInformation)]
    query.restype = wintypes.BOOL
    info = FileInformation()
    if not query(wintypes.HANDLE(msvcrt.get_osfhandle(descriptor)), ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    return info.attributes, info.links


def _acquire(descriptor: int, *, blocking: bool = True) -> None:
    """Wait for the operating system's exclusive lock."""
    if _WINDOWS:  # Windows native boundary
        import msvcrt

        while True:
            os.lseek(descriptor, 0, os.SEEK_SET)
            try:
                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            except OSError as error:
                if error.errno not in {errno.EACCES, errno.EDEADLK} and getattr(
                    error, "winerror", None
                ) not in {33, 36}:
                    raise
                if not blocking:
                    raise BlockingIOError(error.errno, "lock is held") from error
                time.sleep(0.05)
            else:
                return
    else:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))


def _release(descriptor: int) -> None:
    """Release the operating system's exclusive lock."""
    if _WINDOWS:  # Windows native boundary
        import msvcrt

        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_UN)


@contextmanager
def file_lock(path: Path, *, blocking: bool = True) -> Iterator[None]:
    """Lock a persistent file without following links or accepting replacement."""
    descriptor = open_private_file(path)
    acquired = False
    try:
        _acquire(descriptor, blocking=blocking)
        acquired = True
        opened = os.fstat(descriptor)
        current = path.lstat()
        if _WINDOWS:
            attributes, links = _windows_file_info(descriptor)
            # The Windows handle denies FILE_SHARE_DELETE, so the directory
            # entry cannot be replaced while the lock is held.
            unsafe_identity = bool(attributes & _REPARSE_POINT) or links != 1
        else:
            unsafe_identity = opened.st_nlink != 1 or (
                opened.st_dev,
                opened.st_ino,
            ) != (current.st_dev, current.st_ino)
        if (
            not stat.S_ISREG(opened.st_mode)
            or not owned_by_current_user(opened)
            or is_reparse_point(opened)
            or is_reparse_point(current)
            or unsafe_identity
        ):
            message = f"untrusted lock file: {path}"
            logger.error(message)
            raise OSError(message)
        yield
    finally:
        try:
            if acquired:
                _release(descriptor)
        finally:
            os.close(descriptor)


def _same_file(descriptor: int, path: Path) -> bool:
    """Check whether the pathname still names the opened lock inode."""
    opened = os.fstat(descriptor)
    try:
        current = path.lstat()
    except FileNotFoundError:
        return False
    return (opened.st_dev, opened.st_ino) == (current.st_dev, current.st_ino)


@contextmanager
def _windows_target_lock(target: Path) -> Iterator[None]:
    """Use a named kernel mutex so Windows leaves no lock artifact."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateMutexW
    create.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    create.restype = wintypes.HANDLE
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(target)))).hexdigest()
    handle = create(None, False, f"Global\\FanInSAR-{key}")
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    wait = kernel.WaitForSingleObject
    wait.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    wait.restype = wintypes.DWORD
    release = kernel.ReleaseMutex
    release.argtypes = [wintypes.HANDLE]
    release.restype = wintypes.BOOL
    try:
        outcome = wait(handle, 0xFFFFFFFF)
        if outcome not in (0, 0x80):  # WAIT_OBJECT_0 or abandoned mutex
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            if not release(handle):
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(wintypes.HANDLE(handle))


@contextmanager
def target_lock(target: Path) -> Iterator[None]:
    """Serialize one target and remove the lock sibling after use.

    Waiters revalidate the pathname after acquiring the lock; if its prior
    holder unlinked it, they retry against the current inode before entering.
    """
    target = target.parent.resolve() / os.path.normcase(target.name)
    if _WINDOWS:
        with _windows_target_lock(target):
            yield
        return
    key = hashlib.sha256(os.fsencode(target.name)).hexdigest()
    path = target.parent / f".faninsar-lock-{key}"
    while True:
        descriptor = open_private_file(path)
        acquired = False
        try:
            _acquire(descriptor)
            acquired = True
            if not _same_file(descriptor, path):
                continue
            opened = os.fstat(descriptor)
            if (
                not stat.S_ISREG(opened.st_mode)
                or not owned_by_current_user(opened)
                or opened.st_nlink != 1
            ):
                message = f"untrusted lock file: {path}"
                logger.error(message)
                raise OSError(message)
            try:
                yield
            finally:
                try:
                    if _same_file(descriptor, path):
                        path.unlink(missing_ok=True)
                except OSError as error:
                    logger.warning("could not remove target lock %s: %s", path, error)
            return
        finally:
            try:
                if acquired:
                    _release(descriptor)
            finally:
                os.close(descriptor)
