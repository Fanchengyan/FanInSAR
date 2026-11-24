"""Race-resistant local Zarr reads confined to a product asset directory."""

from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from zarr.abc.store import OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.core.buffer import default_buffer_prototype
from zarr.storage import LocalStore

from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from collections.abc import Iterable

    from zarr.abc.store import ByteRequest
    from zarr.core.buffer import Buffer, BufferPrototype

logger = setup_logger(__name__)


def _open_contained(root: Path, key: str) -> int:
    """Open a regular file by walking directories without following links."""
    path = PurePosixPath(key)
    if path.is_absolute() or any(part in {".", ".."} for part in path.parts):
        message = f"Unsafe Zarr key: {key!r}"
        logger.error(message)
        raise ValueError(message)
    root = root.absolute()
    components = (*root.parts[1:], *path.parts)
    if not components:
        message = "Zarr key must identify a file"
        logger.error(message)
        raise ValueError(message)
    directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for component in components[:-1]:
            child = os.open(
                component,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory,
            )
            os.close(directory)
            directory = child
        descriptor = os.open(
            components[-1],
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=directory,
        )
        file_info = os.fstat(descriptor)
        if not stat.S_ISREG(file_info.st_mode) or file_info.st_nlink != 1:
            os.close(descriptor)
            message = f"Zarr key is not a regular file: {key!r}"
            logger.error(message)
            raise ValueError(message)
    except FileNotFoundError:
        raise
    except OSError as error:
        message = f"Unsafe or inaccessible Zarr path for {key!r}: {error}"
        logger.exception(message)
        raise ValueError(message) from error
    else:
        return descriptor
    finally:
        os.close(directory)


def _read_contained(
    root: Path,
    key: str,
    prototype: BufferPrototype,
    byte_range: ByteRequest | None,
) -> Buffer | None:
    """Read a Zarr key through an already-validated file descriptor."""
    try:
        descriptor = _open_contained(root, key)
    except FileNotFoundError:
        return None
    with os.fdopen(descriptor, "rb") as source:
        if os.fstat(source.fileno()).st_size > 16 * 1024 * 1024:
            message = f"Zarr key exceeds the read buffer limit: {key!r}"
            logger.error(message)
            raise ValueError(message)
        if isinstance(byte_range, RangeByteRequest):
            length = byte_range.end - byte_range.start
            if length < 0 or length > 16 * 1024 * 1024:
                message = f"Zarr byte range exceeds the read buffer limit: {key!r}"
                logger.error(message)
                raise ValueError(message)
            source.seek(byte_range.start)
            result = source.read(length)
        elif isinstance(byte_range, OffsetByteRequest):
            source.seek(byte_range.offset)
            result = source.read(16 * 1024 * 1024 + 1)
        elif isinstance(byte_range, SuffixByteRequest):
            source.seek(max(0, os.fstat(source.fileno()).st_size - byte_range.suffix))
            result = source.read(16 * 1024 * 1024 + 1)
        elif byte_range is None:
            result = source.read(16 * 1024 * 1024 + 1)
        else:
            message = f"Unsupported Zarr byte request: {byte_range!r}"
            logger.error(message)
            raise TypeError(message)
    if len(result) > 16 * 1024 * 1024:
        message = f"Zarr key exceeds the read buffer limit: {key!r}"
        logger.error(message)
        raise ValueError(message)
    return prototype.buffer.from_bytes(result)


class ContainedLocalStore(LocalStore):
    """A read-only Zarr local store that refuses links at every read.

    Parameters
    ----------
    root : pathlib.Path
        Root directory of the Zarr array.
    read_only : bool, optional
        Must be true; this store is reserved for immutable reads.

    """

    def __init__(self, root: Path | str, *, read_only: bool = True) -> None:
        """Initialize an immutable local asset store."""
        if not read_only:
            message = "ContainedLocalStore must be read-only"
            logger.error(message)
            raise ValueError(message)
        super().__init__(root, read_only=True)

    async def get(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        """Read one metadata or chunk key without following symbolic links."""
        if prototype is None:
            prototype = default_buffer_prototype()
        return await asyncio.to_thread(
            _read_contained, self.root, key, prototype, byte_range
        )

    async def get_partial_values(
        self,
        prototype: BufferPrototype,
        key_ranges: Iterable[tuple[str, ByteRequest | None]],
    ) -> list[Buffer | None]:
        """Apply containment to each requested byte range."""
        return list(
            await asyncio.gather(
                *(
                    self.get(key, prototype, byte_range)
                    for key, byte_range in key_ranges
                )
            )
        )

    async def exists(self, key: str) -> bool:
        """Check for a key without following symbolic links."""

        def check() -> bool:
            try:
                descriptor = _open_contained(self.root, key)
            except FileNotFoundError:
                return False
            os.close(descriptor)
            return True

        return await asyncio.to_thread(check)
