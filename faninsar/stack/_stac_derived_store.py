"""Read Zarr arrays through a service-owned, read-only capability."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from zarr.abc.store import OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.core.buffer import default_buffer_prototype
from zarr.storage import LocalStore

from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable

    from zarr.abc.store import ByteRequest
    from zarr.core.buffer import Buffer, BufferPrototype


logger = setup_logger(__name__)


class CapabilityStore(LocalStore):
    """Adapt a bounded, authorized key reader to the Zarr store interface.

    Parameters
    ----------
    read : callable
        Reads a registered asset key, returning bytes or ``None`` for a
        genuinely absent key. Authorization failures must raise an exception.

    """

    def __init__(self, read: Callable[[str], bytes | None]) -> None:
        super().__init__(Path(), read_only=True)
        self._read = read

    async def get(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        """Read a key through the supplied capability and apply its byte range."""
        payload = await asyncio.to_thread(self._read, key)
        if payload is None:
            return None
        if isinstance(byte_range, RangeByteRequest):
            payload = payload[byte_range.start : byte_range.end]
        elif isinstance(byte_range, OffsetByteRequest):
            payload = payload[byte_range.offset :]
        elif isinstance(byte_range, SuffixByteRequest):
            payload = payload[-byte_range.suffix :]
        elif byte_range is not None:
            message = f"Unsupported Zarr byte request: {byte_range!r}"
            logger.error(message)
            raise TypeError(message)
        prototype = prototype or default_buffer_prototype()
        return prototype.buffer.from_bytes(payload)

    async def get_partial_values(
        self,
        prototype: BufferPrototype,
        key_ranges: Iterable[tuple[str, ByteRequest | None]],
    ) -> list[Buffer | None]:
        """Read each requested key through the same capability."""
        return [
            await self.get(key, prototype, byte_range) for key, byte_range in key_ranges
        ]

    @property
    def supports_listing(self) -> bool:
        """Forbid filesystem listing through the inherited store."""
        return False

    async def exists(self, key: str) -> bool:
        """Check key existence without bypassing the capability."""
        return await asyncio.to_thread(self._read, key) is not None

    def with_read_only(self, read_only: bool = False) -> CapabilityStore:
        """Keep the source capability read-only across Zarr store copies."""
        if not read_only:
            message = "CapabilityStore is read-only"
            logger.error(message)
            raise ValueError(message)
        return CapabilityStore(self._read)

    async def getsize(self, key: str) -> int:
        """Get a key size only through the authorized reader."""
        payload = await asyncio.to_thread(self._read, key)
        if payload is None:
            raise FileNotFoundError(key)
        return len(payload)

    def list(self) -> AsyncIterator[str]:
        """Deny listing of the process working directory."""
        raise NotImplementedError

    def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        """Deny listing of arbitrary prefixes."""
        raise NotImplementedError

    def list_dir(self, prefix: str) -> AsyncIterator[str]:
        """Deny directory listing."""
        raise NotImplementedError

    async def getsize_prefix(self, prefix: str) -> int:
        """Deny enumeration to obtain aggregate size."""
        raise NotImplementedError
