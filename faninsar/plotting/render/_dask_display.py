"""Dask-style table adapted from Dask 2026.1.1 (BSD-3-Clause).

Adapted from ``dask/widgets/templates/array.html.j2`` and
``dask/utils.py`` (``format_bytes``).

See ``LICENSE-dask.txt`` for the original copyright and license terms.
"""

from __future__ import annotations

import math
from html import escape
from typing import TYPE_CHECKING

from ._chunk_svg import ChunkGridSVG

if TYPE_CHECKING:
    from ._metadata import DisplayVariable


def _format_bytes(n: float) -> str:
    """Format bytes using Dask's binary units and rounding thresholds."""
    for prefix, unit in (
        ("Pi", 2**50),
        ("Ti", 2**40),
        ("Gi", 2**30),
        ("Mi", 2**20),
        ("ki", 2**10),
    ):
        if n >= unit * 0.9:
            return f"{n / unit:.2f} {prefix}B"
    return f"{n} B"


class DaskArrayDisplay:
    """Render projected Dask metadata in the native Dask table layout.

    Parameters
    ----------
    variable : DisplayVariable
        A projected variable backed by an exact Dask Array.

    """

    def __init__(self, variable: DisplayVariable) -> None:
        self.variable = variable

    def to_html(self) -> str:
        """Return an escaped HTML table and an optional chunk diagram."""
        var = self.variable
        dask = var.dask
        assert dask is not None
        if "sparse" in dask.storage:
            bytes_row = ""
        else:
            if math.isfinite(var.nbytes) and dask.chunk_bytes is not None:
                array_bytes = _format_bytes(var.nbytes)
                chunk_bytes = _format_bytes(dask.chunk_bytes)
            else:
                array_bytes = chunk_bytes = "unknown"
            bytes_row = (
                "<tr><th> Bytes </th>"
                f"<td> {escape(array_bytes)} </td>"
                f"<td> {escape(chunk_bytes)} </td></tr>"
            )
        if dask.layers is None:
            layers = "unknown graph layers"
        else:
            suffix = "" if dask.layers == 1 else "s"
            layers = f"{dask.layers} graph layer{suffix}"
        graph = f"{dask.chunk_count} chunks in {layers}"
        grid = ChunkGridSVG(dask.chunks, size=120).to_svg()
        return (
            "<div class='xr-dask-details'><table><tr><td>"
            '<table style="border-collapse: collapse;">'
            "<thead><tr><td> </td><th> Array </th><th> Chunk </th></tr></thead>"
            "<tbody>"
            f"{bytes_row}"
            "<tr><th> Shape </th>"
            f"<td> {escape(str(var.shape))} </td>"
            f"<td> {escape(str(dask.chunksize))} </td></tr>"
            "<tr><th> Dask graph </th>"
            f'<td colspan="2"> {escape(graph)} </td></tr>'
            "<tr><th> Data type </th>"
            f'<td colspan="2"> {escape(var.dtype)} {escape(dask.storage)} </td></tr>'
            "</tbody></table></td><td>"
            f"{grid}</td></tr></table></div>"
        )
