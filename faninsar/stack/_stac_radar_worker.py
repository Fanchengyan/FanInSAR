"""Isolated GDAL preview worker for the read-only STAC adapter."""

from __future__ import annotations

import base64
import json
import queue
import subprocess
import sys
import threading
from contextlib import suppress
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from faninsar.stack._stac_radar import _Discovery

_MAX_RESPONSE_BYTES = 2_000_000
_TIMEOUT_SECONDS = 45.0


class WorkerView:
    """Own one bounded, isolated GDAL process and its window RPCs."""

    def __init__(
        self,
        discovery: _Discovery,
        block_size: int,
        max_pixels: int,
        *,
        on_start: Callable[[WorkerView], None] | None = None,
    ) -> None:
        """Start a fresh interpreter and open the source lazily."""
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._process = subprocess.Popen(
            [sys.executable, "-m", "faninsar.stack._stac_radar_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        try:
            if on_start is not None:
                on_start(self)
            data = self._call(
                {
                    "command": "open",
                    "discovery": asdict(discovery),
                    "block_size": block_size,
                    "max_pixels": max_pixels,
                }
            )
            for name in (
                "shape",
                "transform",
                "crs",
                "data_type",
                "fill_value",
                "chunk_shape",
            ):
                setattr(self, name, data[name])
        except BaseException:
            self.close()
            raise

    def _call(self, message: dict[str, Any]) -> dict[str, Any]:
        """Perform one bounded request, stopping a failed or stalled worker."""
        from faninsar.stack._stac_radar import RadarUnavailableError

        unavailable = "backend-unavailable"
        timeout_reason = "backend-timeout"
        with self._lock:
            process = self._process
            if (
                process.poll() is not None
                or process.stdin is None
                or process.stdout is None
            ):
                raise RadarUnavailableError(unavailable, 503, "worker exited")
            try:
                process.stdin.write((json.dumps(message) + "\n").encode())
                process.stdin.flush()
            except (BrokenPipeError, OSError) as error:
                raise RadarUnavailableError(
                    unavailable,
                    503,
                    "worker pipe closed",
                ) from error
            responses: queue.Queue[bytes | BaseException] = queue.Queue(maxsize=1)

            def receive() -> None:
                try:
                    responses.put(process.stdout.readline(_MAX_RESPONSE_BYTES))
                except BaseException as error:
                    responses.put(error)

            threading.Thread(target=receive, daemon=True).start()
            try:
                response = responses.get(timeout=_TIMEOUT_SECONDS)
            except queue.Empty as error:
                process.kill()
                process.wait()
                raise RadarUnavailableError(
                    timeout_reason,
                    503,
                    "worker timed out",
                ) from error
            if not isinstance(response, bytes) or not response.endswith(b"\n"):
                raise RadarUnavailableError(
                    unavailable,
                    503,
                    "invalid worker response",
                )
            try:
                reply = json.loads(response)
            except (UnicodeError, ValueError) as error:
                raise RadarUnavailableError(
                    unavailable,
                    503,
                    "invalid worker response",
                ) from error
            if not reply.get("ok"):
                raise RadarUnavailableError(
                    reply.get("reason", "backend-unavailable"),
                    int(reply.get("status", 503)),
                )
            return reply["value"]

    def read_window(self, window: tuple[int, int, int, int]) -> Any:
        """Read exactly one requested geographic window from the worker."""
        import numpy as np

        result = self._call({"command": "read", "window": window})
        return np.frombuffer(
            base64.b64decode(result["data"], validate=True), dtype=result["dtype"]
        ).reshape(result["shape"])

    def abort(self) -> None:
        """Interrupt an in-flight open or read without waiting on its RPC lock."""
        process = self._process
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.terminate()

    def close(self) -> None:
        """Terminate and reap the isolated backend process."""
        with self._close_lock:
            process = self._process
            if process.poll() is None:
                self.abort()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            for pipe in (process.stdin, process.stdout):
                if pipe is not None and not pipe.closed:
                    pipe.close()


def _serve() -> None:
    """Serve a single preview until the parent closes its input pipe."""
    from faninsar.stack._stac_radar import (
        RadarUnavailableError,
        _Discovery,
        _open_failure,
        _open_local_backend_view,
    )

    view: Any = None
    try:
        for line in sys.stdin.buffer:
            try:
                request = json.loads(line)
                if request["command"] == "open":
                    discovery = _Discovery(**request["discovery"])
                    view = _open_local_backend_view(
                        discovery, request["block_size"], request["max_pixels"]
                    )
                    value = {
                        name: getattr(view, name)
                        for name in (
                            "shape",
                            "transform",
                            "crs",
                            "data_type",
                            "fill_value",
                            "chunk_shape",
                        )
                    }
                elif request["command"] == "read" and view is not None:
                    array = view.read_window(tuple(request["window"]))
                    value = {
                        "data": base64.b64encode(array.tobytes()).decode("ascii"),
                        "dtype": array.dtype.str,
                        "shape": array.shape,
                    }
                else:
                    raise ValueError("unknown worker request")  # noqa: EM101, TRY003, TRY301
                reply = {"ok": True, "value": value}
            except Exception as error:
                failure = (
                    error
                    if isinstance(error, RadarUnavailableError)
                    else _open_failure(error)
                )
                reply = {
                    "ok": False,
                    "reason": failure.reason,
                    "status": failure.status,
                }
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()
    finally:
        if view is not None:
            view.close()


if __name__ == "__main__":
    _serve()
