"""Browser regression tests for linked explorer navigation."""

from __future__ import annotations

import socket
import time

import numpy as np
import pytest
import xarray as xr

pn = pytest.importorskip("panel")
playwright = pytest.importorskip("playwright.sync_api")

from faninsar.plotting.viewer.explorer import DatasetExplorer
from faninsar.plotting.viewer.model import FrameModel


def test_linked_pan_and_zoom_repaint_both_panels() -> None:
    """Both populated canvases repaint when either linked panel is navigated."""
    size = 512
    data = np.arange(size * size, dtype=np.float32).reshape(size, size)
    dataset = xr.Dataset(
        {"phase": (("y", "x"), data), "coherence": (("y", "x"), data / data.size)},
        coords={"y": np.arange(size), "x": np.arange(size)},
    )
    viewers = []

    def make_app() -> pn.viewable.Viewable:
        viewer = DatasetExplorer(
            FrameModel(dataset, variable="phase", ref_points=None), width=420
        )
        viewers.append(viewer)
        return viewer.panel

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = pn.serve(
        make_app,
        port=port,
        address="127.0.0.1",
        show=False,
        threaded=True,
        verbose=False,
        websocket_origin=[f"127.0.0.1:{port}"],
    )
    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        with playwright.sync_playwright() as manager:
            try:
                browser = manager.chromium.launch(headless=True, channel="chrome")
            except Exception as exc:
                pytest.skip(f"Chrome unavailable: {exc}")
            try:
                page = browser.new_page(viewport={"width": 1400, "height": 1000})
                page.goto(f"http://127.0.0.1:{port}/")
                panels = page.locator(".explorer-panel")
                add = page.get_by_role("button", name="+ Add variable")
                playwright.expect(panels).to_have_count(1)
                add.click()
                playwright.expect(panels).to_have_count(2)
                panels.locator(".explorer-variable select").nth(1).select_option(
                    label="coherence"
                )
                viewer = viewers[-1]
                ids = [view.figure.id for view in viewer._views]
                source_ids = [view.source.id for view in viewer._views]
                page.wait_for_function(
                    "ids => ids.every(id => "
                    "Bokeh.documents[0].get_model_by_id(id).data.image.length)",
                    arg=source_ids,
                )
                page.wait_for_timeout(1000)
                page.evaluate(
                    """ids => {
                      window.plots = ids.map(id =>
                        Bokeh.documents[0].get_model_by_id(id));
                      window.draws = [];
                      window.changes = [];
                      const seen = new WeakMap(); let next = 0;
                      const orig = CanvasRenderingContext2D.prototype.drawImage;
                      CanvasRenderingContext2D.prototype.drawImage = function(...args) {
                        if (!seen.has(this.canvas)) seen.set(this.canvas, next++);
                        draws.push({t: performance.now(),
                          canvas: seen.get(this.canvas)});
                        return orig.apply(this, args);
                      };
                      const ranges = new Set(
                        plots.flatMap(p => [p.x_range, p.y_range]));
                      for (const range of ranges)
                        for (const prop of ['start', 'end'])
                          range.properties[prop].change.connect(
                            () => changes.push(performance.now()));
                    }""",
                    ids,
                )
                for remove_anchor in (False, True):
                    if remove_anchor:
                        add.click()
                        playwright.expect(panels).to_have_count(3)
                        panels.locator(".explorer-variable select").nth(
                            2
                        ).select_option(label="phase")
                        source_id = viewer._views[2].source.id
                        page.wait_for_function(
                            "id => Bokeh.documents[0].get_model_by_id(id)"
                            ".data.image.length",
                            arg=source_id,
                        )
                        panels.nth(0).get_by_role("button", name="Remove panel").click()
                        playwright.expect(panels).to_have_count(2)
                        ids = [view.figure.id for view in viewer._views]
                        page.wait_for_function(
                            "ids => ids.every(id => "
                            "Bokeh.documents[0].get_model_by_id(id))",
                            arg=ids,
                        )
                        page.evaluate(
                            "ids => window.plots = ids.map(id => "
                            "Bokeh.documents[0].get_model_by_id(id))",
                            ids,
                        )
                        page.wait_for_timeout(500)
                    for index in (0, 1):
                        canvas = panels.nth(index).locator(".bk-Canvas").first
                        box = canvas.bounding_box()
                        assert box is not None
                        x = box["x"] + box["width"] * 0.5
                        y = box["y"] + box["height"] * 0.5
                        for action in ("pan", "wheel"):
                            page.evaluate("window.draws = []; window.changes = []")
                            before = page.evaluate(
                                "plots.map(p => [p.x_range.start, p.x_range.end, "
                                "p.y_range.start, p.y_range.end])"
                            )
                            page.mouse.move(x, y)
                            if action == "pan":
                                page.mouse.down()
                                page.mouse.move(x + 70, y + 35, steps=12)
                                page.mouse.up()
                            else:
                                page.mouse.wheel(0, -180)
                            page.wait_for_timeout(900)
                            result = page.evaluate(
                                """() => ({draws, changes, now: performance.now(),
                                  ranges: plots.map(p => ({
                                    x: [p.x_range.start, p.x_range.end],
                                    y: [p.y_range.start, p.y_range.end],
                                    w: p.inner_width, h: p.inner_height}))})"""
                            )
                            assert result["changes"]
                            assert result["now"] - result["changes"][-1] > 300
                            assert (
                                len({draw["canvas"] for draw in result["draws"]}) >= 2
                            )
                            first, second = result["ranges"]
                            assert first["x"] == pytest.approx(second["x"])
                            assert first["y"] == pytest.approx(second["y"])
                            assert first["x"] + first["y"] != pytest.approx(before[0])
                            assert (first["x"][1] - first["x"][0]) / first[
                                "w"
                            ] == pytest.approx(
                                (first["y"][1] - first["y"][0]) / first["h"], rel=1e-3
                            )
            finally:
                browser.close()
    finally:
        server.stop()
        for viewer in viewers:
            viewer.close()
