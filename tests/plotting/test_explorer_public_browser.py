"""Browser checks for public coordinate-aware explorer comparisons."""

from __future__ import annotations

import socket
import time

import numpy as np
import pytest
import xarray as xr

pn = pytest.importorskip("panel")
playwright = pytest.importorskip("playwright.sync_api")

from faninsar.plotting.viewer.explorer import explore_dataset


def test_browser_complex_coordinates_and_navigation() -> None:
    """A browser changes a panel coordinate and shared frame for both I/Q axes."""
    values = np.arange(24).reshape(2, 2, 2, 3)
    dataset = xr.Dataset(
        {"signal": (("time", "band", "y", "x"), values + 1j * (values + 3))},
        coords={"time": [1, 1], "band": ["a", "b"]},
    )
    viewers = []

    def make_app() -> pn.viewable.Viewable:
        viewer = explore_dataset(
            dataset,
            variables=["signal", "signal"],
            compare_coords="band",
            frame_coord="time",
            ref_points=None,
            gap=12,
            width=300,
            height=200,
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
            browser = manager.chromium.launch(headless=True, channel="chrome")
            try:
                page = browser.new_page(viewport={"width": 1100, "height": 900})
                page.goto(f"http://127.0.0.1:{port}/")
                panels = page.locator(".explorer-panel")
                playwright.expect(panels).to_have_count(2)
                coord = panels.nth(1).locator("select").first
                coord.select_option(label="b")
                viewer = viewers[-1]
                ids = [viewer._views[1].source.id, viewer._views[1].imag_source.id]
                page.wait_for_function(
                    "ids => ids.every((id, i) => "
                    "Bokeh.documents[0].get_model_by_id(id).data.image[0]?.[0] "
                    "=== 6 + 3*i)",
                    arg=ids,
                )
                observations = page.locator("select").filter(
                    has=page.locator("option", has_text="1 [2]")
                )
                observations.select_option(index=1)
                page.wait_for_function(
                    "ids => ids.every((id, i) => "
                    "Bokeh.documents[0].get_model_by_id(id).data.image[0]?.[0] "
                    "=== 18 + 3*i)",
                    arg=ids,
                )
                page.get_by_role("button", name="Figure", exact=True).click()
                gap = page.locator(".explorer-gap input")
                gap.fill("25")
                gap.press("Tab")
                playwright.expect(gap).to_have_value("25")
                deadline = time.monotonic() + 5
                while viewer._panel_grid.styles.get("gap") != "25px":
                    if time.monotonic() >= deadline:
                        pytest.fail("Browser gap change did not reach the server")
                    time.sleep(0.05)
                assert page.get_by_role("button", name="Export").count() == 0
            finally:
                browser.close()
    finally:
        server.stop()
        for viewer in viewers:
            viewer.close()
