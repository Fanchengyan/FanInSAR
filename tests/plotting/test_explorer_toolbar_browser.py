"""Browser regression for interactive explorer comparison controls."""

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


@pytest.mark.parametrize("axis", ["dates", "pairs"])
def test_toolbar_add_select_remove_and_narrow_layout(axis: str) -> None:
    """A browser can add, configure and remove panels at a narrow viewport."""
    dataset = xr.Dataset(
        {
            "phase": ((axis, "y", "x"), np.arange(12).reshape(2, 2, 3)),
            "coherence": ((axis, "y", "x"), np.arange(12).reshape(2, 2, 3) + 20),
        },
        coords={
            axis: ["20200101_20200113", "20200113_20200125"]
            if axis == "pairs"
            else ["2020-01-01", "2020-01-13"],
            "y": [0, 1],
            "x": [0, 1, 2],
        },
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
                page = browser.new_page(viewport={"width": 390, "height": 900})
                page.goto(f"http://127.0.0.1:{port}/")
                toolbar = page.locator(".explorer-toolbar")
                panels = page.locator(".explorer-panel")
                add = toolbar.get_by_role("button", name="+ Add variable")
                layout = toolbar.locator("select")
                expect = playwright.expect
                expect(panels).to_have_count(1)
                single_remove = panels.get_by_role("button", name="Remove panel")
                expect(single_remove).to_be_visible()
                expect(single_remove).to_be_disabled()
                add.click()
                expect(panels).to_have_count(2)
                expect(
                    panels.nth(0).get_by_role("button", name="Remove panel")
                ).to_be_enabled()
                selectors = panels.locator(".explorer-variable select")
                expect(selectors).to_have_count(2)
                expect(selectors.nth(1)).to_be_focused()
                selectors.nth(1).select_option(label="coherence")
                expect(selectors.nth(1)).to_have_value("coherence")
                viewer = viewers[-1]
                model_ids = [
                    {"source": view.source.id, "figure": view.figure.id}
                    for view in viewer._views
                ]
                state_js = """ids => ids.map(id => {
                    const source = Bokeh.documents[0].get_model_by_id(id.source);
                    const figure = Bokeh.documents[0].get_model_by_id(id.figure);
                    return {values: Array.from(source.data.image[0]),
                            title: figure.title.text};
                })"""
                page.wait_for_function(
                    "ids => ids.every(id => "
                    "Bokeh.documents[0].get_model_by_id(id.source).data.image.length)",
                    arg=model_ids,
                )
                initial = page.evaluate(state_js, model_ids)
                assert [item["values"] for item in initial] == [
                    list(range(6)),
                    list(range(20, 26)),
                ]
                observation = page.locator("select").filter(
                    has=page.locator(
                        "option",
                        has_text="2020-01-13" if axis == "dates" else "20200113",
                    )
                )
                observation.select_option(index=1)
                page.wait_for_function(
                    """ids => ids.every((id, index) => {
                        const source = Bokeh.documents[0].get_model_by_id(id.source);
                        return source.data.image[0]?.[0] === 6 + index * 20;
                    })""",
                    arg=model_ids,
                )
                changed = page.evaluate(state_js, model_ids)
                assert [item["values"] for item in changed] == [
                    list(range(6, 12)),
                    list(range(26, 32)),
                ]
                assert all(
                    before["title"] != after["title"]
                    for before, after in zip(initial, changed, strict=True)
                )
                for orientation in ("Horizontal", "Vertical"):
                    layout.focus()
                    layout.select_option(label=orientation)
                    expect(layout).to_have_value(orientation)
                    expect(layout).to_be_focused()
                    for panel in panels.all():
                        header = panel.locator(".explorer-panel-header")
                        visual = panel.locator(".explorer-visual")
                        assert header.bounding_box()["y"] < visual.bounding_box()["y"]
                        assert visual.locator(".bk-Canvas").count() >= 1
                remove = panels.nth(1).get_by_role("button", name="Remove panel")
                assert (
                    remove.evaluate(
                        "button => getComputedStyle(button, '::after').content"
                    )
                    == '"\u00d7"'
                )
                remove.click()
                expect(panels).to_have_count(1)
                expect(single_remove).to_be_visible()
                expect(single_remove).to_be_disabled()
                add.scroll_into_view_if_needed()
                assert add.is_visible()
                add.click()
                expect(panels).to_have_count(2)
                expect(
                    panels.locator(".explorer-variable select").nth(1)
                ).to_be_focused()
                panels.nth(1).get_by_role("button", name="Remove panel").click()
                expect(panels).to_have_count(1)
            finally:
                browser.close()
    finally:
        server.stop()
        for viewer in viewers:
            viewer.close()
