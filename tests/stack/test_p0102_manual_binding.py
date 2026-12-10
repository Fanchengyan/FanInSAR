"""Manual product transactions retain explicit scientific support."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from faninsar.stack.product_groups import ProductGroup
from tests.interferograms.test_indexed_burst_regressions import _scene_stack


def _fill(writer, key, values):
    for region in writer[key].regions():
        writer[key][region] = values[region]


def test_direct_named_region_and_float_support_reopen(tmp_path: Path) -> None:
    """An explicit common region and independent float support survive reopen."""
    from faninsar.interferograms.readers._indexed import InterferogramDataset

    stack = _scene_stack(tmp_path)
    dims = ("pairs", "y", "x")
    coords = {"pairs": ["20240101_20240113"], "y": [0], "x": [0, 1, 2]}
    region = xr.DataArray(
        [[True, True, False]],
        dims=("y", "x"),
        coords={"y": coords["y"], "x": coords["x"]},
    )
    support = xr.DataArray([[[True, False, False]]], dims=dims, coords=coords)
    phase = xr.DataArray(
        np.array([[[0, 5, 7]]], dtype=np.float32),
        dims=dims,
        coords=coords,
        attrs={"faninsar:role": "linear_phase", "units": "rad"},
    )
    source = InterferogramDataset.from_dataset(
        xr.Dataset({"unwrapped_phase": phase}, coords={"valid_region": region}),
        supports={"unwrapped_phase": support},
    )
    stack.add_interferograms("region", source)
    reopened = ProductGroup(stack.interferograms._root, "interferograms", lambda: None)[
        "region"
    ]
    np.testing.assert_array_equal(reopened.valid_region, region)
    native = reopened.to_xarray()
    np.testing.assert_array_equal(native.valid_region, region)
    assert "valid_mask" not in native.variables
    assert "unwrapped_phase_valid_mask" not in native.variables
    assert native.unwrapped_phase.dtype == np.float32
    np.testing.assert_allclose(native.unwrapped_phase, [[[0, np.nan, np.nan]]])


def test_manual_scene_writes_only_independent_arrays_and_new_mask(tmp_path):
    stack = _scene_stack(tmp_path)
    source = stack.scenes.default
    mask = source.slc._faninsar_support.values.copy()
    mask[..., 0, 0] = False
    slc = source.slc.values * np.complex64(2j)
    with stack.add_scenes("manual", like=source) as writer:
        _fill(writer, "slc", slc)
        _fill(writer, "valid_mask", mask)
    saved = stack.scenes.manual
    np.testing.assert_array_equal(saved.slc._faninsar_support, mask)
    expected = np.where(mask, slc, np.nan)
    np.testing.assert_allclose(saved.slc.values, expected, equal_nan=True)
    np.testing.assert_allclose(saved.amplitude.values, np.abs(expected), equal_nan=True)
    np.testing.assert_allclose(
        saved.intensity.values, np.abs(expected) ** 2, equal_nan=True
    )
    np.testing.assert_allclose(saved.phase.values, np.angle(expected), equal_nan=True)
    assert hasattr(saved, "merge_bursts")
    reopened = ProductGroup(stack.scenes._root, "scenes", lambda: None)["manual"]
    np.testing.assert_array_equal(reopened.phase._faninsar_support, mask)
    assert not hasattr(reopened.merge_bursts(), "merge_bursts")
    manifest = reopened._faninsar_binding[0]
    assert {"phase", "amplitude", "intensity"}.isdisjoint(manifest.dataset.data_vars)
    fork = stack.add_scenes("manual_fork", reopened)
    np.testing.assert_array_equal(fork.slc._faninsar_support.values, mask)
    import shutil

    shutil.rmtree(stack._layout_dir())
    assert fork.slc.merge_bursts().sizes["x"] == source.sizes["x"]


def test_manual_missing_mask_or_independent_support_cannot_publish(tmp_path):
    stack = _scene_stack(tmp_path)
    source = stack.scenes.default
    with pytest.raises(ValueError, match="Incomplete coverage"):
        with stack.add_scenes("gap", like=source) as writer:
            _fill(writer, "slc", source.slc.values)
    assert "gap" not in list(stack.scenes)
    with pytest.raises(ValueError, match="Incomplete coverage"):
        with stack.add_scenes("independent", like=source) as writer:
            _fill(writer, "slc", source.slc.values)
            _fill(writer, "valid_mask", source.slc._faninsar_support.values)
            _fill(writer, "phase", source.phase.values)
    assert "independent" not in list(stack.scenes)


def test_manual_schema_unwrapped_uses_written_mask(tmp_path):
    stack = _scene_stack(tmp_path)
    phase = xr.DataArray(
        np.ones((1, 2, 2), np.float32),
        dims=("pairs", "y", "x"),
        coords={"pairs": ["20240101_20240113"], "y": [0, 1], "x": [0, 1]},
        attrs={"faninsar:role": "unwrapped_phase", "units": "rad"},
    )
    mask = xr.ones_like(phase, dtype=bool)
    mask.attrs = {"faninsar:role": "mask"}
    schema = xr.Dataset({"unwrapped_phase": phase, "valid_mask": mask})
    with stack.add_interferograms("manual", schema=schema) as writer:
        _fill(writer, "unwrapped_phase", phase.values)
        _fill(writer, "valid_mask", np.array([[[True, False], [True, True]]]))
    saved = stack.interferograms.manual
    np.testing.assert_array_equal(
        saved.unwrapped_phase._faninsar_support.values, [[[True, False], [True, True]]]
    )


def test_manual_writer_keeps_observation_masks_distinct(tmp_path: Path) -> None:
    """A spatial union never supplies a broadcast observation mask."""
    from faninsar.interferograms.readers._indexed import InterferogramDataset

    stack = _scene_stack(tmp_path)
    phase = xr.DataArray(
        np.ones((2, 1, 2), dtype=np.float32),
        dims=("pairs", "y", "x"),
        coords={
            "pairs": ["20240101_20240113", "20240113_20240125"],
            "y": [0],
            "x": [0, 1],
        },
        attrs={"faninsar:role": "linear_phase", "units": "rad"},
    )
    support = xr.DataArray(
        [[[True, False]], [[False, True]]], dims=phase.dims, coords=phase.coords
    )
    template = InterferogramDataset.from_dataset(
        xr.Dataset(
            {"unwrapped_phase": phase}, coords={"valid_region": support.any("pairs")}
        ),
        supports={"unwrapped_phase": support},
    )
    with stack.add_interferograms("distinct", like=template) as writer:
        _fill(writer, "unwrapped_phase", phase.values)
        _fill(writer, "valid_mask", support.values)
    saved = stack.interferograms.distinct
    assert "valid_mask" not in saved
    np.testing.assert_array_equal(saved.unwrapped_phase._faninsar_support, support)
    np.testing.assert_array_equal(saved.valid_region, [[True, True]])
    np.testing.assert_array_equal(np.isfinite(saved.unwrapped_phase), support)


def test_manual_unwrap_labels_share_native_support_and_zero_fill(tmp_path):
    """Named unwrap values and labels use one mask without narrowing labels."""
    stack = _scene_stack(tmp_path)
    phase = xr.DataArray(
        np.array([[[0.0, 9.0], [2.0, 3.0]]], dtype=np.float32),
        dims=("pairs", "y", "x"),
        coords={"pairs": ["20240101_20240113"], "y": [0, 1], "x": [0, 1]},
        attrs={"faninsar:role": "unwrapped_phase", "units": "rad"},
    )
    labels = xr.DataArray(
        np.array([[[0, 2**31], [2, 3]]], dtype=np.uint64),
        dims=phase.dims,
        coords=phase.coords,
        attrs={"faninsar:role": "labels"},
    )
    mask = xr.DataArray(
        np.array([[[True, False], [True, True]]]),
        dims=phase.dims,
        coords=phase.coords,
        attrs={"faninsar:role": "mask"},
    )
    with stack.add_interferograms(
        "masked",
        schema=xr.Dataset(
            {
                "unwrapped_phase": phase,
                "connected_components": labels,
                "valid_mask": mask,
            }
        ),
    ) as writer:
        _fill(writer, "unwrapped_phase", phase.values)
        _fill(writer, "connected_components", labels.values)
        _fill(writer, "valid_mask", mask.values)
    saved = stack.interferograms.masked
    assert saved.connected_components.dtype == np.dtype("uint64")
    assert int(saved.connected_components.values[0, 0, 0]) == 0
    assert int(saved.connected_components.values[0, 0, 1]) == 0
    assert float(saved.unwrapped_phase.values[0, 0, 0]) == 0.0
    assert np.isnan(saved.unwrapped_phase.values[0, 0, 1])
    raw = saved._faninsar_binding[0].dataset
    assert float(raw.unwrapped_phase.values[0, 0, 1]) == 0.0
    assert int(raw.connected_components.values[0, 0, 1]) == 0
    np.testing.assert_array_equal(saved.connected_components._faninsar_support, mask)


def test_manual_independent_variable_has_its_own_support(tmp_path):
    """An explicitly written phase cannot silently inherit the SLC mask."""
    stack = _scene_stack(tmp_path)
    source = stack.scenes.default
    mask = source.slc._faninsar_support.values
    phase_support = mask.copy()
    phase_support[..., 1, 1] = False
    with stack.add_scenes("explicit", like=source) as writer:
        _fill(writer, "slc", source.slc.values)
        _fill(writer, "valid_mask", mask)
        _fill(writer, "phase", source.phase.values)
        for region in writer.support("phase").regions():
            writer.support("phase")[region] = phase_support[region]
    saved = stack.scenes.explicit
    np.testing.assert_array_equal(saved.slc._faninsar_support.values, mask)
    np.testing.assert_array_equal(saved.phase._faninsar_support.values, phase_support)
    reopened = ProductGroup(stack.scenes._root, "scenes", lambda: None)["explicit"]
    np.testing.assert_array_equal(
        reopened.phase._faninsar_support.values, phase_support
    )


def test_manual_pair_order_payload_fork_and_reopen(tmp_path):
    """Repeated, reordered pair labels keep their corresponding samples."""
    stack = _scene_stack(tmp_path)
    names = ["20240113_20240125", "20240101_20240113", "20240113_20240125"]
    values = np.array([[[3.0]], [[1.0]], [[4.0]]], dtype=np.float32)
    phase = xr.DataArray(
        values,
        dims=("pairs", "y", "x"),
        coords={"pairs": names, "y": [0], "x": [0]},
        attrs={"faninsar:role": "unwrapped_phase", "units": "rad"},
    )
    mask = xr.DataArray(
        np.ones(values.shape, dtype=bool),
        dims=phase.dims,
        coords=phase.coords,
        attrs={"faninsar:role": "mask"},
    )
    with stack.add_interferograms(
        "ordered", schema=xr.Dataset({"unwrapped_phase": phase, "valid_mask": mask})
    ) as writer:
        _fill(writer, "unwrapped_phase", values)
        _fill(writer, "valid_mask", mask.values)
    fork = stack.add_interferograms("fork", stack.interferograms.ordered)
    reopened = ProductGroup(stack.interferograms._root, "interferograms", lambda: None)[
        "fork"
    ]
    assert reopened.pairs.names.tolist() == names
    np.testing.assert_array_equal(reopened.unwrapped_phase.values[:, 0, 0], [3, 1, 4])
    assert fork.pairs.names.tolist() == names


def test_manual_template_from_named_snapshot_preserves_derived_proof(tmp_path):
    """Forked typed source still requires only its independent science arrays."""
    stack = _scene_stack(tmp_path)
    named = stack.add_scenes("direct", stack.scenes.default)
    reopened = ProductGroup(stack.scenes._root, "scenes", lambda: None)["direct"]
    with stack.add_scenes("manual_from_named", like=reopened) as writer:
        _fill(writer, "slc", reopened.slc.values)
        _fill(writer, "valid_mask", reopened.slc._faninsar_support.values)
    np.testing.assert_allclose(
        stack.scenes.manual_from_named.phase.values, named.phase.values, equal_nan=True
    )


def test_manual_product_complete_stack_reopen_and_source_change(tmp_path):
    """A manual version reopens from its own values after source replacement."""
    from faninsar.stack.session import Stack
    from tests.stack.test_reopen import _stack
    from tests.support.scene_stores import write_test_scene

    stack = _stack(tmp_path)
    stack.prepare_data()
    source = stack.scenes.default
    values = source.slc.values * np.complex64(3)
    mask = source.slc._faninsar_support.values.copy()
    mask[..., 0, 0] = False
    with stack.add_scenes("manual", like=source) as writer:
        _fill(writer, "slc", values)
        _fill(writer, "valid_mask", mask)
    write_test_scene(
        stack.config.work_dir,
        date_id="20240113",
        reference_id="20240101",
        payload=np.full((2, 2), 9, np.complex64),
        reference_payload=np.ones((2, 2), np.complex64),
        tag="f0_IW1_b0",
        row_origin=0,
        col_origin=0,
        grid_shape=(2, 2),
    )
    reopened = Stack.open(stack.config.work_dir, device="cpu")
    expected = np.where(mask, values, np.nan)
    np.testing.assert_allclose(
        reopened.scenes.manual.slc.values, expected, equal_nan=True
    )
    np.testing.assert_array_equal(
        reopened.scenes.manual.slc._faninsar_support.values, mask
    )
    np.testing.assert_allclose(
        reopened.scenes.manual.amplitude.values, abs(expected), equal_nan=True
    )


def test_schema_without_common_mask_requires_independent_support(tmp_path):
    """A declared scientific role is not published without explicit support."""
    stack = _scene_stack(tmp_path)
    phase = xr.DataArray(
        np.ones((1, 2, 2), np.float32),
        dims=("pairs", "y", "x"),
        coords={"pairs": ["20240101_20240113"], "y": [0, 1], "x": [0, 1]},
        attrs={"faninsar:role": "unwrapped_phase", "units": "rad"},
    )
    with pytest.raises(ValueError, match="Incomplete coverage"):
        with stack.add_interferograms(
            "gap_role", schema=xr.Dataset({"unwrapped_phase": phase})
        ) as writer:
            _fill(writer, "unwrapped_phase", phase.values)
    assert "gap_role" not in stack.interferograms
    with stack.add_interferograms(
        "supported", schema=xr.Dataset({"unwrapped_phase": phase})
    ) as writer:
        _fill(writer, "unwrapped_phase", phase.values)
        for region in writer.support("unwrapped_phase").regions():
            writer.support("unwrapped_phase")[region] = np.ones(
                phase.shape, dtype=bool
            )[region]
    assert stack.interferograms.supported.unwrapped_phase._faninsar_support.values.all()


def test_bare_schema_does_not_inherit_geometry_from_template_arrays(tmp_path):
    """Schema data graphs do not authorize copying source layout evidence."""
    stack = _scene_stack(tmp_path)
    source = stack.scenes.default
    schema = source[["slc"]]
    with stack.add_scenes("bare", schema=schema) as writer:
        _fill(writer, "slc", source.slc.values)
        _fill(writer, "valid_mask", source.slc._faninsar_support.values)
    saved = stack.scenes.bare
    assert getattr(saved, "_faninsar_source", None) is None
    assert not hasattr(saved, "merge_bursts")
    np.testing.assert_array_equal(
        saved.slc._faninsar_support.values, source.slc._faninsar_support.values
    )


def test_manual_ifg_reconstructs_derived_views_from_complex(tmp_path):
    """A complex IFG and written mask are its only independent arrays."""
    from tests.stack.test_indexed_stack import _stack_with_ifg

    stack = _stack_with_ifg(tmp_path, coherence=False)
    source = stack.interferograms.default
    values = source.complex.values * np.complex64(2j)
    mask = source.complex._faninsar_support.values.copy()
    mask[..., 1, 1] = False
    with stack.add_interferograms("manual", like=source) as writer:
        _fill(writer, "complex", values)
        _fill(writer, "valid_mask", mask)
    saved = stack.interferograms.manual
    expected = np.where(mask, values, np.nan)
    np.testing.assert_allclose(saved.amplitude.values, abs(expected), equal_nan=True)
    np.testing.assert_allclose(
        saved.wrapped_phase.values, np.angle(expected), equal_nan=True
    )
    np.testing.assert_array_equal(saved.wrapped_phase._faninsar_support.values, mask)
    assert {"amplitude", "wrapped_phase"}.isdisjoint(
        saved._faninsar_binding[0].dataset.data_vars
    )
