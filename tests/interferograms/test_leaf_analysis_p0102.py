"""Standalone labeled interferogram analysis."""

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from faninsar import InterferogramDataset


def make_leaf() -> InterferogramDataset:
    """Create a lazy supported redundant graph."""
    labels = ["20200101_20200102", "20200102_20200103", "20200101_20200103"]
    phase = xr.DataArray(
        da.from_array(
            np.array([[[1.0, 1.0]], [[2.0, 2.0]], [[3.0, 3.0]]]), chunks=(1, 1, 1)
        ),
        dims=("pairs", "y", "x"),
        coords={"pairs": labels},
        attrs={
            "units": "rad",
            "faninsar:role": "unwrapped_phase",
            "faninsar:phase_convention": "primary_minus_secondary",
        },
    )
    support = xr.ones_like(phase, dtype=bool)
    support = support.where(~((support.pairs == labels[1]) & (support.x == 1)), False)
    support = support.where(~((support.pairs == labels[2]) & (support.x == 1)), False)
    return InterferogramDataset.from_dataset(
        xr.Dataset({"unwrapped_phase": phase, "unwrapped_corrected": phase * 2}),
        supports={"unwrapped_phase": support, "unwrapped_corrected": support},
    )


def test_open_and_invert_standalone_without_stack() -> None:
    """Selected data and support are used lazily, including invalid pixels."""
    leaf = make_leaf()
    leaf["unwrapped_corrected"].attrs.update(
        units="rad",
        **{
            "faninsar:role": "unwrapped_phase",
            "faninsar:phase_convention": "primary_minus_secondary",
        },
    )

    class Reader:
        def read(self, path: str) -> InterferogramDataset:  # noqa: ARG002
            return leaf

    opened = InterferogramDataset.open("ignored", reader=Reader)
    result = opened.invert_timeseries(wavelength_m=0.056)
    assert isinstance(result.phase_cumulative_rad, da.Array)
    values = result.phase_cumulative_rad.compute()
    np.testing.assert_allclose(values[:, 0, 0], [0, 1, 3], atol=1e-5)
    assert np.isnan(values[:, 0, 1]).all()
    np.testing.assert_allclose(
        result.displacement_cumulative_m.compute()[:, 0, 0],
        -0.056 / (4 * np.pi) * np.array([0, 1, 3]),
        atol=1e-6,
    )
    corrected = (
        opened.unwrapped_corrected.invert_timeseries().phase_cumulative_rad.compute()
    )
    np.testing.assert_allclose(corrected[:, 0, 0], [0, 2, 6], atol=1e-5)


def test_reordered_graph_keeps_solver_rows_and_sign() -> None:
    """A reordered observation graph produces the same signed inversion."""
    leaf = make_leaf()
    reordered = leaf.isel(pairs=[2, 0, 1])
    assert reordered.pairs.names.tolist() == [
        "20200101_20200103",
        "20200101_20200102",
        "20200102_20200103",
    ]
    np.testing.assert_allclose(reordered.unwrapped_phase.values[:, 0, 0], [3, 1, 2])
    np.testing.assert_array_equal(
        reordered.pairs.sbas_matrix(), leaf.pairs.sbas_matrix()[[2, 0, 1]]
    )
    values = reordered.invert_timeseries(wavelength_m=0.056)
    np.testing.assert_allclose(
        values.phase_cumulative_rad.compute()[:, 0, 0], [0, 1, 3], atol=1e-5
    )
    np.testing.assert_allclose(
        values.displacement_cumulative_m.compute()[:, 0, 0],
        -0.056 / (4 * np.pi) * np.array([0, 1, 3]),
        atol=1e-6,
    )
    with pytest.raises(ValueError, match="unique"):
        leaf.isel(pairs=[2, 0, 2]).invert_timeseries()

    from faninsar.timeseries import LinearModel

    reordered_nsbas = reordered.invert_timeseries(model=LinearModel)
    original_nsbas = leaf.invert_timeseries(model=LinearModel)
    np.testing.assert_allclose(
        reordered_nsbas.phase_cumulative_rad.compute(),
        original_nsbas.phase_cumulative_rad.compute(),
        atol=1e-5,
        equal_nan=True,
    )


def test_inversion_rejects_unqualified_phase() -> None:
    """Missing physical role cannot be inferred from a variable name."""
    leaf = make_leaf()
    leaf["unwrapped_phase"].attrs.pop("faninsar:role")
    with pytest.raises(ValueError, match="linear_phase role"):
        leaf.invert_timeseries()


def test_nsbas_model_runs_per_block() -> None:
    """The existing model solver runs against the selected pair graph."""
    from faninsar.timeseries import LinearModel

    result = make_leaf().invert_timeseries(model=LinearModel)
    assert result.metadata["method"] == "nsbas"
    assert isinstance(result.phase_cumulative_rad, da.Array)
    values = result.phase_cumulative_rad.compute()
    design = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 0, 1e-4],
            [1e-4, 0, 1e-4, 1e-4],
            [1e-4, 1e-4, 2e-4, 1e-4],
        ]
    )
    expected = np.linalg.lstsq(design, np.array([1, 2, 3, 0, 0, 0]), rcond=None)[0]
    np.testing.assert_allclose(
        values[:, 0, 0], [0, expected[0], expected[0] + expected[1]], atol=1e-5
    )
    assert np.isnan(values[:, 0, 1]).all()


def test_weighted_inversion_matches_independent_least_squares() -> None:
    """Coherence weighting matches a direct weighted linear solve."""
    phase = make_leaf()["unwrapped_phase"]
    phase_data = phase.data.compute()
    phase_data[2, 0, 0] = 4.0
    phase = type(phase).from_array(
        phase.copy(data=phase_data),
        support=phase._faninsar_support,
        role="unwrapped_phase",
    )
    coherence = xr.full_like(phase, 0.8)
    coherence.data[0] = 0.5
    coherence.data[2] = 0.9
    coherence.attrs = {"faninsar:role": "coherence", "units": "1"}
    coherence = type(phase).from_array(
        coherence, support=xr.ones_like(coherence, dtype=bool)
    )
    result = phase.invert_timeseries(coherence=coherence, weight_func="coh")
    design = np.array([[1.0, 0], [0, 1.0], [1.0, 1.0]])
    weights = np.sqrt(np.array([0.5, 0.8, 0.9]))
    expected = np.linalg.lstsq(
        design * weights[:, None], np.array([1, 2, 4]) * weights, rcond=None
    )[0]
    np.testing.assert_allclose(
        result.phase_increments_rad.compute()[:, 0, 0], expected, atol=1e-5
    )


def test_detached_displacement_requires_phase_convention() -> None:
    """Unknown phase orientation cannot silently produce signed displacement."""
    leaf = make_leaf()
    leaf["unwrapped_phase"].attrs.pop("faninsar:phase_convention")
    with pytest.raises(ValueError, match="phase convention"):
        leaf.invert_timeseries(wavelength_m=0.056)


def test_detached_radar_grid_identity_and_coordinates_are_preserved() -> None:
    """A declared detached radar grid retains its selected physical labels."""
    leaf = make_leaf()
    raw = leaf.to_xarray().assign_coords(y=[10], x=[20, 25])
    support = xr.ones_like(raw["unwrapped_phase"], dtype=bool)
    leaf = InterferogramDataset.from_dataset(raw, supports={"unwrapped_phase": support})
    array = leaf["unwrapped_phase"]
    array.attrs.update(domain="radar", grid_identity="radar:test")
    result = array.invert_timeseries()
    assert result.spatial.grid_identity == "radar:test"
    assert result.spatial.radar_coordinates == {"y": [10], "x": [20, 25]}
    projected = result.to_dataset()
    assert projected.x.values.tolist() == [20, 25]
    assert projected.y.values.tolist() == [10]


def test_retired_network_public_imports_are_unavailable() -> None:
    """The historical public Network entry points no longer resolve."""
    import importlib

    import faninsar
    import faninsar.interferograms

    assert not hasattr(faninsar, "Network")
    assert not hasattr(faninsar.interferograms, "Network")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("faninsar.interferograms.network")


def test_detached_geogrid_survives_inversion() -> None:
    """A declared affine grid remains georeferenced and preserves labels."""
    raw = make_leaf().to_xarray().assign_coords(y=[9.5], x=[10.5, 11.5])
    raw["unwrapped_phase"].attrs.update(
        domain="geo",
        grid_identity="geo:test",
        crs="EPSG:4326",
        transform=(1, 0, 10, 0, -1, 10),
    )
    support = xr.ones_like(raw["unwrapped_phase"], dtype=bool)
    leaf = InterferogramDataset.from_dataset(raw, supports={"unwrapped_phase": support})
    result = leaf.invert_timeseries()
    assert result.spatial.crs == "EPSG:4326"
    assert result.spatial.transform == (1, 0, 10, 0, -1, 10)
    projected = result.to_dataset()
    assert projected.x.values.tolist() == [10.5, 11.5]
    assert projected.y.values.tolist() == [9.5]


def test_committed_stack_leaf_inversion_and_baseline(tmp_path: object) -> None:
    """Read committed unwrap support and measured baseline through the leaf."""
    from pathlib import Path

    from faninsar.io.storage.ifg_store import (
        InterferogramArtifactStore,
        write_unwrapped_artifact,
    )
    from tests.stack.test_indexed_stack import SHAPE, _stack_with_ifg

    stack = _stack_with_ifg(Path(tmp_path))
    store = InterferogramArtifactStore.open(
        stack.config.work_dir / "ifg" / "ml_1x1" / "20240101_20240113"
    )
    write_unwrapped_artifact(
        store.root,
        unwrapped_phase=np.full(SHAPE, 0.7, dtype=np.float32),
        connected_components=np.ones(SHAPE, dtype=np.int32),
        method="test",
        method_parameters={},
        ifg_manifest_digest=store.write_id,
    )
    group = stack.interferograms
    leaf = getattr(group, "default", group)
    # The science-layout candidate supplies this built-in reader role.
    leaf["unwrapped_phase"].attrs["faninsar:role"] = "unwrapped_phase"
    result = leaf.invert_timeseries()
    values = result.phase_cumulative_rad.compute()
    np.testing.assert_allclose(values[:, 1, 1], [0, 0.7], atol=1e-5)
    assert np.isnan(values[:, 0, 0]).all()
    assert result.spatial.grid_identity
    baseline = leaf.baseline
    assert np.isnan(baseline.values[1])
    assert baseline.plot().pairs_collection is None
