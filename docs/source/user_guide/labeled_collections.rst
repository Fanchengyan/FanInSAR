Indexed collection contract
===========================

.. note::

   The named synthetic ``xarray`` blocks below run standalone with no
   FanInSAR objects; the Stack example near the end requires a produced,
   bound ``stack``. ``stack.scenes`` and ``stack.interferograms`` are
   FanInSAR ``SceneCollection`` / ``InterferogramCollection`` wrappers
   backed by ``xarray.Dataset``. They expose the same indexed-collection
   contract.

The runnable examples use ordinary ``xarray.Dataset`` objects with explicit
labels and native ``DataArray`` variables. FanInSAR collections compose those
datasets; they do not inherit from Dataset, are not Dataset accessors, and
are not public root classes. Pair endpoints are ``primary`` and
``secondary``, matching ``Pair``. ``reference`` is the scalar Stack
registration Reference: never an endpoint alias, an assumed first endpoint,
or a duplicate Dataset attribute. Public observation axes, coordinates, and
label-selection keywords are ``dates``, ``pairs``, and ``bursts``. There
are no singular public aliases. Native MultiIndex levels remain
``subswath`` and ``burst_id``.

The setup below builds three dates and two pairs in memory, with no network,
filesystem, or real sensor data. Dask arrays stay lazy.

.. code-block:: python
   :name: labeled-example-setup
   :caption: Executable synthetic setup (no filesystem writes)

   import numpy as np
   import pandas as pd
   import xarray as xr
   import dask.array as da
   dates = pd.to_datetime(["2024-01-01", "2024-01-13", "2024-01-25"]).to_numpy()
   reference = dates[0]
   y, x = np.arange(4), np.arange(5)
   common_attrs = {"mission": "synthetic", "domain": "radar",
                   "representation": "slant_range", "grid": "synthetic_4x5"}
   height = xr.DataArray(np.zeros((y.size, x.size), dtype="float32"),
                         dims=("y", "x"), coords={"y": y, "x": x}, name="height")
   shape = (dates.size, y.size, x.size)
   phase = np.linspace(0.0, 2.0 * np.pi, np.prod(shape), dtype="float32")
   slc_values = np.exp(1j * phase.reshape(shape)).astype("complex64")
   slc_values[:, 0, 1] = 0.0  # supported zero sample
   slc = da.from_array(slc_values, chunks=(1, y.size, x.size))
   support = np.ones((y.size, x.size), dtype=bool)
   support[0, 0] = False
   valid_mask = da.from_array(
       np.broadcast_to(support, shape).copy(), chunks=(1, y.size, x.size)
   )

Synthetic scenes share one ``dates`` axis and ``y``/``x`` grid. Calendar dates
here are midnight UTC labels stored as timezone-naive ``datetime64`` values;
real acquisition timestamps must preserve their ordering and uniqueness.
``valid_mask`` is explicit per-pixel source support, not inferred from
zero-valued samples and not the same as per-observation inventory.
Derived rasters stay lazy. The synthetic height is a two-dimensional data
variable on the same grid, never copied along ``dates``. Coordinate and data
attribute access returns native ``DataArray`` objects.

.. code-block:: python
   :name: labeled-example-scenes
   :caption: Executable synthetic scene collection

   scenes = xr.Dataset(
       data_vars={
           "slc": (("dates", "y", "x"), slc,
                   {"units": "1", "long_name": "Complex SLC"}),
           "valid_mask": (
               ("dates", "y", "x"), valid_mask,
               {"long_name": "Valid pixel mask",
                "description": "Explicit support; not zero-inferred"},
           ),
       },
       coords={"dates": dates, "y": y, "x": x, "reference": reference},
       attrs=common_attrs,
   )
   scenes["height"] = height
   scenes["amplitude"] = np.abs(scenes["slc"])
   scenes["intensity"] = scenes["amplitude"] ** 2
   scenes["phase"] = xr.apply_ufunc(np.angle, scenes["slc"], dask="allowed")
   scenes["amplitude"].attrs["units"] = "1"
   scenes["amplitude"].attrs["long_name"] = "SLC amplitude"
   scenes["intensity"].attrs["units"] = "1"
   scenes["intensity"].attrs["long_name"] = "SLC intensity"
   scenes["phase"].attrs["units"] = "rad"
   scenes["phase"].attrs["long_name"] = "SLC phase"

   assert dict(scenes.sizes) == {"dates": 3, "y": 4, "x": 5} and scenes.reference.dims == ()
   assert isinstance(scenes.dates, xr.DataArray) and scenes.dates.dims == ("dates",)
   assert "reference" in scenes.coords and "reference" not in scenes.attrs
   assert scenes["slc"].isel(dates=0, y=0, x=1).compute().item() == 0
   assert bool(scenes["valid_mask"].isel(dates=0, y=0, x=1).compute())
   assert not bool(scenes["valid_mask"].isel(dates=0, y=0, x=0).compute())
   assert scenes["amplitude"].attrs["long_name"] == "SLC amplitude"
   assert "dates" in scenes.indexes and {"slc", "amplitude"} <= set(scenes.data_vars)

An interferogram is indexed by ``pairs``. ``primary`` and ``secondary`` are
non-index auxiliary coordinates on that dimension; ``reference`` stays scalar.
The second pair, ``20240113``–``20240125``, has neither endpoint equal to the
``20240101`` reference. Coherence is omitted: a deterministic sample is not an
estimated coherence.

.. code-block:: python
   :name: labeled-example-interferograms
   :caption: Executable synthetic interferogram collection

   pair_ids = np.array(["20240101_20240113", "20240113_20240125"])
   primary = pd.to_datetime(["2024-01-01", "2024-01-13"]).to_numpy()
   secondary = pd.to_datetime(["2024-01-13", "2024-01-25"]).to_numpy()
   complex_ifg = scenes["slc"].data[[0, 1]] * scenes["slc"].data[[1, 2]].conj()
   ifgs = xr.Dataset(
       data_vars={
           "complex": (
               ("pairs", "y", "x"), complex_ifg,
               {"long_name": "Complex interferogram",
                "description": "primary times conjugate(secondary)"},
           ),
       },
       coords={
           "pairs": pair_ids, "primary": ("pairs", primary),
           "secondary": ("pairs", secondary), "reference": reference,
           "y": y, "x": x,
       },
       attrs=common_attrs,
   )
   ifgs["height"] = height  # This synthetic example uses the same unlooked grid.
   ifgs["wrapped_phase"] = xr.apply_ufunc(np.angle, ifgs["complex"], dask="allowed")
   ifgs["wrapped_phase"].attrs["units"] = "rad"
   ifgs["wrapped_phase"].attrs["long_name"] = "Wrapped phase"
   assert ifgs.primary.dims == ("pairs",) and ifgs.secondary.dims == ("pairs",)
   assert "primary" not in ifgs.indexes and "secondary" not in ifgs.indexes
   assert ifgs.primary.sel(pairs="20240113_20240125").values != reference
   assert ifgs.secondary.sel(pairs="20240113_20240125").values != reference
   assert scenes.height.dims == ifgs.height.dims == ("y", "x")

Selection and access
--------------------

A scalar ``dates`` or ``pairs`` selection drops that dimension but keeps its
scalar coordinate; a list preserves it. ``dataset["name"]`` returns a
``DataArray`` and ``dataset[["name"]]`` a ``Dataset``. On a FanInSAR
collection, ``collection["name"]`` is still a native ``DataArray``, while
``collection[["name"]]`` keeps the bound collection view.
Label selection with ``.sel`` follows xarray, including partial date strings such as
``"2024-01-01"``. An empty label list is an empty view, not a hidden full
collection.

.. code-block:: python
   :name: labeled-example-select
   :caption: Executable synthetic selection

   one_scene = scenes.sel(dates=dates[1])
   assert dict(one_scene.sizes) == {"y": 4, "x": 5}
   assert one_scene.dates.dims == ()
   two_scenes = scenes.sel(dates=dates[[0, 2]])
   assert two_scenes.sizes["dates"] == 2
   assert isinstance(scenes["slc"], xr.DataArray) and isinstance(scenes[["slc"]], xr.Dataset)
   crop = scenes["slc"].isel(y=slice(1, 3), x=slice(2, 4))
   assert dict(crop.sizes) == {"dates": 3, "y": 2, "x": 2}
   one_ifg = ifgs.sel(pairs="20240113_20240125")
   assert dict(one_ifg.sizes) == {"y": 4, "x": 5}
   assert one_ifg.reference.dims == () and one_ifg.reference.values == reference

``pairs`` is the canonical selection dimension. ``primary`` and ``secondary``
are auxiliary coordinates, not independent unique indexes, so
``ifgs.sel(primary=...)`` is not a label lookup. Filter endpoints with a
boolean pair indexer. This preserves the dimensionality of static geometry;
applying Dataset-wide ``where`` can broadcast that geometry along ``pairs``.

.. code-block:: python
   :name: labeled-example-filter
   :caption: Executable synthetic endpoint filter

   after_primary = ifgs.isel(
       pairs=(ifgs["primary"] >= np.datetime64("2024-01-13"))
   )
   after_secondary = ifgs.isel(
       pairs=(ifgs["secondary"] >= np.datetime64("2024-01-25"))
   )
   assert after_primary.sizes["pairs"] == after_secondary.sizes["pairs"] == 1
   assert after_primary.height.dims == after_secondary.height.dims == ("y", "x")

.. dropdown:: Object layout and access

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - Expression
        - Result
      * - ``scenes.sel(dates=timestamp)`` / ``dates=[...]``
        - Scalar drops ``dates``; a list keeps it
      * - ``scenes["slc"]`` / ``scenes[["slc"]]``
        - Native ``DataArray`` / native ``Dataset`` (bound collection view on FanInSAR)
      * - ``scenes.isel(y=..., x=...)``
        - Explicit spatial crop; no implicit bbox
      * - ``ifgs.sel(pairs=id)``
        - Canonical pair selection
      * - ``ifgs.reference``
        - Scalar registration Reference, independent of the selected pair
      * - ``scenes.dates`` / ``ifgs.pairs`` / ``scenes.bursts``
        - Native coordinate ``DataArray`` objects
      * - ``scenes.dims`` / ``scenes.sizes``
        - Dataset dimension names and lengths; use ``sizes`` for size lookup
      * - ``scenes.coords`` / ``scenes.indexes``
        - All coordinates / real pandas-compatible label indexes
      * - ``scenes.data_vars``
        - Scientific variables; not dates, pairs or a band axis
      * - ``scenes.attrs`` / ``scenes.phase.attrs``
        - Collection context / this variable's units and ``long_name``

For a produced Stack, inspect ``available_looks`` and switch the full view to
one native multilook grid before slicing it. Look factors are range-first.
For example, ``(2, 10)`` means two range looks and ten azimuth looks.
``looks`` reports the selected view's factors.

.. code-block:: python

   ifgs = stack.interferograms
   print(ifgs.available_looks)
   selected = ifgs.sel(looks=(2, 10), pairs="20240113_20240125")
   print(selected.looks)

Mission bursts
--------------

Bursts use one standard MultiIndex ``bursts`` with levels ``subswath`` and
``burst_id``; the tuple is the stable physical identity. There is no unit,
layer, or band dimension and no implicit swath-by-burst square. Identifiers
below are illustrative synthetic identities, not local tags and not catalog
or ASF names. Real Sentinel-1 physical identities are opaque persisted
strings such as ``IW2-6731877``.

.. code-block:: python
   :name: labeled-example-bursts
   :caption: Executable synthetic burst collection

   burst_index = pd.MultiIndex.from_tuples(
       [("IW1", "B001"), ("IW1", "B002"), ("IW2", "B003")],
       names=("subswath", "burst_id"),
   )
   burst_shape = (dates.size, burst_index.size, y.size, x.size)
   burst_chunks = (1, 1, y.size, x.size)
   bursts = xr.Dataset(
       data_vars={
           "slc": (("dates", "bursts", "y", "x"),
                   da.ones(burst_shape, chunks=burst_chunks, dtype="complex64")),
           "valid_mask": (("dates", "bursts", "y", "x"),
                          da.ones(burst_shape, chunks=burst_chunks, dtype=bool),
                          {"long_name": "Valid pixel mask"}),
       },
       coords=xr.Coordinates.from_pandas_multiindex(burst_index, "bursts"),
       attrs=common_attrs,
   )
   bursts = bursts.assign_coords(
       dates=dates, y=y, x=x, reference=reference,
   )
   bursts["height"] = height
   assert dict(bursts.sizes) == {"dates": 3, "bursts": 3, "y": 4, "x": 5}
   assert bursts.valid_mask.dims == ("dates", "bursts", "y", "x")

Selecting ``subswath="IW1"`` reduces the MultiIndex to the remaining
``burst_id`` dimension. A full tuple in a list keeps ``bursts``; a scalar
tuple drops it. A local tag may be auxiliary, never the identity.

.. code-block:: python
   :name: labeled-example-burst-select
   :caption: Executable synthetic burst selection

   iw1 = bursts.sel(subswath="IW1")
   assert iw1.sizes["burst_id"] == 2 and "burst_id" in iw1.dims

   one_burst = bursts.sel(bursts=[("IW1", "B001")])
   assert one_burst.sizes["bursts"] == 1

   scalar_burst = bursts.sel(bursts=("IW1", "B001"))
   assert "bursts" not in scalar_burst.dims
   assert scalar_burst.burst_id.item() == "B001"

NISAR chunk identifiers are not a native dimension of this model; unknown mission labels are not guessed.

Grid and lazy semantics
-----------------------

Selection never resamples: ``sel(dates=...)``, ``sel(pairs=...)``, and
``sel(bursts=...)`` keep the common Reference-grid coordinates, so crop with
``isel(y=..., x=...)``. When a north-up CRS and affine are present, ``y``/``x``
are those pixel-center coordinates, not radar samples labeled as longitude and
latitude. Different burst footprints use placement plus invalid support outside
coverage; an absent observation is not the same as a damaged committed file.
``valid_mask`` reports per-pixel source support on each observation.
Laziness is not sparsity: an unselected
full-grid burst cube can still be expensive to compute.

Query product availability
--------------------------

Given a Stack with committed products, use ``available()`` to check which
observations can supply a variable without loading raster values.

.. code-block:: python

   scene_inventory = stack.scenes.available()
   slc_available = stack.scenes.available("slc")
   unwrapped_available = stack.interferograms.available("unwrapped_phase")

The result is a boolean DataArray aligned to the selected observation labels.
Scene queries use ``dates`` and interferogram queries use ``pairs``. Burst
views also include ``bursts`` when that axis is retained. Omit the variable
name on a scene view to query the inventory. A recognized variable that has
not been produced returns all false, and an unknown variable raises
``KeyError``.

Different polarizations, looks or Reference grids cannot be concatenated
implicitly. A two-dimensional geometry variable is not broadcast over dates.
Include geometry only when it already shares the raster's actual grid; do not
attach native-resolution geometry to a multilooked IFG by relabeling its axes.

FanInSAR API and export
-----------------------

``stack.scenes`` and ``stack.interferograms`` are wrappers whose text and HTML
lead with ``FanInSAR SceneCollection`` or ``FanInSAR InterferogramCollection``,
optionally ``backed by xarray.Dataset``. They reuse native xarray sections and
stay sample-free. ``attrs["mission"]`` comes from the registered
``Sensor.name``, including legacy products through the bound Stack; it is not
inferred from filenames or local tags.

``.dates`` remains a native coordinate ``DataArray``. ``.acquisitions`` returns
existing physical :class:`~faninsar.core.acquisition.Acquisitions` from pinned
authoritative keys and sensing-time records, preserving selected order. An
empty date selection returns an empty ``Acquisitions``. Missing legacy
date-only records raise explicitly and point to ``.dates``; identities are not
fabricated from timestamps. Duplicate selected labels and two records that
map to the same UTC calendar day raise rather than choosing the first. A
single non-midnight sensing time still matches that day key.

``reference`` stays a scalar coordinate, including on extracted arrays, and is
not copied into Dataset ``attrs``. Variable ``long_name`` values are
conventional labels (``SLC amplitude``, ``SLC intensity``, ``SLC phase``,
``Valid pixel mask``). ``local_tag`` and ``source_write_id`` are not scientific
coordinates. ``.provenance`` is a detached metadata-only native
``xarray.Dataset`` that follows the current source selection. Diagnostic
``dates`` / ``bursts`` dimensions remain complete so identity is recoverable
after ``drop=True`` or a reduced MultiIndex. Provenance carries no runtime
handles and has no export methods.

General Dataset operations use ``to_xarray``. ``to_cog`` and ``merge_bursts``
stay on the bound collection view; they are not methods of an arbitrary
computed ``DataArray``.

This example requires a produced, bound ``stack``; it is separate from the
synthetic blocks above, which run with no FanInSAR objects or filesystem
writes.

.. code-block:: python
   :name: target-api-export
   :caption: Export from a produced Stack

   view = stack.scenes.sel(dates=["2024-01-01", "2024-01-13"]).merge_bursts()[
       ["amplitude", "phase"]
   ]
   report = view.to_cog("./outputs/", mask=None, overwrite=False)
   assert report.paths  # CogExportReport, not a bare path list
   dataset = view.to_xarray()
   assert hasattr(view, "to_cog") and not hasattr(view["amplitude"], "to_cog")
   _ = view.dates
   _ = view.provenance

``merge_bursts`` is explicit: select one burst or merge deliberately. Variable
selection replaces ``layers=``. A native ``DataArray`` has no ``to_cog`` method;
select ``collection[["amplitude"]]`` instead of ``collection["amplitude"]``
when retaining the bound collection view for export. Export keeps
:doc:`cog_export` guarantees: ``CogExportReport.paths``, automatically embedded
persisted validity (finiteness only when no plane exists), a custom boolean
matrix intersected with that validity, existence-only skip or explicit
overwrite, and P0093 filenames. Multiple dates or pairs remain separate files.
This model adds no Zarr export verb, accessor or report type.

A single-date result stays in the collection family with the ``dates``
dimension dropped. ``.layers`` is not part of the public collection.

Migration outline
-----------------

- Replace ``stack.scenes[date]`` with ``stack.scenes.sel(dates=date)``.
- Replace ``.layers`` name-list inspection with ``data_vars`` inspection.
- Replace singular ``date=`` / ``pair=`` / ``burst=`` with ``dates=`` /
  ``pairs=`` / ``bursts=``. There are no public singular aliases.
- For data with true burst identity, use the ``bursts`` index instead of
  generic unit selectors; do not rename arbitrary storage chunks into bursts.
- Replace ``.to_cog(layers=[...])`` with ``view[[...]].to_cog(...)``.
- Use ``to_xarray`` for general Dataset operations; keep ``to_cog`` and
  ``merge_bursts`` on the bound collection.
- Use ``.dates`` for native timestamps and ``.acquisitions`` only when
  physical records exist; do not treat ``.dates`` as ``Acquisitions``.
