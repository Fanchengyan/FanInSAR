Scene burst inspection
======================

.. note::

   ``stack.scenes`` is a FanInSAR SceneCollection backed by
   ``xarray.Dataset``. It exposes the indexed-collection contract in
   :doc:`labeled_collections`. ``stack.scenes.bursts`` is the native
   MultiIndex coordinate, not a typed burst-inspection property.

``stack.scenes`` is one labeled scene collection: ``dates`` is a
dimension, scientific quantities are data variables, and a genuine
Sentinel-1 ``bursts`` axis is a standard MultiIndex. Constructing the
view does not read SLC samples, prepare inputs, or make network
requests.

Typical selection
-----------------

Use native indexes. There is no public unit, layers, or singular-axis
alias, and NISAR algorithmic chunks are not a burst dimension::

   stack.scenes.sel(dates=["20200110", "20200116"])
   stack.scenes.sel(dates="20200110")          # drops dates; same collection family
   stack.scenes["slc"]                         # native DataArray
   stack.scenes[["slc", "amplitude"]]          # bound collection view
   stack.scenes.sel(subswath="IW2")            # residual burst_id dimension
   stack.scenes.sel(bursts=[("IW2", "IW2-6731877")])  # keeps bursts
   stack.scenes.sel(bursts=("IW2", "IW2-6731877"))    # drops bursts

``burst_id`` is the opaque persisted physical identity, a string such as
``IW2-6731877``. It is not a per-date ESA absolute integer, not a local
``b0`` tag, and not a synthetic tutorial label. Partial MultiIndex
selection follows xarray: one level reduces the residual dimension; a
list of full tuples keeps ``bursts``.

Without a trustworthy physical identity the view is a common-frame mosaic.
Do not guess bursts from local tag order. ``y``/``x`` stay the common
Reference frame until an explicit pixel ``isel``; selection never
resamples.

``stack.scenes.reference`` is the scalar registration datum, not a scene
view. Brackets no longer select a date.

Metadata is not the index
-------------------------

Keep these distinct:

- **Physical identity** — MultiIndex ``(subswath, burst_id)`` on ``bursts``,
  stable across dates.
- **Local tag** — product-local name such as ``f0_IW2_b0``, auxiliary only
  on ``.provenance``, not a scientific coordinate.
- **Absolute burst ID** — optional per-acquisition official integer, or
  ``None``; never a substitute for physical identity.
- **Source footprint** — geographic coverage of the source observation,
  not the processed valid-pixel support.

A local tag or absolute ID may be missing without blocking inspection.
Internal ``faninsar:burst_id`` / ANX keys are never substituted.

Advanced footprint inspection
-----------------------------

There is no typed burst-inspection property and no new plot accessor on
the indexed collection. ``stack.scenes.bursts`` is only the native
coordinate. Source-footprint inspection remains the existing reader and
plotting modules, not a user-workflow replacement for native indexes:

- ``faninsar.network.readers.scene_bursts``
- ``faninsar.plotting.burst_footprints``

Open a committed scene with ``CoregisteredSceneStore`` when you
need the typed product, not the Dataset view::

   from faninsar.io.storage.scene_store import CoregisteredSceneStore

   store = CoregisteredSceneStore.open("coreg/20200110")
   store.units  # local tags, optional absolute_burst_id, persisted burst_id

Plot labels, when that advanced renderer is used, remain the P0084 pair::

   Burst: f0_IW1_b0
   Absolute burst ID: None

The official integer replaces ``None`` when known. Those two lines name
the source observation, not the physical MultiIndex. Missing geographic
geometry is a null row or an omitted plot, not a pixel rectangle drawn on
longitude/latitude axes.

To write rasters, see :doc:`cog_export`.
