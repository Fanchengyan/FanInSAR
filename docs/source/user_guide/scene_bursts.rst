Scene burst inspection
======================

``stack.scenes.bursts`` is a Sentinel-1 read-only collection of per-acquisition
scene units. Constructing it does not open annotation, read SLC samples,
prepare inputs, or make network requests.

Other missions use the same scene read view with their own unit labels and
metadata. There is no universal ``tiles`` selector, and unit tag strings are
never parsed as Sentinel-1 burst or swath names.

Collection vs scalar demotion
-----------------------------

A date **list** keeps a scene collection, so ``.bursts`` stays available::

   stack.scenes.bursts
   stack.scenes.sel(dates=["20200110", "20200116"]).bursts
   stack.scenes.sel(track="128D").bursts

A **scalar** date returns a ``SceneLayers`` read view with the same type and
semantics as ``stack.scenes[date]``. That is not a promised object identity
or cache. ``stack.scenes.reference`` remains a date id, not that view::

   scene = stack.scenes["20200110"]
   scene = stack.scenes.sel(dates="20200110")  # SceneLayers, same type/semantics
   scene.slc
   scene.amplitude
   scene.intensity
   scene.phase
   scene.layers     # list of raster names, not a navigation object
   scene.store      # complete persistence store

Selection does not mutate the store. Rasters are attributes of the scene, not
``scene.layers.slc``. There is no ``scene.selectors`` property.

``scenes.sel(burst=integer)`` is still the optional absolute-ID **date
filter**. It does not select a local unit tag. Missing official IDs do not
block inspection.

Unit selection
--------------

``scene.sel(units=...)`` is retained. ``scene.sel(unit=...)`` is accepted
because the coordinate index key is ``unit``. Sentinel-1 ``bursts=`` aliases
units; ``swaths=`` is a metadata filter. Combined filters **intersect**.
Unknown or inapplicable names fail with the available aliases::

   scene.sel(units=["f0_IW1_b0"])
   scene.sel(unit=["f0_IW1_b0"])
   scene.sel(bursts=["f0_IW1_b0"], swaths=["IW1"])

Inspection
----------

``scene.dims`` and ``scene.sizes`` are the immutable mapping
``{"unit": N, "y": H, "x": W}``. ``y``/``x`` are the default SLC or
derived-raster frame (bbox or full). Geometry and LOS keep their own
full-grid frames. The view is not an ``xarray.Dataset`` subclass and is not
one homogeneous cube of all variables.

``scene.coords`` holds the real ``unit`` index, a scalar date, and optional
mission metadata. ``scene.indexes`` contains only real indexes, normally
``unit`` — not a fake swath, ``y``, or ``x`` index. ``scene.attrs`` holds
common metadata and aliases.

Notebook HTML and the text repr show Dimensions, Coordinates, Raster layers,
Indexes, and Attributes, including ``Dimensions without coordinates: y, x``.
They never read raster samples. A scene collection describes its date axis,
not an invented raster cube.

To write rasters, see :doc:`cog_export`.

Handles
-------

Each handle exposes ``date``, ``track``, local ``burst`` tag, and
``absolute_burst_id`` (``None`` when the catalog/annotation did not provide an
official ESA identifier). Internal ``faninsar:burst_id`` / ANX keys are never
substituted. Local tags are never cross-date physical identities.

Geographic coverage is not specified on this page. Geometry resolution and
persistence are owned outside this inspection surface and are not yet a
stable public API. This page does not promise a local ``rdr2geo`` four-corner
solve, an annotation bbox, or any other fallback when geometry is missing.
Missing geometry is a null row or an omitted plot, not an implemented
substitute.

Plot labels
-----------

Collection and individual ``.plot()`` draw WGS84 longitude/latitude polygons
when plottable geometry is present. Each observation keeps these two lines::

   Burst: f0_IW1_b0
   Absolute burst ID: None

The official integer replaces ``None`` when known. The plot does not draw a
legend and does not color or style outlines by date. Every GeoDataFrame row is
retained. Drawing display-deduplicates identical geometry and identical
``Burst`` / ``Absolute burst ID`` text; remaining identities are a right-hand
callout column with leaders to a representative centroid.

Query product availability
--------------------------

Use ``available()`` on a produced Stack to inspect observation availability
without loading raster values::

   scene_inventory = stack.scenes.available()
   slc_available = stack.scenes.available("slc")
   unwrapped_available = stack.interferograms.available("unwrapped_phase")

The boolean DataArray follows the selected observation labels. Scene results
use ``dates``, interferogram results use ``pairs``, and burst views also use
``bursts`` when retained. Omit the variable on a scene view to query inventory.
A recognized but unproduced variable returns false; an unknown variable raises
``KeyError``.
