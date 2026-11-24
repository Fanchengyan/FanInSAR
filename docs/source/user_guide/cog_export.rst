COG export
==========

.. note::

   Collection ``to_cog`` is the bound-view export contract; see
   :doc:`labeled_collections`. A native ``DataArray`` has no ``to_cog``.

``to_cog`` writes Cloud Optimized GeoTIFFs from committed scene and
interferogram rasters. It is format conversion only: it never geocodes,
reprojects, or resamples.

Call ``to_cog``
---------------

Select variables with double brackets, then export that bound collection
view::

   view = stack.scenes.sel(dates=["20240101", "20240113"])[["amplitude", "phase"]]
   report = view.to_cog("outputs", mask=None, overwrite=False)
   # outputs/20240101/amplitude_20240101_radar.cog.tif
   # outputs/20240101/phase_20240101_radar.cog.tif
   # outputs/20240113/amplitude_20240113_radar.cog.tif
   # outputs/20240113/phase_20240113_radar.cog.tif

   ifgs = stack.interferograms.sel(pairs="20240101_20240113")[["complex"]]
   ifgs.to_cog("outputs")
   # outputs/20240101_20240113/complex_20240101-20240113_radar.cog.tif

``to_cog(path=None, *, mask=None, overwrite=False)`` returns a
``CogExportReport``. There is no ``layers=`` argument. Omitted variable
selection exports every selected data variable. ``collection["amplitude"]``
is a native ``DataArray`` and has no ``to_cog``; keep
``collection[["amplitude"]]``.

A view with more than one burst must select a single burst or call
``merge_bursts()``. Export never stitches bursts implicitly.

Destinations
------------

``path=None`` writes beside the source Zarr, at the product root. An
explicit directory is always an export root. Each date or pair writes
under ``<root>/<date-or-pair>/<filename>``. Pair directories use the
canonical id ``20240101_20240113``. Dates and pairs are always separate
files.

An exact ``.tif`` / ``.tiff`` path is allowed only for one product and one
variable. A multi-date, multi-pair, or multi-variable request must be a
directory.

Overwrite
---------

``overwrite=False`` skips an existing regular file before any raster read.
A skip is not a content match and does not certify the file. ``overwrite=True``
replaces the destination. There is no hash, identity, or reuse machinery.

Report
------

Use ``report.paths``, not ``report.path``. ``paths`` lists written and skipped
files and omits failures. Each item has ``status`` ``written``, ``skipped``,
or ``failed``. ``report.items``, ``report.failed``, ``report.complete``, and
``report.outcome`` summarize the batch.

A bad argument or destination preflight raises ``TypeError`` or
``ValueError``. An operational read or write failure marks that target failed
and continues.

Mask
----

``mask=None`` always embeds persisted validity as an internal TIFF mask
(finite-value fallback only when no support plane exists). A 2-D boolean
``ndarray`` is **additional** exclusion: ``source_valid & mask``. Scalar
booleans, numeric arrays, and incompatible shapes are rejected.

Raw samples are unchanged. A supported ``0`` can stay valid. A finite
invalid sample stays invalid in the mask. Export does not write
``valid.tif`` or ``.msk``. A batch custom mask must share grid, origin,
and shape; otherwise export the targets separately.

Names
-----

File stem::

   <label>[_ml<range>x<azimuth>]_<date-or-pair>[_<unit>]_<domain>

Omit the look token when looks are ``1x1``. The pair token in the filename is
hyphenated (``20240101-20240113``). A unit token appears only on physical
per-unit payloads. A no-unit scene COG is the merged read-view file, including
when selected bursts are merged, so ``slc_20240101_radar.cog.tif`` is not
necessarily a full frame. ``slc_20240101_f0_IW1_b0_radar.zarr`` is one unit.

New canonical scene, interferogram, unwrap, ionosphere, and geometry Zarr
rasters use the same stem with a ``.zarr`` suffix. Logical asset keys stay
stable. Readers follow recorded hrefs, so legacy short names still open.
Existing products are not mass-renamed. This is not a claim that every GIS
reads Zarr. This page adds no Zarr export verb.

``faninsar.io.write_cog`` and ``faninsar.io.validate_cog`` remain separate
low-level primitives.

Migration
---------

- ``export_cog`` is removed; call ``to_cog``.
- ``layers=`` is removed; select variables with ``view[[...]]``.
- A former ``Path`` return is ``report.paths[0]``.
- Boolean ``mask`` switches become ``mask=None`` (automatic) or a boolean
  array (additional exclusion).
- Scalar date lookup is ``sel(dates=...)``; brackets no longer select a date.
- The default destination is beside the source Zarr, not a ``cog/``
  subdirectory.
- New Zarr rasters are self-describing; old products keep their recorded
  hrefs and are not renamed.
