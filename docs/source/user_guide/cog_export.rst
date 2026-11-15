COG export
==========

``to_cog`` writes Cloud Optimized GeoTIFFs from committed scene and
interferogram rasters. It is format conversion only: it never geocodes,
reprojects, or resamples. Select a scene as in :doc:`scene_bursts`.

Call ``to_cog``
---------------

``ProductLayer.to_cog(path=None, *, mask=None, overwrite=False)`` returns a
``CogExportReport``. Scene, store, and scene-collection calls take the same
arguments plus ``layers="slc"``. Interferogram views and collections default
to ``layers="complex"``.

``layers`` is a string, list, or tuple. Each source and each layer writes one
file::

   scene = stack.scenes["20240101"]
   report = scene.to_cog("outputs", layers=["amplitude", "phase"])
   # outputs/20240101/amplitude_20240101_radar.cog.tif
   # outputs/20240101/phase_20240101_radar.cog.tif

   ifg = stack.interferograms["20240101_20240113"]
   ifg.to_cog("outputs")  # layers="complex"
   # outputs/20240101_20240113/complex_20240101-20240113_radar.cog.tif

Destinations
------------

``path=None`` writes beside the source Zarr. An explicit directory is always
an export root. Both a single layer and a container write under
``<root>/<date-or-pair>/<filename>``. Pair directories use the canonical id
``20240101_20240113``.

An exact ``.tif`` / ``.tiff`` path is allowed only for one product and one
layer. A collection or a multi-layer request must be a directory.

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

Raw samples are unchanged. A supported ``0`` can stay valid. Export does not
write ``valid.tif`` or ``.msk``. A batch custom mask must share grid, origin,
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
reads Zarr.

``faninsar.io.write_cog`` and ``faninsar.io.validate_cog`` remain separate
low-level primitives.

Migration
---------

- ``export_cog`` is removed; call ``to_cog``.
- ``name=`` / ``assets=`` become ``layers=``.
- A former ``Path`` return is ``report.paths[0]``.
- Boolean ``mask`` switches become ``mask=None`` (automatic) or a boolean
  array (additional exclusion).
- Scalar date lookup is the scene view; the store is ``scene.store``.
- The default destination is beside the source Zarr, not a ``cog/``
  subdirectory.
- New Zarr rasters are self-describing; old products keep their recorded
  hrefs and are not renamed.
