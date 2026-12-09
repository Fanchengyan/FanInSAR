Serving a Stack as a read-only STAC API
=======================================

A Stack can expose its committed products as a local, read-only STAC API and
HTTP asset service. The service is a disposable view over the canonical
``item.json`` records and payloads already in the work directory. Qualified
live views can compute bounded derived or lazy geographic rasters on request.
The service does not prepare inputs, publish, or change scientific products.
``stack.json`` remains the single workspace identity and canonical
``item.json`` remains product truth.

Start the service
-----------------

Serve in Python with :meth:`Stack.serve_stac
<faninsar.stack.session.Stack.serve_stac>`. The handle is a context manager so
the server always stops::

   from faninsar.stack.session import Stack

   stack = Stack.open("study")
   with stack.serve_stac(host="127.0.0.1", port=8000) as service:
       print(service.catalog_url)
       print(service.api_url)
       service.wait()

``stack.serve_stac`` prints the actual Catalog and API addresses once, after
the socket is bound, the application is ready, and the optional catalog write
has been attempted. Copy either printed address into a STAC client or browser.
A failed startup prints no address.

Pass ``port=0`` to let the operating system assign a free port. The returned
handle and the printed URLs always report the assigned port. Committed managed products become visible automatically. Call
``service.refresh()`` to request a full rebuild and ``service.stop()``
to stop the server; ``stop()`` is idempotent and ``wait()`` blocks until the
server stops.

The command line runs the same service in the foreground::

   faninsar stack stac-serve study --port 8000

``Ctrl-C`` stops it cleanly. Use ``--no-persist-catalog`` on a read-only work
directory or when no derived files should be written.

Live browse pages contain 20 Items by default. To choose a different page size
or show all Items in a collection on one page, use::

   service = stack.serve_stac(page_size=100)
   # Alternatively: stack.serve_stac(page_size="all")

The command-line equivalent is ``--page-size 100`` or ``--page-size all``.
Large pages may take longer for a client to load. This setting affects live
browsing, not the STAC search API or the portable catalog.

Reuse a running service in Notebooks
------------------------------------

In one Python process, a second ``Stack.serve_stac`` call for the same
canonical Stack, bind host, and fixed port returns the identical live handle
and logs an info-level reuse message. It does not refresh the index, rewrite
the portable catalog, print the URLs again, or start another server. The
original ``persist_catalog`` choice remains effective even when a later call
requests a different value. The original ``page_size`` also remains in effect.
Stop the service explicitly and start it again to change the host, port,
persistence, page size, or other configuration.

``port=0`` always starts a new service on an assigned port; a later call using
that host and assigned port returns the same handle. A different Stack, an
external process already bound to the port, or any bind failure is reported as
an error and never reuses another handle. ``stop()`` clears the registration so
a later call can start again; reuse is process-local. Kernels started before
this behavior was installed are not retro-registered: keep the original handle
or, if it is lost, restart the kernel once; that migration is one-time. Use
``stack.serve_stac(port=0)`` for a temporary service without stopping an
existing server. Reacquire a fixed-port service as follows::

   s1 = stack.serve_stac(host="127.0.0.1", port=8000)
   s2 = stack.serve_stac(host="127.0.0.1", port=8000)
   assert s1 is s2  # one live service; no duplicate server or URL print
   s2.stop()        # stop only when intended; no automatic shutdown here

Stopping ``s2`` stops the shared service, so do not attach an automatic
shutdown to a reused handle unless stopping that service is intended. If the
first call raises during bind, execution never reaches a later ``stop()`` line,
so no service was started to stop.

What is served
--------------

Every committed product that passes normalization becomes one STAC Item. Public
ids are unique across the workspace even when product basenames collide,
because they include the product kind, a sanitized source locator, and the
current ``faninsar:write_id``. The canonical raw Item id is preserved as a
property; product families are grouped by family Catalogs rather than merged
into one Item.

Browsable Item links and ``properties.title`` use readable labels. For an IFG
with a recorded date pair, the label identifies the two dates, for example
``IFG 2024-01-01 → 2024-01-02 · looks 5x1 (range x azimuth)``. Looks and burst
identity appear when recorded; when the pair is unavailable, the source path
is used. The stable Item ``id`` and URL still encode the source locator and
write id, so clients that display only IDs may show repeated ``ifg`` tokens.
An interferogram-family ``geocoded`` child with an inherited pair is labeled
with its own product name, for example ``Geocoded coherence 2020-01-01 →
2020-01-03``; looks appear only when present on the child.

Radar-coordinate products keep their radar grid. They are published with
``geometry: null`` and no ``bbox``, and they remain discoverable through the
family Catalog tree and through global Item search with no spatial filter.
They never match ``bbox`` or ``intersects`` queries. A client that enumerates
only Collections cannot list them; use ``/search`` or the family Catalog views
instead.

Committed ``geocoded`` children appear as their own Items with true geographic
geometry and the scientific family and observation coverage of their recorded
source input. Committed products remain distinct from lazy geographic previews. Committed
geocoded products already in the workspace are visible, and a newly committed child
appears automatically after its canonical commit. In-memory or uncommitted results are not served.

The geographic family entry opens its real extent-backed Collection directly
when all of that family's geographic Items belong to it. This avoids a separate
family Catalog level while preserving the Collection ID and the ``/collections``
API. Radar and lazy views remain separate paths to the native and preview assets.

Search supports ``ids``, ``collections``, ``datetime``, ``bbox``, ``intersects``,
``limit``, and the opaque pagination token. The service advertises STAC API Core,
Item Search, and Collections. Assets are served through the same origin with
HTTP ``Range`` support, including ``206`` partial responses.

Persistence and refresh
-----------------------

With ``persist_catalog=True`` (the default), startup and explicit ``refresh()``
write a portable derived tree under the work directory::

   catalog.json
   stac/items/<public_id>.json
   stac/browse/<view>/catalog.json
   stac/browse/<view>/families/<family>.json
   stac/collections/<collection_id>.json

The tree uses relative hrefs, including valid ``../`` pointers to original
persisted assets; it does not advertise live-only lazy or virtual URLs. Payloads
are not copied, canonical Items are not edited, and the tree
is initially created only after the service is ready. An already-owned tree
may be repaired during managed startup after a successful bind. Once owned,
it is updated on managed product commits even while the service is stopped.

``catalog.json`` and ``stac/`` are disposable derived views, never scientific
commit truth. Refresh swaps the in-memory index atomically and retains the
previous good index if a rebuild fails. If a product is overwritten, its old
public id disappears when the committed update is adopted. Before adoption, old asset URLs fail
rather than returning replacement bytes because every request revalidates the
source write id and the opened file identity. The service makes no
cross-request snapshot guarantee without retained product generations.

``persist_catalog=False`` does not create a portable catalog. An already-owned
catalog remains enabled and is updated by managed commits regardless of this
setting. Without an owned catalog, no portable files are written in the
workspace; the reconstructible index is stored in a host-local cache.

A running service checks for committed revisions on requests and independently
reconciles canonical metadata every 60 seconds. Install ``faninsar[stac]`` to
use filesystem notification hints for earlier reconciliation; the periodic
metadata pass remains authoritative when notifications are unavailable. A
long-lived ``Stack.open()`` reader also runs this recovery while it is open,
even without an HTTP service; multiple readers of one workspace share the
worker. Call ``stack.close()`` when finished to release it; garbage collection
also releases it. An ordinary open without an existing index or owned catalog
does not synchronously scan solely for STAC. Opening an initialized workspace
reconciles it before returning. If notifications are unavailable, a subsequent
service startup performs its own metadata scan rather than reusing the open
reader's potentially stale baseline. Portable files are individually replaced atomically; a
crash between replacements can leave a mixed tree until a managed process
reconciles it. If no managed process is running, static readers may see that
mixed state until the next managed open or write. The 60-second interval is
not a universal wall-clock guarantee: a pass, publication, scheduling, and
filesystem access also take time.

Formats and clients
-------------------

Native asset endpoints provide read-only discovery and byte-range access to
persisted bytes. Qualified live derived and lazy views compute the representations
described below; they are not a general-purpose conversion service.
COG and TIFF payloads are served as bytes, and a client can request windows with
HTTP ``Range``. A Zarr directory asset is published with
``type: application/vnd+zarr`` when the canonical writer did not declare a media
type, and its asset href addresses the store directory root with a trailing
slash (``.../assets/<public_id>/<asset>/``). The href is not replaced with a
pointer to ``zarr.json``; Zarr clients append the metadata document or chunk
paths beneath it and use the same HTTP ``Range`` support. A direct ``GET`` or
``HEAD`` of a verified Zarr root returns a temporary ``307`` redirect to its
actual ``zarr.json``, ``.zarray``, or ``.zgroup`` metadata. This is not a download
of the entire store, and plain directories still have no listing or root
response. A client must support Zarr storage to read the arrays.
Multi-dimensional time-series Zarr clients are not qualified in this version,
and the service does not create per-epoch Items, tiles, COGs, or reprojected
copies.

No graphical-client display is claimed here. In particular, QGIS, GeoLibre, or
other GIS display of radar-coordinate Items and Zarr assets is not verified by
this feature; client behavior depends on the client and its format support.
Use the printed API and Catalog URLs with a suitable STAC client, and verify
rendering in that client before relying on it.

Georeferenced Zarr view
~~~~~~~~~~~~~~~~~~~~~~~

For supported two-dimensional geographic Zarr v3 arrays, the HTTP Item keeps
the original scientific asset key. There is no separate ``_georef`` asset and
no format or view choice to make: the asset the client already uses for the
science product becomes the georeferenced view. Its href points at
``/zarr/<public_id>/<source_asset_key>.zarr/``, its type is
``application/vnd+zarr``, and its title is the existing human title if there is
one, otherwise the scientific asset key.

The view asset adds ``proj:code``, ``proj:shape``, and ``proj:transform`` from
the view's actual CRS and grid, plus ``faninsar:source_asset``,
``faninsar:gdal_uri``, and ``faninsar:native_href``. The native href is the
original ``/assets/...`` URL, which continues to serve the raw store for
advanced clients; the ``/zarr/`` view route serves the georeferenced group.
Neither the canonical Item nor its asset keys, hrefs, checksums, payloads, or
scientific samples are edited. Native payload facts such as file checksums and
sizes are not copied onto the HTTP-only view asset because they describe the
raw store.

The virtual group publishes a fixed four-entry discovery manifest
(``zarr.json``, ``values/``, ``x/``, and ``y/``), the generated group and array
metadata, bounded float64 pixel-centre coordinates, and the original
``values`` chunks through the existing pinned, write-id-checked, range-capable
asset path. There is no directory enumeration, parent link, or undeclared
child. Requests for unknown children, traversal, symbolic links, out-of-bounds
chunks, and stale views return ``404``.

Unsupported assets keep their original raw asset document and key. This
includes radar-coordinate Items, rotated or sheared grids, rank-1 arrays,
unsupported data types, and assets the metadata worker rejects. They receive
no synthesized CRS or projection metadata, their ``/zarr/`` route returns
``404``, and the service makes no universal format promise for the raw asset:
read it with a client that supports its actual format.

Open the values with GDAL's Zarr driver rather than relying on generic plain
HTTP autodetection::

   ZARR:"/vsicurl/http://127.0.0.1:8000/zarr/<public_id>/coherence.zarr/":/values

The connection string above is the supported contract; opening the bare view
root also works when the driver reads the fixed HTML manifest. A generic GIS
"add raster from URL" click is not guaranteed to select the Zarr driver, so use
the GDAL connection string or a client with explicit Zarr support. This
metadata georeference view does not resample, convert, recompute or geocode
its source array; its values chunks are the registered native bytes.

The portable catalog remains the raw, frozen disk rendering. It contains
native asset hrefs and no virtual view hrefs or ``faninsar:native_href``. View
augmentation is an HTTP presentation layer rebuilt from current backend
descriptors, so no offline or static view matching is promised.

Dataset-derived raster views
----------------------------

Live Items can expose source-qualified derived Zarr v3 assets alongside their
native complex assets. Scene SLC units provide amplitude, intensity, phase
and ``slc_iq``; interferogram complex sources provide amplitude, wrapped
phase and ``complex_iq``. Views are omitted when the source or its explicit
boolean support is unavailable. Each derived asset names its exact source in
``faninsar:source_asset`` and its Dataset operation in
``faninsar:dataset_variable``; a single unit does not represent a mosaic.

For example, when a native IFG source asset is named ``complex``, its derived
asset keys can include ``complex.amplitude``, ``complex.wrapped_phase``, and
``complex.complex_iq``. Their displayed titles identify both operation and
source, such as ``Interferogram amplitude (complex)`` and
``Complex I/Q (real, imaginary) (complex)``. A geographic lazy view adds
``.lazy_geo`` to the derived key. The original ``complex`` asset remains
available. Derived keys depend on the actual source key; inspect the Item's
``assets`` and metadata rather than assuming every Item has these views.

For a Scene already on a geographic grid, derived views compute only requested
tiles, with up to 256 pixels per axis. Repeated requests can reuse completed
tiles from a temporary per-service least-recently-used cache, bounded to 32 MiB
and 4,096 entries. Source and support identities are still revalidated. A
refresh, source generation change, or service shutdown invalidates the cache;
the cache writes nothing to disk.

I/Q values are a float32 ``values`` array with dimensions ``band, y, x``:
band 1 is I (real), band 2 is Q (imaginary). The ordered ``band_names``
attribute carries these labels, and the separate ``validity`` array carries
the common support. Both bands use NaN for invalid pixels, so GDAL's nodata
mask distinguishes an invalid pixel from a valid zero. For the tested
rasterio 1.5.0 / GDAL 3.12.1 client, the labels appear as the ordered dataset
tag ``band_names={I,Q}``; individual GDAL band descriptions may be unset.
The asset's ``faninsar:gdal_uri`` gives the exact GDAL connection string.
Do not assume a graphical client displays the labels as band descriptions.
In the tested rasterio/GDAL versions, opening a cold radar I/Q URL in the
same Python process as the service can hang while rasterio holds the GIL
and GDAL requests auxiliary metadata. Use a separate client process for that
configuration; the external-client checks do not establish other versions.

A radar Scene or interferogram can also expose a geographic derived view when a prepared Stack
has a resolvable output grid, an ellipsoidal constant-height DEM and a
receipt-bound Reference geometry. Managed or loaded raster DEMs, including
common default Stack configurations, are not currently qualified for this
operation and do not advertise the geographic derived view. Geographic windows use the Dataset operation
and its role-aware kernel; no scientific raster is persisted. Discovery reads
metadata only, while each requested chunk computes its bounded window and
required source halo. The service processes at most four such reads at once,
keeps no derived chunk cache, and rejects a changed source or Reference receipt.
The service captures at most 100,000 source-store entries and 8 MiB of
key names per generation without reading pixel payloads. Discovery and every
virtual URL request revalidate the bounded source and support key identities,
including sparse keys; data reads recheck their two stores after computation. A changed key cannot supply new pixels to the old
URL, and refresh creates new view identities. Registered malformed or unsafe
Zarr sources are reported in the Item property ``faninsar:derived_errors``.
A stale view returns 404 when detected before reading; a source that becomes
stale during a read or a computation that cannot meet the bounds returns 503.
A view that fails during metadata, coordinate, or chunk computation is withdrawn
from discovery for the current generation; other qualified views remain
available, and refresh allows the failed view to be evaluated again. Failure
tracking is bounded and fails closed if its limit is reached. Derived URLs are
tied to the service generation and are absent from portable catalogs.

Lazy radar geolocation preview
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Radar-coordinate Items stay radar-coordinate Items: ``geometry`` remains
``null`` and no synthetic Item extent is published. When a committed Reference
scene already declares full-grid ``latitude`` and ``longitude`` arrays, the
service can serve a lazily resampled EPSG:4326 preview of a bound scalar asset
as a separate selectable asset in canonical search results. The original key
continues to identify the native radar grid. The ``Lazy Geocode`` browse path
projects the same Item with the preview under the source key, while
``Radar (on disk)`` selects native bytes. ``Geocoded (on disk)`` covers
persisted geographic grids regardless of processing history. A branch is
omitted when empty; geographic-only or radar-only catalogs show their family
entries directly. View representations have different URLs but retain one
scientific Item ID and are not extra search results. Binding follows recorded
provenance only: an IFG's ``faninsar:inputs`` primary and secondary scene write
ids lead to the scenes' ``faninsar:reference`` identifier and declared
Reference write id, and an unwrap product follows its recorded IFG input. Shape
or grid identity alone never selects a Reference, and an ambiguous or cyclic
chain is not guessed.

A supported preview gets a ``/radar/<public_id>/<asset_key>.zarr/`` href with
``type: application/vnd+zarr``, its existing title and roles,
``faninsar:native_href`` pointing at the original raw asset URL,
``faninsar:gdal_uri`` with the exact GDAL Zarr connection string,
``faninsar:resampling: bilinear``, ``faninsar:preview: true``, and
``faninsar:view_status: lazy-geolocation``. No projected shape or transform is
invented on the asset or Item; GDAL derives the actual grid from the served
group. Native checksums and file sizes are not copied because they describe
the raw store, not the preview.

The virtual group has the same fixed four-entry discovery manifest
(``zarr.json``, ``values/``, ``x/``, and ``y/``) and the same range-capable
HTTP behavior as the geographic view. Its ``values`` array declares the
backend's actual warped shape, preserved ``float32``/``float64`` type, an
uncompressed little-endian byte codec, NaN fill, and EPSG:4326 ``_CRS``.
``x`` and ``y`` carry bounded generated pixel-centre longitude and latitude
chunks. A target image chunk is read through the lazy backend only for the
requested block; metadata or Item rendering never initializes a warp or reads
the scientific image array. The first metadata or chunk request for one asset
initializes its geolocation maps once, under a bounded pixel cap. Each open
warp runs in an isolated Python worker so a same-process GDAL client cannot
deadlock against GDAL's global VSICurl lock. Workers are started only on preview
access, not during catalog discovery. Open warps are cached up to eight entries
with a byte-bounded target-chunk LRU; workers are stopped on eviction, refresh
replacement, and service shutdown. A stalled worker request fails with a bounded
timeout rather than leaving the client waiting indefinitely.

Supported inputs are scalar real ``coherence`` and continuous
``unwrapped_phase`` assets (and scalar scene unit assets with declared
``faninsar:rows``, ``faninsar:cols``, ``faninsar:row_origin``, and
``faninsar:col_origin``). Complex SLC, wrapped phase, integer labels, and other
non-continuous arrays remain raw assets. Missing or undeclared Reference
geolocation, an ambiguous or cyclic chain, a mismatched parent grid, or an
unsupported scalar type leaves the native asset unchanged and adds a stable
``faninsar:view_unavailable`` diagnostic such as ``missing-geolocation``; the
``/radar/`` route returns ``404`` rather than fabricating a preview. A backend
geolocation cap is reported as ``503``; the failed preview is then omitted
from discovery until refresh or a source fingerprint change. Geometry assets added while a scene
write id is preserved are detected during reconciliation and by a current
receipt/asset fingerprint, not by the index generation or a permanent negative
cache. Stale source or Reference-map receipts make existing preview URLs fail
with ``404``.

Open the preview with the advertised GDAL connection string::

   ZARR:"/vsicurl/http://127.0.0.1:8000/radar/<public_id>/coherence.zarr/":/values

This read-only derived preview computes a bounded geographic view on request.
It does not change canonical products, write COGs, or provide a general-purpose
geocoding service.

Network scope and CORS
----------------------

The default bind is loopback (``127.0.0.1``). ``localhost``, ``127.0.0.1``,
and ``::1`` are treated as loopback. Passing any other host is honored
explicitly and warns that the service is reachable beyond the local machine.
The service has no authentication, TLS, accounts, or multi-host deployment
contract; do not bind it to an untrusted network as a publication endpoint.

Read-only CORS is enabled with ``Access-Control-Allow-Origin: *``. That is a
deliberate access policy, not a confidentiality boundary: any origin that can
reach the bound port can read the served metadata and payloads, and the
wildcard additionally lets a browser origin read responses the network already
permits. Treat starting the service as a data-sharing decision.

Browser mixed-content and private-network policies may block or restrict an
HTTPS page from fetching a local ``http://`` service. Those rules vary by
browser, version, and user policy, and CORS cannot override them. If a browser
refuses the request, use a local tool or client instead of assuming the service
is broken.

Limitations
-----------

- No writes to canonical Items or payloads, repair, publication, general-purpose
  geocoding, tiling, reprojection, or COG conversion. Qualified live lazy and
  Dataset-derived views perform the bounded computations described above.
- No database, external catalog service, tile server, authentication, TLS, or
  public deployment contract.
- No merging of a product family into one Item and no virtual assets for
  unwrap, ion, or related sibling products.
- No per-epoch Items or COGs synthesized from a persisted TimeSeries; the
  persisted TimeSeries is one aggregate Item.
- Collection-only clients cannot enumerate radar-coordinate Items.
- The derived index is disposable. Derived URLs bind a service generation and
  source identity; source or support changes make the old virtual view stale.
  Other in-place mutation outside the commit and write-id contract is outside
  the service's general snapshot guarantee.
