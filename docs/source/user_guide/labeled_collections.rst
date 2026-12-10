Working with labeled products
=============================

Each of ``stack.scenes``, ``stack.interferograms``, and ``stack.timeseries``
returns its typed default Dataset when that is the family's only product.
When named products exist, or the family is empty, it returns a product group.
Each named product has its own grid and labeled Dataset. This guide assumes a
Stack with produced default scenes and interferograms; see :doc:`quick_start`
for preparation.

The text and notebook HTML display of a Stack follows the same family view.
When a family contains only its default product, its Dataset is shown directly
at the family name. When named products are registered, the display shows a
group with the available default and named leaves. This is a presentation of
the Stack; the underlying DataTree paths still include the ``default`` child, and
``stack.scenes.default`` (and the corresponding paths for the other families)
remains available.

Choose a product and select data
--------------------------------

.. code-block:: python

   scenes = stack.scenes  # when only the default scene product exists
   ifgs = stack.interferograms  # when only the default exists
   result = stack.timeseries  # after a time series has been published

   # When a family has named products, choose a leaf explicitly:
   ifgs = stack.interferograms.default
   alternative = stack.interferograms["corrected"]

   scene = scenes.sel(dates="2024-01-13")
   scene_list = scenes.sel(dates=["2024-01-13"])
   one_grid = ifgs.sel(looks=(5, 1))  # range, azimuth
   one_pair = one_grid.sel(pairs="20240101_20240113")
   pair_list = one_grid.sel(pairs=["20240101_20240113"])

A scalar selection drops the corresponding dimension; a list retains it,
including a list of length one. An empty list selects an empty inventory.
``group.sel(...)`` and ``group.isel(...)`` are shortcuts to the default leaf;
all other Dataset operations start from a leaf. A default leaf also returns
itself through ``.default``, so that spelling works in both cases. A data
variable named ``default`` is accessible with ``leaf["default"]``. Reacquire
the family property after publishing a named product to access the group; a
previously obtained leaf remains a snapshot. A missing default or name
raises an error. Named products can also use dot access when their names are
valid and do not collide with group methods.

Look factors are range-first: ``(5, 1)`` means five range looks and one
azimuth look. With multiple committed grids, the default interferogram Dataset
and Stack tree show a ``looks`` dimension containing the actual grid labels and
per-grid availability. ``.data_vars`` lists the scientific variables present
across those grids, including custom variables; ``.available(variable)`` reports
which pairs contain each one. The grids can have different shapes, so the
inventory has no shared ``x`` or ``y`` coordinates. Select one physical grid
before reading its native raster values, either with
``inventory.sel(looks=(5, 1)).complex`` or
``inventory.complex.sel(looks=(5, 1))``. A list of
look tuples selects an ordered inventory, not a regridded raster. Selection does
not resample, and a selected or detached view cannot expand its source support.
For cropping, select the desired grid first, then use ``isel(y=..., x=...)``.

Pairs and look values
---------------------

.. code-block:: python

   from faninsar import Look, Looks, Pair, Pairs

   pair = Pair.from_name("20240101_20240113")
   pairs = Pairs.from_names(["20240101_20240113", "20240113_20240125"])
   look = Look(5, 1)
   looks = Looks([(5, 1), (10, 2)])
   selected = ifgs.sel(looks=look, pairs=pairs)
   graph = selected.pairs
   design = graph.sbas_matrix()
   coordinate = selected.coords["pairs"]
   index = selected.xindexes["pairs"]
   assert graph is index

The selected ``.pairs`` is the bound ``Pairs`` xarray index, while
``.coords["pairs"]`` is the coordinate DataArray and ``.indexes["pairs"]``
is its pandas projection. Label and positional pair selection preserve the
requested order and multiplicity: ``ifgs.isel(pairs=[2, 0])`` returns rows 2
and 0 with their associated samples. Observation reads can repeat rows;
formation, plans and inversion require unique edges. A Pair always has the
earlier date as primary. ``Pairs(values)`` sorts by default while retaining duplicates;
``Pairs(values, sort=False)`` and ``Pairs.from_names(names)`` preserve row
order and duplicates. The legacy ``pairs.sort()`` removes duplicates.
``pairs.is_sorted`` describes the actual lexicographic
primary/secondary order, including after selection or reopening. Look list
selection preserves requested look order. Construct one look with
``Look(5, 1)`` and a collection with ``Looks([(5, 1)])``.

Standalone Pairs selection
--------------------------

Standalone ``Pairs`` selects pair rows by label or position. Both methods
always return a ``Pairs``, even for a scalar or an empty result::

   pairs = Pairs.from_names([
       "20200101_20200113", "20200113_20200125", "20200101_20200125"
   ])
   pairs.sel(pairs="20200101_20200113")
   pairs.isel(pairs=[2, 0])  # preserves requested order
   pairs.sel(dates=["20200101", "20200113"])  # only 20200101_20200113
   pairs.sel(dates=slice(None, "20200113"))  # includes January 13
   pairs.isel(dates=slice(1, 3))  # Python positional slice
   pairs.isel(dates=pairs.dates.year == 2020)

A row is retained when both acquisition dates are selected. The date axis
consists of sorted unique acquisition dates, so a single selected date
generally yields no pairs. The legacy ``pairs["20200113"]`` instead finds
rows incident to that date. When both ``pairs=`` and ``dates=`` are provided,
both selectors refer to the original axes. Their results are intersected, and
pair selection determines the output order and multiplicity.

Use ``pairs.to_xarray()`` for a detached native xarray DataArray with dimensions
``pairs`` and ``primary-secondary``, plus ``primary``, ``secondary`` and
``days`` coordinates. The ``pairs`` coordinate contains pair-name strings::

   array = pairs.to_xarray()
   print(array.coords["days"])

Publish and update named products
---------------------------------

Copy a complete scene leaf into a named product, add a qualified corrected
phase, and form an interferogram. This example uses the existing phase as a
placeholder for a correction; replace it with your own correctly supported
phase values.

.. code-block:: python

   from faninsar import VariableRole

   source = stack.scenes.default
   corrected = stack.add_scenes("corrected", source)
   corrected = corrected.add_variable(
       "phase_corrected", source.phase, role=VariableRole.CIRCULAR_PHASE
   )
   trial = corrected.form_interferograms(phase="phase_corrected", multilook=(1, 1))
   ifgs = stack.add_interferograms("corrected", trial)
   unwrapped = ifgs.unwrap(method="irls", irls_kwargs={"device": "cpu"})
   inversion = unwrapped.invert_timeseries()
   output = stack.add_timeseries("corrected", inversion.to_dataset())

A role states the physical meaning of a variable; its dtype and units must
match that role. The variable name and its role are separate:

=================== ==================== =============================
Example name        Role                 Meaning
=================== ==================== =============================
``wrapped_phase``   ``circular_phase``   Phase on a circular cycle
``unwrapped_phase`` ``linear_phase``     Phase without a fixed cycle
=================== ==================== =============================

Existing variable names remain unchanged. Wrap an external xarray DataArray
with an explicit role and optional boolean pixel support:

.. code-block:: python

   import faninsar as fi
   import xarray as xr
   from faninsar.interferograms import InSARDataArray

   raw = xr.DataArray(
       [[0.1, -0.2]], dims=("y", "x"), name="wrapped_phase",
       attrs={"units": "rad"},
   )
   support = xr.DataArray([[True, False]], dims=("y", "x"))
   phase = InSARDataArray.from_array(
       raw, role=fi.VariableRole.CIRCULAR_PHASE, support=support
   )

Omit ``support`` when no mask is available. No validity mask is invented.
An indexed product exposes its shared physical footprint as a boolean
``valid_region`` coordinate on ``(y, x)``. Read it with ``leaf.valid_region``.
It is the union of known common observation masks. Selection and cropping
select this coordinate alongside the data. Floating-point and complex values
use NaN for additional variable-specific missing samples. A valid zero remains
zero. Boolean and integer variables retain their exact dtype and use separate
support when their validity differs from the shared region. ``to_xarray()``
preserves these semantics in a native xarray object.

For detached arrays, pass ``valid_region=`` when the shared region is known,
and use ``support=`` for independent variable validity. Legacy external
``valid_mask`` references remain supported. Managed arrays and datasets expose
the shared spatial region through the ``valid_region`` coordinate.

Ordinary xarray ``assign`` constructs an in-memory or
lazy result and does not publish it. ``add_variable`` requires the complete
bound leaf. To publish a subset, first add it under a new product name, then
update that full named leaf.

Every successful publication returns a new disk-backed snapshot. Existing
handles retain their prior values and provenance; reacquire the named leaf or
use the returned handle to see the new version. Updating an obsolete snapshot
raises a conflict. Product names do not overwrite existing products.

For data too large to materialize at once, use the transaction writer and
cover every required region. Here ``template`` is an existing compatible
Dataset and ``read_block`` supplies each array region:

.. code-block:: python

   with stack.add_interferograms("external", like=template) as writer:
       for region in writer["unwrapped_phase"].regions():
           writer["unwrapped_phase"][region] = read_block("unwrapped_phase", region)
       for region in writer["valid_mask"].regions():
           writer["valid_mask"][region] = read_block("valid_mask", region)
   external = stack.interferograms["external"]

The writer's legacy ``valid_mask`` field takes explicit per-observation support
on the full observation grid. The context validates coverage before publication.
A failed or incomplete transaction leaves the previous visible version intact.
Streaming the output does not by itself bound memory used by the upstream
computation.

Standalone interferograms and time series
------------------------------------------

An external reader must explicitly return an ``InterferogramDataset`` with
qualified phase, support, labels and physical metadata. The reader and path
below are application-provided:

.. code-block:: python

   from faninsar import InterferogramDataset

   ifgs = InterferogramDataset.open(path, reader=MyReader)
   inversion = ifgs.invert_timeseries(wavelength_m=0.056)
   labeled = inversion.to_dataset()
   displacement = labeled.los_displacement  # mm, when wavelength is available

Inversion can also be called on a qualified unwrapped variable such as
``ifgs.unwrapped_corrected.invert_timeseries()``. Without the information
needed for LOS displacement, the labeled result can contain cumulative phase
instead; do not infer a displacement unit or datum. See
:doc:`/api/workflows` for the external-reader entry point.

Working with Stack products
---------------------------

- Use ``stack.scenes.default["slc"]`` when code must work both before and
  after named products are added; brackets on a group select a *named product*.
- Use ``stack.scenes.default.available()`` and
  ``stack.interferograms.default.available("unwrapped_phase")`` for
  observation availability; ``valid_region`` describes the shared physical
  pixel region. Variable-specific missing samples can further restrict it. A multi-look
  inventory retains its ``looks`` and ``pairs`` coordinates while availability
  remains metadata returned by ``available(variable)``, not a data variable.
  Select one look to access its independently gridded rasters.
- Use ``Look(5, 1)`` for one look and ``Looks([(5, 1)])`` for a collection.
  Persisted factors remain range-first.
- Open external products with ``InterferogramDataset.open(path, reader=...)``
  and analyze a leaf with ``invert_timeseries()``.
- Use explicit default/name lookup for time series and handle a missing product.
  An empty family is a group.
- Use ``.data_vars`` to inspect variables and ``.sel(dates=...)``,
  ``.sel(pairs=...)`` or ``.sel(bursts=...)`` for labeled selection.
  Select variables as ``leaf[["amplitude", "phase"]]`` before COG export.

For physical burst IDs and footprint discovery see :doc:`scene_bursts`;
for export see :doc:`cog_export`.

Interactive inspection
----------------------

Select a leaf before opening a viewer. Independent look grids can be selected
per panel in the viewer. Qualified
physical bursts are merged lazily for display using the committed layout;
select a burst first to inspect it individually:

.. code-block:: python

   burst = stack.scenes.default.sel(bursts="IW2-6731877")
   burst.plot()

Unqualified burst axes retain their individual burst selector. The
Matplotlib view offers basic navigation and can save its current figure:

.. code-block:: python

   leaf = stack.interferograms.default.sel(looks=(5, 1))
   view = leaf.plot()
   view.figure.savefig("interferogram.png")
   view.close()

``figure.savefig`` writes the displayed frame as an image; it does not write
or modify the scientific raster. The Dataset viewer returns a handle with
``figure`` and ``ax``. Managed DataArrays use the same viewer, including a
single selected 2-D raster. Supply ``ax=ax`` to draw in an existing Matplotlib
figure; closing the view leaves that figure open. The existing product-layer
``layer.plot()`` continues to return ``(figure, axes, artist)``; the new Dataset handle does not replace
that layer API. To change persistent Stack reference defaults use
``stack.set_ref_points(points, policy="common")`` or ``policy="per_image"``;
viewer policy controls are temporary overrides.

Install ``FanInSAR[explore]`` for the richer, Python-backed Panel explorer.
In a supported live notebook, display the returned object. In a terminal,
``show()`` starts a local server and opens a browser; close the handle when
finished:

.. code-block:: python

   explorer = leaf.explore(basemap=None)
   explorer.show()
   explorer.close()

The explorer is offline by default. Selecting the built-in OpenStreetMap
basemap explicitly sends tile requests that disclose the view extent and IP
address to its provider. A basemap requires a real georeferenced grid; radar
coordinates remain on a native canvas. Selecting a complex variable displays
its real (I) and imaginary (Q) components together with a shared zero-centered
scale. Select variables by their actual names and supply them in the desired
order. Each panel may select comparison coordinates independently while the
frame selector navigates observations by position:

.. code-block:: python

   import faninsar as fi

   view = stack.interferograms.default.plot(
       variables=["complex", "coherence"],
       compare_coords="looks", frame_coord="pairs", ncols=2,
   )
   assert isinstance(view, fi.DatasetPlot)
   # Choose a grid present in the selected inventory.
   selected_look = stack.interferograms.default.coords["looks"].values[-1]
   view.set_panel(0, looks=selected_look)
   view.figure.savefig("comparison.png")

The public ``fi.DatasetPlot`` also accepts a native xarray Dataset without
changing xarray's own plotting accessor. For example,
``fi.DatasetPlot(ds, compare_coords=["member", "level"], frame_coord="time")``
uses panel-local coordinate selectors and one shared frame selector.
Comparison labels must be unique; duplicate frame labels remain distinct by
position. A caller can scope the dataset with ``ds.sel(...)`` before opening
the viewer. Native variables can declare a validated scientific display role
with ``attrs["faninsar:role"]``, such as ``"circular_phase"`` with radians in
``attrs["units"]``. An undeclared floating-point variable named exactly
``wrapped_phase`` with radians is displayed as wrapped phase; this is a
display convention and does not modify the Dataset or confer scientific
capabilities. ``"linear_phase"`` describes a non-circular phase and uses a
signed scale rather than a fixed phase cycle. The historical declarations
``"phase"`` and ``"unwrapped_phase"`` remain accepted. The caller can still
choose a colormap explicitly. Preview
reads depend on the underlying reader: a reader that eagerly opens its data
cannot provide bounded end-to-end disk I/O. Reference and scale settings in a
viewer are local to that viewer. The ``FanInSAR[notebook]`` extra installs
ipympl for qualified notebook Matplotlib interactions.

In a live notebook, an interactive viewer uses its own ipympl canvas when
ipympl is installed, without changing the global Matplotlib backend. Its toolbar provides
Home, Back, Forward, Pan, Zoom and Save without requiring PyQt. The notebook
viewer has an Add variable button above the image and a Variable selector for
each panel; Remove is visible and closes a panel when more than one is present.
It is disabled when only one panel remains. Empty panels
do not read a raster until a variable is selected. Panels share observation
navigation, while Display controls set each panel's colors and scale. Panels
on the same grid share spatial navigation. Wide views scroll horizontally. When
ipympl is unavailable and ipywidgets is available, the viewer supplies controls and a PNG preview; a
headless environment without widgets produces a static figure. To use native
xarray plotting and obtain its Matplotlib artist, explicitly convert the managed
object: ``leaf["wrapped_phase"].isel(pairs=0).to_xarray().plot(ax=ax)``.
The conversion returns a new native xarray object and leaves the managed
object unchanged; backing data may be shared and remains lazy. A numeric
one-dimensional profile is shown as a labeled line with its units.

Other FanInSAR Matplotlib plots also use a figure-local notebook canvas.
They display owned figures even when the return value is assigned, and retain
their usual return types. Supplied ``ax`` objects remain owned by the caller.
Numeric profiles accept ``interactive=False`` for a static PNG. When ipympl
is unavailable, owned plots use a PNG preview. To disable local widgets for
the kernel or for one scope::

    import faninsar

    faninsar.set_options(notebook_ipympl=False)
    with faninsar.set_options(notebook_ipympl=True):
        result = pairs.plot()

For a plot returning an Axes, release the owned figure and widget resources
with ``faninsar.plotting.close_figure(ax)``. Dataset and profile controllers
provide their own ``close()`` method. Figure-local widgets leave the backend,
existing pyplot figures and other notebook cells unchanged.

Raster plots show a histogram colorbar by default. For a managed DataArray,
you can choose its initial placement and histogram count scale:

.. code-block:: python

   phase = leaf["wrapped_phase"].isel(pairs=0)
   view = phase.plot(hist_colorbar_kwargs={"location": "right", "log": True})
   view

The notebook Display controls change visibility, location, linear or log
histogram counts, and geometry independently for each logical panel; an I/Q
pair shares these settings. These controls do not change the image color scale.
Defaults are bottom, linear counts, shrink 1, fraction 0.2, pad 0.12 and
histogram fraction 0.85. Pass ``hist_colorbar=False`` to hide it initially.


An ordinary managed ``mean`` retains linear-phase and coherence roles by
default. Circular phase loses its role by default because its arithmetic mean
can differ from ``circular_mean``. Pass ``keep_attrs=True`` to retain a
compatible declared role, or ``keep_attrs=False`` to drop it. These options do
not change the numerical operation or confer scientific provenance.

The shared ``leaf.valid_region`` remains a boolean coordinate on ``(y, x)``
after a mean over observations. Its values describe the spatial union.

Other nonspatial data has no raster viewer; convert explicitly to use an
xarray plotting method.

The default preview bounds the displayed pixel count and reports whether it is
sampled. Sampling can still read every intersecting source block when no
overview is available. Use ``leaf.plot(full_resolution=True)`` or
``leaf.explore(full_resolution=True)`` to request all
pixels; this can require substantially more I/O and memory. The explorer places
Observation, Display and Figure tabs below the imagery. One tab is open
at a time; clicking it again collapses it. Observation controls include first,
previous, next and last buttons, a frame slider, and a date or pair selector.
The toolbar above the panels provides Layout and Add variable controls. Each
panel has a Variable selector and a remove button, which is enabled when more
than one panel is present. Add variable appends an empty panel without reading a
raster; select its variable to display it. Selecting a complex variable opens
its I/Q views together. Panels share the selected observation,
and panels on the same grid share spatial navigation. Static variables stay
unchanged as the observation moves. Each panel has its own histogram above a
horizontal color strip. In the Display tab, each panel groups palette filters
and reversal under Colormap, and comparison mode and limits under Scale.
The toolbar selects Horizontal or Vertical layout. Horizontal places each
legend below its image and scrolls horizontally on narrow screens; Vertical
stacks the panels with each legend to the right. Explorer ``width`` and
``height`` are CSS pixels per panel; its PNG export
scale multiplies output pixels and requires a Bokeh-compatible browser and
Selenium. The exported PNG contains the imagery and its legends without the
controls, follows the selected layout, and omits empty panels. Python callers
can use ``explorer.export_png(path, scale_factor=2)`` to write locally. Matplotlib figure size is measured in inches and export density in
DPI. New Matplotlib figures default to 300 DPI; pass ``figsize=(width, height)``
and ``dpi=...`` to set the initial output size and density. Interactive
notebook and desktop controls use a stable screen preview, while Figure settings
change the saved output and fit its proportions into the notebook preview.
A supplied ``ax`` keeps its existing figure settings.
These settings do not change source sampling. Changing colors
uses the displayed frame and does not reread the source. Wrapped phase and
coherence have fixed role-aware limits; other automatic comparison limits
remain locked per variable unless the user chooses per-frame scaling.
Discrete integer labels retain stable colors by literal ID modulo 256: colors
are reused when IDs share a slot, and the colorbar shows visible IDs where
space permits. False and True use distinct slots, and missing support remains
masked. Colorbar clipping messages indicate values outside the displayed range.

New time-series stores use one observation per physical chunk. Opening them
checks metadata for each physical chunk, so the number of chunks affects open
time. Older stores with whole-series chunks may still have to decode a whole
chunk to show one observation; creating a preview does not rewrite that store.
