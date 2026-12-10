Stack and interferogram analysis
================================

A mission Stack produces scenes and interferograms. Analyze a selected
interferogram leaf after unwrapping:

.. code-block:: python

   from faninsar.missions import NISARStack, S1Stack
   from faninsar.timeseries import LinearModel

   s1_stack = S1Stack.from_safes(safe_paths, work_dir=work_dir)
   nisar_stack = NISARStack.from_rslc(rslc_paths, work_dir=work_dir)
   s1_stack.unwrap()
   ifgs = s1_stack.interferograms.default
   time_series = ifgs.invert_timeseries()
   nsbas_result = ifgs.invert_timeseries(model=LinearModel)

A standalone external product requires an explicit reader that returns an
``InterferogramDataset``; external layouts are not auto-detected:

.. code-block:: python

   from faninsar import InterferogramDataset

   ifgs = InterferogramDataset.open(path, reader="netcdf")
   time_series = ifgs.invert_timeseries()

The built-in ``netcdf`` reader accepts a labeled NetCDF file containing
``unwrapped_phase`` on ``(pairs, y, x)`` and a boolean ``valid_region``
coordinate aligned to any subset of those dimensions. It also accepts the
legacy boolean ``valid_mask`` on the full phase grid. If both are present,
``valid_region`` supplies shared support unless a variable explicitly
references another support coordinate. The phase
must declare ``units="rad"`` and ``faninsar:role="linear_phase"`` (the legacy
role ``"unwrapped_phase"`` is also accepted). Signed
LOS requires its ``faninsar:phase_convention`` attribute to be
``primary_minus_secondary``; without this declaration only phase inversion is
available. Optional ``faninsar:source_version``, ``faninsar:source_uri`` and
``faninsar:spatial_reference`` variable attributes carry external provenance.
Other layouts require a reader implementing ``read(path)`` that returns an
``InterferogramDataset``. Readers can be registered on
``InterferogramDataset.readers`` or supplied through an isolated registry.

Open a Stack with its mission class to access its stored products, or use an
explicit external reader. Select pairs on the leaf before analysis.

``faninsar.stack.Stack`` is the developer extension contract; it is not a root
constructor. ``Interferogram`` is available from ``faninsar.interferograms`` and
``TimeSeries`` from ``faninsar.timeseries``.

Reference points
----------------

Configure geographic reference points once on the Stack. Stack production
inversion subtracts each pair's valid-point arithmetic mean from a copy;
leaf inversion records source reference information but does not apply Stack
reference points automatically. In Stack production, plots of
unwrapped phase and displacement do the same for display. Original rasters are
unchanged. The mean does not independently align unwrap components.

::

   from faninsar.data.query import Points

   stack.set_ref_points(Points([[100.12, 31.45], [100.18, 31.50]]))
   time_series = stack.invert_timeseries()
   stack.interferograms.default.sel(pairs="20240101_20240113").unwrapped_phase.plot()

   stack.set_ref_points(None)

See :doc:`/user_guide/reference_points`.

API
---

.. autosummary::
   :toctree: generated/

   faninsar.InterferogramDataset
   faninsar.missions.S1Stack
   faninsar.missions.NISARStack
   faninsar.interferograms.Interferogram
   faninsar.timeseries.TimeSeries
