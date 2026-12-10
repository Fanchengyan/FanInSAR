.. _baseline:

=========
Baselines
=========

.. autoclass:: faninsar.Baselines
   :members:
   :undoc-members:
   :member-order: bysource
   :show-inheritance:

Provenance and display
----------------------

A ``Baselines`` object can carry optional ``kind``, ``units``, and
``reference_date`` metadata alongside its acquisition values. These attributes
are read-only; an unknown field is ``None``. Selecting pairs retains
the original reference date, even when that acquisition is outside the
selected pairs. Values missing from a selection remain ``NaN``.

Stack interferogram baselines represent signed perpendicular distance in
metres relative to the Stack reference. NISAR GUNW temporal baselines represent
days relative to the first acquisition. Select acquisitions with ``baselines.sel(dates=...)`` or pairs with
``baselines.sel(pairs=...)``; ``isel`` selects by position. Pair selection
preserves the measured values and the original reference date. Date selection
retains only pairs whose endpoints remain selected.

The notebook display summarizes the minimum and maximum values and the
reference date and value beside the acquisition graph. Expand ``Values`` to
inspect a bounded preview of date and value pairs. The coordinates and
attributes follow below. The header reports both the date and pair counts;
an unbound pair coordinate is ``None``, while a bound empty selection has a
zero-length ``pairs`` dimension. Kind and units appear as attributes. For at
most 500 dates, the graph shows finite observations and bound edges between
consecutive distinct acquisition dates. Larger selections omit the graph.
The plain-text display contains the coordinates and values without a graph.
