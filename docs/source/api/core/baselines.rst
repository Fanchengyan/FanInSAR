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
are read-only; an unknown field is ``None``. Binding a pair selection retains
the original reference date, even when that acquisition is outside the
selected pairs. Values missing from a selection remain ``NaN``.

Stack interferogram baselines represent signed perpendicular distance in
metres relative to the Stack reference. NISAR GUNW temporal baselines represent
days relative to the first acquisition. The notebook display uses the familiar
DataArray layout: a ``baseline(dates)`` array, date coordinates and index,
and provenance attributes. Its array section includes a graph of finite
acquisition values and, when bound, the corresponding pair connections.
Pair details and array previews respect xarray display settings. The plain-text
display contains values and metadata without the graph.
