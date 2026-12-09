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
days relative to the first acquisition. Notebook and text displays summarize
the available provenance and values, including missing values; their previews
are bounded by xarray display settings.
