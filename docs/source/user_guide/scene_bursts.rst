Scene burst inspection
======================

For a prepared Stack, ``stack.bursts`` provides a one-dimensional inventory of
persisted physical burst identities and their geographic source footprints.
It is independent of the scene raster and is ``None`` when no physical burst
inventory exists. Inspecting and plotting the inventory does not read raster
samples or prepare remote inputs.

.. code-block:: python

   footprints = stack.bursts
   if footprints is not None:
       print(footprints.bursts.values)
       footprints.plot()
       one = footprints.sel(bursts="IW2-6731877")
       several = footprints.sel(bursts=["IW2-6731877"])

Copy the exact label from the inventory or plot into the scene selection:

.. code-block:: python

   scenes = stack.scenes.default
   one_scene_burst = scenes.sel(dates="20200110", bursts="IW2-6731877")
   burst_list = scenes.sel(bursts=["IW2-6731877"])

A scalar drops the ``bursts`` dimension; a list retains it. ``subswath`` is
auxiliary metadata, while the opaque ``bursts`` label is the selectable
physical identity. It is not a local product tag or a per-acquisition absolute
burst integer. Missing footprint geometry remains missing and is reported by
plotting; it is not synthesized from raster bounds.

Raster selection retains its grid and does not resample. Use ``isel`` to crop
pixels and ``merge_bursts()`` only when the raster has qualified burst layout
and support. A merged result is no longer a burst raster. See
:doc:`labeled_collections` for product groups and :doc:`cog_export` for export.
