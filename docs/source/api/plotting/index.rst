==================
``faninsar.plotting``
==================

.. currentmodule:: faninsar.plotting

HistColorbar
============

.. autosummary::
   :toctree: generated/

   HistColorbar
   BokehHistColorbar
   Figure.hist_colorbar

Bokeh standalone histogram
==========================

Install the optional ``explore`` extra to use Bokeh. A standalone histogram
accepts an array and can be displayed directly::

   import numpy as np
   from bokeh.io import show
   from faninsar.plotting import BokehHistColorbar

   legend = BokehHistColorbar(np.random.default_rng(0).normal(size=1000))
   show(legend.figure)

Pass ``cmap="SCM:batlow"`` to choose a qualified FanInSAR colormap. Call
``legend.update(values, valid_mask=mask, low=-2, high=2)`` to reuse the
figure with supported values and explicit limits. Values outside those limits
are counted in the endpoint bins. ``clipped_low=True`` or
``clipped_high=True`` marks the corresponding endpoint. For categorical IDs,
use ``categorical=True``; IDs sharing a color slot remain separate bars and
their literal ID and count are available on hover.

Formatters
==========



.. autosummary::
   :toctree: generated/

   PiFormatter
   PiLocator
   AutoPiLocator
   setup_phase_axis

Colormaps
---------

.. autosummary::
   :toctree: generated/

   faninsar.plotting.cmaps
   faninsar.plotting.create_discrete_colormap
