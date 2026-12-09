"""Figure-local notebook canvas creation, publication, and cleanup."""

from __future__ import annotations

import io
import sys
from contextvars import ContextVar
from functools import wraps
from threading import RLock, get_ident
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

from faninsar._options import notebook_ipympl_enabled
from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_P = ParamSpec("_P")
_R = TypeVar("_R")
_owned: ContextVar[list[Figure] | None] = ContextVar(
    "faninsar_plot_figures", default=None
)
_import_lock = RLock()
logger = setup_logger(__name__)


def in_notebook() -> bool:
    """Return whether the current process has a live IPython kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    return getattr(get_ipython(), "kernel", None) is not None


def ipympl_manager(figure: Figure) -> Any:
    """Attach an unregistered ipympl manager without changing the backend."""
    import matplotlib as mpl

    with _import_lock:
        if "ipympl" in sys.modules:
            from ipympl.backend_nbagg import Canvas, FigureManager
        else:
            original_use = mpl.use
            importing_thread = get_ident()

            def guarded_use(backend: Any, *args: Any, **kwargs: Any) -> Any:
                if (
                    get_ident() == importing_thread
                    and backend == "module://ipympl.backend_nbagg"
                    and sys._getframe(1).f_globals.get("__name__") == "ipympl"
                ):
                    return None
                return original_use(backend, *args, **kwargs)

            try:
                mpl.use = guarded_use
                from ipympl.backend_nbagg import Canvas, FigureManager
            finally:
                mpl.use = original_use
    canvas = Canvas(figure)
    try:
        manager = FigureManager(canvas, 0)
    except BaseException:
        layout = canvas._trait_values.get("layout")
        canvas.close()
        if layout is not None:
            layout.close()
        raise
    manager._faninsar_owned_layouts = tuple(
        layout
        for widget in (canvas, manager.toolbar)
        if (layout := widget._trait_values.get("layout")) is not None
    )
    return manager


def close_ipympl_manager(manager: Any) -> None:
    """Release a local manager and its originally owned widget layouts."""
    if getattr(manager, "_faninsar_closed", False):
        return
    manager._faninsar_closed = True
    manager.toolbar.close()
    manager.destroy()
    for layout in getattr(manager, "_faninsar_owned_layouts", ()):
        layout.close()
    manager._faninsar_owned_layouts = ()


def new_figure(
    *, figsize: Any = None, dpi: float | None = None, **figure_kwargs: Any
) -> Figure:
    """Create an owned figure using a local canvas in a live notebook.

    Returns
    -------
    matplotlib.figure.Figure
        A local notebook figure or an ordinary pyplot figure elsewhere.

    """
    if not in_notebook() or not notebook_ipympl_enabled():
        import matplotlib.pyplot as plt

        return plt.figure(figsize=figsize, dpi=dpi, **figure_kwargs)
    from matplotlib.figure import Figure

    figure = Figure(figsize=figsize, dpi=dpi, **figure_kwargs)
    figure._faninsar_local_figure = True
    try:
        try:
            manager = ipympl_manager(figure)
        except ImportError:
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            FigureCanvasAgg(figure)
        else:
            figure._faninsar_canvas_manager = manager
            figure.canvas.mpl_connect(
                "close_event", lambda _event: close_figure(figure)
            )
    except BaseException:
        figure.clear()
        raise
    # Matplotlib captures _original_dpi on canvas creation and otherwise keeps
    # using that stale value for savefig(dpi="figure") after set_dpi().
    # Track explicit user changes on this owned figure only; backend HiDPI
    # changes call _set_dpi directly and therefore leave the export DPI alone.
    set_dpi = figure.set_dpi

    def set_export_dpi(val: float) -> None:
        try:
            numeric_dpi = float(val)
        except (TypeError, ValueError):
            logger.exception("Invalid figure DPI: %r", val)
            raise
        set_dpi(numeric_dpi * figure.canvas.device_pixel_ratio)
        figure._original_dpi = numeric_dpi

    figure.set_dpi = set_export_dpi
    if getattr(figure, "_faninsar_canvas_manager", None) is not None:
        figure.canvas.layout.width = "100%"
        figure.canvas.layout.max_width = "100%"
        figure.canvas.layout.max_height = "700px"
        figure.canvas.layout.overflow = "auto"
    figures = _owned.get()
    if figures is not None:
        figures.append(figure)
    return figure


def new_static_figure(*, figsize: Any = None, dpi: float | None = None) -> Figure:
    """Create an unregistered Agg figure for a static notebook preview."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=figsize, dpi=dpi)
    figure._faninsar_local_figure = True
    FigureCanvasAgg(figure)
    figures = _owned.get()
    if figures is not None:
        figures.append(figure)
    return figure


def close_figure(figure: Figure | Axes) -> None:
    """Close an owned figure, accepting a Figure or one of its Axes.

    Parameters
    ----------
    figure : matplotlib.figure.Figure or matplotlib.axes.Axes
        The figure, or an axes returned by a FanInSAR plot. Its widget manager
        and toolbar are also closed.

    """
    from matplotlib.axes import Axes

    if isinstance(figure, Axes):
        figure = figure.get_figure(root=True)
    manager = getattr(figure, "_faninsar_canvas_manager", None)
    if manager is not None:
        figure._faninsar_canvas_manager = None
        close_ipympl_manager(manager)
        figure.clear()
    elif getattr(figure, "_faninsar_local_figure", False):
        figure.clear()
    elif "matplotlib.pyplot" in sys.modules:
        import matplotlib.pyplot as plt

        plt.close(figure)
    else:
        figure.clear()


def _publish(figure: Figure) -> None:
    from IPython.display import Image, display

    if getattr(figure, "_faninsar_canvas_manager", None) is not None:
        display(figure.canvas)
    else:
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png")
        display(Image(data=buffer.getvalue()))


def notebook_plot(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Publish newly owned notebook figures once per outer plotting call."""

    @wraps(function)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        if _owned.get() is not None:
            return function(*args, **kwargs)
        figures: list[Figure] = []
        token = _owned.set(figures)
        try:
            result = function(*args, **kwargs)
            for figure in figures:
                _publish(figure)
        except BaseException:
            for figure in figures:
                close_figure(figure)
            raise
        finally:
            _owned.reset(token)
        return result

    return wrapper
