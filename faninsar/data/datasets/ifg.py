"""Module for base classes of interferogram and coherence datasets."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import rasterio
import xarray as xr
from rasterio.enums import Resampling
from tqdm import tqdm

from faninsar.core import Pairs
from faninsar.data.query import BoundingBox, GeoQuery, Points
from faninsar.logging import reject, setup_logger
from faninsar.processing.errors import InvalidProcessingStateError

from . import PairDataset, RasterDataset
from .aps import ApsPairs

if TYPE_CHECKING:
    from collections.abc import Iterable
    from os import PathLike

    from pyproj.crs import CRS

    from faninsar.core import Baselines, PhaseDeformationConverter
    from faninsar.data.datasets.gacos import GACOS

logger = setup_logger(__name__)


@dataclass(frozen=True, slots=True)
class StackInterferogramDataset:
    """Internal array view of one committed Stack IFG product.

    This narrow Stack seam is intentionally separate from the path-discovery
    :class:`faninsar.IFGDataset`.  All five named Stack layers are obtained
    through the artifact store read seam: the persisted ``complex_ifg`` is
    loaded once, ``wrapped_phase`` and ``amplitude`` are derived from it as
    ``angle`` and ``abs``, and payload digests are not recomputed during a
    normal read.

    Attributes
    ----------
    complex_ifg : numpy.ndarray
        Complex wrapped interferogram samples.
    coherence : numpy.ndarray or None
        Optional dimensionless coherence values, normally in ``[0, 1]``.
        A missing persisted layer remains ``None``; it does not remove phase
        support or cause the Dataset to synthesize a coherence raster.
    wrapped_phase : numpy.ndarray
        Wrapped phase in radians, derived as ``angle(complex_ifg)``.
    amplitude : numpy.ndarray
        IFG amplitude in the same raster grid, derived as ``abs(complex_ifg)``.
    valid_mask : numpy.ndarray
        Boolean authoritative support mask.

    Notes
    -----
    All rasters use ``(azimuth, range)`` order and are eagerly loaded as NumPy
    arrays. ``wrapped_phase`` is in radians; coherence is dimensionless and
    expected in ``[0, 1]``; amplitude and complex IFG use the product's native
    normalized units. ``wrapped_phase`` and ``amplitude`` are virtual layers
    and never materialize their own stores; samples where a persisted
    ``valid_mask`` is False are NaN in both derived layers. When no
    ``valid_mask.zarr`` is persisted, the mask is derived from finite values
    as a narrow read-only fallback; a persisted ``valid_mask.zarr`` takes
    precedence.

    """

    complex: np.ndarray
    coherence: np.ndarray | None
    wrapped_phase: np.ndarray
    amplitude: np.ndarray
    valid_mask: np.ndarray

    @classmethod
    def from_product(cls, store: object) -> StackInterferogramDataset:
        """Read the named layers of a committed IFG product.

        Reading delegates to the artifact store read seam: the canonical
        ``complex_ifg`` is loaded once, ``wrapped_phase`` and ``amplitude``
        are derived from it as ``angle`` and ``abs``, and a persisted
        ``valid_mask`` is authoritative.

        Parameters
        ----------
        store : InterferogramArtifactStore
            Opened store whose ``root`` is the product directory.

        Returns
        -------
        StackInterferogramDataset
            Eager arrays in ``(azimuth, range)`` order.

        Raises
        ------
        TypeError
            If ``store`` is not an opened artifact store.
        ValueError
            If a named layer is missing, malformed, has the wrong dtype, or
            layer shapes do not agree. A persisted ``valid_mask`` must be
            boolean and match the common ``(azimuth, range)`` shape.

        """
        product_root = getattr(store, "root", None)
        read = getattr(store, "read", None)
        if not isinstance(product_root, Path) or not callable(read):
            message = "Stack IFG Dataset requires an opened artifact store"
            reject(message, TypeError)
        try:
            artifact = read()
        except InvalidProcessingStateError as error:
            message = (
                f"Stack IFG Dataset layers cannot be read: {error} "
                f"(product root: {product_root})"
            )
            reject(message, ValueError, cause=error)

        complex_ifg = artifact.complex
        coherence = artifact.coherence
        wrapped_phase = artifact.wrapped_phase
        amplitude = artifact.amplitude
        if artifact.valid_mask is not None:
            valid_mask = np.asarray(artifact.valid_mask, dtype=bool)
        else:
            valid_mask = (
                np.isfinite(complex_ifg)
                & np.isfinite(wrapped_phase)
                & np.isfinite(amplitude)
            )
            if coherence is not None:
                valid_mask &= np.isfinite(coherence)
        return cls(
            complex=complex_ifg,
            coherence=coherence,
            wrapped_phase=wrapped_phase,
            amplitude=amplitude,
            valid_mask=np.asarray(valid_mask, dtype=bool),
        )


class CoherenceDataset(PairDataset):
    """A base class for coherence datasets."""

    _range: tuple[float, float]

    @property
    def range(self) -> tuple[float, float]:
        """Return the range of the coherence."""
        return self._range

    def scale_range(self, arr: np.ndarray) -> np.ndarray:
        """Scale the coherence array to the range of [0, 1]."""
        if self.range[0] != 0 or self.range[1] != 1:
            arr = (arr - self.range[0]) / (self.range[1] - self.range[0])
        return arr

    def trim_extreme(
        self,
        arr: np.ndarray,
        val_range: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Trim the extreme values of the coherence array.

        Parameters
        ----------
        arr : np.ndarray
            coherence array to be trimmed.
        val_range : tuple[float, float], optional
            value range to clip the array. If None, the range of the dataset will
            be used. Default is None.

        """
        if val_range is None:
            val_range = self.range
        return np.clip(arr, val_range[0], val_range[1])

    def get_mean_coh(
        self,
        pairs: Pairs | None = None,
        roi: BoundingBox | None = None,
    ) -> np.ndarray:
        """Calculate the mean coherence for given region of interest.

        Parameters
        ----------
        pairs : Pairs, optional
            pairs to calculate the mean coherence. If None, all pairs will be used.
        roi : BoundingBox, optional
            region of interest to calculate the mean coherence. If None, the roi
            of the dataset will be used.

        Returns
        -------
        mean_coh : np.ndarray
            mean coherence array with values in the interval of [0, 1].

        """
        if roi is None:
            roi = self.roi

        profile = self.get_profile(roi)
        width, height = profile["width"], profile["height"]

        # get files
        m = self.valid
        if pairs is not None:
            m &= self.pairs.where(pairs, return_type="mask")
        files_coh_used = self.files.paths[m]

        coh_sum = np.zeros((height, width))
        count = np.zeros((height, width))
        for index, _ in tqdm(files_coh_used.items(), total=len(files_coh_used)):
            coh_data = self.boxes_query(roi, index).data
            count += np.where(coh_data.mask, 0, 1)
            coh_sum += np.where(coh_data.mask, 0, coh_data.data)

        coh_mean = coh_sum / count
        coh_mean = np.where(count == 0, np.nan, coh_mean)  # mask the no-data

        return self.scale_range(coh_mean)


class IFGDataset(PairDataset):
    """Discover and sample paired unwrapped-phase and coherence rasters.

    .. Note::
        1. Only the pairs that **both unwrapped interferograms and coherence files
        are valid will be used**.

        2. The unwrapped interferograms are used to initialize this dataset.
        The ``coherence``, ``dem``, and ``mask`` files can be accessed as attributes
        :attr:`coh_dataset`, :attr:`dem_dataset`, and :attr:`mask_dataset` respectively.
    """

    #: pattern used to find interferogram files.
    pattern_unw = "*"
    #: pattern used to find coherence files.
    pattern_coh = "*"
    #: pattern used to find line-of-sight angle files. ``None`` skips auto-attach.
    pattern_los: str | None = None
    #: value range of coherence.
    coh_range: tuple[float, float] = (0, 1)
    #: default angle type for :meth:`load_los_ratio`.
    los_angle_type: Literal["incidence", "look"] = "look"
    #: class used to build the coherence dataset. Subclasses whose coherence
    #: products need a different reader (e.g. HDF5 subdatasets) override this.
    _coh_dataset_cls: type[CoherenceDataset] = CoherenceDataset

    _ds_coh: CoherenceDataset
    _ds_dem: RasterDataset | None = None
    _ds_mask: RasterDataset | None = None
    _ds_aps: RasterDataset | None = None
    _ds_los: RasterDataset | None = None
    _ds_gacos: GACOS | None = None

    def __init__(
        self,
        root_dir: str | PathLike = "data",
        paths_unw: Iterable[PathLike] | None = None,
        paths_coh: Iterable[PathLike] | None = None,
        crs: CRS | None = None,
        res: float | tuple[float, float] | None = None,
        dtype: np.dtype | None = None,
        nodata: float | None = None,
        roi: BoundingBox | None = None,
        bands_unw: Iterable[str] | None = None,
        bands_coh: Iterable[str] | None = None,
        cache: bool = True,
        resampling: Resampling = Resampling.nearest,
        fill_nodata: bool = False,
        verbose: bool = True,
        keep_common: bool = True,
        chunks: dict[str, int] | int | Literal["auto"] | None = None,
        reindex: bool = False,
    ) -> None:
        """Initialize a new IFGDataset instance.

        Parameters
        ----------
        root_dir: str or PathLike
            root_dir directory where dataset can be found.
        paths_unw: list of str, optional
            list of unwrapped interferogram file paths to use instead of searching
            for files in ``root_dir``. If None, files will be searched for in
            ``root_dir``.
        paths_coh: list of str, optional
            list of coherence file paths to use instead of searching for files in
            ``root_dir``. If None, files will be searched for in ``root_dir``.
        crs: CRS, optional
            the output coordinate reference system term:`(CRS)` of the dataset.
            If None, the CRS of the first file found will be used.
        res: float, optional
            resolution of the output dataset in units of CRS. If None, the resolution
            of the first file found will be used.
        dtype: numpy.dtype, optional
            data type of the output dataset. If None, the data type of the first
            file found will be used.
        nodata: float or int, optional
            no data value of the output dataset. If None, the no data value of the
            first file found will be used. This parameter is useful when the no
            data value is not stored in the file.
        roi: BoundingBox, optional
            region of interest to load from the dataset. If None, the union of all
            files bounds in the dataset will be used.
        bands_unw: list of str, optional
            names of bands to return (defaults to all bands) for unwrapped
            interferograms.
        bands_coh: list of str, optional
            names of bands to return (defaults to all bands) for coherence.
        cache: bool, optional
            if True, cache file handle to speed up repeated sampling
        resampling: Resampling, optional
            Resampling algorithm used when reading input files.
            Default: `Resampling.nearest`.
        fill_nodata : bool, optional
            Whether to fill holes in the queried data by interpolating them using
            inverse distance weighting method provided by the
            :func:`rasterio.fill.fillnodata`. Default: False.

            .. note::
                This parameter is only used when sampling data using bounding
                boxes or polygons queries, and will not work for points queries.
        verbose: bool, optional, default: True
            if True, print verbose output.
        keep_common: bool, optional, default: True
            Only used when the number of interferograms and coherence files are
            not equal. If True, keep the common pairs of interferograms and
            coherence files and raise a warning. If False, raise an error.
        chunks : dict[str, int] | int | Literal["auto"] | None, optional
            Chunk sizes for dask arrays. Controls lazy vs eager loading:
            - ``None`` (default): Load data eagerly into memory.
            - ``"auto"`` or ``{}``: Lazy loading with auto-detected block size.
            - ``int``: Lazy loading with same chunk size for y and x.
            - ``dict``: Lazy loading with specified y and x chunk sizes.
            Example: chunks={'y': 512, 'x': 512} or chunks=512 or chunks="auto".
        reindex : bool, optional
            If True, ignore any existing ``faninsar.manifest.json`` entry and
            rescan all files, rewriting the entries. If False (default), reuse
            previously written manifest entries when they are present.

        """
        root_dir = Path(root_dir)
        self.root_dir = root_dir
        self.cache = cache
        self.resampling = resampling
        self.verbose = verbose
        self._reindex = reindex

        if paths_unw is None:
            paths_unw = sorted(set(root_dir.rglob(self.pattern_unw)))
        if paths_coh is None:
            paths_coh = sorted(set(root_dir.rglob(self.pattern_coh)))

        paths_unw = np.array([Path(i) for i in paths_unw], dtype=object)
        paths_coh = np.array([Path(i) for i in paths_coh], dtype=object)

        # Pairs: ensure there are no duplicate pairs
        # remove duplicate pairs
        paths_unw, pairs_unw = self._deduplicate_pairs(
            paths_unw,
            "unwrapped interferograms",
        )
        paths_coh, pairs_coh = self._deduplicate_pairs(paths_coh, "coherence files")

        # different number of interferograms and coherence files
        if len(paths_unw) != len(paths_coh):
            mismatch_info = (
                f"Number of interferogram files ({len(paths_unw)}) does not match "
                f"number of coherence files ({len(paths_coh)})."
            )
            if not keep_common:
                raise ValueError(mismatch_info)

            mismatch_info += " Only common pairs will be used."
            warnings.warn(mismatch_info, stacklevel=2)
            # keep paths only with the common pairs
            pairs = pairs_unw.intersect(pairs_coh)
            paths_unw = paths_unw[pairs_unw.where(pairs)]
            paths_coh = paths_coh[pairs_coh.where(pairs)]

        super().__init__(
            root_dir=root_dir,
            paths=paths_unw,
            crs=crs,
            res=res,
            dtype=dtype,
            nodata=nodata,
            roi=roi,
            bands=bands_unw,
            cache=cache,
            resampling=resampling,
            fill_nodata=fill_nodata,
            verbose=verbose,
            ds_name="Interferogram",
            chunks=chunks,
            reindex=reindex,
        )

        self._ds_coh = self._coh_dataset_cls(
            root_dir=root_dir,
            paths=paths_coh,
            crs=self.crs,
            res=self.res,
            dtype=self.dtype,
            nodata=self.nodata,
            roi=self.roi,
            bands=bands_coh,
            cache=cache,
            resampling=resampling,
            fill_nodata=fill_nodata,
            verbose=verbose,
            ds_name="Coherence",
            chunks=chunks,
            pair_parser=self.parse_pairs,
            reindex=reindex,
        )
        self._ds_coh._range = self.coh_range

        _valid = self._valid & self._ds_coh.valid

        # remove invalid files for unw and coh
        self._files = self._files[_valid]
        self._valid = self._valid[_valid]
        self._ds_coh._files = self._ds_coh._files[_valid]
        self._ds_coh._valid = self._ds_coh._valid[_valid]

        # remove invalid pairs and refresh metadata
        self._assign_pairs_from_paths()

        self._ds_coh._assign_pairs_from_paths()
        self._ds_los = None
        self._ds_gacos = None
        self._attach_los_dataset()

    def _deduplicate_pairs(
        self, paths: np.ndarray, dataset_name: str
    ) -> tuple[np.ndarray, Pairs]:
        """Remove duplicate pairs from the list of paths."""
        pairs = self.parse_pairs(paths)
        _, index = pairs.sort(inplace=False)
        if len(index) < len(paths):
            deduplicated = "".join(
                [f"\n\t{i.parent.stem}" for i in set(paths) - set(paths[index])],
            )
            warnings.warn(
                f"Duplicate pairs found in dataset {dataset_name}, "
                "keeping only the first occurrence"
                f"\nDeduplicate pairs: {deduplicated}",
                stacklevel=2,
            )
        return paths[index], pairs

    def parse_baselines(self, pairs: Pairs | None) -> Baselines:
        """Parse the baseline of the interferogram for given pairs.

        Parameters
        ----------
        pairs : Pairs
            The pairs which the baseline will be parsed. Default is None, which
            means all pairs will be parsed.

        """
        msg = "parse_baseline method must be implemented in subclass"
        raise NotImplementedError(msg)

    @classmethod
    def parse_pairs(cls, paths: Iterable[str | PathLike]) -> Pairs:
        """Parse interferometric pair dates from filenames or pair directories.

        Automatically detects the following date pair formats:

        - ``YYYYMMDD``:
          e.g. ``S1A_IW_20200314_20200326_unw_phase.tif``
        - ``YYYYMMDDTHHMMSS``:
          e.g. ``S1A_IW_20200314T170000_20200326T170000_unw.tif``
        - ``YYYY-MM-DD``:
          e.g. ``S1A_IW_2020-03-14_2020-03-26_unw_phase.tif``
        - ``YYYYMMDDTHHMMSS.sss``:
          e.g. ``S1A_IW_20200314T170000.000_20200326T170000.000.tif``

        If the filename has no date pair, an immediate parent directory named
        ``YYYYMMDD_YYYYMMDD`` is also accepted. Extracted dates are normalized
        to ``YYYYMMDD_YYYYMMDD`` pair names.
        """
        _date_pair_re = re.compile(
            r"(\d{4})-?(\d{2})-?(\d{2})(?:T\d[\d.:]*)?"
            r"[-_ ]"
            r"(\d{4})-?(\d{2})-?(\d{2})(?:T\d[\d.:]*)?"
        )
        pair_names = []
        for path in map(Path, paths):
            name = path.name
            match = _date_pair_re.search(name)
            if match is None:
                match = _date_pair_re.fullmatch(path.parent.name)
            if match:
                d1 = f"{match.group(1)}{match.group(2)}{match.group(3)}"
                d2 = f"{match.group(4)}{match.group(5)}{match.group(6)}"
                pair_names.append(f"{d1}_{d2}")
            else:
                msg = (
                    f"Cannot parse pair dates from filename: {name}. "
                    "Expected a filename or pair directory containing two dates in "
                    "YYYYMMDD, YYYYMMDDTHHMMSS, YYYY-MM-DD, or "
                    "YYYYMMDDTHHMMSS.sss format."
                )
                reject(msg, ValueError)
        return Pairs.from_names(pair_names)

    @property
    def coh_dataset(self) -> CoherenceDataset:
        """Return the coherence dataset."""
        return self._ds_coh

    @property
    def aps_dataset(self) -> RasterDataset | None:
        """Return the aps (Atmospheric Phase Screen) dataset.

        If None, no aps data is used.
        """
        return self._ds_aps

    @property
    def los_dataset(self) -> RasterDataset | None:
        """Return the theta dataset. If None, no theta data is used."""
        return self._ds_los

    @property
    def gacos_dataset(self) -> GACOS | None:
        """Return the attached GACOS dataset. If None, no GACOS data is used."""
        return self._ds_gacos

    @property
    def gacos(self) -> GACOS | None:
        """Return the attached GACOS dataset. If None, no GACOS data is used."""
        return self._ds_gacos

    @property
    def dem_dataset(self) -> RasterDataset | None:
        """Return the DEM dataset. If None, no DEM data is used."""
        return self._ds_dem

    @property
    def mask_dataset(self) -> RasterDataset | None:
        """Return the mask dataset. If None, no Mask data is used."""
        return self._ds_mask

    def _ensure_ds_kwargs(self, kwargs: dict) -> dict:
        """Format the kwargs for creating a new RasterDataset object.

        Parameters
        ----------
        kwargs : dict
            Keyword arguments used to create a new RasterDataset object.

        Returns
        -------
        kwargs : dict
            Formatted keyword arguments.

        """
        kwargs.setdefault("crs", self.crs)
        kwargs.setdefault("res", self.res)
        kwargs.setdefault("roi", self.roi)
        kwargs.setdefault("cache", self.cache)
        kwargs.setdefault("resampling", self.resampling)
        kwargs.setdefault("verbose", self.verbose)
        kwargs.setdefault("reindex", self._reindex)
        return kwargs

    def _ensure_ds(
        self,
        dataset: RasterDataset | None,
        ds_str: str,
        ds_class: type[RasterDataset] = RasterDataset,
        **kwargs,
    ) -> RasterDataset:
        """Ensure the dataset is an instance of ds_class.

        If dataset is None, a new ``ds_class`` object will be created using
        the kwargs.
        """
        if dataset is None:
            kwargs = self._ensure_ds_kwargs(kwargs)
            dataset = ds_class(**kwargs)
        elif not isinstance(dataset, ds_class):
            msg = f"{ds_str} must be an instance of {ds_class}, got {type(dataset)}"
            raise TypeError(
                msg,
            )
        return dataset

    def set_aps_dataset(
        self,
        aps_dataset: ApsPairs | None = None,
        **kwargs: dict,
    ) -> None:
        """Set the aps dataset.

        If aps_dataset is None, a new ApsPairs object will be created using the kwargs.

        Parameters
        ----------
        aps_dataset : ApsPairs, optional
            A ApsPairs object. ApsPairs is used to remove the atmospheric phase
            screen (APS) from the unwrapped interferograms. If None, no APS data
            is used.
        **kwargs : dict, optional
            Keyword arguments used to create a new ApsPairs object if aps_dataset
            is None.

        """
        kwargs.setdefault("ds_name", "ApsPairs")
        self._ds_aps = self._ensure_ds(aps_dataset, "aps_dataset", ApsPairs, **kwargs)

    def set_gacos_dataset(
        self,
        gacos_dataset: GACOS | None = None,
        **kwargs: dict,
    ) -> None:
        """Attach a GACOS dataset, inheriting crs, res, and roi from this dataset.

        Parameters
        ----------
        gacos_dataset : GACOS, optional
            An existing GACOS dataset. If None, a new GACOS object is created
            from ``kwargs``.
        **kwargs : dict, optional
            Keyword arguments used to create a new GACOS object if
            ``gacos_dataset`` is None. ``crs``, ``res``, and ``roi`` default
            to this interferogram dataset.

        """
        from faninsar.data.datasets.gacos import GACOS

        kwargs.setdefault("ds_name", "GACOS")
        kwargs.setdefault("nodata", np.nan)
        self._ds_gacos = self._ensure_ds(
            gacos_dataset,
            "gacos_dataset",
            GACOS,
            **kwargs,
        )

    def set_los_dataset(
        self,
        los_dataset: RasterDataset | None = None,
        **kwargs: dict,
    ) -> None:
        """Set the los dataset.

        los file could be incidence angle (relative to vertical) or look
        angle (relative to horizontal, including HyP3 ``lv_theta``). This
        file is used to convert differential atmospheric phase from
        vertical to line-of-sight (LOS) direction or convert LOS
        deformation phase to vertical.

        Parameters
        ----------
        los_dataset : RasterDataset, optional
            A RasterDataset object containing the los files.
        **kwargs : dict, optional
            Keyword arguments used to create a new RasterDataset object if
            ``los_dataset`` is None.

        """
        kwargs.setdefault("ds_name", "LOS")
        self._ds_los = self._ensure_ds(los_dataset, "los_dataset", **kwargs)

    def _attach_los_dataset(self) -> None:
        """Attach LOS files found under ``root_dir`` when ``pattern_los`` is set."""
        if not self.pattern_los:
            return
        suffix = self.pattern_los.lstrip("*")
        paths = sorted(
            path
            for path in Path(self.root_dir).rglob(f"*{suffix}")
            if path.is_file() and path.name.endswith(suffix)
        )
        if not paths:
            logger.warning(
                "No LOS files matching %s found under %s; "
                "los_dataset was not attached.",
                self.pattern_los,
                self.root_dir,
            )
            return
        # A single LOS file is sufficient — every granule in one track shares
        # the same incidence angle, so keep only the first path for both the
        # manifest entry and the runtime dataset.
        self.set_los_dataset(
            root_dir=self.root_dir, paths=paths[:1], verbose=self.verbose
        )

    def set_dem_dataset(
        self,
        dem_dataset: RasterDataset | None = None,
        **kwargs: dict,
    ) -> None:
        """Set the dem dataset.

        Parameters
        ----------
        dem_dataset : RasterDataset, optional
            A RasterDataset object containing the dem file.
        **kwargs : dict, optional
            Keyword arguments used to create a new RasterDataset object if
            ``dem_dataset`` is None.

        """
        kwargs.setdefault("ds_name", "DEM")
        self._ds_dem = self._ensure_ds(dem_dataset, "dem_dataset", **kwargs)

    def set_mask_dataset(
        self,
        mask_dataset: RasterDataset | None = None,
        **kwargs,
    ) -> None:
        """Set the mask dataset."""
        kwargs.setdefault("ds_name", "Mask")
        self._ds_mask = self._ensure_ds(mask_dataset, "mask_dataset", **kwargs)

    def load_los_ratio(
        self,
        roi: BoundingBox | None = None,
        angle_type: Literal["incidence", "look"] | None = None,
    ) -> np.ndarray:
        """Load and convert los angle map to ratio map for given region of interest.

        The ratio map is used to convert differential atmospheric phase from
        vertical to line-of-sight (LOS) direction or convert LOS deformation
        phase to vertical.

        Parameters
        ----------
        roi : BoundingBox, optional
            region of interest to load. If None, the roi of the dataset will be
            used.
        angle_type : Literal['incidence', 'look'], optional
            Angle type. ``incidence`` is from vertical and uses ``cos(θ)``.
            ``look`` is from horizontal (HyP3 ``lv_theta``) and uses
            ``sin(θ)``. Default is :attr:`los_angle_type` (``"look"`` on
            HyP3 and the interferogram base class).

        """
        if self.los_dataset is None:
            return None
        if angle_type is None:
            angle_type = self.los_angle_type
        if roi is None:
            roi = self.roi if self.roi is not None else self.los_dataset.roi

        sample_theta = self.los_dataset[roi]
        arr_theta = np.asarray(sample_theta["data"], dtype=np.float64)
        arr_theta = np.squeeze(arr_theta)
        if arr_theta.ndim == 0:
            arr_theta = arr_theta.reshape(1)
        elif arr_theta.ndim > 2:
            arr_theta = arr_theta[0]
        if angle_type == "incidence":
            los_ratio = np.cos(arr_theta)
        elif angle_type == "look":
            los_ratio = np.sin(arr_theta)
        else:
            msg = f"angle_type must be 'incidence' or 'look', got {angle_type!r}"
            reject(msg, ValueError)
        return los_ratio

    def get_nan_count(
        self,
        pairs: Pairs | None = None,
        roi: BoundingBox | None = None,
    ) -> np.ndarray:
        """Calculate the number of nan values for given region of interest.

        Parameters
        ----------
        pairs : Pairs, optional
            pairs to calculate the number of nan values. If None, will calculate
            the number of nan values for all pairs.
        roi : BoundingBox, optional
            region of interest to calculate the mean coherence. If None, the roi
            of the dataset will be used.

        """
        if roi is None:
            roi = self.roi
        fill_nodata = self.fill_nodata
        self.fill_nodata = False

        # get files
        m = self.valid
        if pairs is not None:
            m &= self.pairs.where(pairs, return_type="mask")
        files = [self._load_warp_file(f) for f in self.files.paths[m]]

        # calculate the number of nan values
        nan_count = (self._file_query_bbox(roi, files[0]).squeeze(0).mask).astype(int)
        for f in tqdm(files[1:]):
            nan_count += (self._file_query_bbox(roi, f).squeeze(0).mask).astype(int)

        # reset fill_nodata to original value
        self.fill_nodata = fill_nodata

        return nan_count

    def to_netcdf(
        self,
        filename: PathLike,
        roi: BoundingBox | None = None,
        ref_points: Points | None = None,
    ) -> None:
        """Save the dataset to a netCDF file for given region of interest.

        Parameters
        ----------
        filename : str
            path to the netCDF file to save
        roi : BoundingBox, optional
            region of interest to save. If None, the roi of the dataset will be
            used.
        ref_points : Points, optional, default: None
            reference points to save. If None, will keep the original values.

        """
        if roi is None:
            roi = self.roi

        # TODO: using netcdf4 to save the data to avoid the memory issue
        profile = self.get_profile(roi)
        x, y = profile.geogrid.get_xy()

        query = GeoQuery(boxes=roi, points=ref_points)

        sample_unw = self[query]
        sample_coh = self.coh_dataset[query]

        if ref_points is None:
            unw = sample_unw.boxes.data[0]
        else:
            ref_mean = np.nanmean(sample_unw.points.data, axis=1)
            unw = sample_unw.boxes.data[0] - ref_mean[:, None, None]

        ds = xr.Dataset(
            {
                "unw": (["pair", "y", "x"], unw),
                "coh": (["pair", "y", "x"], sample_coh.boxes.data[0]),
            },
            coords={
                "pair": self.pairs.to_names(),
                "y": y,
                "x": x,
            },
        )

        ds["unw"] = ds["unw"].fis.set_spatial_ref(
            crs=self.crs,
            x_dim="x",
            y_dim="y",
        )
        ds["coh"] = ds["coh"].fis.set_spatial_ref(
            crs=self.crs,
            x_dim="x",
            y_dim="y",
        )
        ds.to_netcdf(filename)

    def to_tiffs(
        self,
        out_dir: PathLike,
        roi: BoundingBox | None = None,
        ref_points: Points | None = None,
        pairs: Pairs | None = None,
        pdc: PhaseDeformationConverter | None = None,
        los_ratio: np.ndarray | None = None,
        names_unw: list[str] | None = None,
        names_coh: list[str] | None = None,
        overwrite: bool = True,
    ) -> None:
        """Save the dataset to files for given region of interest.

        Parameters
        ----------
        out_dir : str
            path to the directory to save the files
        roi : BoundingBox, optional
            region of interest to save. If None, the roi of the dataset will be
            used.
        ref_points : Points, optional, default: None
            reference points to save. If None, will keep the original values.
        pairs : Pairs, optional
            pairs to save. If None, will save all pairs.
        pdc : PhaseDeformationConverter, optional
            PhaseDeformationConverter object used to convert the phase to
            deformation. If None, will save the phase.
        los_ratio : np.ndarray, optional
            los angle ratio map used to convert deformation from line-of-sight
            (LOS) direction to vertical. You can use the method :meth:`load_los_ratio`
            to load the los angle ratio map. If None, will save the LOS deformation.
        names_unw : list of str, optional
            names of the unwrapped interferograms to save. If None, original names
            files to save. If None, original names will be used.
            If pairs is not None, names should be with the same length as pairs.
        names_coh : list of str, optional
            names of the files to save. If None, original names will be used.
            If pairs is not None, names should be with the same length as pairs.
        overwrite : bool, optional
            if True, overwrite the existing files. Default is True.

        """
        out_dir = Path(out_dir)
        if roi is None:
            roi = self.roi

        profile = self.get_profile(roi)
        profile["count"] = 1

        if pairs is None:
            pairs = self.pairs

        m_pairs = self.pairs.where(pairs, return_type="mask")
        files_unw = self.files.paths[m_pairs].values
        files_coh = self._ds_coh.files.paths[m_pairs].values

        if self.verbose:
            files_unw = tqdm(files_unw, desc="Saving unwrapped interferograms")
        for i, f_unw in enumerate(files_unw):
            if names_unw is None:
                out_file = out_dir / Path(f_unw).name
            else:
                out_file = out_dir / names_unw[i]

            if out_file.exists() and not overwrite:
                msg = f"File {out_file} exists, skip"
                logger.info(msg)
                continue

            src = self._load_warp_file(f_unw)
            dest_arr = self._file_query_bbox(roi, src).squeeze(0)

            if ref_points is not None:
                ref_val = (self._points_query(ref_points, src)).mean()
                dest_arr = dest_arr - ref_val
            if pdc is not None:
                dest_arr = pdc.phase2deformation(dest_arr)
            if los_ratio is not None:
                dest_arr = dest_arr / los_ratio

            with rasterio.open(out_file, "w", **profile) as dst:
                dst.write(dest_arr, 1)

        if self.verbose:
            files_coh = tqdm(files_coh, desc="Saving coherence files")
        for i, f_coh in enumerate(files_coh):
            if names_coh is None:
                out_file = out_dir / Path(f_coh).name
            else:
                out_file = out_dir / names_coh[i]

            if out_file.exists() and not overwrite:
                msg = f"File {out_file} exists, skip"
                logger.info(msg)
                continue

            src = self._load_warp_file(f_coh)
            dest_arr = self._file_query_bbox(roi, src).squeeze(0)

            with rasterio.open(out_file, "w", **profile) as dst:
                dst.write(dest_arr, 1)


class HierarchicalIFGDataset(IFGDataset):
    """A base class for hierarchical interferogram datasets.

    Hierarchical dataset is a dataset that contains multiple sub-datasets,
    like h5 and nc files.
    """

    #: pattern used to find files containing sub-datasets in the root directory
    pattern_files = "*"

    #: file type of the dataset, one of ['nc', 'h5']
    file_type: Literal["nc", "h5"] = "nc"

    #: group name of the unwrapped interferogram
    group_unw = "/science/grids/data/unwrappedPhase"
    #: group name of the coherence
    group_coh = "/science/grids/data/coherence"
    #: value range of coherence.
    coh_range: tuple[float, float] | None = [0, 1]

    _ds_coh: CoherenceDataset
    _ds_dem: RasterDataset | None = None
    _ds_mask: RasterDataset | None = None
    _ds_aps: RasterDataset | None = None

    def __init__(
        self,
        root_dir: str = "data",
        paths_unw: Iterable[PathLike] | None = None,
        paths_coh: Iterable[PathLike] | None = None,
        crs: CRS | None = None,
        res: float | tuple[float, float] | None = None,
        dtype: np.dtype | None = None,
        nodata: float | None = None,
        roi: BoundingBox | None = None,
        bands_unw: Iterable[str] | None = None,
        bands_coh: Iterable[str] | None = None,
        cache: bool = True,
        resampling: Resampling = Resampling.nearest,
        fill_nodata: bool = False,
        verbose: bool = True,
        keep_common: bool = True,
        chunks: dict[str, int] | int | Literal["auto"] | None = None,
        reindex: bool = False,
    ) -> None:
        """Initialize a new IFGDataset instance.

        Parameters
        ----------
        root_dir: str
            root_dir directory where dataset can be found.
        paths_unw: list of str, optional
            list of unwrapped interferogram file paths to use instead of searching
            for files in ``root_dir``. If None, files will be searched for in
            ``root_dir``.
        paths_coh: list of str, optional
            list of coherence file paths to use instead of searching for files in
            ``root_dir``. If None, files will be searched for in ``root_dir``.
        crs: CRS, optional
            the output coordinate reference system term:`(CRS)` of the dataset.
            If None, the CRS of the first file found will be used.
        res: float, optional
            resolution of the output dataset in units of CRS. If None, the resolution
            of the first file found will be used.
        dtype: numpy.dtype, optional
            data type of the output dataset. If None, the data type of the first
            file found will be used.
        nodata: float or int, optional
            no data value of the output dataset. If None, the no data value of the
            first file found will be used. This parameter is useful when the no
            data value is not stored in the file.
        roi: BoundingBox, optional
            region of interest to load from the dataset. If None, the union of all
            files bounds in the dataset will be used.
        bands_unw: list of str, optional
            names of bands to return (defaults to all bands) for unwrapped
            interferograms.
        bands_coh: list of str, optional
            names of bands to return (defaults to all bands) for coherence.
        cache: bool, optional
            if True, cache file handle to speed up repeated sampling
        resampling: Resampling, optional
            Resampling algorithm used when reading input files.
            Default: `Resampling.nearest`.
        fill_nodata : bool, optional
            Whether to fill holes in the queried data by interpolating them using
            inverse distance weighting method provided by the
            :func:`rasterio.fill.fillnodata`. Default: False.

            .. note::
                This parameter is only used when sampling data using bounding
                boxes or polygons queries, and will not work for points queries.
        verbose: bool, optional, default: True
            if True, print verbose output.
        keep_common: bool, optional, default: True
            Only used when the number of interferograms and coherence files are
            not equal. If True, keep the common pairs of interferograms and
            coherence files and raise a warning. If False, raise an error.
        chunks : dict[str, int] | int | Literal["auto"] | None, optional
            Chunk sizes for dask arrays. Controls lazy vs eager loading:
            - ``None`` (default): Load data eagerly into memory.
            - ``"auto"`` or ``{}``: Lazy loading with auto-detected block size.
            - ``int``: Lazy loading with same chunk size for y and x.
            - ``dict``: Lazy loading with specified y and x chunk sizes.
            Example: chunks={'y': 512, 'x': 512} or chunks=512 or chunks="auto".
        reindex : bool, optional
            If True, ignore any existing ``faninsar.manifest.json`` entry and
            rescan all files, rewriting the entries. If False (default), reuse
            previously written manifest entries when they are present.

        """
        root_dir = Path(root_dir)

        if paths_unw is None and paths_coh is None:
            files = np.unique(list(root_dir.rglob(self.pattern_files)))
            paths_unw = self._get_sub_dataset_paths(files, self.group_unw)
            paths_coh = self._get_sub_dataset_paths(files, self.group_coh)

        super().__init__(
            root_dir=root_dir,
            paths_unw=paths_unw,
            paths_coh=paths_coh,
            crs=crs,
            res=res,
            dtype=dtype,
            nodata=nodata,
            roi=roi,
            bands_unw=bands_unw,
            bands_coh=bands_coh,
            cache=cache,
            resampling=resampling,
            fill_nodata=fill_nodata,
            verbose=verbose,
            keep_common=keep_common,
            chunks=chunks,
            reindex=reindex,
        )

    def _get_sub_dataset_paths(self, file_paths: list[str], group: str) -> list[str]:
        if self.file_type == "nc":
            paths = [f"netcdf:{path}:{group}" for path in file_paths]
        elif self.file_type == "h5":
            paths = [f"hdf5:{path}:{group}" for path in file_paths]
        else:
            msg = f"Invalid file type: {self.file_type}"
            reject(msg, ValueError)

        return paths
