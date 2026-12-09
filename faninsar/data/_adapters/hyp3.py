"""HyP3 Sentinel-1 interferogram dataset."""

from __future__ import annotations

import numpy as np

from faninsar.core import Baselines, Pairs
from faninsar.core.sar_missions import Sentinel1
from faninsar.data.datasets.ifg import IFGDataset
from faninsar.io.file_tools import load_meta
from faninsar.logging import reject, setup_logger

logger = setup_logger(__name__)


class HyP3S1(IFGDataset, Sentinel1):
    """HyP3 Sentinel-1 InSAR product dataset.

    Supports both full-frame and burst products from the
    `HyP3 <https://hyp3-docs.asf.alaska.edu/>`_ processing service.
    """

    pattern_unw = "*unw_phase.tif"
    pattern_coh = "*corr.tif"
    #: HyP3 ``lv_theta`` is look-vector elevation from horizontal, in radians.
    pattern_los = "*_lv_theta.tif"
    los_angle_type = "look"

    def parse_baselines(self, pairs: Pairs | None = None) -> Baselines:
        """Parse baselines from HyP3 metadata files.

        Parameters
        ----------
        pairs : Pairs
            Pairs to parse baselines for. Default is None (all pairs).

        Returns
        -------
        baselines : Baselines

        """
        if pairs is None:
            pairs = Pairs(self.pairs.values[self.valid], sort=False)

        names = pairs.to_names().tolist()
        if not names:
            return Baselines([], np.array([]), pairs, kind="perpendicular", units="m")
        rows = self.files.loc[self.valid, ["pair_name", "paths"]]
        rows = rows[rows.pair_name.isin(names)]
        duplicated = rows.pair_name[rows.pair_name.duplicated()]
        if not duplicated.empty:
            reject(
                f"Multiple HyP3 files match pair {duplicated.iloc[0]}",
                ValueError,
                logger=logger,
            )
        paths_by_pair = rows.set_index("pair_name").paths
        for name in names:
            if name not in paths_by_pair.index:
                reject(f"No valid HyP3 file for pair {name}", ValueError, logger=logger)
        files = paths_by_pair.loc[names]
        baselines = []
        for f in files:
            meta_file = str(f).replace("_unw_phase.tif", ".txt")
            value = load_meta(meta_file, "Baseline")
            try:
                baselines.append(float(value) if value is not None else np.nan)
            except ValueError as exc:
                reject(
                    f"Invalid baseline value in HyP3 metadata {meta_file}: {value!r}",
                    ValueError,
                    logger=logger,
                    cause=exc,
                )
        return Baselines.from_pair_wise(
            pairs, np.asarray(baselines, dtype=float), kind="perpendicular", units="m"
        )
