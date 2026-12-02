"""Physical orientation and immutable lineage for interferogram inversion."""

from __future__ import annotations

from typing import Any

from faninsar.logging import reject, setup_logger

logger = setup_logger(__name__)
_CANONICAL = "primary_minus_secondary"


def inversion_lineage(
    array: Any, source: Any, labels: list[str], wavelength_m: float | None
) -> dict[str, Any]:
    """Validate source orientation and return selected input version evidence."""
    declared = array.attrs.get("faninsar:phase_convention")
    if source is not None:
        from faninsar.interferograms.readers._indexed import _qualified_labels

        if source._family != "interferogram" or not _qualified_labels(array, source):
            reject(
                "inversion source does not match the selected interferogram grid",
                ValueError,
                logger=logger,
            )
        if declared is not None and declared != _CANONICAL:
            reject(
                "declared phase convention contradicts the canonical "
                "interferogram source",
                ValueError,
                logger=logger,
            )
        observations = []
        sources = source._sources.get(str(array.name), {})
        for label in labels:
            key = (label,)
            ifg = source._products.get(key) or source._products.get(label)
            observation = sources.get(key)
            product = None if observation is None else observation.product
            if ifg is None:
                reject(
                    f"source version is unavailable for selected pair {label}",
                    ValueError,
                    logger=logger,
                )
            ifg_convention = ifg.properties.get("faninsar:phase_convention")
            if ifg_convention is not None and ifg_convention != _CANONICAL:
                reject(
                    "stored IFG phase convention contradicts its canonical source",
                    ValueError,
                    logger=logger,
                )
            if product is not None and product.inputs.get("ifg") != ifg.write_id:
                reject(
                    f"unwrap lineage does not match selected IFG for {label}",
                    ValueError,
                    logger=logger,
                )
            observations.append(
                {
                    "pair": label,
                    "ifg_write_id": ifg.write_id,
                    "unwrap_write_id": None if product is None else product.write_id,
                    "ifg_inputs": ifg.inputs,
                    "unwrap_inputs": None if product is None else product.inputs,
                }
            )
        return {
            "phase_convention": _CANONICAL,
            "source_versions": observations,
            "source_reference_acquisition": source._attrs.get("reference"),
            "reference": array.attrs.get("faninsar:spatial_reference"),
        }
    if declared not in (None, _CANONICAL, "secondary_minus_primary"):
        reject("unknown phase convention", ValueError, logger=logger)
    if wavelength_m is not None and declared != _CANONICAL:
        reject(
            "detached displacement requires primary_minus_secondary phase convention",
            ValueError,
            logger=logger,
        )
    result: dict[str, Any] = {
        "phase_convention": declared,
        "reference": array.attrs.get("faninsar:spatial_reference"),
    }
    for name in (
        "source_version",
        "source_uri",
        "source_reference_acquisition",
        "source_versions",
    ):
        value = array.attrs.get(f"faninsar:{name}")
        if value is not None:
            if name == "source_versions":
                if not isinstance(value, list) or any(
                    not isinstance(record, dict) or "pair" not in record
                    for record in value
                ):
                    reject(
                        "source_versions must be pair-aligned records",
                        ValueError,
                        logger=logger,
                    )
                records = {str(record["pair"]): record for record in value}
                if any(label not in records for label in labels):
                    reject(
                        "source_versions do not cover selected pairs",
                        ValueError,
                        logger=logger,
                    )
                value = [records[label] for label in labels]
            result[name] = value
    return result


def unwrap_input_lineage(array: Any, labels: list[str]) -> dict[str, Any]:
    """Describe IFGs used by an in-memory unwrap, without inventing its ID."""
    source = getattr(array, "_faninsar_source", None)
    if source is None:
        return {}
    from faninsar.interferograms.readers._indexed import _qualified_labels

    if source._family != "interferogram" or not _qualified_labels(array, source):
        reject(
            "unwrap source does not match its physical grid", ValueError, logger=logger
        )
    declared = array.attrs.get("faninsar:phase_convention")
    if declared is not None and declared != _CANONICAL:
        reject(
            "declared phase convention contradicts the canonical interferogram source",
            ValueError,
            logger=logger,
        )
    versions = []
    pinned_versions = getattr(source, "_pinned_ifg_versions", {})
    for label in labels:
        product = source._products.get((label,)) or source._products.get(label)
        if product is None:
            record = pinned_versions.get(label)
            if record is None:
                from faninsar.interferograms.readers._pinned_physical import (
                    PinnedCollection,
                )

                if not isinstance(source, PinnedCollection):
                    reject(
                        f"IFG version is unavailable for selected pair {label}",
                        ValueError,
                        logger=logger,
                    )
                # Older named snapshots retain qualified pixels and geometry but
                # predate exact IFG-version evidence. They remain valid unwrap
                # inputs; do not manufacture an upstream write id.
                continue
            convention = record["phase_convention"]
            if convention is not None and convention != _CANONICAL:
                reject(
                    "stored IFG phase convention contradicts its canonical source",
                    ValueError,
                    logger=logger,
                )
            versions.append(
                {
                    "pair": label,
                    "ifg_write_id": record["write_id"],
                    "ifg_inputs": dict(record["inputs"]),
                    "unwrap_write_id": None,
                }
            )
            continue
        convention = product.properties.get("faninsar:phase_convention")
        if convention is not None and convention != _CANONICAL:
            reject(
                "stored IFG phase convention contradicts its canonical source",
                ValueError,
                logger=logger,
            )
        versions.append(
            {
                "pair": label,
                "ifg_write_id": product.write_id,
                "ifg_inputs": product.inputs,
                "unwrap_write_id": None,
            }
        )
    result = {
        "faninsar:phase_convention": _CANONICAL,
        "faninsar:source_reference_acquisition": source._attrs.get("reference"),
    }
    if len(versions) == len(labels):
        result["faninsar:source_versions"] = versions
    return result
