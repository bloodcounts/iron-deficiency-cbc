"""Typed accessor for ``params.yaml`` / ``dvc.api.params_show()``.

Every script previously called ``dvc.api.params_show()`` and then picked
individual keys by hand. This module provides a single call site so parameter
names are defined once and IDEs / type-checkers see them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import dvc.api


@dataclass(frozen=True)
class Params:
    """Strongly-typed view of ``params.yaml``."""

    out_dir: str
    interval_export: str
    interval_decrypt_export_linkage: str
    willtable: str
    interval_machine_linkage: str
    interval_raw_rbc_embeddings: str
    interval_raw_ret_pltf: str
    interval_raw_flowcyto: str
    interval_haas_folder: str
    interval_ferritin_pgs: str
    interval_fbc_pgs: str
    interval_omicsmap: str
    interval_hfe_gt: str
    outlier_MAD_threshold: float
    ferr_threshold: int
    interval: str = ""
    dataset: str = "INTERVAL"
    # additional optional keys
    _extra: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)


def get_params() -> Params:
    """Return a typed view of the current DVC params.

    Calls ``dvc.api.params_show()`` exactly once. Downstream callers should
    cache the result if they call this inside a loop.
    """
    raw: dict[str, Any] = dvc.api.params_show()
    known = {
        "out_dir",
        "interval_export",
        "interval_decrypt_export_linkage",
        "willtable",
        "interval_machine_linkage",
        "interval_raw_rbc_embeddings",
        "interval_raw_ret_pltf",
        "interval_raw_flowcyto",
        "interval_haas_folder",
        "interval_ferritin_pgs",
        "interval_fbc_pgs",
        "interval_omicsmap",
        "interval_hfe_gt",
        "outlier_MAD_threshold",
        "ferr_threshold",
        "interval",
        "dataset",
    }
    extra = {k: v for k, v in raw.items() if k not in known}
    return Params(
        out_dir=raw.get("out_dir", "outs"),
        interval_export=raw.get("interval_export", ""),
        interval_decrypt_export_linkage=raw.get("interval_decrypt_export_linkage", ""),
        willtable=raw.get("willtable", ""),
        interval_machine_linkage=raw.get("interval_machine_linkage", ""),
        interval_raw_rbc_embeddings=raw.get("interval_raw_rbc_embeddings", ""),
        interval_raw_ret_pltf=raw.get("interval_raw_ret_pltf", ""),
        interval_raw_flowcyto=raw.get("interval_raw_flowcyto", ""),
        interval_haas_folder=raw.get("interval_haas_folder", ""),
        interval_ferritin_pgs=raw.get("interval_ferritin_pgs", ""),
        interval_fbc_pgs=raw.get("interval_fbc_pgs", ""),
        interval_omicsmap=raw.get("interval_omicsmap", ""),
        interval_hfe_gt=raw.get("interval_hfe_gt", ""),
        outlier_MAD_threshold=float(raw.get("outlier_MAD_threshold", 8.0)),
        ferr_threshold=int(raw.get("ferr_threshold", 15)),
        interval=raw.get("interval", ""),
        dataset=raw.get("dataset", "INTERVAL"),
        _extra=extra,
    )
