import re
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

_logger = logging.getLogger(__name__)
_FILENAME_RE = re.compile(
    r"^([A-Z]+)_\[([^\]]+)\]\[[^\]]+\]\[(\d{8}_\d{6})\]\[\s*([^\]]+)\]\.116(?:_transformed)?\.csv$",
    flags=re.IGNORECASE,
)


def parse_fc_filename(filename: str) -> dict:
    match = _FILENAME_RE.match(filename)
    if match:
        channel_name, analyser_id, dt_str, sample_number = match.groups()
        return {
            "channel_name": channel_name.upper(),
            "analyser_id": analyser_id,
            "datetime": datetime.strptime(dt_str, "%Y%m%d_%H%M%S"),
            "sample_number": sample_number.strip(),
        }

    # Also support "special chars replaced by underscores" naming, e.g.
    # wdf_xn-10_36668_00-22_123_20240503_181012_88247178108_.116.csv
    lowered = filename.lower()
    suffix = ".116_transformed.csv" if lowered.endswith(".116_transformed.csv") else ".116.csv"
    if not lowered.endswith(suffix):
        raise ValueError(f"Invalid SCT filename format: {filename}")

    stem = filename[: -len(suffix)]
    parts = stem.split("_")
    if len(parts) < 5:
        raise ValueError(f"Invalid SCT filename format: {filename}")

    channel_name = parts[0].upper()
    dt_idx = None
    for i in range(1, len(parts) - 1):
        if re.fullmatch(r"\d{8}", parts[i]) and re.fullmatch(r"\d{6}", parts[i + 1]):
            dt_idx = i
            break
    if dt_idx is None:
        raise ValueError(f"Invalid SCT filename format: {filename}")

    analyser_id = "_".join(parts[1:dt_idx]).strip()
    sample_number = "_".join(parts[dt_idx + 2 :]).strip().rstrip("_").strip()
    if not analyser_id or not sample_number:
        raise ValueError(f"Invalid SCT filename format: {filename}")

    return {
        "channel_name": channel_name,
        "analyser_id": analyser_id,
        "datetime": datetime.strptime(f"{parts[dt_idx]}_{parts[dt_idx + 1]}", "%Y%m%d_%H%M%S"),
        "sample_number": sample_number,
    }


def _process_sysmex_sample(channel_name: str, filepath: Path, gatingpath: Path) -> dict:
    from external_validation_package.flow_gating_pipeline import FlowGatingSystem

    fs = FlowGatingSystem()
    fs.load_data(str(filepath))
    fs.load_gates(str(gatingpath))
    sample_name = filepath.name[:-8]
    channels = fs.column_names
    results = fs.fit_gaussians_to_all_gates()
    output = {}
    for gate_name, params in results.items():
        prefix = f"{channel_name}_{gate_name}"
        for i, mean_entry in enumerate(params["mean"]):
            output[f"{prefix}_mean_{channels[i]}"] = mean_entry
        for i in range(len(params["mean"])):
            for j in range(i, len(params["mean"])):
                output[f"{prefix}_cov_{channels[i]}_{channels[j]}"] = params["covariance"][i][j]
    output["_sample_name"] = sample_name
    return output


def _metadata_allowed_sample_nos(metadata_df: pd.DataFrame) -> set[str]:
    """Samples to score: all metadata rows, optionally requiring DIFF in Discrete."""
    meta = metadata_df.copy()
    meta["Sample No."] = meta["Sample No."].astype(str)
    if "Discrete" in meta.columns:
        keep = meta["Discrete"].fillna("").astype(str).str.contains(
            "DIFF", case=False, regex=False
        )
        meta = meta.loc[keep]
    return set(meta["Sample No."].unique())


def _collect_sct_files(sct_folders: list[Path], allowed_samples: set[str]) -> list[Path]:
    """Collect WNR/WDF files and keep only files for allowed metadata samples."""
    scan_start = time.perf_counter()
    all_paths: list[str] = []
    all_names: list[str] = []
    scanned_entries = 0

    for sct in sct_folders:
        if not sct.exists():
            _logger.debug("SCT folder missing, skipping: %s", sct)
            continue
        _logger.debug("Scanning SCT folder: %s", sct)
        with os.scandir(sct) as it:
            for entry in it:
                scanned_entries += 1
                if not entry.is_file(follow_symlinks=False):
                    continue
                all_paths.append(entry.path)
                all_names.append(entry.name)
                if scanned_entries % 50_000 == 0:
                    _logger.info(
                        "SCT scan progress: %d entries enumerated in %.1fs",
                        scanned_entries,
                        time.perf_counter() - scan_start,
                    )

    if not all_names:
        _logger.info("SCT scan complete in %.1fs: no files found", time.perf_counter() - scan_start)
        return []

    files: list[Path] = []
    seen: set[Path] = set()
    base_filtered = 0
    parsed = 0
    for p_str, name in zip(all_paths, all_names):
        lowered = name.lower()
        if (
            not lowered.endswith(".csv")
            or lowered.endswith(").csv")
            or not lowered.startswith(("wnr", "wdf"))
            or ".116" not in lowered
        ):
            continue
        base_filtered += 1
        try:
            parsed_name = parse_fc_filename(name)
        except ValueError:
            continue
        parsed += 1
        if parsed_name["sample_number"] not in allowed_samples:
            continue
        rp = Path(p_str).resolve()
        if rp in seen:
            continue
        seen.add(rp)
        files.append(rp)
    matched = len(files)

    _logger.info(
        "SCT scan complete in %.1fs: scanned=%d, base_filtered=%d, parsed=%d, matched=%d",
        time.perf_counter() - scan_start,
        scanned_entries,
        base_filtered,
        parsed,
        matched,
    )
    return files


def generate_flow_features(
    dataset_root: Path,
    gate_dir: Path,
    metadata_df: pd.DataFrame,
) -> pd.DataFrame:
    allowed_samples = _metadata_allowed_sample_nos(metadata_df)
    if not allowed_samples:
        _logger.warning(
            "Flow extraction received 0 allowed samples from metadata — "
            "either metadata is empty or the 'Discrete' filter excluded everything."
        )
        return pd.DataFrame(columns=["Sample No.", "ana_datetime"])
    _logger.info("Flow extraction target sample count: %d", len(allowed_samples))
    _logger.debug(
        "Flow extraction allowed_samples sample (first 5): %s",
        sorted(allowed_samples)[:5],
    )

    sct_folders = [
        dataset_root / "XN-10^11036" / "SCT",
        dataset_root / "XN-10^11041" / "SCT",
        dataset_root / "SCT",
    ]
    for sct in sct_folders:
        _logger.debug(
            "SCT candidate folder: %s (exists=%s, is_dir=%s)",
            sct, sct.exists(), sct.is_dir() if sct.exists() else False,
        )
    if not any(sct.exists() for sct in sct_folders):
        _logger.warning(
            "None of the expected SCT folders exist under %s. "
            "Flow extraction will return 0 rows. Checked: %s",
            dataset_root, [str(s) for s in sct_folders],
        )
    files = _collect_sct_files(sct_folders, allowed_samples)
    _logger.info("Collected %d candidate SCT files for flow processing", len(files))
    if files:
        _logger.debug("First 5 flow files: %s", [str(f) for f in files[:5]])

    # One wide row per Sample No.: merge WNR + WDF; latest file wins per channel.
    by_sample: dict[str, dict[str, tuple]] = {}
    processed = 0
    parse_skips = 0
    gate_missing_skips = 0
    errors = 0
    process_start = time.perf_counter()

    for f in files:
        try:
            parsed = parse_fc_filename(f.name)
            sample_no = parsed["sample_number"]
            if sample_no not in allowed_samples:
                parse_skips += 1
                continue
            channel_name = parsed["channel_name"]
            gate_path = gate_dir / f"{channel_name}_gates.pkl"
            if not gate_path.exists():
                gate_missing_skips += 1
                continue
            feats = _process_sysmex_sample(channel_name, f, gate_path)
            dt = parsed["datetime"]
            feats.pop("_sample_name", None)

            if sample_no not in by_sample:
                by_sample[sample_no] = {}
            ch_store = by_sample[sample_no]
            if channel_name not in ch_store or dt >= ch_store[channel_name][0]:
                ch_store[channel_name] = (dt, feats)
            processed += 1
            if processed % 100 == 0:
                _logger.info(
                    "Flow processing progress: %d/%d files processed, %d samples aggregated",
                    processed,
                    len(files),
                    len(by_sample),
                )
                _logger.debug(
                    "Flow processing elapsed %.1fs after %d processed files",
                    time.perf_counter() - process_start,
                    processed,
                )
        except Exception:
            errors += 1
            if errors <= 5:
                _logger.debug("Flow processing error on %s", f, exc_info=True)
            continue

    if not by_sample:
        _logger.warning(
            "Flow extraction produced no samples. parse_skips=%d, missing_gates=%d, errors=%d",
            parse_skips,
            gate_missing_skips,
            errors,
        )
        return pd.DataFrame(columns=["Sample No.", "ana_datetime"])
    _logger.info(
        "Flow extraction complete: processed=%d, samples=%d, parse_skips=%d, missing_gates=%d, errors=%d",
        processed,
        len(by_sample),
        parse_skips,
        gate_missing_skips,
        errors,
    )

    out_rows = []
    for sample_no, ch_map in by_sample.items():
        row: dict = {"Sample No.": sample_no}
        max_dt = None
        for _ch, (dt, feats) in ch_map.items():
            if max_dt is None or dt > max_dt:
                max_dt = dt
            row.update(feats)
        row["ana_datetime"] = max_dt
        out_rows.append(row)

    return pd.DataFrame(out_rows).reset_index(drop=True)
