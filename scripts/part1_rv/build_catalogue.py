"""
Part 1 — Script 3
=================
Assemble the final master catalogue (Table 1 of the paper):
  - Merge RV measurements + EWs with Gaia target list
  - Rename pipeline column names to catalogue conventions
  - Remove known bad/duplicate entries
  - Combine multi-epoch observations via weighted mean
  - Flag high-RUWE stars
  - Classify youth from Hα and Li EW (using EAGLES)
  - Report SNR range (for referee response)
  - Write table1_T_subcomponent.csv

Usage
-----
    python scripts/part1_rv/build_catalogue.py \\
        --rv-file tables/all_data_with_sky_corrections_and_ew.csv \\
        --targets targets_gaia_radec.csv \\
        --output tables/table1_T_subcomponent.csv
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from scocen.catalogue import Catalogue

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Entries to remove before combining epochs.
# Each entry is (target_id, condition_on_df) where condition returns a boolean
# Series — rows where BOTH match are dropped.
# T003: the manual extraction used the same cube as the automatic one,
#       identified by spec_file starting with a digit.
# ---------------------------------------------------------------------------
MANUAL_REMOVALS = [
    ("T003", lambda df: df["spec_file"].str[0].str.isdigit()),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rv-file",  required=True,
                   help="Output of run_spectral_lines.py "
                        "(all_data_with_sky_corrections_and_ew.csv)")
    p.add_argument("--targets",  required=True,
                   help="targets_gaia_radec.csv (Gaia IDs, coords, distances)")
    p.add_argument("--output",   default="tables/table1_T_subcomponent.csv")
    p.add_argument("--ruwe-threshold", type=float, default=1.4)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------
    # 1. Load and merge
    # ------------------------------------------------------------------
    targets = pd.read_csv(args.targets, dtype={"GAIA source_id": str})
    rv_data = pd.read_csv(args.rv_file)

    # Merge: targets provides Gaia columns; rv_data provides RVs + EWs
    merged = targets.merge(rv_data, on="target_id", how="left")

    # Drop stars that were never observed
    merged = merged[merged["spec_file"].notna()].copy()
    logger.info("Stars with observations: %d", len(merged))

    # ------------------------------------------------------------------
    # 2. Column rename: pipeline outputs 'rv'/'rv_err';
    #    Catalogue expects 'corr_rv'/'corr_rv_err'.
    #    (Sky correction is applied inside RVPipeline, so 'rv' IS already
    #    the sky-corrected radial velocity.)
    # ------------------------------------------------------------------
    rename_map = {}
    if "rv"              in merged.columns and "corr_rv"      not in merged.columns:
        rename_map["rv"]          = "corr_rv"
    if "rv_err"          in merged.columns and "corr_rv_err"  not in merged.columns:
        rename_map["rv_err"]      = "corr_rv_err"
    if "rv_err_formal"   in merged.columns:
        rename_map["rv_err_formal"] = "corr_rv_err_formal"
    if rename_map:
        merged = merged.rename(columns=rename_map)
        logger.info("Renamed columns: %s", rename_map)

    # ------------------------------------------------------------------
    # 3. Remove known bad / duplicate entries
    # ------------------------------------------------------------------
    cat = Catalogue.from_dataframe(merged)
    for target_id, condition in MANUAL_REMOVALS:
        mask = (cat.df["target_id"] == target_id) & condition(cat.df)
        n = int(mask.sum())
        if n:
            cat.df = cat.df[~mask].copy()
            logger.info("Removed %d row(s) for %s (manual_removals)", n, target_id)

    # ------------------------------------------------------------------
    # 4. Combine multi-epoch observations
    # ------------------------------------------------------------------
    cat.combine_epochs()

    # ------------------------------------------------------------------
    # 5. Flag high-RUWE stars
    # ------------------------------------------------------------------
    cat.flag_binaries(ruwe_threshold=args.ruwe_threshold)

    # ------------------------------------------------------------------
    # 6. Re-classify youth on the combined (weighted-mean) EWs.
    #    This is more reliable than the per-epoch classification written
    #    by run_spectral_lines.py, since it uses the averaged EW for
    #    multi-epoch stars.
    # ------------------------------------------------------------------
    cat.classify_youth()

    # ------------------------------------------------------------------
    # 7. SNR summary — for referee response ("state SNR range")
    # ------------------------------------------------------------------
    try:
        snr = cat.snr_summary()
        logger.info(
            "SNR per pixel: min=%.0f  median=%.0f  max=%.0f  "
            "(16th–84th pct: %.0f–%.0f)  N=%d spectra",
            snr["min"], snr["median"], snr["max"],
            snr["p16"], snr["p84"], snr["n"],
        )
    except ValueError:
        logger.warning("SNR column not found — re-run run_rv_pipeline.py to populate it")

    # ------------------------------------------------------------------
    # 8. Save
    # ------------------------------------------------------------------
    cat.save(args.output)

    n_ha = int(cat.df["ha_young"].sum()) if "ha_young" in cat.df.columns else "?"
    n_li = int(cat.df["li_young"].sum()) if "li_young" in cat.df.columns else "?"
    logger.info(
        "Final catalogue: %d unique targets  |  Hα-young: %s  |  Li-young: %s  →  %s",
        len(cat), n_ha, n_li, args.output,
    )


if __name__ == "__main__":
    main()
