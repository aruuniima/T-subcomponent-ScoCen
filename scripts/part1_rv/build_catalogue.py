"""
Part 1 — Script 3
=================
Assemble the final master catalogue (Table 1 of the paper):
  - Merge RV measurements with Gaia
  - Combine multi-epoch observations via weighted mean
  - Flag high-RUWE stars
  - Classify youth from Hα and Li EW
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rv-file",  required=True)
    p.add_argument("--targets",  required=True, help="targets_gaia_radec.csv")
    p.add_argument("--output",   default="tables/table1_T_subcomponent.csv")
    p.add_argument("--ruwe-threshold", type=float, default=1.4)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Merge target list (which has Gaia IDs, coords) with RV results
    targets = pd.read_csv(args.targets)
    rv_data = pd.read_csv(args.rv_file)
    merged = targets.merge(rv_data, on="target_id", how="left")

    # Remove stars that weren't observed
    merged = merged[~merged["spec_file"].isna()].copy()

    # Build catalogue
    cat = Catalogue.from_dataframe(merged)

    # Remove known bad targets (T003 manual extraction is a duplicate cube)
    # Modify this list as needed
    manual_removals = [("T003", lambda df: df["spec_file"].str[0].str.isdigit())]
    for target_id, condition in manual_removals:
        mask = (cat.df["target_id"] == target_id) & condition(cat.df)
        cat.df = cat.df[~mask].copy()
        logger.info("Removed %s rows for %s", mask.sum(), target_id)

    cat.combine_epochs()
    cat.flag_binaries(ruwe_threshold=args.ruwe_threshold)
    cat.classify_youth()
    cat.save(args.output)

    n_ha  = cat.df["ha_young"].sum() if "ha_young"  in cat.df.columns else "?"
    n_li  = cat.df["li_young"].sum() if "li_young"  in cat.df.columns else "?"
    logger.info(
        "Final catalogue: %d targets, %s Hα-young, %s Li-young",
        len(cat), n_ha, n_li,
    )


if __name__ == "__main__":
    main()
