"""
Part 2 — Script 1
=================
Prepare the input file for Chronostar from the master catalogue.

Chronostar expects a CSV with columns:
    source_id, ra, dec, parallax, pmra, pmdec, radial_velocity,
    parallax_error, pmra_error, pmdec_error, radial_velocity_error

This script selects stars with measured WiFeS RVs and outputs both a
'full' sample (605 stars) and a 'clean' sample with likely field
contaminants removed (580 stars), as described in Section 3.

Outputs
-------
data/chronostar_input_full.csv
data/chronostar_input_clean.csv

Usage
-----
    python scripts/part2_kinematics/prepare_chronostar_input.py \\
        --catalogue tables/table1_T_subcomponent.csv \\
        --output-dir data/
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from scocen.catalogue import (
    COL_GAIA_ID, COL_RA, COL_DEC, COL_PARALLAX, COL_PARALLAX_E,
    COL_PMRA, COL_PMDEC, COL_RV, COL_RV_ERR, COL_RUWE, COL_HIGH_RUWE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Columns required by Chronostar (renaming from our catalogue names)
CHRONOSTAR_COL_MAP = {
    COL_GAIA_ID:    "source_id",
    COL_RA:         "ra",
    COL_DEC:        "dec",
    COL_PARALLAX:   "parallax",
    COL_PARALLAX_E: "parallax_error",
    COL_PMRA:       "pmra",
    COL_PMDEC:      "pmdec",
    COL_RV:         "radial_velocity",
    COL_RV_ERR:     "radial_velocity_error",
}

# Approximate pmra / pmdec errors (Gaia columns — add to catalogue if available)
_OPT_ERR_COLS = {
    "pmra_error":  "pmra_error",
    "pmdec_error": "pmdec_error",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalogue",   required=True)
    p.add_argument("--output-dir",  default="data/")
    # Approximate distance cuts to remove obvious field stars
    p.add_argument("--parallax-min", type=float, default=4.0,   help="mas")
    p.add_argument("--parallax-max", type=float, default=12.0,  help="mas")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.catalogue, dtype={COL_GAIA_ID: str})

    # Keep only stars with a measured RV
    df = df[df[COL_RV].notna()].copy()

    # Rename to Chronostar column names
    rename = {k: v for k, v in CHRONOSTAR_COL_MAP.items() if k in df.columns}
    out = df.rename(columns=rename)

    # Add optional proper-motion errors if present
    for src, dst in _OPT_ERR_COLS.items():
        if src in df.columns:
            out[dst] = df[src]
        else:
            out[dst] = np.nan
            logger.warning("Column %s not found — pmra/pmdec errors set to NaN", src)

    chronostar_cols = list(CHRONOSTAR_COL_MAP.values()) + list(_OPT_ERR_COLS.values())
    out = out[[c for c in chronostar_cols if c in out.columns]]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Full sample
    out.to_csv(out_dir / "chronostar_input_full.csv", index=False)
    logger.info("Full sample: %d stars", len(out))

    # Clean sample: remove likely field contaminants (parallax cut + high RUWE)
    if "high_ruwe" in df.columns:
        field_mask = (
            (df[COL_PARALLAX] < args.parallax_min) |
            (df[COL_PARALLAX] > args.parallax_max) |
            df["high_ruwe"]
        )
    else:
        field_mask = (
            (df[COL_PARALLAX] < args.parallax_min) |
            (df[COL_PARALLAX] > args.parallax_max)
        )
    clean = out[~field_mask.values].copy()
    clean.to_csv(out_dir / "chronostar_input_clean.csv", index=False)
    logger.info("Clean sample: %d stars (removed %d)", len(clean), field_mask.sum())


if __name__ == "__main__":
    main()
