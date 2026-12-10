"""
Part 2 — Script 2
=================
Read Chronostar output and produce:
  - Table 2: fitted component parameters (age, position, velocity, spread)
  - Table 3: star-by-star membership posteriors and posterior-weighted ages

Chronostar output directory is expected to contain:
    result.hdf5  (or result_*.hdf5 for multiple runs)

Usage
-----
    python scripts/part2_kinematics/postprocess_chronostar.py \\
        --chronostar-dir ScoCen/models_1756446539 \\
        --catalogue tables/table1_T_subcomponent.csv \\
        --output-dir tables/
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_chronostar_result(result_dir: Path) -> dict:
    """
    Load a Chronostar HDF5 result file.

    Returns a dict with keys:
        ages_myr    : array, shape (n_components,)
        age_errs    : array, shape (n_components,)
        memberships : array, shape (n_stars, n_components)
        component_params : dict of component label -> parameter dict
    """
    import h5py

    result_files = sorted(result_dir.glob("*.hdf5"))
    if not result_files:
        raise FileNotFoundError(f"No .hdf5 files found in {result_dir}")

    # Use the last (highest-BIC) model
    result_file = result_files[-1]
    logger.info("Loading Chronostar result from %s", result_file)

    with h5py.File(result_file, "r") as f:
        # Exact key names depend on the Chronostar version
        # Adjust as needed for your run
        ages_myr = np.array(f["ages"])          # Myr
        age_lo   = np.array(f.get("age_lo", np.zeros_like(ages_myr)))
        age_hi   = np.array(f.get("age_hi", np.zeros_like(ages_myr)))
        memberships = np.array(f["memberships"])  # (n_stars, n_components)

    return {
        "ages_myr":    ages_myr,
        "age_lo":      age_lo,
        "age_hi":      age_hi,
        "memberships": memberships,
        "source":      str(result_file),
    }


def posterior_weighted_age(
    ages_myr: np.ndarray,
    memberships_row: np.ndarray,
    background_mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """
    Compute the posterior-weighted mean age for a single star.

    Parameters
    ----------
    ages_myr : array, shape (n_components,)
    memberships_row : array, shape (n_components,)  — membership posteriors
    background_mask : bool array, shape (n_components,)
        True for components classified as background (excluded from age).

    Returns
    -------
    (mean_age_myr, age_uncertainty_myr)
    """
    p = memberships_row.copy()
    if background_mask is not None:
        p[background_mask] = 0.0
    if p.sum() == 0:
        return np.nan, np.nan
    p /= p.sum()
    mean_age = float(np.sum(p * ages_myr))
    age_var  = float(np.sum(p * (ages_myr - mean_age) ** 2))
    return mean_age, float(np.sqrt(age_var))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chronostar-dir", required=True)
    p.add_argument("--catalogue",      required=True)
    p.add_argument("--output-dir",     default="tables/")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    result = load_chronostar_result(Path(args.chronostar_dir))
    catalogue = pd.read_csv(args.catalogue)

    ages  = result["ages_myr"]
    memb  = result["memberships"]
    n_components = len(ages)

    # ----- Table 2: component parameters -----
    table2_rows = []
    for i in range(n_components):
        table2_rows.append({
            "component":  i,
            "age_myr":    ages[i],
            "age_lo_myr": result["age_lo"][i],
            "age_hi_myr": result["age_hi"][i],
        })
    table2 = pd.DataFrame(table2_rows)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table2.to_csv(out_dir / "table2_component_params.csv", index=False)
    logger.info("Table 2 written (%d components)", n_components)

    # ----- Table 3: star-by-star memberships and ages -----
    n_stars = min(len(catalogue), memb.shape[0])
    rows = []
    for i in range(n_stars):
        row = catalogue.iloc[i].to_dict()
        for j in range(n_components):
            row[f"p_comp{j}"] = memb[i, j]
        mean_age, age_err = posterior_weighted_age(ages, memb[i])
        row["pw_age_myr"]     = mean_age
        row["pw_age_err_myr"] = age_err
        rows.append(row)

    table3 = pd.DataFrame(rows)
    table3.to_csv(out_dir / "table3_membership.csv", index=False)
    logger.info("Table 3 written (%d stars)", n_stars)


if __name__ == "__main__":
    main()
