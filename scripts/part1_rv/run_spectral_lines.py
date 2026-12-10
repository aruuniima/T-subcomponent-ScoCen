"""
Part 1 — Script 2
=================
Measure Hα and Li I 6708 Å equivalent widths for all spectra
and append them to the master RV catalogue.

Outputs
-------
tables/all_data_with_sky_corrections_and_ew.csv
    The input CSV with four new columns:
    ew_ha, ew_ha_err, ew_li_mA, ew_li_err_mA

Usage
-----
    python scripts/part1_rv/run_spectral_lines.py \\
        --catalogue tables/all_radial_velocities.csv \\
        --spectra-dir ScoCen/spectrum_extraction \\
        --output tables/all_data_with_sky_corrections_and_ew.csv
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import astropy.io.fits as fits

from scocen.spectral_lines import SpectralLineMeasurer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def measure_ews_for_spectrum(spec_path: Path, target_id: str = "") -> dict:
    with fits.open(spec_path) as hdul:
        hdr = hdul[0].header
        flux = hdul[0].data
        sigma = hdul[1].data
        crval = hdr["CRVAL1"]
        cdelt = hdr["CDELT1"]
        wave = np.arange(len(flux)) * cdelt + crval

    m = SpectralLineMeasurer(wave, flux, sigma, star_name=target_id)
    ew_ha, ew_ha_err = m.halpha_ew()
    ew_li, ew_li_err = m.lithium_ew()

    return {
        "ew_ha":         ew_ha,
        "ew_ha_err":     ew_ha_err,
        "ew_li_mA":      ew_li,
        "ew_li_err_mA":  ew_li_err,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalogue",   required=True)
    p.add_argument("--spectra-dir", required=True)
    p.add_argument("--output",      default="tables/all_data_with_sky_corrections_and_ew.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.catalogue)
    spectra_dir = Path(args.spectra_dir)

    ew_rows = []
    for _, row in df.iterrows():
        spec_path = spectra_dir / row["spec_file"]
        if not spec_path.exists():
            logger.warning("Spectrum not found: %s", spec_path)
            ew_rows.append({"ew_ha": np.nan, "ew_ha_err": np.nan,
                            "ew_li_mA": np.nan, "ew_li_err_mA": np.nan})
            continue
        try:
            ew_rows.append(measure_ews_for_spectrum(spec_path, row.get("target_id", "")))
        except Exception as exc:
            logger.error("Failed for %s: %s", row["spec_file"], exc)
            ew_rows.append({"ew_ha": np.nan, "ew_ha_err": np.nan,
                            "ew_li_mA": np.nan, "ew_li_err_mA": np.nan})

    ew_df = pd.DataFrame(ew_rows)
    out = pd.concat([df.reset_index(drop=True), ew_df], axis=1)
    out.to_csv(args.output, index=False)
    logger.info("Saved %s", args.output)


if __name__ == "__main__":
    main()
