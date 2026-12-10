"""
Part 1 — Script 2
=================
Measure Hα and Li I 6708 Å equivalent widths for all spectra
and append them to the master RV catalogue.

Outputs
-------
<output CSV>
    The input catalogue with six new columns:
        ew_ha, ew_ha_err           Hα EW and uncertainty (Å)
        ew_li_mA, ew_li_err_mA    Li EW and uncertainty (mÅ)
        ha_young                   bool: EW(Hα) < -3 Å
        li_young                   bool: EW(Li) > EAGLES threshold at Teff (≥2σ)

Usage
-----
    python scripts/part1_rv/run_spectral_lines.py \\
        --catalogue tables/all_radial_velocities.csv \\
        --spectra-dir ScoCen/spectrum_extraction \\
        --output tables/all_data_with_sky_corrections_and_ew.csv

    # For manually extracted spectra:
    python scripts/part1_rv/run_spectral_lines.py \\
        --catalogue ScoCen/spectrum_extraction_manual/matched_spectra_with_rv.csv \\
        --spectra-dir ScoCen/spectrum_extraction_manual/out/spectra \\
        --output tables/all_data_with_sky_corrections_and_ew_manual.csv
"""

import argparse
import logging
import re
from pathlib import Path

import astropy.io.fits as fits
import numpy as np
import pandas as pd

from scocen.spectral_lines import SpectralLineMeasurer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Teff extraction
# ---------------------------------------------------------------------------

def teff_from_template_name(template_name: str) -> float | None:
    """
    Extract Teff from a BT-Settl template filename.

    Handles both full paths and bare names, e.g.:
        new_templates/lte04000-4.50-0.0...h5  →  4000
        lte05800-...npz                        →  5800

    Returns None if no match found.
    """
    m = re.search(r"lte0*(\d{3,5})", str(template_name))
    if not m:
        return None
    raw = m.group(1)
    # BT-Settl names encode Teff/100 when 3 digits (e.g. '040' → 4000)
    # or directly when 4-5 digits (e.g. '4000')
    val = int(raw)
    return float(val * 100 if val < 100 else val)


# ---------------------------------------------------------------------------
# Spectrum reader
# ---------------------------------------------------------------------------

def read_spectrum(spec_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read a WiFeS FITS spectrum and return (wavelength, flux, sigma).

    Extension layout (same as real_one.py):
        hdul[0]  flux
        hdul[1]  variance  →  sigma = sqrt(variance)

    Note: sky_correction.py uses hdul[1].data directly as sigma (no sqrt).
    We follow real_one.py and take the square root, which is the correct
    treatment when extension 1 stores the variance frame.
    """
    with fits.open(spec_path) as hdul:
        hdr  = hdul[0].header
        flux = hdul[0].data.astype(float)
        var  = hdul[1].data.astype(float) if len(hdul) > 1 else np.ones_like(flux)
        sigma = np.sqrt(np.abs(var))   # abs guards against tiny negative rounding errors
        crval = hdr["CRVAL1"]
        cdelt = hdr["CDELT1"]
        wave  = np.arange(len(flux)) * cdelt + crval
    return wave, flux, sigma


# ---------------------------------------------------------------------------
# Per-spectrum measurement
# ---------------------------------------------------------------------------

def measure_ews(
    spec_path: Path,
    target_id: str = "",
    teff: float | None = None,
) -> dict:
    """
    Measure Hα and Li EW for one spectrum.

    Parameters
    ----------
    spec_path : Path
    target_id : str
    teff : float or None
        Effective temperature in K, used for Li youth classification.
        If None, youth classification is skipped.

    Returns
    -------
    dict with keys: ew_ha, ew_ha_err, ew_li_mA, ew_li_err_mA,
                    ha_young, li_young
    """
    wave, flux, sigma = read_spectrum(spec_path)
    m = SpectralLineMeasurer(wave, flux, sigma, star_name=target_id)

    ew_ha, ew_ha_err   = m.halpha_ew()
    ew_li, ew_li_err   = m.lithium_ew(teff=teff)

    ha_young, ha_class = m.classify_halpha_youth()

    if teff is not None and not np.isnan(ew_li):
        li_young, li_class = m.classify_lithium_youth(teff=teff)
    else:
        li_young, li_class = False, "Teff not available"

    logger.debug(
        "%s: EW(Hα)=%.2f±%.2f Å [%s]  EW(Li)=%.0f±%.0f mÅ [%s]",
        target_id, ew_ha, ew_ha_err, ha_class,
        ew_li if not np.isnan(ew_li) else -999,
        ew_li_err if not np.isnan(ew_li_err) else -999,
        li_class,
    )

    return {
        "ew_ha":        ew_ha,
        "ew_ha_err":    ew_ha_err,
        "ew_li_mA":     ew_li,
        "ew_li_err_mA": ew_li_err,
        "ha_young":     ha_young,
        "li_young":     li_young,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--catalogue",   required=True,
                   help="Input CSV (all_radial_velocities.csv or matched_spectra_with_rv.csv)")
    p.add_argument("--spectra-dir", required=True,
                   help="Directory containing the spectrum FITS files")
    p.add_argument("--output", default="tables/all_data_with_sky_corrections_and_ew.csv")
    p.add_argument("--teff-col", default="temperature_template",
                   help="Column holding Teff or template filename (default: temperature_template)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.catalogue)
    spectra_dir = Path(args.spectra_dir)

    nan_row = {
        "ew_ha": np.nan, "ew_ha_err": np.nan,
        "ew_li_mA": np.nan, "ew_li_err_mA": np.nan,
        "ha_young": False, "li_young": False,
    }

    rows = []
    for i, row in df.iterrows():
        spec_path = spectra_dir / row["spec_file"]
        target_id = str(row.get("target_id", row.get("object", f"row{i}")))

        if not spec_path.exists():
            logger.warning("Spectrum not found: %s", spec_path)
            rows.append(nan_row.copy())
            continue

        # --- Teff: try numeric column first, then parse from template name ---
        teff = None
        if args.teff_col in row.index:
            val = row[args.teff_col]
            if pd.notna(val):
                try:
                    teff = float(val)
                except (ValueError, TypeError):
                    # It's a template filename string — extract Teff from it
                    teff = teff_from_template_name(str(val))

        try:
            rows.append(measure_ews(spec_path, target_id=target_id, teff=teff))
        except Exception as exc:
            logger.error("Failed for %s (%s): %s", row["spec_file"], target_id, exc)
            rows.append(nan_row.copy())

    ew_df = pd.DataFrame(rows)
    out   = pd.concat([df.reset_index(drop=True), ew_df], axis=1)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    n_ha = ew_df["ha_young"].sum()
    n_li = ew_df["li_young"].sum()
    n_ok = ew_df["ew_ha"].notna().sum()
    logger.info(
        "Done: %d/%d spectra measured  |  Hα-young: %d  |  Li-young: %d  →  %s",
        n_ok, len(df), n_ha, n_li, out_path,
    )


if __name__ == "__main__":
    main()
