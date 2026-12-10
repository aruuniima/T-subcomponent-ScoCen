"""
scocen.catalogue
================
Assemble and clean the master stellar catalogue (Table 1 of the paper).

Paper reference: Section 2 of Arunima et al. (2026).

Wraps the logic from clean_everything_up.py and final_combine_multiple_obs.py.

Classes
-------
Catalogue
    Master catalogue of radial velocities, Gaia parameters, and youth diagnostics.

Usage
-----
    from scocen.catalogue import Catalogue

    cat = Catalogue.from_files(
        rv_file="tables/table1_T_subcomponent.csv",
        gaia_file="data/gaia_data.fits",
    )
    cat.combine_epochs()
    cat.flag_binaries()
    cat.save("tables/table1_T_subcomponent.csv")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column name constants (matches the CSV headers used throughout the paper)
# ---------------------------------------------------------------------------
COL_TARGET     = "target_id"
COL_GAIA_ID    = "GAIA source_id"
COL_RA         = "RA"
COL_DEC        = "Dec (deg)"
COL_G_MAG      = "phot_g_mean_mag"
COL_BP_RP      = "bp_rp"
COL_PARALLAX   = "parallax"
COL_PARALLAX_E = "parallax_error"
COL_RUWE       = "ruwe"
COL_PMRA       = "pmra"
COL_PMDEC      = "pmdec"
COL_DIST_PC    = "distance_pc"
COL_G_ABS      = "G_abs"
COL_RV         = "corr_rv"
COL_RV_ERR     = "corr_rv_err"
COL_TEFF       = "teff"
COL_EW_HA      = "ew_ha"
COL_EW_HA_ERR  = "ew_ha_err"
COL_EW_LI      = "ew_li_mA"
COL_EW_LI_ERR  = "ew_li_err_mA"
COL_HA_YOUNG   = "ha_young"
COL_LI_YOUNG   = "li_young"
COL_HIGH_RUWE  = "high_ruwe"
COL_SB_FLAG    = "possible_sb"
COL_SNR        = "snr"

# RUWE threshold for flagging potential binaries / astrometric noise
RUWE_THRESHOLD = 1.4


class Catalogue:
    """
    Master stellar catalogue.

    Attributes
    ----------
    df : pd.DataFrame
        The underlying catalogue dataframe.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy()

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_files(
        cls,
        rv_file: str | Path,
        gaia_file: Optional[str | Path] = None,
    ) -> "Catalogue":
        """
        Build a Catalogue from the processed RV CSV and optionally a Gaia FITS file.

        Parameters
        ----------
        rv_file : str or Path
            Path to the all_radial_velocities.csv (or table1_T_subcomponent.csv).
        gaia_file : str or Path, optional
            Path to the Gaia FITS table. If not provided the Gaia columns
            already in rv_file are used.
        """
        df = pd.read_csv(rv_file, dtype={COL_GAIA_ID: str})

        if gaia_file is not None:
            import astropy.io.fits as fits
            with fits.open(gaia_file) as hdul:
                gaia_df = pd.DataFrame(hdul[1].data)
            gaia_df[COL_GAIA_ID] = gaia_df["source_id"].astype(str)
            gaia_cols = [
                COL_GAIA_ID, COL_G_MAG, COL_BP_RP, COL_PARALLAX,
                COL_PARALLAX_E, COL_RUWE, COL_PMRA, COL_PMDEC,
            ]
            gaia_df = gaia_df[[c for c in gaia_cols if c in gaia_df.columns]]
            df = df.merge(gaia_df, on=COL_GAIA_ID, how="left", suffixes=("", "_gaia"))

        return cls(df)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "Catalogue":
        """Wrap an existing dataframe."""
        return cls(df)

    # ------------------------------------------------------------------
    # Processing methods
    # ------------------------------------------------------------------

    def combine_epochs(self) -> "Catalogue":
        """
        Collapse multi-epoch observations of the same star to a single row
        using an inverse-variance weighted mean.

        For RV, Hα EW, and Li EW the weighted mean is used. Static Gaia
        columns are taken from the first row. If the scatter between epochs
        exceeds the formal uncertainty the scatter is used instead (conservative).

        Returns self for chaining.
        """
        averaged_cols = {
            COL_RV:     COL_RV_ERR,
            COL_EW_HA:  COL_EW_HA_ERR,
            COL_EW_LI:  COL_EW_LI_ERR,
        }

        static_cols = [
            COL_TARGET, COL_GAIA_ID, COL_RA, COL_DEC,
            COL_G_MAG, COL_BP_RP, COL_PARALLAX, COL_PARALLAX_E,
            COL_RUWE, COL_PMRA, COL_PMDEC, COL_DIST_PC, COL_G_ABS,
        ]

        # For SNR: take the median across epochs (it's a property of the
        # spectrum, not an averaged measurement, so weighted mean isn't right)
        snr_col_present = COL_SNR in self.df.columns

        rows = []
        for target_id, group in self.df.groupby(COL_TARGET):
            row: dict = {c: group[c].iloc[0] for c in static_cols if c in group.columns}
            # Average the measured quantities
            for val_col, err_col in averaged_cols.items():
                if val_col not in group.columns:
                    continue
                mean, err = _weighted_mean(
                    group[val_col].values,
                    group[err_col].values if err_col in group.columns
                    else np.ones(len(group)),
                )
                row[val_col] = mean
                if err_col in group.columns:
                    row[err_col] = err
            # Keep best-fit Teff (from the highest S/N epoch — lowest rv_err)
            if COL_TEFF in group.columns and COL_RV_ERR in group.columns:
                best_idx = group[COL_RV_ERR].idxmin()
                row[COL_TEFF] = group.loc[best_idx, COL_TEFF]
            # SNR: median across epochs
            if snr_col_present:
                row[COL_SNR] = float(np.nanmedian(group[COL_SNR].values))
            rows.append(row)

        self.df = pd.DataFrame(rows)
        logger.info("Combined to %d unique targets", len(self.df))
        return self

    def flag_binaries(
        self,
        ruwe_threshold: float = RUWE_THRESHOLD,
    ) -> "Catalogue":
        """
        Flag stars with high RUWE as likely astrometric binaries or
        problematic astrometric solutions.

        Parameters
        ----------
        ruwe_threshold : float
            RUWE above this value is flagged (default 1.4, as in the paper).

        Returns self for chaining.
        """
        if COL_RUWE not in self.df.columns:
            logger.warning("RUWE column not found — skipping binary flagging")
            return self
        self.df[COL_HIGH_RUWE] = self.df[COL_RUWE] > ruwe_threshold
        n_flagged = self.df[COL_HIGH_RUWE].sum()
        logger.info("Flagged %d stars with RUWE > %.1f", n_flagged, ruwe_threshold)
        return self

    def classify_youth(self) -> "Catalogue":
        """
        Assign ha_young and li_young boolean columns based on measured EWs.

        Uses the thresholds from Section 2.3 of the paper:
          - Hα young: ew_ha < -3 Å (WTTS/active emission)
          - Li young: ew_li_mA above the EAGLES Teff-dependent 50 Myr boundary

        Returns self for chaining.
        """
        from .spectral_lines import HA_YOUNG_THRESHOLD
        from scocen import eagles as eg

        if COL_EW_HA in self.df.columns:
            self.df[COL_HA_YOUNG] = self.df[COL_EW_HA] < HA_YOUNG_THRESHOLD
        else:
            logger.warning("Hα EW column not found — skipping Hα youth classification")

        if COL_EW_LI in self.df.columns and COL_TEFF in self.df.columns:
            thresholds = np.array([
                eg.AT2EWm(np.array([np.log10(t)]), 6 + np.log10(50))[0]
                for t in self.df[COL_TEFF].values
            ])
            # Also require > 2σ detection
            if COL_EW_LI_ERR in self.df.columns:
                det_sigma = self.df[COL_EW_LI].values / self.df[COL_EW_LI_ERR].values
                self.df[COL_LI_YOUNG] = (
                    (self.df[COL_EW_LI].values > thresholds) & (det_sigma >= 2)
                )
            else:
                self.df[COL_LI_YOUNG] = self.df[COL_EW_LI].values > thresholds
        else:
            logger.warning("Li EW or Teff column not found — skipping Li youth classification")

        return self

    def snr_summary(self) -> dict:
        """
        Return a summary of the SNR distribution across the sample.
        Useful for quoting in the paper (e.g. referee response to 'state SNR range').

        Returns
        -------
        dict with keys: min, max, median, mean, p16, p84
            All values are per-pixel continuum SNR.
        """
        if COL_SNR not in self.df.columns:
            raise ValueError("No SNR column found — run the RV pipeline with SNR enabled first.")
        snr = self.df[COL_SNR].dropna()
        summary = {
            "min":    float(snr.min()),
            "max":    float(snr.max()),
            "median": float(snr.median()),
            "mean":   float(snr.mean()),
            "p16":    float(np.percentile(snr, 16)),
            "p84":    float(np.percentile(snr, 84)),
            "n":      int(len(snr)),
        }
        logger.info(
            "SNR: min=%.0f  median=%.0f  max=%.0f  (N=%d spectra)",
            summary["min"], summary["median"], summary["max"], summary["n"],
        )
        return summary

    def remove_target(self, target_id: str) -> "Catalogue":
        """Remove a target by its target_id."""
        self.df = self.df[self.df[COL_TARGET] != target_id].copy()
        return self

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """
        Write the catalogue to a CSV file, preserving Gaia ID as a string.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df_out = self.df.copy()
        if COL_GAIA_ID in df_out.columns:
            df_out[COL_GAIA_ID] = df_out[COL_GAIA_ID].astype(str)
        df_out.to_csv(path, index=False)
        logger.info("Catalogue saved to %s (%d rows)", path, len(df_out))

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        return f"Catalogue({len(self.df)} targets)"


# ---------------------------------------------------------------------------
# Utility function
# ---------------------------------------------------------------------------

def _weighted_mean(
    values: np.ndarray,
    errors: np.ndarray,
) -> tuple[float, float]:
    """
    Inverse-variance weighted mean, with scatter-flooring of the uncertainty.

    If the rms scatter of the values around the weighted mean exceeds the
    formal propagated uncertainty, the scatter is returned instead — this
    is the conservative choice used in the paper for multi-epoch RVs.
    """
    values = np.asarray(values, dtype=float)
    errors = np.asarray(errors, dtype=float)
    mask = np.isfinite(values) & np.isfinite(errors) & (errors > 0)

    if mask.sum() == 0:
        return np.nan, np.nan
    if mask.sum() == 1:
        return float(values[mask][0]), float(errors[mask][0])

    w = 1.0 / errors[mask] ** 2
    mean = float(np.sum(w * values[mask]) / np.sum(w))
    formal_err = float(np.sqrt(1.0 / np.sum(w)))
    scatter = float(np.sqrt(np.sum(w * (values[mask] - mean) ** 2) / np.sum(w)))
    return mean, max(formal_err, scatter)
