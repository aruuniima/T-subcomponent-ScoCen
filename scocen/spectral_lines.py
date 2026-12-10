"""
scocen.spectral_lines
=====================
Measure Hα and Li I 6708 Å equivalent widths from WiFeS spectra, and
classify stars as 'young' using the thresholds from the paper.

Paper reference: Section 2.3 of Arunima et al. (2026).

Classes
-------
SpectralLineMeasurer
    Measures EWs from (wave, flux, sigma) arrays.

Usage
-----
    from scocen.spectral_lines import SpectralLineMeasurer

    measurer = SpectralLineMeasurer(wave, flux, sigma)
    ew_ha, ew_ha_err  = measurer.halpha_ew()
    ew_li, ew_li_err  = measurer.lithium_ew(teff=4500.)
    is_ha_young       = measurer.classify_halpha_youth()
    is_li_young       = measurer.classify_lithium_youth(teff=4500.)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Vacuum rest wavelengths (Angstrom)
# ---------------------------------------------------------------------------
HALPHA_VAC = 6564.61    # Hα vacuum
LI_VAC     = 6707.856   # Li I resonance doublet (unresolved at R=7000), vacuum

# ---------------------------------------------------------------------------
# Hα continuum and line windows (Angstrom)
# ---------------------------------------------------------------------------
_HA_CONT_BLUE = (6530.0, 6550.0)
_HA_CONT_RED  = (6580.0, 6600.0)
_HA_LINE_WIN  = (6550.0, 6580.0)

# ---------------------------------------------------------------------------
# Li continuum and line windows (Angstrom)
# Tight local windows from Zerjal et al. (2021) for WiFeS R=7000
# ---------------------------------------------------------------------------
_LI_CONT_BLUE = (6700.0, 6706.0)
_LI_CONT_RED  = (6709.5, 6715.0)
_LI_LINE_WIN  = (LI_VAC - 1.4, LI_VAC + 1.4)   # ≈ (6706.46, 6709.26)

# ---------------------------------------------------------------------------
# Hα youth thresholds (Section 2.3 of paper)
# ---------------------------------------------------------------------------
HA_YOUNG_THRESHOLD      = -3.0   # Å: EW < -3 → WTTS/active young star
HA_MARGINAL_THRESHOLD   =  0.0   # Å: -3 ≤ EW < 0 → marginal emission
HA_AMBIGUOUS_THRESHOLD  =  2.0   # Å: 0 ≤ EW < 2 → ambiguous


class SpectralLineMeasurer:
    """
    Equivalent-width measurer for Hα and Li I 6708 Å.

    Parameters
    ----------
    wave : array-like
        Wavelength array in Angstrom.
    flux : array-like
        Flux array (arbitrary units; EW is a dimensionless ratio).
    sigma : array-like
        1-sigma uncertainty on flux.
    star_name : str, optional
        Used in log/print messages.
    """

    def __init__(
        self,
        wave: np.ndarray,
        flux: np.ndarray,
        sigma: np.ndarray,
        star_name: str = "",
    ) -> None:
        self.wave     = np.asarray(wave,  dtype=float)
        self.flux     = np.asarray(flux,  dtype=float)
        self.sigma    = np.asarray(sigma, dtype=float)
        self.star_name = star_name

    # ------------------------------------------------------------------
    # Public methods — Hα
    # ------------------------------------------------------------------

    def halpha_ew(self) -> tuple[float, float]:
        """
        Measure the Hα equivalent width via linear continuum normalisation
        and trapezoidal integration.

        Sign convention (matches the paper):
            EW < 0  → emission
            EW > 0  → absorption

        Uncertainty is computed from the rms scatter of the continuum
        residuals propagated through the integration:
            σ_EW = std(cont_residuals) × Δλ × √N_pixels

        Returns
        -------
        (ew, ew_err) : (float, float)
            EW and 1-sigma uncertainty in Angstrom.
            Returns (nan, nan) if there are insufficient points.
        """
        return self._measure_ew_halpha()

    def classify_halpha_youth(self) -> tuple[bool, str]:
        """
        Classify the star based on its Hα EW.

        Returns
        -------
        (is_young, classification) : (bool, str)
            is_young is True for EW < -3 Å (WTTS/active young star).
            classification is a descriptive string.
        """
        ew, _ = self.halpha_ew()
        if np.isnan(ew):
            return False, "Could not measure"
        if ew < -10:
            return True,  "CTTS (strong accretion)"
        elif ew < -3:
            return True,  "Young star (WTTS/active)"
        elif ew < 0:
            return False, "Marginal emission"
        elif ew < 2:
            return False, "Flat/weak absorption — ambiguous"
        else:
            return False, "Absorption — likely old/field star"

    # ------------------------------------------------------------------
    # Public methods — Li
    # ------------------------------------------------------------------

    def lithium_ew(self, teff: Optional[float] = None) -> tuple[float, float]:
        """
        Measure the Li I 6708 Å equivalent width using tight local continuum
        windows (Zerjal et al. 2021 for WiFeS R=7000).

        Parameters
        ----------
        teff : float, optional
            Effective temperature in K. Used only for logging the
            Teff-dependent threshold; not required for the EW measurement.

        Returns
        -------
        (ew_mA, ew_err_mA) : (float, float)
            EW and 1-sigma uncertainty in milli-Angstrom (mÅ),
            as used in the EAGLES input format.
            Returns (nan, nan) if there are insufficient points.
        """
        ew_ang, ew_err_ang = self._measure_ew_lithium()
        ew_mA     = ew_ang     * 1000.0
        ew_err_mA = ew_err_ang * 1000.0

        if teff is not None and not np.isnan(ew_mA):
            det_sigma = ew_mA / ew_err_mA if ew_err_mA > 0 else 0.0
            logger.debug(
                "%s (Teff=%.0f K): EW(Li) = %.1f ± %.1f mÅ (%.1fσ)",
                self.star_name, teff, ew_mA, ew_err_mA, det_sigma,
            )

        return ew_mA, ew_err_mA

    def classify_lithium_youth(self, teff: float) -> tuple[bool, str]:
        """
        Classify the star as young based on its Li EW relative to the
        EAGLES Teff-dependent threshold for stars younger than 50 Myr.

        Parameters
        ----------
        teff : float
            Effective temperature in K.

        Returns
        -------
        (is_young, classification) : (bool, str)
        """
        try:
            from scocen import eagles as eg
        except ImportError:
            raise ImportError(
                "EAGLES is required for Li youth classification. "
                "Install it from https://github.com/robdjeff/eagles"
            )
        threshold = float(eg.AT2EWm(np.array([np.log10(teff)]), 6 + np.log10(50))[0])

        ew_mA, ew_err_mA = self.lithium_ew(teff=teff)

        if np.isnan(ew_mA):
            return False, "Could not measure"

        det_sigma = ew_mA / ew_err_mA if ew_err_mA > 0 else 0.0

        if det_sigma < 2:
            return False, f"Non-detection (<2σ) — upper limit {2 * ew_err_mA:.0f} mÅ"
        elif ew_mA > threshold:
            return True,  f"Li detected — consistent with young star (threshold {threshold:.0f} mÅ at {teff:.0f} K)"
        else:
            return False, f"Li too weak for youth at Teff={teff:.0f} K (threshold {threshold:.0f} mÅ)"

    def li_expected_at_age(self, teff: float, age_myr: float = 15.0) -> float:
        """
        Expected EW(Li) in mÅ at a given age and Teff, from EAGLES.

        Parameters
        ----------
        teff : float
            Effective temperature in K.
        age_myr : float
            Age in Myr. Default 15 Myr (approximate Sco-Cen age).
        """
        try:
            from scocen import eagles as eg
            return float(
                eg.AT2EWm(np.array([np.log10(teff)]), np.array([np.log10(age_myr) + 6]))[0]
            )
        except ImportError:
            logger.warning("EAGLES not installed — cannot compute expected Li EW")
            return np.nan

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _measure_ew_halpha(self) -> tuple[float, float]:
        """
        Hα EW: linear continuum fit, trapezoidal integration.
        Uncertainty: std(cont_residuals) × Δλ × √N_line_pixels.
        """
        m_blue = (self.wave > _HA_CONT_BLUE[0]) & (self.wave < _HA_CONT_BLUE[1])
        m_red  = (self.wave > _HA_CONT_RED[0])  & (self.wave < _HA_CONT_RED[1])

        if m_blue.sum() < 5 or m_red.sum() < 5:
            logger.debug("%s: insufficient continuum points near Hα", self.star_name)
            return np.nan, np.nan

        cont_w = np.concatenate([self.wave[m_blue], self.wave[m_red]])
        cont_f = np.concatenate([self.flux[m_blue], self.flux[m_red]])
        p = np.polyfit(cont_w, cont_f, 1)

        m_line = (self.wave > _HA_LINE_WIN[0]) & (self.wave < _HA_LINE_WIN[1])
        if m_line.sum() < 10:
            logger.debug("%s: insufficient line pixels for Hα", self.star_name)
            return np.nan, np.nan

        w_line = self.wave[m_line]
        f_line = self.flux[m_line]
        cont_at_line = np.polyval(p, w_line)
        f_norm = f_line / cont_at_line

        ew = float(np.trapezoid(1.0 - f_norm, w_line))

        # Uncertainty: rms of normalised continuum residuals × pixel scale × √N
        cont_resid = np.concatenate([
            self.flux[m_blue] / np.polyval(p, self.wave[m_blue]) - 1,
            self.flux[m_red]  / np.polyval(p, self.wave[m_red])  - 1,
        ])
        noise_per_pixel = float(np.std(cont_resid))
        dwave  = float(np.median(np.diff(w_line)))
        n_pix  = int(m_line.sum())
        ew_err = noise_per_pixel * dwave * np.sqrt(n_pix)

        return ew, ew_err

    def _measure_ew_lithium(self) -> tuple[float, float]:
        """
        Li EW: 2nd-order polynomial continuum from tight local windows,
        narrow ±1.4 Å integration window.
        Returns (ew_Å, ew_err_Å).
        """
        if self.wave.min() > LI_VAC - 2 or self.wave.max() < LI_VAC + 2:
            logger.debug("%s: wavelength range does not cover Li line", self.star_name)
            return np.nan, np.nan

        m_cont = (
            ((self.wave > _LI_CONT_BLUE[0]) & (self.wave < _LI_CONT_BLUE[1]))
            | ((self.wave > _LI_CONT_RED[0])  & (self.wave < _LI_CONT_RED[1]))
        )
        if m_cont.sum() < 8:
            logger.debug("%s: insufficient continuum points near Li", self.star_name)
            return np.nan, np.nan

        p = np.polyfit(self.wave[m_cont], self.flux[m_cont], 2)

        m_line = (self.wave > _LI_LINE_WIN[0]) & (self.wave < _LI_LINE_WIN[1])
        if m_line.sum() < 5:
            logger.debug("%s: insufficient line pixels for Li", self.star_name)
            return np.nan, np.nan

        w_line = self.wave[m_line]
        f_line = self.flux[m_line]
        cont_at_line = np.polyval(p, w_line)
        f_norm = f_line / cont_at_line

        ew = float(np.trapezoid(1.0 - f_norm, w_line))

        # Uncertainty: same rms formula as Hα
        cont_resid     = self.flux[m_cont] / np.polyval(p, self.wave[m_cont]) - 1
        noise_per_pixel = float(np.std(cont_resid))
        dwave  = float(np.median(np.diff(w_line)))
        n_pix  = int(m_line.sum())
        ew_err = noise_per_pixel * dwave * np.sqrt(n_pix)

        return ew, ew_err

    @staticmethod
    def _li_threshold_fallback(teff: float) -> float:
        raise ImportError(
            "EAGLES is required for Li youth classification. "
            "Install it from https://github.com/robdjeff/eagles"
        )
