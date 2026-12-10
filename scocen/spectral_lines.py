"""
scocen.spectral_lines
=====================
Measure Hα and Li I 6708 Å equivalent widths from WiFeS spectra, and
classify stars as 'young' using the thresholds from the paper.

Paper reference: Section 2.3 of Srivastava et al. (2026).

Classes
-------
SpectralLineMeasurer
    Measures EWs from (wave, flux, sigma) arrays.

Usage
-----
    from scocen.spectral_lines import SpectralLineMeasurer

    measurer = SpectralLineMeasurer(wave, flux, sigma)
    ew_ha, ew_ha_err  = measurer.halpha_ew()
    ew_li, ew_li_err  = measurer.lithium_ew()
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
HALPHA_VAC = 6564.61   # Hα vacuum
LI_VAC     = 6707.76   # Li I 6708 vacuum (blend centre)
FE_VAC     = 6707.43   # nearby Fe I line (for deblending if needed)

# Continuum windows (Angstrom) — line-free regions either side of each feature
_HA_CONT_BLUE  = (6530.0, 6550.0)
_HA_CONT_RED   = (6580.0, 6600.0)
_HA_LINE_WIN   = (6550.0, 6580.0)

_LI_CONT_BLUE  = (6680.0, 6700.0)
_LI_CONT_RED   = (6720.0, 6740.0)
_LI_LINE_WIN   = (6700.0, 6718.0)

# Youth thresholds used in the paper (Section 2.3)
# Hα: EW < HA_YOUNG_THRESHOLD → emission → young
HA_YOUNG_THRESHOLD = 0.0   # Angstrom (EW < 0 = emission)

# Li youth is Teff-dependent; we use the boundary from Zerjal et al. 2023
# as a simple polynomial.  Values here are ew_li (mÅ) thresholds at given Teff.
_LI_YOUNG_TEFF = np.array([3500., 4000., 4500., 5000., 5500., 6000., 6500.])
_LI_YOUNG_EW   = np.array([ 400.,  380.,  350.,  300.,  200.,  120.,   80.])  # mÅ


class SpectralLineMeasurer:
    """
    Equivalent-width measurer for Hα and Li I 6708 Å.

    Parameters
    ----------
    wave : array-like
        Wavelength array in Angstrom (vacuum or air; must be consistent with
        the rest wavelengths used — vacuum by default).
    flux : array-like
        Flux array (arbitrary units; EW is dimensionless ratio).
    sigma : array-like
        1-sigma uncertainty on flux.
    """

    def __init__(
        self,
        wave: np.ndarray,
        flux: np.ndarray,
        sigma: np.ndarray,
        star_name: str = "",
    ) -> None:
        self.wave = np.asarray(wave, dtype=float)
        self.flux = np.asarray(flux, dtype=float)
        self.sigma = np.asarray(sigma, dtype=float)
        self.star_name = star_name

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def halpha_ew(self) -> tuple[float, float]:
        """
        Measure the Hα equivalent width via continuum normalisation and
        trapezoidal integration.

        Sign convention (matches the paper):
            EW < 0  → emission
            EW > 0  → absorption

        Returns
        -------
        (ew, ew_err) : (float, float)
            EW and 1-sigma uncertainty in Angstrom.
            Returns (nan, nan) if there are insufficient continuum or line points.
        """
        return self._measure_ew(
            rest_wavelength=HALPHA_VAC,
            cont_blue=_HA_CONT_BLUE,
            cont_red=_HA_CONT_RED,
            line_window=_HA_LINE_WIN,
            min_cont_pts=5,
            min_line_pts=10,
            feature_name="H-alpha",
        )

    def lithium_ew(self) -> tuple[float, float]:
        """
        Measure the Li I 6708 Å equivalent width.

        Returns
        -------
        (ew_mA, ew_err_mA) : (float, float)
            EW and 1-sigma uncertainty in milli-Angstrom (mÅ),
            as used in the EAGLES input format.
        """
        ew_ang, ew_err_ang = self._measure_ew(
            rest_wavelength=LI_VAC,
            cont_blue=_LI_CONT_BLUE,
            cont_red=_LI_CONT_RED,
            line_window=_LI_LINE_WIN,
            min_cont_pts=5,
            min_line_pts=5,
            feature_name="Li I 6708",
        )
        return ew_ang * 1000.0, ew_err_ang * 1000.0  # Å → mÅ

    def classify_halpha_youth(self) -> bool:
        """
        Return True if the star shows Hα emission (ew_ha < threshold).
        Uses the same criterion as Section 2.3 of the paper.
        """
        ew, _ = self.halpha_ew()
        if np.isnan(ew):
            return False
        return ew < HA_YOUNG_THRESHOLD

    def classify_lithium_youth(self, teff: float) -> bool:
        """
        Return True if the Li EW exceeds the age-dependent threshold
        at the given effective temperature.

        Parameters
        ----------
        teff : float
            Effective temperature in Kelvin.
        """
        ew_mA, _ = self.lithium_ew()
        if np.isnan(ew_mA):
            return False
        threshold = float(np.interp(teff, _LI_YOUNG_TEFF, _LI_YOUNG_EW))
        return ew_mA > threshold

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _measure_ew(
        self,
        rest_wavelength: float,
        cont_blue: tuple[float, float],
        cont_red: tuple[float, float],
        line_window: tuple[float, float],
        min_cont_pts: int,
        min_line_pts: int,
        feature_name: str,
    ) -> tuple[float, float]:
        """
        Generic EW measurement: fit linear continuum, normalise, integrate.
        """
        m_blue = (self.wave > cont_blue[0]) & (self.wave < cont_blue[1])
        m_red  = (self.wave > cont_red[0])  & (self.wave < cont_red[1])

        if m_blue.sum() < min_cont_pts or m_red.sum() < min_cont_pts:
            logger.debug(
                "%s %s: insufficient continuum points", self.star_name, feature_name
            )
            return np.nan, np.nan

        cont_w = np.concatenate([self.wave[m_blue], self.wave[m_red]])
        cont_f = np.concatenate([self.flux[m_blue], self.flux[m_red]])
        p = np.polyfit(cont_w, cont_f, 1)

        m_line = (self.wave > line_window[0]) & (self.wave < line_window[1])
        if m_line.sum() < min_line_pts:
            logger.debug(
                "%s %s: insufficient line pixels", self.star_name, feature_name
            )
            return np.nan, np.nan

        w_line = self.wave[m_line]
        f_line = self.flux[m_line]
        s_line = self.sigma[m_line]

        cont_at_line = np.polyval(p, w_line)
        f_norm = f_line / cont_at_line

        # EW = integral of (1 - f_norm) dλ, trapezoidal
        ew = float(np.trapezoid(1.0 - f_norm, w_line))

        # Uncertainty from continuum scatter propagated through normalisation
        cont_pixels = np.concatenate([self.flux[m_blue], self.flux[m_red]])
        cont_cont   = np.concatenate([
            np.polyval(p, self.wave[m_blue]),
            np.polyval(p, self.wave[m_red]),
        ])
        cont_snr = float(np.median(np.abs(cont_cont / (cont_pixels - cont_cont + 1e-30))))
        # Width of line window times 1/SNR gives rough EW uncertainty
        line_width = line_window[1] - line_window[0]
        ew_err = line_width / max(cont_snr, 1.0)

        return ew, ew_err
