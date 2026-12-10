"""
scocen.utils
============
Small shared helpers used across the scocen package.
"""

from __future__ import annotations
import numpy as np


C_KMS = 299_792.458  # speed of light, km/s


def wavelength_air_to_vac(wave_air: np.ndarray) -> np.ndarray:
    """
    Convert air wavelengths to vacuum using the Ciddor (1996) formula.

    Parameters
    ----------
    wave_air : array
        Air wavelengths in Angstrom.

    Returns
    -------
    array
        Vacuum wavelengths in Angstrom.
    """
    wave_air = np.asarray(wave_air, dtype=float)
    sigma2 = (1e4 / wave_air) ** 2
    n = (
        1
        + 0.00008336624212083
        + 0.02408926869968 / (130.1065924522 - sigma2)
        + 0.0001599740894897 / (38.92568793293 - sigma2)
    )
    return wave_air * n


def rv_to_wavelength_shift(rv_kms: float, wave_rest: float) -> float:
    """Return the wavelength shift (Å) corresponding to a given RV (km/s)."""
    return wave_rest * rv_kms / C_KMS


def wavelength_shift_to_rv(delta_wave: float, wave_rest: float) -> float:
    """Return the RV (km/s) corresponding to a wavelength shift (Å)."""
    return C_KMS * delta_wave / wave_rest


def distance_from_parallax(parallax_mas: np.ndarray) -> np.ndarray:
    """
    Naive distance estimate: 1/parallax in pc.
    Only valid for high-SNR parallaxes (σ_π/π < 0.2).

    Parameters
    ----------
    parallax_mas : array
        Gaia parallax in milli-arcseconds.

    Returns
    -------
    array
        Distance in parsecs.
    """
    return 1000.0 / np.asarray(parallax_mas, dtype=float)


def absolute_magnitude(app_mag: np.ndarray, distance_pc: np.ndarray) -> np.ndarray:
    """Compute absolute magnitude from apparent magnitude and distance."""
    return np.asarray(app_mag) - 5.0 * np.log10(np.asarray(distance_pc) / 10.0)
