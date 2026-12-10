"""
scocen.radial_velocity
======================
Radial-velocity measurement from WiFeS spectra via template cross-correlation
(CCF) with a maximum-likelihood-narrowing (MLN) uncertainty fallback, plus
sky-line correction.

Paper reference: Section 2 of Srivastava et al. (2026).

Classes
-------
RVPipeline
    End-to-end RV pipeline for a single spectrum or a directory of spectra.

Usage
-----
    from scocen.radial_velocity import RVPipeline

    pipeline = RVPipeline(template_dir="path/to/templates/")
    rv, rv_err, teff_best = pipeline.measure("spectrum.fits")
    corrected_rv = pipeline.apply_sky_correction("spectrum.fits", rv)
"""

from __future__ import annotations

import os
import glob
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import astropy.io.fits as fits
from scipy.interpolate import InterpolatedUnivariateSpline
from scipy.ndimage import gaussian_filter1d
from astropy.stats import sigma_clip

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
C_KMS = 299_792.458  # speed of light, km/s

# Telluric / airglow regions to mask during cross-correlation (Angstrom)
DEFAULT_BAD_REGIONS = [
    (6860, 6940),   # O2 B band
    (7590, 7700),   # O2 A band
    (7150, 7300),   # H2O
    (8100, 8400),   # H2O
    (5555, 5585),   # [O I] 5577 airglow
    (6285, 6325),   # [O I] 6300 airglow
    (6340, 6385),   # [O I] 6363
    (6550, 6575),   # H-alpha (masked if in emission)
    (7200, 7400),   # OH Meinel forest
]

# Sky emission lines used for instrumental correction (Section 2 of paper)
SKY_LINES = {
    5577.35: "high",    # [O I] — very strong
    6300.31: "high",    # [O I] — strong
    6363.78: "medium",  # [O I] — weaker
    6863.97: "medium",  # OH Meinel
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class RVResult:
    """Result of a single-spectrum RV measurement."""
    spec_file: str
    rv: float                        # barycentric-corrected RV, km/s
    rv_err: float                    # 1-sigma uncertainty, km/s
    teff_best: Optional[float]       # temperature of the best-matching template, K
    sky_correction: float = 0.0      # applied sky-line correction, km/s
    used_mln_fallback: bool = False  # True if MLN uncertainty was used


@dataclass
class SpectrumData:
    """Raw data read from a WiFeS spectrum FITS file."""
    wave_log: np.ndarray     # log-spaced wavelength grid
    flux_log: np.ndarray     # flux on log grid
    sigma_log: np.ndarray    # uncertainty on log grid
    sky: np.ndarray          # sky spectrum (original pixel grid)
    wave_orig: np.ndarray    # original wavelength grid
    rv_corr: float           # barycentric correction from header, km/s
    ra: float
    dec: float
    obj_name: str
    n_pixels: int


# ---------------------------------------------------------------------------
# RVPipeline
# ---------------------------------------------------------------------------
class RVPipeline:
    """
    End-to-end radial-velocity pipeline for WiFeS spectra.

    Parameters
    ----------
    template_dir : str or Path
        Directory containing BT-Settl template spectra (HDF5 format).
    dv_kms : float
        Desired velocity resolution of the log-wavelength grid, km/s.
        Default 1.5 km/s (matches the paper).
    search_width_pix : int
        Half-width of the CCF peak search window, in pixels.
    edge_pix : int
        Pixels to trim from each edge of the log grid before cross-correlating.
    bad_regions : list of (float, float)
        Wavelength intervals (Angstrom) to mask during cross-correlation.
        Defaults to DEFAULT_BAD_REGIONS.
    """

    def __init__(
        self,
        template_dir: str | Path,
        dv_kms: float = 1.5,
        search_width_pix: int = 200,
        edge_pix: int = 50,
        bad_regions: list[tuple[float, float]] | None = None,
    ) -> None:
        self.template_dir = Path(template_dir)
        self.dv_kms = dv_kms
        self.search_width_pix = search_width_pix
        self.edge_pix = edge_pix
        self.bad_regions = bad_regions if bad_regions is not None else DEFAULT_BAD_REGIONS
        self._templates: dict[float, np.ndarray] = {}  # cache: teff -> template array

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def measure(self, spectrum_path: str | Path) -> RVResult:
        """
        Measure the radial velocity of a single spectrum.

        Runs the full pipeline:
          1. Read and interpolate spectrum onto a log-wavelength grid.
          2. Cross-correlate against each template to find the best-fit Teff and coarse RV.
          3. Refine RV with the maximum-likelihood-narrowing (MLN) method.
          4. Estimate uncertainty (parabolic fit; MLN profile fallback if needed).

        Parameters
        ----------
        spectrum_path : str or Path
            Path to a WiFeS spectrum FITS file.

        Returns
        -------
        RVResult
        """
        spec = self._read_spectrum(spectrum_path)
        mask = self._build_mask(spec.wave_log)
        rv, rv_err, teff_best, used_mln = self._fit_all_templates(spec, mask)
        return RVResult(
            spec_file=str(Path(spectrum_path).name),
            rv=rv + spec.rv_corr,
            rv_err=rv_err,
            teff_best=teff_best,
            used_mln_fallback=used_mln,
        )

    def apply_sky_correction(
        self,
        spectrum_path: str | Path,
        rv_measured: float,
    ) -> float:
        """
        Correct the measured RV for the instrumental wavelength offset by
        fitting Gaussian profiles to known sky emission lines.

        Parameters
        ----------
        spectrum_path : str or Path
            Path to the same spectrum FITS file.
        rv_measured : float
            RV from :meth:`measure`, km/s.

        Returns
        -------
        float
            Corrected RV, km/s.
        """
        spec = self._read_spectrum(spectrum_path)
        correction = self._fit_sky_lines(spec.wave_orig, spec.sky)
        return rv_measured - correction

    def measure_batch(
        self,
        spectrum_dir: str | Path,
        pattern: str = "*.spec.det1.fits",
        n_jobs: int = -1,
        apply_sky: bool = True,
    ) -> list[RVResult]:
        """
        Measure RVs for all spectra in a directory, in parallel.

        Parameters
        ----------
        spectrum_dir : str or Path
        pattern : str
            Glob pattern for spectrum files.
        n_jobs : int
            Number of parallel workers. -1 uses all available CPUs.
        apply_sky : bool
            If True, apply sky-line correction to each result.

        Returns
        -------
        list of RVResult
        """
        from multiprocessing import Pool, cpu_count

        paths = sorted(Path(spectrum_dir).glob(pattern))
        if not paths:
            raise FileNotFoundError(f"No spectra found in {spectrum_dir} matching {pattern}")

        workers = cpu_count() if n_jobs == -1 else n_jobs
        logger.info("Processing %d spectra with %d workers", len(paths), workers)

        with Pool(workers) as pool:
            results = pool.map(self._measure_one, [str(p) for p in paths])

        if apply_sky:
            results = [self._apply_sky_to_result(r, paths[i]) for i, r in enumerate(results)]

        return results

    # ------------------------------------------------------------------
    # Internal helpers — spectrum I/O
    # ------------------------------------------------------------------

    def _read_spectrum(self, path: str | Path) -> SpectrumData:
        """
        Read a WiFeS FITS spectrum and interpolate onto a log-wavelength grid.
        """
        path = str(path)
        with fits.open(path) as hdul:
            hdr = hdul[0].header
            flux_orig = hdul[0].data
            sigma_orig = hdul[1].data
            try:
                sky = hdul[3].data if not str(Path(path).name[0]).isdigit() else hdul[2].data
            except IndexError:
                logger.warning("No sky extension in %s — sky correction will be zero", path)
                sky = np.zeros_like(flux_orig)

            rv_corr = hdr.get("RADVEL", 0.0) * 1731.48  # AU/day -> km/s
            crval = hdr["CRVAL1"]
            cdelt = hdr["CDELT1"]
            n_pix = flux_orig.shape[0]
            wave_orig = np.arange(n_pix) * cdelt + crval
            ra = hdr.get("RA", 0.0)
            dec = hdr.get("DEC", 0.0)
            obj_name = hdr.get("OBJECT", "")

        # Build log-spaced wavelength grid
        log_step = self.dv_kms / C_KMS
        wave_min = wave_orig[self.edge_pix]
        wave_max = wave_orig[-self.edge_pix - 1]
        n_log = int(np.log(wave_max / wave_min) / log_step)
        wave_log = wave_min * np.exp(log_step * np.arange(n_log))

        good = np.isfinite(flux_orig) & np.isfinite(sigma_orig) & (sigma_orig > 0)
        spl_flux = InterpolatedUnivariateSpline(wave_orig[good], flux_orig[good], k=3)
        spl_sig = InterpolatedUnivariateSpline(wave_orig[good], sigma_orig[good], k=3)
        flux_log = spl_flux(wave_log)
        sigma_log = spl_sig(wave_log)

        return SpectrumData(
            wave_log=wave_log,
            flux_log=flux_log,
            sigma_log=sigma_log,
            sky=sky,
            wave_orig=wave_orig,
            rv_corr=rv_corr,
            ra=ra,
            dec=dec,
            obj_name=obj_name,
            n_pixels=n_log,
        )

    # ------------------------------------------------------------------
    # Internal helpers — masking
    # ------------------------------------------------------------------

    def _build_mask(self, wave_log: np.ndarray) -> np.ndarray:
        """
        Boolean mask: True = pixel is usable for cross-correlation.
        Removes edge pixels and bad (telluric / airglow) regions.
        """
        mask = np.ones(len(wave_log), dtype=bool)
        mask[: self.edge_pix] = False
        mask[-self.edge_pix :] = False
        for w0, w1 in self.bad_regions:
            mask[(wave_log >= w0) & (wave_log <= w1)] = False
        return mask

    # ------------------------------------------------------------------
    # Internal helpers — cross-correlation
    # ------------------------------------------------------------------

    def _fit_all_templates(
        self,
        spec: SpectrumData,
        mask: np.ndarray,
    ) -> tuple[float, float, Optional[float], bool]:
        """
        Cross-correlate the spectrum against all templates, returning the
        best-fit RV, uncertainty, and template temperature.

        Returns (rv_kms, rv_err_kms, teff_best, used_mln_fallback).
        """
        # TODO: implement full CCF + MLN — replace stub with logic from real_one.py
        raise NotImplementedError(
            "Full CCF implementation will be populated from real_one.py. "
            "See scripts/part1_rv/run_rv_pipeline.py for the working version."
        )

    def _measure_one(self, path: str) -> RVResult:
        """Wrapper for Pool.map (must be picklable)."""
        return self.measure(path)

    def _apply_sky_to_result(self, result: RVResult, path: Path) -> RVResult:
        corrected = self.apply_sky_correction(path, result.rv)
        result.sky_correction = result.rv - corrected
        result.rv = corrected
        return result

    # ------------------------------------------------------------------
    # Internal helpers — sky-line correction
    # ------------------------------------------------------------------

    def _fit_sky_lines(
        self,
        wave: np.ndarray,
        sky: np.ndarray,
        window_ang: float = 10.0,
    ) -> float:
        """
        Fit Gaussians to known sky emission lines and return the median
        instrumental velocity offset (km/s) to subtract from measured RVs.

        Parameters
        ----------
        wave : array
            Wavelength array (Angstrom).
        sky : array
            Sky spectrum flux.
        window_ang : float
            Half-window around each sky line for fitting (Angstrom).

        Returns
        -------
        float
            Median velocity offset in km/s (positive = red-shifted sky lines
            → subtract from stellar RV).
        """
        from scipy.optimize import curve_fit

        def _gaussian(x, amp, cen, wid, cont):
            return cont + amp * np.exp(-((x - cen) / wid) ** 2)

        offsets = []
        for line_rest, strength in SKY_LINES.items():
            mask = (wave > line_rest - window_ang) & (wave < line_rest + window_ang)
            if mask.sum() < 12:
                continue
            w, f = wave[mask], sky[mask]
            n = len(w)
            n_wing = max(3, n // 5)
            cont_level = np.median(np.concatenate([f[:n_wing], f[-n_wing:]]))
            amp0 = f.max() - cont_level
            try:
                popt, _ = curve_fit(
                    _gaussian,
                    w, f,
                    p0=[amp0, line_rest, 1.0, cont_level],
                    maxfev=2000,
                )
                _, cen_fit, _, _ = popt
                offset_kms = (cen_fit - line_rest) / line_rest * C_KMS
                if abs(offset_kms) < 50:  # sanity check
                    offsets.append(offset_kms)
            except RuntimeError:
                logger.debug("Sky-line fit failed for %.2f Å", line_rest)

        if not offsets:
            logger.warning("No sky lines fitted — returning zero correction")
            return 0.0

        return float(np.median(offsets))
