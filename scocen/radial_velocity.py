"""
scocen.radial_velocity
======================
Radial-velocity measurement from WiFeS spectra via template cross-correlation
(CCF) with a maximum-likelihood-narrowing (MLN) uncertainty fallback, plus
sky-line correction.

Paper reference: Section 2 of Arunima et al. (2026).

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

import glob
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import astropy.io.fits as pyfits
import scipy.optimize as op
from astropy.stats import sigma_clip
from scipy.interpolate import InterpolatedUnivariateSpline
from scipy.ndimage import gaussian_filter1d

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
    (5875, 5905),   # Na D sky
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
    rv_err: float                    # 1-sigma uncertainty, km/s (chi2-scaled)
    rv_err_formal: float = np.nan    # formal (pre-chi2-scaling) uncertainty, km/s
    chi2_scale: float = 1.0          # factor applied to rv_err: sqrt(chi2 * c/dv/R)
    teff_best: Optional[float] = None
    sky_correction: float = 0.0      # applied sky-line correction, km/s
    used_mln_fallback: bool = False  # True if MLN profile-likelihood fallback was used
    snr: Optional[float] = None      # continuum SNR per pixel (see _calculate_snr)


@dataclass
class SpectrumData:
    """Processed data from a WiFeS spectrum FITS file, ready for cross-correlation."""
    wave_log: np.ndarray      # log-spaced wavelength grid
    flux_log_raw: np.ndarray  # flux on log grid, before continuum normalisation
    flux_log: np.ndarray      # continuum-normalised, smoothed flux on log grid
    sigma_log: np.ndarray     # uncertainty on log grid (also normalised)
    sky: np.ndarray           # sky spectrum (original pixel grid)
    wave_orig: np.ndarray     # original (linear) wavelength grid
    n_log: int                # number of log-grid pixels
    rv_corr: float            # barycentric correction from header, km/s
    ra: float
    dec: float
    obj_name: str


# ---------------------------------------------------------------------------
# RVPipeline
# ---------------------------------------------------------------------------
class RVPipeline:
    """
    End-to-end radial-velocity pipeline for WiFeS spectra.

    Parameters
    ----------
    template_dir : str or Path
        Directory containing BT-Settl template spectra (.npz pre-convolved,
        or .h5 raw PHOENIX; .npz is used if present and is much faster).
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
    resolving_power : float
        Spectral resolving power R used for Gaussian LSF convolution of
        templates. Default 7000 (WiFeS red arm).
    lam_ref : float
        Reference wavelength (Å) for LSF calculation.  Default 6300.
    """

    def __init__(
        self,
        template_dir: str | Path,
        dv_kms: float = 1.5,
        search_width_pix: int = 200,
        edge_pix: int = 50,
        bad_regions: list[tuple[float, float]] | None = None,
        resolving_power: float = 7000.0,
        lam_ref: float = 6300.0,
    ) -> None:
        self.template_dir = Path(template_dir)
        self.dv_kms = dv_kms
        self.search_width_pix = search_width_pix
        self.edge_pix = edge_pix
        self.bad_regions = bad_regions if bad_regions is not None else DEFAULT_BAD_REGIONS
        self.resolving_power = resolving_power
        self.lam_ref = lam_ref

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def measure(self, spectrum_path: str | Path) -> RVResult:
        """
        Measure the radial velocity of a single spectrum.

        Pipeline:
          1. Read spectrum → log-wavelength grid + continuum normalisation.
          2. FFT cross-correlate against each template → coarse RV + best Teff.
          3. MLN fine-fit + sigma-clipping re-fit around coarse RV.
          4. Curvature-based uncertainty; profile-likelihood fallback if needed.

        Parameters
        ----------
        spectrum_path : str or Path

        Returns
        -------
        RVResult
        """
        spec = self._read_spectrum(spectrum_path)
        mask = self._build_mask(spec.wave_log)
        rv, rv_err, rv_err_formal, chi2_scale, teff_best, used_mln = self._fit_all_templates(spec, mask)
        snr = self._calculate_snr(spec)
        return RVResult(
            spec_file=str(Path(spectrum_path).name),
            rv=rv,
            rv_err=rv_err,
            rv_err_formal=rv_err_formal,
            chi2_scale=chi2_scale,
            teff_best=teff_best,
            used_mln_fallback=used_mln,
            snr=snr,
        )

    def apply_sky_correction(
        self,
        spectrum_path: str | Path,
        rv_measured: float,
    ) -> float:
        """
        Correct the measured RV for the instrumental wavelength offset by
        fitting Gaussians to known sky emission lines.

        Parameters
        ----------
        spectrum_path : str or Path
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
        pattern: str = "*WiFeS-Red*.spec.det1.fits",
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
            raise FileNotFoundError(
                f"No spectra found in {spectrum_dir} matching {pattern}"
            )

        workers = cpu_count() if n_jobs == -1 else n_jobs
        logger.info("Processing %d spectra with %d workers", len(paths), workers)

        with Pool(workers) as pool:
            results = pool.map(self._measure_one, [str(p) for p in paths])

        if apply_sky:
            results = [
                self._apply_sky_to_result(r, paths[i])
                for i, r in enumerate(results)
            ]

        return results

    # ------------------------------------------------------------------
    # Spectrum I/O and preprocessing
    # ------------------------------------------------------------------

    def _read_spectrum(self, path: str | Path) -> SpectrumData:
        """
        Read a WiFeS FITS spectrum, clean bad pixels, build a log-wavelength
        grid, and return a continuum-normalised SpectrumData object.
        """
        path = str(path)
        hd = pyfits.open(path)
        hdr = hd[0].header
        flux = hd[0].data
        sigma = (
            np.sqrt(hd[1].data)
            if len(hd) > 1
            else np.ones_like(flux) * np.nan
        )

        # Sky spectrum (extension index depends on whether file is auto- or
        # manually-extracted; manually-extracted files start with a digit)
        try:
            sky = (
                hd[2].data
                if Path(path).name[0].isdigit()
                else hd[3].data
            )
        except IndexError:
            logger.warning("No sky extension in %s — sky correction will be zero", path)
            sky = np.zeros_like(flux)
        hd.close()

        crval1 = hdr["CRVAL1"]
        cdelt1 = hdr["CDELT1"]
        npix = flux.shape[0]
        wave_orig = np.arange(npix) * cdelt1 + crval1

        rv_corr = hdr.get("RADVEL", 0.0) * 1731.48  # AU/day → km/s
        ra       = hdr.get("RA",     0.0)
        dec      = hdr.get("DEC",    0.0)
        obj_name = hdr.get("OBJECT", "")

        # --- bad pixel removal ---
        # Note: flux <= 0 is NOT included — sky-subtracted spectra
        # legitimately have negative flux values and this cut removes too much.
        bad = (
            (sigma <= 0)
            | np.isnan(sigma)
            | np.isnan(flux)
            | (flux <= 0)   
            | (sigma > 2 * np.nanmedian(sigma))
            | (wave_orig < 5900)       # blue end: splice artefacts / air-vac issues
        )
        wave_clean = wave_orig[~bad]
        flux_clean = flux[~bad]
        sigma_clean = sigma[~bad]
        # Safety: if flux<=0 leaves too few pixels (bad spectrum / sky-only
        # detector slice), retry without that cut.
        if len(wave_clean) < 100:
            bad_relaxed = (
                (sigma <= 0)
                | np.isnan(sigma)
                | np.isnan(flux)
                | (sigma > 2 * np.nanmedian(sigma))
                | (wave_orig < 5900)
            )
            wave_clean  = wave_orig[~bad_relaxed]
            flux_clean  = flux[~bad_relaxed]
            sigma_clean = sigma[~bad_relaxed]
            logger.warning(
                "%s: flux<=0 cut left <100 pixels; retrying without it (%d pixels)",
                Path(path).name, len(wave_clean),
            )
        # --- log-wavelength grid ---
        dlambda_factor = np.exp(self.dv_kms / C_KMS)
        n_log = int(
            np.floor(
                np.log(wave_clean.max() / wave_clean.min())
                / np.log(dlambda_factor)
            )
        ) + 1
        wave_log = wave_clean.min() * np.exp(
            np.log(wave_clean.max() / wave_clean.min()) / n_log * np.arange(n_log)
        )

        if len(wave_clean) < 10:
            raise ValueError(
                f"Only {len(wave_clean)} clean pixels remain after bad-pixel removal "
                f"in {Path(path).name} — check the spectrum."
            )

        spl_flux  = InterpolatedUnivariateSpline(wave_clean, flux_clean,  k=3)
        spl_sigma = InterpolatedUnivariateSpline(wave_clean, sigma_clean, k=3)
        flux_log_raw  = spl_flux(wave_log)
        sigma_log_raw = spl_sigma(wave_log)

        # --- continuum normalisation ---
        flux_log_norm, _, sigma_log = self._smooth_normalise(
            wave_log, flux_log_raw.copy(), sigma=sigma_log_raw.copy()
        )

        return SpectrumData(
            wave_log=wave_log,
            flux_log_raw=flux_log_raw,
            flux_log=flux_log_norm,
            sigma_log=sigma_log,
            sky=sky,
            wave_orig=wave_orig,
            n_log=n_log,
            rv_corr=rv_corr,
            ra=ra,
            dec=dec,
            obj_name=obj_name,
        )

    # ------------------------------------------------------------------
    # Continuum normalisation
    # ------------------------------------------------------------------

    @staticmethod
    def _remove_continuum_iterative(
        wave_log: np.ndarray,
        flux_log: np.ndarray,
        order: int = 4,
        sigma: float = 2.5,
        iters: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Iterative polynomial continuum fit + normalisation."""
        flux = flux_log.copy()
        mask = np.isfinite(flux)
        p = np.zeros(order + 1)
        for _ in range(iters):
            p = np.polyfit(wave_log[mask], flux[mask], order)
            model = np.polyval(p, wave_log)
            resid = flux - model
            clipped = sigma_clip(resid, sigma=sigma, maxiters=1)
            mask = ~clipped.mask
        continuum = np.polyval(p, wave_log)
        return flux / continuum, continuum

    def _smooth_normalise(
        self,
        wave_log: np.ndarray,
        flux_log: np.ndarray,
        smooth_distance: int = 501,
        sigma: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """
        Median-normalise, remove iterative polynomial continuum, then subtract
        a running mean.  Mirrors the smoothing_normalising() function in real_one.py.
        """
        med = np.nanmedian(flux_log)
        if med == 0:
            med = 1.0
        flux_log = flux_log / med
        if sigma is not None:
            sigma = sigma / med

        flux_log, continuum = self._remove_continuum_iterative(wave_log, flux_log)
        if sigma is not None:
            sigma = sigma / continuum

        flux_log = flux_log - np.convolve(
            flux_log, np.ones(smooth_distance) / smooth_distance, mode="same"
        )

        return flux_log, continuum, sigma

    # ------------------------------------------------------------------
    # Masking
    # ------------------------------------------------------------------

    def _build_mask(self, wave_log: np.ndarray) -> np.ndarray:
        """
        Boolean mask: True = pixel usable for cross-correlation.
        Removes edge pixels and bad (telluric / airglow) wavelength regions.
        """
        mask = np.ones(len(wave_log), dtype=bool)
        mask[: self.edge_pix]  = False
        mask[-self.edge_pix :] = False
        for w0, w1 in self.bad_regions:
            mask[(wave_log >= w0) & (wave_log <= w1)] = False
        return mask

    # ------------------------------------------------------------------
    # Template loading
    # ------------------------------------------------------------------

    def _load_template(
        self, template_file: str, target_wave: np.ndarray
    ) -> tuple[np.ndarray, Optional[float]]:
        """
        Load and convolve a BT-Settl template, then interpolate onto
        target_wave (the observed log-wavelength grid).

        Supports:
          - .npz  pre-convolved (fast path, used in the paper)
          - .h5   raw PHOENIX HDF5

        Returns (tpl_flux_log_normalised, teff)
        """
        if template_file.endswith(".npz"):
            data = np.load(template_file)
            tpl_wave = data["tpl_wave_conv"]
            tpl_flux_conv = data["tpl_flux_conv"]
            teff = None   # Teff not stored in .npz; derive from filename if needed
        elif template_file.endswith(".h5"):
            with h5py.File(template_file, "r") as fh5:
                tpl_wave = fh5["/PHOENIX_SPECTRUM/wl"][()]
                tpl_flux_conv = 10.0 ** fh5["/PHOENIX_SPECTRUM/flux"][()]
            tpl_wave = self._wavelength_vac_to_air(tpl_wave)
            sort_idx = np.argsort(tpl_wave)
            tpl_wave = tpl_wave[sort_idx]
            tpl_flux_conv = tpl_flux_conv[sort_idx]
            tpl_flux_conv = self._convolve_template(tpl_wave, tpl_flux_conv)
            teff = self._teff_from_filename(template_file)
        else:
            raise ValueError(f"Unsupported template format: {template_file}")

        interp = InterpolatedUnivariateSpline(tpl_wave, tpl_flux_conv, k=3)
        tpl_flux_log = interp(target_wave)

        # normalise template the same way as the observed spectrum
        tpl_flux_norm, _ = self._smooth_normalise(target_wave, tpl_flux_log)[:2]

        return tpl_flux_norm, teff

    def _convolve_template(
        self,
        tpl_wave: np.ndarray,
        tpl_flux: np.ndarray,
        lam_window: float = 50.0,
    ) -> np.ndarray:
        """
        Convolve a high-resolution template with a Gaussian LSF matching the
        WiFeS red arm resolving power at self.lam_ref.
        """
        lam_ref = self.lam_ref
        sel = (tpl_wave >= lam_ref - lam_window) & (tpl_wave <= lam_ref + lam_window)
        dl_tpl = (
            np.median(np.diff(tpl_wave[sel]))
            if sel.sum() >= 5
            else np.median(np.diff(tpl_wave))
        )
        FWHM = lam_ref / self.resolving_power
        sigma_A   = FWHM / 2.355
        sigma_pix = max(sigma_A / dl_tpl, 1.0)
        return gaussian_filter1d(tpl_flux, sigma_pix, mode="nearest")

    @staticmethod
    def _teff_from_filename(path: str) -> Optional[float]:
        """Try to extract Teff from a template filename (e.g. 'lte04000-...')."""
        import re
        m = re.search(r"lte0*(\d{3,5})", Path(path).name)
        if m:
            return float(m.group(1)) * (10 if len(m.group(1)) <= 3 else 1)
        return None

    # ------------------------------------------------------------------
    # Cross-correlation
    # ------------------------------------------------------------------

    def _correlate(
        self,
        obs_flux: np.ndarray,
        tpl_flux: np.ndarray,
        mask: np.ndarray,
        drv: float,
    ) -> tuple[float, int, float]:
        """
        FFT cross-correlation (which=1 in real_one.py).

        Returns (coarse_rv_kms, best_offset_pix, peak_value).
        """
        cor = np.fft.irfft(
            np.fft.rfft(obs_flux * mask)
            * np.conj(np.fft.rfft(tpl_flux * mask))
        )
        cor = np.fft.fftshift(cor)
        cor_norm = cor / np.sqrt(np.sum((tpl_flux * mask) ** 2))

        center = len(cor_norm) // 2
        sw = self.search_width_pix
        window = cor_norm[center - sw : center + sw]
        best_offset = int(np.argmax(window)) - sw
        coarse_rv   = best_offset * drv
        peak        = float(np.max(window))

        return coarse_rv, best_offset, peak

    def _correlate_direct(
        self,
        obs_flux: np.ndarray,
        tpl_flux: np.ndarray,
        mask: np.ndarray,
        drv: float,
    ) -> tuple[float, int, float]:
        """
        Direct (np.correlate) cross-correlation — which=2 in real_one.py.
        Used as a second pass on the best template to refine the coarse RV
        before the MLN fine fit.
        """
        cor = np.correlate(obs_flux * mask, tpl_flux * mask, mode="same")
        cor_norm = cor / np.sqrt(np.sum((tpl_flux * mask) ** 2))

        center = len(cor_norm) // 2
        sw = self.search_width_pix
        window = cor_norm[center - sw : center + sw]
        best_offset = int(np.argmax(window)) - sw
        coarse_rv   = best_offset * drv
        peak        = float(np.max(window))

        return coarse_rv, best_offset, peak
        
    # ------------------------------------------------------------------
    # Maximum-likelihood fine fit
    # ------------------------------------------------------------------

    @staticmethod
    def _rv_fit_mlnlike(
        shift_pixels: float,
        modft: np.ndarray,
        data: np.ndarray,
        errors: np.ndarray,
        gaussian_offset: float,
        mask: np.ndarray,
    ) -> float:
        """
        Minus log-likelihood for a pixel shift (Fourier shift theorem).
        Masked pixels are down-weighted via inflated errors.
        """
        n = len(data)
        freqs = np.arange(len(modft))
        shifted_mod = np.fft.irfft(
            modft * np.exp(-2j * np.pi * freqs / n * shift_pixels), n=n
        )
        resid = (data - shifted_mod) / errors
        return -np.sum(np.log(np.exp(-0.5 * resid[mask] ** 2) + gaussian_offset))

    def _estimate_rv_uncertainty_curvature(
        self,
        x: float,
        modft: np.ndarray,
        data: np.ndarray,
        errors: np.ndarray,
        mask: np.ndarray,
        drv: float,
    ) -> float:
        """Parabolic (Hessian) uncertainty estimate. Returns σ_RV in km/s."""
        f0 = self._rv_fit_mlnlike(x, modft, data, errors, 1e-4, mask)
        for h in [0.25, 0.5, 1.0, 2.0, 4.0]:
            fp = self._rv_fit_mlnlike(x + h, modft, data, errors, 1e-4, mask)
            fm = self._rv_fit_mlnlike(x - h, modft, data, errors, 1e-4, mask)
            denom = fp + fm - 2 * f0
            if not np.isfinite(denom) or abs(denom) < 1e-12:
                continue
            hess_inv = h * h / denom
            if hess_inv > 0:
                return float(np.sqrt(hess_inv) * drv)
        return np.nan

    def _estimate_rv_uncertainty_profile(
        self,
        x: float,
        modft: np.ndarray,
        data: np.ndarray,
        errors: np.ndarray,
        mask: np.ndarray,
        drv: float,
        scan_pix: int = 10,
        ngrid: int = 801,
    ) -> float:
        """
        Profile-likelihood (robust) uncertainty estimate.
        Scans ±scan_pix pixels and finds the Δ(−lnL) = 0.5 crossings.
        Returns σ_RV in km/s.
        """
        xs = np.linspace(x - scan_pix, x + scan_pix, ngrid)
        fs = np.array([
            self._rv_fit_mlnlike(xx, modft, data, errors, 1e-4, mask)
            for xx in xs
        ])
        fmin   = fs.min()
        target = fmin + 0.5
        imin   = int(fs.argmin())

        def _crossing(indices):
            for i in indices:
                if fs[i] >= target:
                    x1, x2 = xs[i], xs[i + 1] if i + 1 < len(xs) else xs[i]
                    y1, y2 = fs[i], fs[i + 1] if i + 1 < len(fs) else fs[i]
                    return x1 + (target - y1) * (x2 - x1) / (y2 - y1) if y2 != y1 else x1
            return None

        left_root  = _crossing(range(imin - 1, -1,     -1))
        right_root = _crossing(range(imin + 1,  len(fs) - 1))

        if left_root is not None and right_root is not None:
            pix_sigma = 0.5 * ((x - left_root) + (right_root - x))
        elif left_root is not None:
            pix_sigma = x - left_root
        elif right_root is not None:
            pix_sigma = right_root - x
        else:
            return np.nan

        return float(pix_sigma * drv) if np.isfinite(pix_sigma) and pix_sigma > 0 else np.nan

    def _refine_rv_with_mln(
        self,
        tpl_flux: np.ndarray,
        obs_flux: np.ndarray,
        obs_sigma: np.ndarray,
        mask: np.ndarray,
        coarse_rv: float,
        drv: float,
        rv_corr: float,
    ) -> tuple[float, float, bool]:
        """
        Fine MLN fit around coarse_rv with iterative sigma-clipping.

        Returns (rv_kms_incl_bary_corr, rv_err_kms, used_profile_fallback).
        """
        coarse_pixels = coarse_rv / drv
        modft  = np.fft.rfft(tpl_flux)
        errors = obs_sigma.copy()
        big    = np.nanmedian(errors) * 1e6
        errors[~mask]    = big
        errors[errors<=0] = big

        x, _, _, _ = op.fminbound(
            self._rv_fit_mlnlike,
            coarse_pixels - 5.0 / drv,
            coarse_pixels + 5.0 / drv,
            args=(modft, obs_flux, errors, 1e-4, mask),
            full_output=True,
        )

        # shifted model for residuals
        n = len(obs_flux)
        def _shifted_model(px):
            return np.fft.irfft(
                modft * np.exp(-2j * np.pi * np.arange(len(modft)) / n * px), n=n
            )

        rv_sigma = self._estimate_rv_uncertainty_curvature(
            x, modft, obs_flux, errors, mask, drv
        )

        # iterative sigma-clipping re-fit
        cur_mask   = mask.copy()
        prev_count = None
        stall      = 0
        for _ in range(10):
            shifted = _shifted_model(x)
            resid   = (obs_flux - shifted) / errors
            new_mask = mask & (np.abs(resid) < 3)

            if new_mask.sum() < 50:
                break
            if prev_count is not None and new_mask.sum() == prev_count:
                break
            if stall >= 10:
                break

            x2, _, _, _ = op.fminbound(
                self._rv_fit_mlnlike,
                x - 1.0, x + 1.0,
                args=(modft, obs_flux, errors, 1e-4, new_mask),
                full_output=True,
            )
            x         = x2
            rv_sigma  = self._estimate_rv_uncertainty_curvature(
                x, modft, obs_flux, errors, new_mask, drv
            )
            prev_count = new_mask.sum()
            cur_mask   = new_mask
            stall     += 1

        # profile-likelihood fallback
        used_profile = False
        if not np.isfinite(rv_sigma):
            rv_sigma     = self._estimate_rv_uncertainty_profile(
                x, modft, obs_flux, errors, cur_mask, drv
            )
            used_profile = True

        rv_kms = x * drv + rv_corr

        # Chi2-based error scaling (from MASTER_parallel_new.py):
        # scale the formal uncertainty by how well the best-fit model
        # actually fits the data, assuming R=7000.
        shifted_final = _shifted_model(x)
        chi2 = float(np.mean(
            (obs_flux[cur_mask] - shifted_final[cur_mask]) ** 2
            / errors[cur_mask] ** 2
        ))
        chi2_scale = float(np.sqrt(max(chi2, 1.0) * C_KMS / self.dv_kms / self.resolving_power))

        rv_sigma_formal = float(rv_sigma) if np.isfinite(rv_sigma) else np.nan
        rv_sigma_scaled = rv_sigma_formal * chi2_scale if np.isfinite(rv_sigma_formal) else np.nan

        return rv_kms, rv_sigma_scaled, rv_sigma_formal, chi2_scale, used_profile

    # ------------------------------------------------------------------
    # Main template loop
    # ------------------------------------------------------------------

    def _fit_all_templates(
        self,
        spec: SpectrumData,
        mask: np.ndarray,
    ) -> tuple[float, float, Optional[float], bool]:
        """
        Cross-correlate the spectrum against all templates, pick the best Teff
        by CCF peak, then run the MLN fine fit.

        Returns (rv_kms, rv_err_kms, teff_best, used_mln_fallback).
        """
        # find template files (.npz preferred, fall back to .h5)
        template_files = sorted(self.template_dir.glob("*.npz"))
        if not template_files:
            template_files = sorted(self.template_dir.glob("*.h5"))
        if not template_files:
            raise FileNotFoundError(
                f"No template files (.npz or .h5) found in {self.template_dir}"
            )

        drv = np.log(spec.wave_log[1] / spec.wave_log[0]) * C_KMS  # km/s per pixel

        # coarse pass: find best template
        best_peak = -np.inf
        best_template_file  = None
        best_tpl_flux       = None
        best_coarse_rv      = 0.0
        best_teff           = None

        for tf in template_files:
            try:
                tpl_flux, teff = self._load_template(str(tf), spec.wave_log)
            except Exception as exc:
                logger.debug("Skipping template %s: %s", tf.name, exc)
                continue

            coarse_rv, _, peak = self._correlate(
                spec.flux_log, tpl_flux, mask, drv
            )

            if peak > best_peak:
                best_peak          = peak
                best_template_file = str(tf)
                best_tpl_flux      = tpl_flux
                best_coarse_rv     = coarse_rv
                best_teff          = teff

        if best_tpl_flux is None:
            raise RuntimeError("No templates could be processed successfully")

        logger.info(
            "Best template: %s  peak=%.4f  coarse RV=%.2f km/s",
            Path(best_template_file).name, best_peak,
            best_coarse_rv + spec.rv_corr,
        )
        
        # Second CCF pass on best template using np.correlate (which=2 in
        # real_one.py) to get a more accurate coarse starting point for MLN.
        coarse_rv_refined, _, _ = self._correlate_direct(
            spec.flux_log, best_tpl_flux, mask, drv
        )

        # fine fit on best template
        rv_kms, rv_err, rv_err_formal, chi2_scale, used_profile = self._refine_rv_with_mln(
            best_tpl_flux,
            spec.flux_log,
            spec.sigma_log,
            mask,
            best_coarse_rv,
            drv,
            spec.rv_corr,
        )

        return rv_kms, rv_err, rv_err_formal, chi2_scale, best_teff, used_profile

    # ------------------------------------------------------------------
    # Batch helpers
    # ------------------------------------------------------------------

    def _measure_one(self, path: str) -> RVResult:
        """Wrapper for Pool.map (must be top-level picklable)."""
        return self.measure(path)

    def _apply_sky_to_result(self, result: RVResult, path: Path) -> RVResult:
        corrected              = self.apply_sky_correction(path, result.rv)
        result.sky_correction  = result.rv - corrected
        result.rv              = corrected
        return result

    # ------------------------------------------------------------------
    # SNR estimation
    # ------------------------------------------------------------------

    @staticmethod
    def _calculate_snr(
        spec: "SpectrumData",
        windows: list[tuple[float, float]] | None = None,
    ) -> Optional[float]:
        """
        Estimate the continuum SNR per pixel as median(flux) / std(residuals)
        in one or more clean continuum windows.

        The residuals are computed by subtracting a 51-pixel running median
        from the raw (pre-normalised) flux, which removes any residual
        continuum slope without needing a template.

        Parameters
        ----------
        spec : SpectrumData
        windows : list of (wave_lo, wave_hi) in Angstrom, optional
            Continuum windows to use.  Defaults to three clean windows in the
            WiFeS red arm that are free of strong stellar lines and tellurics:
              6050–6150 Å, 6160–6250 Å, 6600–6650 Å

        Returns
        -------
        float or None
            Median SNR per pixel across all windows combined.
            Returns None if no pixels fall in any window.
        """
        from scipy.ndimage import median_filter

        if windows is None:
            windows = [
                (6050., 6150.),   # clean red continuum, no strong lines
                (6160., 6250.),   # between Na D and Hα region
                (6600., 6650.),   # red of Hα, before telluric O2 B
            ]

        wave = spec.wave_log       # log-spaced grid
        flux = spec.flux_log_raw   # raw flux on the same log grid (pre-normalisation)

        snr_values = []
        for w0, w1 in windows:
            m = (wave >= w0) & (wave <= w1) & np.isfinite(flux)
            if m.sum() < 20:
                continue
            f = flux[m]
            # running-median continuum estimate (window = 51 pixels or full window)
            kernel = min(51, len(f) | 1)   # must be odd
            if kernel % 2 == 0:
                kernel -= 1
            continuum = median_filter(f, size=kernel)
            residuals = f - continuum
            signal    = np.median(continuum)
            noise     = np.std(residuals)
            if noise > 0 and signal > 0:
                snr_values.append(signal / noise)

        if not snr_values:
            logger.warning("SNR: no usable continuum pixels found in any window")
            return None

        return float(np.median(snr_values))

    # ------------------------------------------------------------------
    # Sky-line correction
    # ------------------------------------------------------------------

    def _fit_sky_lines(
        self,
        wave: np.ndarray,
        sky: np.ndarray,
        window_ang: float = 10.0,
    ) -> float:
        """
        Fit Gaussians to sky emission lines; return the median instrumental
        velocity offset (km/s) to subtract from stellar RVs.
        """
        from scipy.optimize import curve_fit

        def _gaussian(x, amp, cen, wid, cont):
            return cont + amp * np.exp(-((x - cen) / wid) ** 2)

        offsets = []
        for line_rest in SKY_LINES:
            m = (wave > line_rest - window_ang) & (wave < line_rest + window_ang)
            if m.sum() < 12:
                continue
            w, f = wave[m], sky[m]
            n_wing    = max(3, len(w) // 5)
            cont_level = np.median(np.concatenate([f[:n_wing], f[-n_wing:]]))
            amp0      = f.max() - cont_level
            try:
                popt, _ = curve_fit(
                    _gaussian, w, f,
                    p0=[amp0, line_rest, 1.0, cont_level],
                    maxfev=2000,
                )
                offset_kms = (popt[1] - line_rest) / line_rest * C_KMS
                if abs(offset_kms) < 50:
                    offsets.append(offset_kms)
            except RuntimeError:
                logger.debug("Sky-line fit failed for %.2f Å", line_rest)

        if not offsets:
            logger.warning("No sky lines fitted — returning zero correction")
            return 0.0

        return float(np.median(offsets))

    # ------------------------------------------------------------------
    # Wavelength utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _wavelength_vac_to_air(wave_vac: np.ndarray) -> np.ndarray:
        """
        Birch & Downs (1994) vacuum → air conversion.
        Consistent with Korg (2024).
        """
        w = np.asarray(wave_vac, dtype=float)
        return w / (
            1
            + 0.0000834254
            + 0.02406147 / (130 - (1e4 / w) ** 2)
            + 0.00015998 / (38.9 - (1e4 / w) ** 2)
        )
