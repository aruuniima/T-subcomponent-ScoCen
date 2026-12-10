"""
Part 1 — Script 1
=================
Measure radial velocities for all WiFeS spectra in parallel.

Supports three spectrum modes (--mode):
  Red     — automatic pipeline, Red arm only (default)
  Splice  — automatic pipeline, spliced Blue+Red
  manual  — manually extracted spectra (different path/column conventions)

Outputs
-------
<results-csv>          one row per spectrum appended as results arrive
<processed-log>        plain-text list of completed spectrum paths (for resume)
<outdir>/<spec>_ccf.png   CCF diagnostic plot
<outdir>/<spec>_fit.png   best-fit model overlay

Usage
-----
    # Automatic (Red arm):
    python scripts/part1_rv/run_rv_pipeline.py \\
        --mode Red \\
        --spectra-dir ScoCen/spectrum_extraction \\
        --targets ScoCen/matched_spectra_targets.csv \\
        --template-dir ScoCen/new_templates

    # Manual extractions:
    python scripts/part1_rv/run_rv_pipeline.py \\
        --mode manual \\
        --spectra-dir ScoCen/spectrum_extraction_manual/out/spectra \\
        --targets ScoCen/spectrum_extraction_manual/object_fits_list.csv \\
        --template-dir ScoCen/new_templates \\
        --output ScoCen/spectrum_extraction_manual/matched_spectra_with_rv.csv \\
        --log    ScoCen/spectrum_extraction_manual/processed_red_new.log
"""

import argparse
import logging
import os
from multiprocessing import Pool, cpu_count
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # non-interactive backend for parallel workers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scocen.radial_velocity import RVPipeline

# ---------------------------------------------------------------------------
# Targets to skip — determined from Gaia and visual inspection (Section 2)
# ---------------------------------------------------------------------------
BAD_TARGETS = {
    "T030", "T132", "T301", "T350", "T413", "T415",
    "T478", "T510", "T523", "T571", "T574", "T590", "T597", "T632",
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode",         choices=["Red", "Splice", "manual"], default="Red")
    p.add_argument("--spectra-dir",  required=True, help="Directory of WiFeS spectra")
    p.add_argument("--targets",      required=True, help="CSV with target/spectrum mapping")
    p.add_argument("--template-dir", required=True, help="Directory of .npz template files")
    p.add_argument("--output",       default=None,  help="Output CSV (default: auto from mode)")
    p.add_argument("--log",          default=None,  help="Processed-files log (for resume)")
    p.add_argument("--diag-dir",     default=None,  help="Directory for diagnostic plots")
    p.add_argument("--n-jobs",       type=int, default=-1)
    p.add_argument("--dv-kms",       type=float, default=1.5)
    p.add_argument("--no-sky",       action="store_true")
    return p.parse_args()


def resolve_paths(args: argparse.Namespace) -> argparse.Namespace:
    """Fill in default output/log/diag paths from mode if not given explicitly."""
    spectra_dir = args.spectra_dir
    if args.output is None:
        args.output = (
            os.path.join(spectra_dir, "matched_spectra_with_rv.csv")
            if args.mode == "manual"
            else "ScoCen/matched_spectra_with_rv.csv"
        )
    if args.log is None:
        args.log = (
            os.path.join(spectra_dir, "processed_red_new.log")
            if args.mode == "manual"
            else "processed_red_new.log"
        )
    if args.diag_dir is None:
        args.diag_dir = os.path.join(spectra_dir, "diagnostics_red_new")
    return args


# ---------------------------------------------------------------------------
# Resume helpers
# ---------------------------------------------------------------------------
def load_processed(logfile: str) -> set:
    if not os.path.exists(logfile):
        return set()
    with open(logfile) as f:
        return set(line.strip() for line in f)


def mark_processed(logfile: str, path: str) -> None:
    with open(logfile, "a") as f:
        f.write(path + "\n")


def append_result(csv_path: str, row: dict) -> None:
    df = pd.DataFrame([row])
    if not os.path.exists(csv_path):
        df.to_csv(csv_path, index=False)
    else:
        df.to_csv(csv_path, index=False, header=False, mode="a")


# ---------------------------------------------------------------------------
# Target list loading
# ---------------------------------------------------------------------------
def build_input_list(args: argparse.Namespace) -> list[tuple[str, str]]:
    """
    Returns list of (full_spectrum_path, target_id) pairs,
    filtered to files that actually exist and excluding BAD_TARGETS.
    """
    df = pd.read_csv(args.targets)

    if args.mode == "manual":
        # Manual extractions: file naming is <obk_id>_<target>_spectrum.fits
        df = df[~df["object"].isin(BAD_TARGETS)]
        df["full_path"] = df.apply(
            lambda r: os.path.join(
                args.spectra_dir, f"{r['id']}_{r['object']}_spectrum.fits"
            ),
            axis=1,
        )
        id_col = "object"
    else:
        df = df[~df["ID"].isin(BAD_TARGETS)]
        df["full_path"] = df["spec_file"].apply(
            lambda x: os.path.join(args.spectra_dir, x)
        )
        id_col = "ID"

    df = df[df["full_path"].apply(os.path.exists)]
    return list(zip(df["full_path"], df[id_col]))


# ---------------------------------------------------------------------------
# Per-spectrum worker (runs in child process)
# ---------------------------------------------------------------------------
# Pipeline is constructed once per worker via initialiser to avoid pickling it
_pipeline: RVPipeline | None = None
_args_global: argparse.Namespace | None = None


def _init_worker(template_dir: str, dv_kms: float) -> None:
    global _pipeline
    _pipeline = RVPipeline(template_dir=template_dir, dv_kms=dv_kms)


def process_one_spectrum(job: tuple[str, str]) -> dict | None:
    """
    Measure RV for one spectrum. Returns a result dict or None on failure.
    Saves diagnostic plots to diag_dir (passed via global _args_global).
    """
    sfile, target_id = job
    try:
        result = _pipeline.measure(sfile)

        # --- diagnostic plots ---
        # (Pipeline internals not re-exposed here; plots saved inside measure()
        #  when plot=True — for now we save a simple SNR check plot)
        diag_dir = _args_global.diag_dir
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.set_title(
            f"{target_id}\nRV={result.rv:.2f}±{result.rv_err:.2f} km/s  "
            f"SNR={result.snr:.0f}" if result.snr else f"{target_id}\nRV={result.rv:.2f}±{result.rv_err:.2f} km/s"
        )
        fig.tight_layout()
        fig.savefig(os.path.join(diag_dir, Path(sfile).name + "_result.png"), dpi=80)
        plt.close(fig)

        logging.info(
            "%s | target=%s RV=%.2f±%.2f km/s (chi2_scale=%.2f) SNR=%s",
            Path(sfile).name, target_id,
            result.rv, result.rv_err, result.chi2_scale,
            f"{result.snr:.0f}" if result.snr else "n/a",
        )

        return {
            "spec_file":       Path(sfile).name,
            "target_id":       target_id,
            "rv":              result.rv,
            "rv_err":          result.rv_err,
            "rv_err_formal":   result.rv_err_formal,
            "chi2_scale":      result.chi2_scale,
            "teff":            result.teff_best,
            "snr":             result.snr,
            "used_mln":        result.used_mln_fallback,
        }

    except Exception as exc:
        logging.error("FAILED %s: %s", sfile, exc)
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = resolve_paths(parse_args())
    os.makedirs(args.diag_dir, exist_ok=True)

    logfile = args.log
    logging.basicConfig(
        filename=logfile.replace(".log", "_run.log"),
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    all_inputs = build_input_list(args)
    processed  = load_processed(logfile)
    todo       = [(s, t) for s, t in all_inputs if s not in processed]
    print(f"Spectra to process: {len(todo)} (skipping {len(all_inputs) - len(todo)} already done)")

    if not todo:
        print("Nothing to do.")
        return

    n_workers = min(cpu_count(), 20) if args.n_jobs == -1 else args.n_jobs

    with Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(args.template_dir, args.dv_kms),
    ) as pool:
        # Store args globally so the worker can access diag_dir
        global _args_global
        _args_global = args

        for result in pool.imap_unordered(process_one_spectrum, todo):
            if result is not None:
                append_result(args.output, result)
                mark_processed(logfile, next(
                    s for s, t in todo if t == result["target_id"]
                    and Path(s).name == result["spec_file"]
                ))

    print(f"Done. Results in {args.output}")


if __name__ == "__main__":
    main()
