"""
Part 1 — Script 1
=================
Measure radial velocities for all WiFeS spectra in parallel.

Outputs
-------
tables/all_radial_velocities.csv
    One row per spectrum: target_id, spec_file, rv, rv_err, teff, sky_correction.

Usage
-----
    python scripts/part1_rv/run_rv_pipeline.py \\
        --spectra-dir ScoCen/spectrum_extraction \\
        --template-dir ScoCen/new_templates \\
        --output tables/all_radial_velocities.csv \\
        --n-jobs 8
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from scocen.radial_velocity import RVPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spectra-dir",   required=True, help="Directory of WiFeS spectra")
    p.add_argument("--template-dir",  required=True, help="Directory of BT-Settl templates")
    p.add_argument("--output",        default="tables/all_radial_velocities.csv")
    p.add_argument("--pattern",       default="*WiFeS-Red*.spec.det1.fits")
    p.add_argument("--n-jobs",        type=int, default=-1)
    p.add_argument("--dv-kms",        type=float, default=1.5)
    p.add_argument("--no-sky",        action="store_true", help="Skip sky correction")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    pipeline = RVPipeline(
        template_dir=args.template_dir,
        dv_kms=args.dv_kms,
    )

    results = pipeline.measure_batch(
        spectrum_dir=args.spectra_dir,
        pattern=args.pattern,
        n_jobs=args.n_jobs,
        apply_sky=not args.no_sky,
    )

    df = pd.DataFrame([
        {
            "spec_file":       r.spec_file,
            "rv":              r.rv,
            "rv_err":          r.rv_err,
            "teff":            r.teff_best,
            "sky_correction":  r.sky_correction,
            "used_mln":        r.used_mln_fallback,
        }
        for r in results
    ])

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved %d RV measurements to %s", len(df), out_path)


if __name__ == "__main__":
    main()
