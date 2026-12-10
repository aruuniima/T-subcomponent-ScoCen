# T subcomponent of Sco-Cen: kinematic age and implications for PDS 70

[![arXiv](https://img.shields.io/badge/arXiv-2610.25987-b31b1b.svg)](https://arxiv.org/abs/2610.25987)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code and electronic tables for the paper:

> **Kinematic age of the T subcomponent of Scorpius-Centaurus and implications for the PDS 70 planetary system**  
> Arunima et al. (2026)  
> [arXiv:2610.25987](https://arxiv.org/abs/2610.25987)

---

## Overview

This repository is organised into three parts that follow the structure of the paper:

| Part | Folder | Description |
|---|---|---|
| 1 | `scripts/part1_rv/` + `figures/part1_radial_velocities/` | WiFeS spectroscopy → radial velocities, sky corrections, Hα and Li EW, youth diagnostics |
| 2 | `scripts/part2_kinematics/` + `figures/part2_kinematics/` | Chronostar kinematic modelling → component ages, spatial reconstruction |
| 3 | `scripts/part3_pds70/` + `figures/part3_pds70/` | PDS 70 kinematic age and implications for the planets |

The core analysis code lives in the installable `scocen` Python package.  
Figure scripts reproduce every panel in the paper.  
Electronic tables are in `tables/`.

---

## Installation

```bash
git clone https://github.com/aruuniima/T-subcomponent-ScoCen.git
cd T-subcomponent-ScoCen
pip install -e .
```

**External dependency — Chronostar** (Part 2):  
Chronostar must be installed separately. It is publicly available at  
https://github.com/tcrundall/chronostar-tng
Follow the installation instructions there before running any Part 2 scripts.

---

## Data

Raw WiFeS spectra (~94 hours of observations, ANU 2.3 m telescope, 2025) are not
included in this repository due to their size. Contact the authors to request access.

The processed catalogue (radial velocities, EWs, youth flags, Gaia cross-match) is
provided as `tables/table1_T_subcomponent.csv`.

The Chronostar component parameters are provided as `tables/table2_component_params.csv`.

The star-by-star membership catalogue is `tables/table3_membership.csv`.

PDS 70 ages under different radial velocity choices are in `tables/table4_pds70_ages.csv`.

See `data/README.md` for details on the input data files each script expects.

---

## Repository structure

```
T-subcomponent-ScoCen/
│
├── scocen/                     # Installable Python package
│   ├── radial_velocity.py      # RVPipeline class (CCF + MLN, sky correction)
│   ├── spectral_lines.py       # SpectralLineMeasurer class (Hα, Li EW)
│   ├── catalogue.py            # Catalogue class (merge, combine epochs, flags)
│   └── utils.py                # Shared helpers
│
├── scripts/
│   ├── part1_rv/
│   │   ├── run_rv_pipeline.py          # Measure RVs for all spectra (parallelised)
│   │   ├── run_sky_correction.py       # Apply sky-line correction
│   │   ├── run_spectral_lines.py       # Measure Hα and Li EW
│   │   ├── build_catalogue.py          # Assemble master catalogue → Table 1
│   │   └── reduce_wifes.sh             # PyWiFeS reduction runner
│   ├── part2_kinematics/
│   │   ├── prepare_chronostar_input.py # Format catalogue for Chronostar
│   │   └── postprocess_chronostar.py   # Read Chronostar output → Table 2 & 3
│   └── part3_pds70/
│       └── pds70_age.py                # Posterior-weighted age for PDS 70 → Table 4
│
├── figures/
│   ├── part1_radial_velocities/        # Figs 1–9 (spatial, CMD, Hα, Li, RV comparison)
│   ├── part2_kinematics/               # Figs 10–18 (Chronostar, reconstruction, gradients)
│   └── part3_pds70/                    # Fig 19 (PDS 70 component ages)
│
├── tables/
│   ├── table1_T_subcomponent.csv
│   ├── table2_component_params.csv
│   ├── table3_membership.csv
│   └── table4_pds70_ages.csv
│
├── notebooks/
│   ├── 01_rv_pipeline_demo.ipynb
│   └── 02_youth_diagnostics.ipynb
│
└── data/
    └── README.md               # What files are needed and where to get them
```

---

## Usage examples

### Measure the radial velocity of a single spectrum

```python
from scocen.radial_velocity import RVPipeline

pipeline = RVPipeline(template_dir="path/to/templates/", dv_kms=1.5)
rv, rv_err, teff_best = pipeline.measure("OBK-1058690-WiFeS-Red--UT20250417T141259-9.spec.det1.fits")
corrected_rv = pipeline.apply_sky_correction("path/to/spectrum.fits", rv)
print(f"RV = {corrected_rv:.2f} km/s, σ = {rv_err:.2f} km/s, Teff_best = {teff_best} K")
```

### Measure Hα and Li equivalent widths

```python
import numpy as np
from scocen.spectral_lines import SpectralLineMeasurer

# wave, flux, sigma: 1-D arrays from your spectrum
measurer = SpectralLineMeasurer(wave, flux, sigma)
ew_ha, ew_ha_err = measurer.halpha_ew()
ew_li, ew_li_err = measurer.lithium_ew()
is_young = measurer.classify_youth(teff=4500.)
```

### Build the master catalogue

```python
from scocen.catalogue import Catalogue

cat = Catalogue.from_files(
    rv_file="tables/table1_T_subcomponent.csv",
    gaia_file="data/gaia_data.fits",
)
cat.combine_epochs()   # weighted mean for multi-epoch observations
cat.flag_binaries()
cat.save("tables/table1_T_subcomponent.csv")
```

### Reproduce a figure

```bash
python figures/part1_radial_velocities/fig05_gaia_vs_wifes_rv.py
```

---

## Dependencies

- Python >= 3.9
- numpy, scipy, pandas, astropy, matplotlib, h5py, tqdm
- [Chronostar](https://github.com/tcrundall/chronostar-tng) (Part 2 only)
- [EAGLES](https://github.com/robdjeff/eagles) — bundled as `scocen/eagles.py` with attribution (Jeffries et al. 2023)

---

## Citation

If you use this code, please cite:

```bibtex
@ARTICLE{2026arXiv261025987A,
       author = {{Arunima}, Arunima and {Ireland}, Mike and {Krumholz}, Mark},
        title = "{Kinematic structure and age of a Scorpius--Centaurus subcomponent: implications for PDS 70 planetary system}",
      journal = {arXiv e-prints},
     keywords = {Solar and Stellar Astrophysics, Earth and Planetary Astrophysics, Astrophysics of Galaxies},
         year = 2026,
        month = oct,
          eid = {arXiv:2610.25987},
        pages = {arXiv:2610.25987},
archivePrefix = {arXiv},
       eprint = {2610.25987},
 primaryClass = {astro-ph.SR},
       adsurl = {https://scixplorer.org/abs/2026arXiv261025987A},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}


```

---

## Contact

Arunima Arunima — for raw data requests or questions about the code.

## Disclaimer
This has been organised from Arunima's code using Claude and whatever brain power is left with Arunima at the end of her PhD.
