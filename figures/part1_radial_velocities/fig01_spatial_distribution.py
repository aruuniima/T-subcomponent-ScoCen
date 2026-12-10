"""
Figure 1 — spatial distribution
============================================================
Reproduce Figure 1 of Srivastava et al. (2026).

Usage
-----
    python figures/part1_radial_velocities/fig01_spatial_distribution.py

Output
------
    figures/part1_radial_velocities/fig01_spatial_distribution.pdf
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
final = pd.read_csv("tables/table1_T_subcomponent.csv")

# ---------------------------------------------------------------------------
# Plot settings
# ---------------------------------------------------------------------------
FONT_SIZE = 16
plt.rc("font",   size=FONT_SIZE)
plt.rc("axes",   titlesize=FONT_SIZE, labelsize=FONT_SIZE)
plt.rc("xtick",  labelsize=FONT_SIZE)
plt.rc("ytick",  labelsize=FONT_SIZE)
plt.rc("legend", fontsize=FONT_SIZE)
plt.rc("figure", titlesize=FONT_SIZE)

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))

# TODO: implement figure from paper_plots.py

ax.set_title("Figure 1: spatial distribution")
fig.tight_layout()
fig.savefig("figures/part1_radial_velocities/fig01_spatial_distribution.pdf", bbox_inches="tight")
plt.show()
