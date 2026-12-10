"""
Figure 7 — halpha li correlation
============================================================
Reproduce Figure 7 of Srivastava et al. (2026).

Usage
-----
    python figures/part1_radial_velocities/fig07_halpha_li_correlation.py

Output
------
    figures/part1_radial_velocities/fig07_halpha_li_correlation.pdf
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

ax.set_title("Figure 7: halpha li correlation")
fig.tight_layout()
fig.savefig("figures/part1_radial_velocities/fig07_halpha_li_correlation.pdf", bbox_inches="tight")
plt.show()
