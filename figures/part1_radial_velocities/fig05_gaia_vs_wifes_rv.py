"""
Figure 5 — gaia vs wifes rv
============================================================
Reproduce Figure 5 of Srivastava et al. (2026).

Usage
-----
    python figures/part1_radial_velocities/fig05_gaia_vs_wifes_rv.py

Output
------
    figures/part1_radial_velocities/fig05_gaia_vs_wifes_rv.pdf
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

ax.set_title("Figure 5: gaia vs wifes rv")
fig.tight_layout()
fig.savefig("figures/part1_radial_velocities/fig05_gaia_vs_wifes_rv.pdf", bbox_inches="tight")
plt.show()
