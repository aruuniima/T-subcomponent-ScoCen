"""
scocen — code for Srivastava et al. (2026)

'Kinematic age of the T subcomponent of Scorpius-Centaurus
and implications for the PDS 70 planetary system'

arXiv: 2610.25987

Three main modules mirror the three parts of the paper:

    Part 1 — Radial velocities and youth diagnostics
        scocen.radial_velocity   RVPipeline
        scocen.spectral_lines    SpectralLineMeasurer
        scocen.catalogue         Catalogue

    Part 2 — Chronostar kinematic modelling
        (Chronostar itself is an external dependency; see README)
        Scripts in scripts/part2_kinematics/ prepare input and
        postprocess output.

    Part 3 — PDS 70 age
        Scripts in scripts/part3_pds70/
"""

from .radial_velocity import RVPipeline
from .spectral_lines import SpectralLineMeasurer
from .catalogue import Catalogue

__version__ = "1.0.0"
__all__ = ["RVPipeline", "SpectralLineMeasurer", "Catalogue"]
