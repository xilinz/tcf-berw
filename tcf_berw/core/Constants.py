"""Physical constants used everywhere: hbarc (MeV fm) and alpha_EM.  Import them from here only."""
import numpy as np

# Use these values throughout the package to preserve the precision of unit conversions.
# hbar*c in MeV fm.
hbarc = 197.3269804

# Fine-structure constant (CODATA 2022): 7.2973525643e-3 = 1/137.035999177.
alpha_EM = 7.2973525643e-3

# Nucleon mass placeholder.  Masses are explicit inputs at the call sites and
# should be aligned there per system; this value is only a convenience default.
M_N = 940.

tiny_at_double_precision = 1.e-14
