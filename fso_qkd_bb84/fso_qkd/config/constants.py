"""Physical constants in SI units (CODATA 2018)."""
from __future__ import annotations

# Universal
H_PLANCK = 6.62607015e-34       # J·s
C_LIGHT = 2.99792458e8          # m/s
K_BOLTZMANN = 1.380649e-23      # J/K

# Convenient combinations
HC = H_PLANCK * C_LIGHT         # J·m  (photon energy = HC / lambda)

# Wavelengths used in the project
LAMBDA_850 = 850e-9             # m  (Scenario A: night/twilight, Si-SPAD)
LAMBDA_1550 = 1550e-9           # m  (Scenario B: daylight)

# Sky background radiance (W m^-2 sr^-1 nm^-1) — Kim et al. SPIE 2001 baseline.
# These are first-cut values; refine when validating against Cao et al. 2020.
SKY_RADIANCE_NIGHT = 1.5e-7     # at 850 nm, clear moonless night
SKY_RADIANCE_DAY_1550 = 5.0e-2  # at 1550 nm, clear daylight
