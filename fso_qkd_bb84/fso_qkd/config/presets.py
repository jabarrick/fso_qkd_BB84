"""
Scenario presets for the controlled wavelength comparison.

Two operating points are defined exactly as in the proposal:
  - Scenario A: 850 nm / Si-SPAD / night–twilight
  - Scenario B: 1550 nm / Si-SPAD / daylight
The same detector is used in both so that wavelength-dependent atmospheric
effects are isolated from detector-hardware penalties (controlled-comparison
assumption flagged in the proposal).

All parameters are stored in immutable dataclasses so they can be hashed and
used as cache keys for the (mu, nu) LUT.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Literal
import yaml

from .constants import LAMBDA_850, LAMBDA_1550, SKY_RADIANCE_NIGHT, SKY_RADIANCE_DAY_1550


@dataclass(frozen=True)
class TransmitterParams:
    """Tx-side parameters (laser, beam, alignment)."""
    wavelength_m: float
    w0_m: float = 2.5e-3            # beam waist at the transmitter [m]
    pulse_rate_hz: float = 1e8      # 100 MHz clock per the proposal
    mu_signal: float = 0.5          # signal-state mean photon number (will be optimised)
    nu_decoy: float = 0.1           # weak decoy
    p_signal: float = 0.5           # protocol-level basis bias (kept 0.5; refine later)


@dataclass(frozen=True)
class ReceiverParams:
    """Rx-side parameters (aperture, optics, detector)."""
    aperture_diameter_m: float = 0.10  # 10 cm rooftop telescope
    fov_rad: float = 200e-6            # field-of-view (200 µrad typical for QKD)
    filter_bandwidth_nm: float = 1.0   # narrowband optical filter
    optical_efficiency: float = 0.5    # eta_optics
    detector_efficiency: float = 0.5   # eta_d for Si-SPAD at 850 nm; lower at 1550 nm
    dark_count_rate_hz: float = 200.0  # Si-SPAD typical
    dead_time_ns: float = 50.0         # non-paralysable, smooth model
    intrinsic_qber: float = 0.015      # e_d ≈ 1.5 %


@dataclass(frozen=True)
class AtmosphereParams:
    """Atmospheric channel parameters."""
    Cn2: float = 5e-14                 # refractive-index structure constant [m^(-2/3)]
    attenuation_db_per_km: float = 0.5 # alpha_atm; depends on visibility & wavelength
    sky_radiance: float = SKY_RADIANCE_NIGHT  # W m^-2 sr^-1 nm^-1


@dataclass(frozen=True)
class PointingParams:
    """Pointing-jitter parameters (after PAT)."""
    sigma_pointing_rad: float = 5e-6   # residual jitter sigma (radians)


@dataclass(frozen=True)
class LinkParams:
    """End-to-end link geometry and the four sub-parameter blocks."""
    distance_m: float
    tx: TransmitterParams
    rx: ReceiverParams
    atm: AtmosphereParams
    pt: PointingParams
    name: str = "custom"

    def to_yaml(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False, allow_unicode=True)


# -------- Two named scenarios from the proposal --------

def scenario_A(distance_m: float = 1000.0,
               Cn2: float = 5e-14) -> LinkParams:
    """A: 850 nm / Si-SPAD / night–twilight."""
    return LinkParams(
        distance_m=distance_m,
        tx=TransmitterParams(wavelength_m=LAMBDA_850),
        rx=ReceiverParams(detector_efficiency=0.5),  # Si-SPAD ~50 % @850
        atm=AtmosphereParams(Cn2=Cn2, sky_radiance=SKY_RADIANCE_NIGHT,
                             attenuation_db_per_km=0.5),
        pt=PointingParams(),
        name="A_850nm_night",
    )


def scenario_B(distance_m: float = 1000.0,
               Cn2: float = 5e-14) -> LinkParams:
    """B: 1550 nm / same Si-SPAD / daylight.

    Note: Si-SPADs have ~few-% efficiency at 1550 nm. This is the
    'controlled-comparison' penalty flagged in the proposal — do NOT
    silently swap to InGaAs here, the comparison would lose its meaning.
    """
    return LinkParams(
        distance_m=distance_m,
        tx=TransmitterParams(wavelength_m=LAMBDA_1550),
        rx=ReceiverParams(detector_efficiency=0.02),  # Si at 1550 nm is bad
        atm=AtmosphereParams(Cn2=Cn2, sky_radiance=SKY_RADIANCE_DAY_1550,
                             attenuation_db_per_km=0.4),
        pt=PointingParams(),
        name="B_1550nm_day",
    )


# Three operating points used for conditional Sobol' (from the proposal):
OPERATING_POINTS: dict[Literal["weak", "moderate", "strong"], dict] = {
    "weak":     {"distance_m": 300.0,  "Cn2": 1e-14},
    "moderate": {"distance_m": 1000.0, "Cn2": 5e-14},
    "strong":   {"distance_m": 2000.0, "Cn2": 1e-13},
}
