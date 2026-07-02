"""
Sky-background photon rate at the detector.

Per pulse-slot dark+background probability:
    p_bg_pulse = (N_bg + N_dark) * tau_gate
where N_bg is the photon-count rate from sky radiance.

Photon-count rate from radiance L_sky [W m^-2 sr^-1 nm^-1]:
    N_bg = L_sky * Omega_FOV * A_R * Delta_lambda * eta_optics * eta_d / E_photon
with
    Omega_FOV = pi * (FOV/2)^2          (sr)
    A_R       = pi * (D_R/2)^2          (m^2)
    E_photon  = h c / lambda             (J)
"""
from __future__ import annotations
import numpy as np
from ..config.constants import HC


def background_photon_rate(link) -> float:
    """Background photon detection rate [counts/s] (after optics & detector)."""
    fov_half = link.rx.fov_rad / 2.0
    Omega = np.pi * fov_half ** 2
    A_R = np.pi * (link.rx.aperture_diameter_m / 2.0) ** 2
    E_ph = HC / link.tx.wavelength_m
    N_bg = (link.atm.sky_radiance
            * Omega
            * A_R
            * link.rx.filter_bandwidth_nm
            * link.rx.optical_efficiency
            * link.rx.detector_efficiency
            / E_ph)
    return float(N_bg)


def background_per_pulse(link, gate_window_s: float | None = None) -> float:
    """Per-pulse background+dark probability.

    Parameters
    ----------
    gate_window_s : float, optional
        Detection gate width. Defaults to 1 / pulse_rate (no gate compression).
    """
    if gate_window_s is None:
        gate_window_s = 1.0 / link.tx.pulse_rate_hz
    N_bg = background_photon_rate(link)
    p_bg = (N_bg + link.rx.dark_count_rate_hz) * gate_window_s
    return float(p_bg)
