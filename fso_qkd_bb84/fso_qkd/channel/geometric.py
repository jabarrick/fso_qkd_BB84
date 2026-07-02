"""
Deterministic geometric/atmospheric loss eta_geo.

Per the proposal's orthogonal decomposition:
    A_0 (the on-axis capture efficiency) lives HERE, not in pointing.
That avoids double-counting beam-wander effects between eta_geo and h_point.

Long-term beam width at distance L (Gaussian beam, free-space part only):
    w_L = w_0 * sqrt( 1 + (lambda L / (pi w_0^2))^2 )

Andrews-Phillips short-term beam radius (proposal: w_ST in geometric coupling)
adds the turbulence-induced broadening:
    w_ST^2 = w_L^2 * (1 + 1.33 * sigma_R^2 * Lambda^(5/6))
where Lambda = 2 L / (k w_L^2). We expose both so you can switch which one
goes into A_0 — start with w_L (pure diffraction) for the channel-validation
script, then turn on w_ST when comparing against Cao et al. 2020.

A_0 (Farid-Hranilovic 2007, eq. 9):
    A_0 = [erf(v)]^2,   v = sqrt(pi) * a / (sqrt(2) * w)
where a = D_R / 2.
"""
from __future__ import annotations
import numpy as np
from scipy.special import erf


def beam_radius_diffraction(w0: float, wavelength_m: float, L: float) -> float:
    """Long-term (pure-diffraction) Gaussian beam radius at distance L."""
    zR = np.pi * w0 ** 2 / wavelength_m
    return w0 * np.sqrt(1 + (L / zR) ** 2)


def beam_radius_short_term(w0: float, wavelength_m: float, L: float,
                           Cn2: float) -> float:
    """Short-term beam radius w_ST including turbulence broadening.

    Andrews-Phillips eq. (6.106) approximation.
    """
    from .turbulence import rytov_variance
    w_L = beam_radius_diffraction(w0, wavelength_m, L)
    k = 2 * np.pi / wavelength_m
    Lambda = 2 * L / (k * w_L ** 2)
    sigma_R2 = rytov_variance(Cn2, wavelength_m, L)
    return float(w_L * np.sqrt(1 + 1.33 * sigma_R2 * Lambda ** (5 / 6)))


def capture_efficiency(D_R: float, beam_radius: float) -> tuple[float, float]:
    """Farid-Hranilovic on-axis capture A_0 and the equivalent beamwidth w_zeq.

    Returns
    -------
    A_0 : float
        Maximum fraction of beam power captured by the receiver (no jitter).
    w_zeq : float
        Equivalent beamwidth for the pointing PDF (used by `pointing.py`).
    """
    a = D_R / 2.0
    v = np.sqrt(np.pi) * a / (np.sqrt(2.0) * beam_radius)
    A_0 = float(erf(v) ** 2)
    # Equivalent beamwidth (Farid-Hranilovic 2007, eq. 11):
    w_zeq2 = beam_radius ** 2 * np.sqrt(np.pi) * erf(v) / (2 * v * np.exp(-v ** 2))
    return A_0, float(np.sqrt(w_zeq2))


def atmospheric_transmittance(alpha_db_per_km: float, L: float) -> float:
    """Beer-Lambert atmospheric loss eta_atm in [0,1]."""
    return float(10 ** (-alpha_db_per_km * (L / 1000.0) / 10.0))


def geometric_loss(link, use_short_term: bool = False) -> dict:
    """Compute the full deterministic geometric+atmospheric block.

    Returns
    -------
    dict with ``A_0``, ``w_zeq``, ``eta_atm``, ``eta_geo``.
    ``eta_geo = A_0 * eta_atm * eta_optics * eta_detector``  is the constant
    multiplicative prefactor in the mean photon-arrival probability per pulse.
    """
    if use_short_term:
        w = beam_radius_short_term(
            link.tx.w0_m, link.tx.wavelength_m, link.distance_m, link.atm.Cn2
        )
    else:
        w = beam_radius_diffraction(
            link.tx.w0_m, link.tx.wavelength_m, link.distance_m
        )
    A_0, w_zeq = capture_efficiency(link.rx.aperture_diameter_m, w)
    eta_atm = atmospheric_transmittance(link.atm.attenuation_db_per_km, link.distance_m)
    eta_sys = link.rx.optical_efficiency * link.rx.detector_efficiency
    eta_geo = A_0 * eta_atm * eta_sys
    return dict(A_0=A_0, w_z=w, w_zeq=w_zeq, eta_atm=eta_atm,
                eta_sys=eta_sys, eta_geo=eta_geo)
