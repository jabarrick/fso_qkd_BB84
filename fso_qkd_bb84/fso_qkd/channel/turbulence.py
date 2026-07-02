"""
Atmospheric-turbulence fading h_turb.

This module implements *only* the analytical chain documented in the proposal:

    C_n^2, lambda, L, D_R  ──►  sigma^2_I   (aperture-averaged scintillation
                                            index, Andrews-Phillips, weak-to-
                                            strong, horizontal link)
    sigma^2_I              ──►  (alpha, beta, eta_ew)   (Barrios & Dios 2012
                                                        analytical fit for the
                                                        Exponentiated-Weibull
                                                        distribution)
    (alpha, beta, eta_ew)  ──►  PDF / CDF / sampler for h_turb

No iterative solver is used anywhere. All formulae are closed form so the
Sobol' sweep can call them ~10^5 times in seconds.

References
----------
Andrews & Phillips, *Laser Beam Propagation through Random Media*, 2nd ed.
    SPIE, 2005 — eqs. (12.32), (12.51) for sigma^2_I horizontal link.
Barrios, R. & Dios, F. *Appl. Opt.* 51, 6442 (2012) — EW fit, eqs. (8)-(11).
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import quad
from numpy.typing import NDArray


# --------------------------------------------------------------------------- #
# 1.  Rytov variance and aperture-averaged scintillation index
# --------------------------------------------------------------------------- #

def rytov_variance(Cn2: float, wavelength_m: float, L: float) -> float:
    """Plane-wave Rytov variance for a horizontal path (Andrews-Phillips 12.32).

    sigma_R^2 = 1.23 * C_n^2 * k^(7/6) * L^(11/6)
    """
    k = 2 * np.pi / wavelength_m
    return 1.23 * Cn2 * (k ** (7 / 6)) * (L ** (11 / 6))


def scintillation_index_point(sigma_R2: float) -> float:
    """Point-receiver scintillation index, weak-to-strong (Andrews-Phillips 12.51).

    Valid for plane wave horizontal propagation, all turbulence regimes.
    """
    a = 0.49 * sigma_R2 / (1 + 1.11 * sigma_R2 ** (6 / 5)) ** (7 / 6)
    b = 0.51 * sigma_R2 / (1 + 0.69 * sigma_R2 ** (6 / 5)) ** (5 / 6)
    return float(np.exp(a + b) - 1)


def scintillation_index_aperture(Cn2: float, wavelength_m: float,
                                 L: float, D_R: float) -> float:
    """Aperture-averaged scintillation index for a circular receiver D_R.

    Uses Andrews-Phillips formulation including aperture averaging factor d^2
    = k D_R^2 / (4 L).
    """
    k = 2 * np.pi / wavelength_m
    sigma_R2 = rytov_variance(Cn2, wavelength_m, L)
    d2 = k * D_R ** 2 / (4 * L)

    num1 = 0.49 * sigma_R2
    den1 = (1 + 0.65 * d2 + 1.11 * sigma_R2 ** (6 / 5)) ** (7 / 6)

    num2 = 0.51 * sigma_R2 * (1 + 0.69 * sigma_R2 ** (6 / 5)) ** (-5 / 6)
    den2 = 1 + 0.9 * d2 + 0.62 * d2 * sigma_R2 ** (6 / 5)

    return float(np.exp(num1 / den1 + num2 / den2) - 1)


# --------------------------------------------------------------------------- #
# 2.  EW parameters from sigma^2_I (Barrios & Dios 2012)
# --------------------------------------------------------------------------- #

def ew_parameters(sigma_I2: float) -> tuple[float, float, float]:
    """Return EW (alpha, beta, eta) given the aperture-averaged sigma^2_I.

    Closed-form fit from Barrios & Dios 2012, Table 2 (universal coefficients).
    Validity: 0.05 <= sigma^2_I <= 20 (covers weak through strong turbulence).
    """
    if sigma_I2 <= 0:
        raise ValueError("sigma_I2 must be positive")

    # Eqs. (10) of Barrios & Dios 2012
    beta = 1.012 * (sigma_I2) ** (-13 / 25) + 0.142
    alpha = 3.931 * (sigma_I2) ** (-0.519)

    # eta normalises <h_turb> = 1.  Derivation (substitute u = h/eta, t = u^beta):
    #     <h> = alpha * eta * I(alpha, beta),
    #     I  = ∫_0^∞ t^(1/beta) e^{-t} (1 - e^{-t})^(alpha - 1) dt.
    # The alternating-binomial series for I has catastrophic cancellation for
    # large alpha (weak turbulence), so we evaluate I directly by quadrature.
    I = _ew_first_moment_integral(alpha, beta)
    eta = 1.0 / (alpha * I)
    return float(alpha), float(beta), float(eta)


def _ew_first_moment_integral(alpha: float, beta: float) -> float:
    """Numerically stable evaluation of  ∫_0^∞ t^(1/β) e^{-t} (1-e^{-t})^(α-1) dt.

    The integrand is smooth and decays super-exponentially, so adaptive
    quadrature converges in microseconds. We split at t=1 to help when alpha
    is large (the (1-e^{-t})^(α-1) factor is sharply peaked away from 0).
    """
    def integrand(t):
        return t ** (1.0 / beta) * np.exp(-t) * (1.0 - np.exp(-t)) ** (alpha - 1.0)
    I1, _ = quad(integrand, 0.0, 1.0, limit=100)
    I2, _ = quad(integrand, 1.0, np.inf, limit=100)
    return I1 + I2


# --------------------------------------------------------------------------- #
# 3.  EW PDF / CDF / sampler
# --------------------------------------------------------------------------- #

def ew_pdf(h: NDArray, alpha: float, beta: float, eta: float) -> NDArray:
    """Exponentiated-Weibull PDF for the turbulence-induced channel gain h."""
    h = np.asarray(h, dtype=float)
    z = h / eta
    out = np.zeros_like(h)
    mask = h > 0
    zm = z[mask]
    base = 1 - np.exp(-zm ** beta)
    out[mask] = (alpha * beta / eta) * (zm ** (beta - 1)) \
        * np.exp(-zm ** beta) * base ** (alpha - 1)
    return out


def ew_cdf(h: NDArray, alpha: float, beta: float, eta: float) -> NDArray:
    """Exponentiated-Weibull CDF."""
    h = np.asarray(h, dtype=float)
    z = np.maximum(h / eta, 0.0)
    return (1 - np.exp(-z ** beta)) ** alpha


def ew_sample(alpha: float, beta: float, eta: float,
              size: int, rng: np.random.Generator | None = None) -> NDArray:
    """Draw `size` samples from EW via inverse-CDF transform.

    F^{-1}(u) = eta * [-ln(1 - u^(1/alpha))]^(1/beta)
    """
    rng = rng or np.random.default_rng()
    u = rng.random(size)
    # Guard against u==0 or u==1
    u = np.clip(u, 1e-15, 1 - 1e-15)
    inv = -np.log1p(-(u ** (1 / alpha)))
    return eta * inv ** (1 / beta)


# --------------------------------------------------------------------------- #
# 4.  Convenience: one call, given a LinkParams
# --------------------------------------------------------------------------- #

def turbulence_state(link) -> dict:
    """Compute sigma^2_I and EW params for a LinkParams object.

    Returns
    -------
    dict with keys ``sigma_R2``, ``sigma_I2``, ``alpha``, ``beta``, ``eta``.
    """
    sigma_R2 = rytov_variance(link.atm.Cn2, link.tx.wavelength_m, link.distance_m)
    sigma_I2 = scintillation_index_aperture(
        link.atm.Cn2, link.tx.wavelength_m, link.distance_m, link.rx.aperture_diameter_m
    )
    alpha, beta, eta = ew_parameters(sigma_I2)
    return dict(sigma_R2=sigma_R2, sigma_I2=sigma_I2,
                alpha=alpha, beta=beta, eta=eta)
