"""
Secure-key-rate (SKR) computation in the asymptotic GLLP form:

    R  >=  q * { Q_1^L * [1 - h(e_1^U)]  -  Q_mu * f(E_mu) * h(E_mu) }

where:
    q          = 1/2          (basis-sift factor for BB84 with equal bases)
    f(E_mu)    = 1.16          (Shor-Preskill / typical EC inefficiency)
    h(x)       = -x log2(x) - (1-x) log2(1-x)   (binary Shannon entropy)

R has units of bits per pulse; multiply by the pulse rate to get bits/s.
"""
from __future__ import annotations
import numpy as np

from .decoy import decoy_estimates


def binary_entropy(x: np.ndarray | float) -> np.ndarray | float:
    """Binary Shannon entropy in bits. Safe at 0 and 1."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    mask = (x > 0) & (x < 1)
    xm = x[mask]
    out[mask] = -xm * np.log2(xm) - (1 - xm) * np.log2(1 - xm)
    return out if out.ndim else float(out)


def key_rate_asymptotic(mu: float, nu: float,
                        eta_mean: float, Y0: float, e_d: float,
                        f_ec: float = 1.16, q: float = 0.5) -> dict:
    """Bits/pulse, plus the intermediate quantities for plotting/debug."""
    d = decoy_estimates(mu, nu, eta_mean, Y0, e_d)
    Q1L, e1U = d["Q1L"], d["e1U"]
    Qmu, Emu = d["Q_mu"], d["E_mu"]

    privacy = Q1L * (1.0 - binary_entropy(e1U))
    leakage = Qmu * f_ec * binary_entropy(Emu)
    R = q * (privacy - leakage)
    d.update(R=float(R), privacy=float(privacy), leakage=float(leakage))
    return d


def key_rate_bps(mu: float, nu: float,
                 eta_mean: float, Y0: float, e_d: float,
                 pulse_rate_hz: float,
                 f_ec: float = 1.16, q: float = 0.5) -> float:
    """Convenience wrapper returning the SKR in bits per second."""
    return key_rate_asymptotic(mu, nu, eta_mean, Y0, e_d, f_ec, q)["R"] * pulse_rate_hz
