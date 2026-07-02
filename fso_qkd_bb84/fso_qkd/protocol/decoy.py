"""
Asymptotic decoy-state analysis (Ma, Qi, Zhao, Lo, PRA 72, 012326, 2005).

Given the experimentally measured signal/decoy gains and QBERs:
    Q_mu, E_mu       — signal state (mean photon number mu)
    Q_nu, E_nu       — weak decoy (mean photon number nu)
    Y_0              — vacuum (or upper-bound estimate)
this module returns the GLLP-relevant single-photon quantities:
    Y_1^L            — lower bound on the single-photon yield
    e_1^U            — upper bound on the single-photon error rate
    Q_1^L            — lower bound on the single-photon gain  ( = Y_1^L * mu * exp(-mu) )

The protocol is the standard two-decoy (signal, weak, vacuum) BB84 in the
*asymptotic* limit — this matches the proposal's commitment to DV-BB84 in
the asymptotic regime.
"""
from __future__ import annotations
import numpy as np


def signal_gain(mu: float, eta_mean: float, Y0: float) -> float:
    """Q_mu = Y_0 + 1 - (1 - Y_0) * exp(-mu * eta_mean)  ~=  Y_0 + 1 - exp(-mu*eta).

    For typical Y_0 << 1 the simpler form is fine. We use the exact one.
    """
    return Y0 + 1.0 - (1.0 - Y0) * np.exp(-mu * eta_mean)


def signal_qber(mu: float, eta_mean: float, Y0: float,
                e_d: float, e_0: float = 0.5) -> float:
    """E_mu * Q_mu = e_0 Y_0 + e_d (1 - exp(-mu * eta)).

    e_0 = 1/2 because dark/background clicks are basis-independent.
    """
    Qmu = signal_gain(mu, eta_mean, Y0)
    return (e_0 * Y0 + e_d * (1 - np.exp(-mu * eta_mean))) / Qmu


def y1_lower(mu: float, nu: float,
             Qmu: float, Qnu: float, Y0: float) -> float:
    """Ma 2005 eq. (34) — asymptotic lower bound on the single-photon yield."""
    if nu <= 0 or mu <= nu:
        raise ValueError("Require 0 < nu < mu.")
    pref = mu / (mu * nu - nu * nu)
    Y1L = pref * (Qnu * np.exp(nu) - Qmu * np.exp(mu) * (nu / mu) ** 2
                  - (mu ** 2 - nu ** 2) / mu ** 2 * Y0)
    return float(max(Y1L, 0.0))


def e1_upper(nu: float, Y0: float, Qnu: float, Enu: float, Y1L: float,
             e_0: float = 0.5) -> float:
    """Ma 2005 eq. (37) — asymptotic upper bound on the single-photon QBER."""
    if Y1L <= 0:
        return 0.5
    numerator = Enu * Qnu * np.exp(nu) - e_0 * Y0
    e1U = numerator / (Y1L * nu)
    # Clamp to physical range
    return float(min(max(e1U, 0.0), 0.5))


def q1_lower(mu: float, Y1L: float) -> float:
    """Q_1^L = mu * exp(-mu) * Y_1^L."""
    return float(mu * np.exp(-mu) * Y1L)


# --------------------------------------------------------------------------- #
# All-in-one wrapper for use by the SKR module
# --------------------------------------------------------------------------- #

def decoy_estimates(mu: float, nu: float,
                    eta_mean: float, Y0: float, e_d: float) -> dict:
    """Run the full asymptotic decoy bookkeeping for a single (eta_mean, Y0, e_d).

    Returns dict with Q_mu, E_mu, Q_nu, E_nu, Y_1^L, e_1^U, Q_1^L.
    """
    Qmu = signal_gain(mu, eta_mean, Y0)
    Emu = signal_qber(mu, eta_mean, Y0, e_d)
    Qnu = signal_gain(nu, eta_mean, Y0)
    Enu = signal_qber(nu, eta_mean, Y0, e_d)
    Y1L = y1_lower(mu, nu, Qmu, Qnu, Y0)
    e1U = e1_upper(nu, Y0, Qnu, Enu, Y1L)
    Q1L = q1_lower(mu, Y1L)
    return dict(Q_mu=Qmu, E_mu=Emu, Q_nu=Qnu, E_nu=Enu,
                Y1L=Y1L, e1U=e1U, Q1L=Q1L)
