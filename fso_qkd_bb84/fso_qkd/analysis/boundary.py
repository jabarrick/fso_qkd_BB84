"""
Closed-form (semi-analytical) failure boundary R(L, Cn^2, ...) = 0.

This is contribution C4 of the proposal.

Mathematical derivation
=======================

The asymptotic SKR (GLLP, Ma 2005) is

    R = q * [ Q_1 (1 - h(e_1))  -  f * Q_mu * h(E_mu) ]

with

    Q_mu = Y_0 + 1 - (1 - Y_0) exp(-mu eta)              ≈  Y_0 + mu eta    (small mu eta)
    Q_1  = mu exp(-mu) Y_1
    E_mu = (e_0 Y_0 + e_d [1 - exp(-mu eta)]) / Q_mu     ≈  (0.5 Y_0 + e_d mu eta) / (Y_0 + mu eta)

Y_1 and e_1 come from the two-decoy estimator. In the *low-eta /
background-limited* regime — the only regime in which scenarios A/B
ever actually fail in the proposal's parameter envelope — the
following two simplifications hold to leading order:

  (i)  Y_1  ~  eta
  (ii) e_1  ~  e_d        (because the Y_0 contribution cancels
                          between numerator and denominator of e_1^U)

Justification of (ii):
    e_1^U = (E_nu Q_nu exp(nu) - 0.5 Y_0) / (Y_1 nu)
    E_nu Q_nu ≈ 0.5 Y_0 + e_d nu eta
    exp(nu) = 1 + O(nu)
    so the numerator → e_d nu eta + O(nu Y_0),  and Y_1 nu ≈ eta nu
    giving e_1^U ≈ e_d.  Numerical checks in the unit test confirm
    this approximation is good to within a few percent across the
    relevant Y_0 / eta range.

Substituting (i)-(ii) into R and dividing through by mu eta gives an
equation in the dimensionless signal-to-background ratio

    x  =  mu * eta / Y_0

R = 0 then becomes the SINGLE-VARIABLE implicit equation

    exp(-mu) * x * (1 - h(e_d))
        =  f_ec * (1 + x) * h( (0.5 + e_d x) / (1 + x) )       (*)

which is monotone-decreasing in 1/x and so admits a unique critical
x_c found by one 1-D bisection. The critical mean transmittance is
then

    eta_c  =  x_c * Y_0 / mu                                    (**)

and projecting back to (L, Cn^2, sigma_p, ...) via the channel model

    < eta_total >(link)  =  eta_c

gives the failure boundary as a curve in physical-parameter space.

Validation strategy
-------------------
1. Sanity: at e_d → 0, the boundary should give x_c → some moderate
   number (where R = 0 from EC inefficiency alone).
2. Quantitative: the boundary curve in (L, Cn^2) plane must lie
   along the 50% outage contour of Script 03. Script 05 overlays
   both and shows agreement.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from ..channel.composite import build_channel_state, mean_eta_total
from ..protocol.skr import binary_entropy

# Standard Shor-Preskill EC inefficiency (matches skr.py default)
_F_EC_DEFAULT = 1.16
_E0_DEFAULT = 0.5


# --------------------------------------------------------------------------- #
# Step 1 :  solve the 1-D implicit equation (*)                                
# --------------------------------------------------------------------------- #
def critical_x(mu: float,
               e_d: float,
               f_ec: float = _F_EC_DEFAULT,
               e_0: float = _E0_DEFAULT) -> float:
    """Solve  exp(-mu) x (1 - h(e_d))  =  f_ec (1+x) h( (e_0 + e_d x)/(1 + x) )
    for x.

    Returns x_c such that the *deterministic* asymptotic SKR is zero
    when mu * <eta> / Y_0 = x_c.  Below x_c, R = 0 (link fails).

    Raises
    ------
    ValueError
        If e_d alone already kills the key (no positive R at any x).
    """
    privacy_const = float(np.exp(-mu) * (1.0 - binary_entropy(e_d)))

    def lhs_minus_rhs(x: float) -> float:
        Emu = (e_0 + e_d * x) / (1.0 + x)
        return privacy_const * x - f_ec * (1.0 + x) * binary_entropy(Emu)

    # Behaviour:
    #   x -> 0      : LHS = 0, RHS = f_ec * h(0.5) = f_ec > 0   => negative
    #   x -> infty  : LHS ~ priv * x, RHS ~ f_ec * h(e_d) * x
    #                 sign is positive iff priv > f_ec * h(e_d), i.e. R > 0 at high x
    if privacy_const <= f_ec * binary_entropy(e_d):
        raise ValueError(
            f"Asymptotic SKR is non-positive for any x at mu={mu}, e_d={e_d}, "
            f"f_ec={f_ec}: privacy term {privacy_const:.4f} <= leakage term "
            f"{f_ec * binary_entropy(e_d):.4f}. The link cannot give key even at "
            f"infinite SNR."
        )

    # Find a bracket. lhs_minus_rhs(0+) < 0; large x makes it positive.
    x_lo, x_hi = 1e-6, 1.0
    while lhs_minus_rhs(x_hi) < 0 and x_hi < 1e12:
        x_hi *= 10.0
    if x_hi >= 1e12:
        raise RuntimeError(
            f"Could not bracket the root: lhs_minus_rhs stays negative up to x=1e12."
        )

    return float(brentq(lhs_minus_rhs, x_lo, x_hi, xtol=1e-10))


# --------------------------------------------------------------------------- #
# Step 2 :  map x_c -> critical mean transmittance eta_c                       
# --------------------------------------------------------------------------- #
def critical_eta(mu: float, Y_0: float, e_d: float,
                 f_ec: float = _F_EC_DEFAULT) -> float:
    """eta_c = x_c * Y_0 / mu.

    The minimum mean channel transmittance for which positive SKR is possible
    given background level Y_0 and intrinsic QBER e_d.
    """
    x_c = critical_x(mu, e_d, f_ec=f_ec)
    return x_c * Y_0 / mu


# --------------------------------------------------------------------------- #
# Step 3 :  failure distance L_max for a given Cn^2 (and other link params)   
# --------------------------------------------------------------------------- #
def failure_distance(base_link,
                     Cn2: float,
                     L_search: tuple[float, float] = (100.0, 5000.0),
                     f_ec: float = _F_EC_DEFAULT) -> float:
    """Return the largest L (in metres) for which the link is feasible.

    For a given base_link (which fixes mu, nu, e_d, sigma_p, D_R, lambda, ...),
    at the specified Cn^2, find L* such that <eta_total>(L*) = eta_c.

    Parameters
    ----------
    base_link : LinkParams
        Link configuration. Its distance_m and Cn2 are ignored; this function
        sweeps over distance and uses the supplied Cn^2.
    Cn2 : float
        Turbulence strength to use.
    L_search : (float, float)
        Search bracket for L in metres. Default (100, 5000).

    Returns
    -------
    float
        L* in metres. If the link is feasible at the entire bracket, returns
        L_search[1] (no failure within range). If infeasible everywhere,
        returns L_search[0].
    """
    mu = base_link.tx.mu_signal
    e_d = base_link.rx.intrinsic_qber

    def eta_state(L: float):
        link = replace(
            base_link,
            distance_m=float(L),
            atm=replace(base_link.atm, Cn2=float(Cn2)),
        )
        st = build_channel_state(link)
        return mean_eta_total(st), st.p_bg

    # eta_c depends on Y_0 = p_bg, which itself depends on L only through
    # the (negligible) atmospheric absorption of background — i.e. p_bg is
    # approximately L-independent. We evaluate p_bg at the midpoint as a
    # representative value, then solve <eta>(L) = eta_c with a 1-D bisection.
    L_mid = 0.5 * (L_search[0] + L_search[1])
    _, Y_0 = eta_state(L_mid)
    try:
        eta_c = critical_eta(mu, Y_0, e_d, f_ec=f_ec)
    except ValueError:
        return float(L_search[0])  # Infeasible at all L

    # <eta>(L) is monotone decreasing in L. Define g(L) = <eta>(L) - eta_c;
    # the root is the failure distance.
    eta_lo, _ = eta_state(L_search[0])
    eta_hi, _ = eta_state(L_search[1])

    if eta_lo - eta_c < 0:
        # Infeasible even at the shortest L in the bracket
        return float(L_search[0])
    if eta_hi - eta_c > 0:
        # Feasible across the entire bracket
        return float(L_search[1])

    def g(L: float) -> float:
        eta, _ = eta_state(L)
        return eta - eta_c

    return float(brentq(g, L_search[0], L_search[1], xtol=1.0))


# --------------------------------------------------------------------------- #
# Convenience : vectorised boundary curve over a Cn^2 grid                    
# --------------------------------------------------------------------------- #
def failure_boundary_curve(base_link,
                           Cn2_grid: np.ndarray,
                           L_search: tuple[float, float] = (100.0, 5000.0),
                           f_ec: float = _F_EC_DEFAULT) -> np.ndarray:
    """Compute L_max(Cn^2) for every Cn^2 in the grid.

    Returns
    -------
    np.ndarray
        Same shape as Cn2_grid. Entries clamped to L_search bounds.
    """
    return np.array([
        failure_distance(base_link, float(Cn2), L_search=L_search, f_ec=f_ec)
        for Cn2 in Cn2_grid
    ])
