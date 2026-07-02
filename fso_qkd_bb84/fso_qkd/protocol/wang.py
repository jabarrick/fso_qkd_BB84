"""
Wang (PRA 79, 062320, 2009) multi-block accumulation with an EXPLICIT
finite-block decoy bound.

When the per-block detection count N_det is too small to give a tight decoy
bound (the proposal sets the threshold at N_det >= 100), several coherence
blocks are pooled into a window of K blocks. The window length K is
pre-scheduled from a basis-independent click rate so the procedure does not
leak block-by-block channel information (a security requirement).

FINITE-BLOCK BOUND (journal version)
------------------------------------
The asymptotic Ma 2005 estimators assume the measured gains (Q_mu, Q_nu, Y_0)
equal their true expectations. With a finite number of sent pulses this is
false: each gain is a sample mean whose deviation from its expectation is
bounded only probabilistically. We use a Chernoff (multiplicative) tail
bound, which -- unlike Hoeffding -- tightens with the *observed count* rather
than only the number of sends, and is therefore far less pessimistic in the
sparse-click, background-limited FSO regime studied here.

For a quantity measured as m clicks, the true expected count lies, except
with probability eps, within m +/- Delta(m), with the Gaussian-equivalent
Chernoff deviation (Zhang et al., PRA 95, 012333, 2017)
    Delta(m) = sqrt( 2 * ln(1/eps) * m ),   valid for m >~ 10.

The single-photon yield lower bound and QBER upper bound are formed from the
worst-case-corrected gains:
    Y1L  from  Q_nu^-, Q_mu^+, Y0^+      (pessimistic)
    e1U  from  E_nu^+ , Y1L              (pessimistic)
As K grows, every count scales ~K while Delta ~ sqrt(K), so the relative
penalty Delta/m ~ 1/sqrt(K) shrinks -- this is exactly why pooling helps.

Security parameter
------------------
EPS_SEC = 1e-9 (per-estimate failure probability), the standard decoy
finite-key value. Exposed as a module constant so an eps sensitivity sweep
(1e-9 vs 1e-10) only changes one number.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


# Default security parameter (per-estimate failure probability).
EPS_SEC = 1e-9


@dataclass
class WangWindow:
    """Aggregated statistics over K coherence blocks for the Wang bound."""
    K: int                # number of pooled blocks
    Q_mu: float           # pooled signal gain
    Q_nu: float           # pooled decoy gain
    E_mu: float           # pooled signal QBER
    E_nu: float           # pooled decoy QBER
    Y0: float             # pooled vacuum (upper bound)
    n_signal: int = 0     # pooled # of signal-intensity sends
    n_decoy: int = 0      # pooled # of decoy-intensity sends
    n_vacuum: int = 0     # pooled # of vacuum sends
    n_click_sig: int = 0  # pooled signal clicks
    n_click_dec: int = 0  # pooled decoy clicks
    n_click_vac: int = 0  # pooled vacuum clicks


def schedule_window_size(click_rate_basis_independent: float,
                         target_clicks: int = 100,
                         max_seconds: float = 1.0,
                         pulse_rate_hz: float = 1e8) -> int:
    """Choose K so the expected detection count in the window is at least
    `target_clicks` while total real-time stays under `max_seconds`. Returns
    0 if the link is in outage (cannot satisfy both)."""
    if click_rate_basis_independent <= 0:
        return 0
    seconds_per_click = 1.0 / click_rate_basis_independent
    seconds_needed = target_clicks * seconds_per_click
    if seconds_needed > max_seconds:
        return 0
    return int(np.ceil(seconds_needed * pulse_rate_hz))  # in pulses


# --------------------------------------------------------------------------- #
# Chernoff finite-block machinery
# --------------------------------------------------------------------------- #

def chernoff_delta(counts, eps: float = EPS_SEC):
    """One-sided Chernoff deviation on an observed count m:
    Delta = sqrt(2 * ln(1/eps) * m), the Gaussian-equivalent valid for m>~10."""
    beta = np.log(1.0 / eps)
    m = np.asarray(counts, dtype=float)
    return np.sqrt(2.0 * beta * np.maximum(m, 0.0))


def _finite_gains(n_send, n_click, eps):
    """(gain_minus, gain_plus) confidence bounds for gain n_click/n_send."""
    n_send_safe = np.maximum(n_send, 1)
    delta = chernoff_delta(n_click, eps)
    cl_minus = np.maximum(n_click - delta, 0.0)
    cl_plus = n_click + delta
    return cl_minus / n_send_safe, cl_plus / n_send_safe


def y1_lower_finite(mu, nu,
                    n_signal, n_decoy, n_vacuum,
                    n_click_sig, n_click_dec, n_click_vac,
                    eps: float = EPS_SEC):
    """Finite-block lower bound on the single-photon yield (vectorised).
    Worst-case corrected: Q_nu at lower bound, Q_mu and Y0 at upper bounds."""
    Qnu_m, Qnu_p = _finite_gains(n_decoy, n_click_dec, eps)
    Qmu_m, Qmu_p = _finite_gains(n_signal, n_click_sig, eps)
    Y0_m, Y0_p = _finite_gains(n_vacuum, n_click_vac, eps)

    pref = mu / (mu * nu - nu * nu)
    Y1L = pref * (
        Qnu_m * np.exp(nu)
        - Qmu_p * np.exp(mu) * (nu / mu) ** 2
        - (mu ** 2 - nu ** 2) / mu ** 2 * Y0_p
    )
    return np.maximum(Y1L, 0.0), Qmu_m, Qmu_p


def e1_upper_finite(nu, Y1L,
                    n_decoy, n_click_dec, n_err_dec, n_vacuum, n_click_vac,
                    eps: float = EPS_SEC, e_0: float = 0.5):
    """Finite-block upper bound on the single-photon QBER (vectorised).
    Error count at upper bound; subtracted vacuum term at lower bound."""
    n_decoy_safe = np.maximum(n_decoy, 1)
    n_vac_safe = np.maximum(n_vacuum, 1)
    delta_err = chernoff_delta(n_err_dec, eps)
    err_plus = n_err_dec + delta_err
    EnuQnu_plus = (err_plus / n_decoy_safe) * np.exp(nu)
    delta_vac = chernoff_delta(n_click_vac, eps)
    Y0_minus = np.maximum(n_click_vac - delta_vac, 0.0) / n_vac_safe

    nu_Y1L = nu * Y1L + 1e-30
    e1U = np.where(Y1L > 0,
                   (EnuQnu_plus - e_0 * Y0_minus) / nu_Y1L,
                   0.5)
    return np.clip(e1U, 0.0, 0.5)


def y1_lower_wang(window: WangWindow, mu: float, nu: float,
                  eps: float = EPS_SEC) -> float:
    """Explicit Wang 2009 finite-block single-photon yield lower bound
    (single-window scalar wrapper). Falls back to asymptotic Ma if the
    window carries no per-send count bookkeeping."""
    if window.n_decoy == 0 or window.n_signal == 0:
        from .decoy import y1_lower
        return y1_lower(mu, nu, window.Q_mu, window.Q_nu, window.Y0)
    Y1L, _, _ = y1_lower_finite(
        mu, nu,
        np.array([window.n_signal]), np.array([window.n_decoy]),
        np.array([window.n_vacuum]),
        np.array([window.n_click_sig]), np.array([window.n_click_dec]),
        np.array([window.n_click_vac]),
        eps,
    )
    return float(Y1L[0])
