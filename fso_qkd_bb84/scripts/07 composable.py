"""
Composable finite-key analysis (Lim et al., PRA 89, 022307, 2014) for the
journal-version direction (2).

This extends the explicit Wang 2009 finite-block estimator of protocol/wang.py
to a full composable security statement with separated correctness (eps_cor)
and secrecy (eps_sec) parameters. The secure key length is

    l = s0 + s1 (1 - h(phi1_U))
          - lambda_EC
          - 6 log2(19/eps_sec)        <- privacy-amplification penalty
          - log2(2/eps_cor)           <- correctness penalty

where
    s0          secure counts from vacuum events (Eve has no information)
    s1          secure single-photon counts (lower bound, finite-size)
    phi1_U      single-photon phase error rate (upper bound, finite-size)
    lambda_EC   actual error-correction leakage = f_EC * n * h(E)

The two log2 penalties are the distinctive composable terms: they are fixed
entropy losses independent of block length n, so they dominate at small n
(short keys) and are amortised at large n -- this is what separates the
composable curve from the per-estimate finite-block (Wang) curve.

Security parameters (this work):
    eps_sec = eps_cor = 5e-10  ->  eps_tot = 1e-9  (matches Section IV.F)

References
----------
C. C. W. Lim, M. Curty, N. Walenta, F. Xu, H. Zbinden,
  "Concise security bounds for practical decoy-state QKD," PRA 89, 022307 (2014).
M. Tomamichel, C. C. W. Lim, N. Gisin, R. Renner,
  "Tight finite-key analysis for QKD," Nat. Commun. 3, 634 (2012).
"""
from __future__ import annotations
import numpy as np

from .skr import binary_entropy
from .wang import chernoff_delta

EPS_SEC = 5e-10
EPS_COR = 5e-10


def _hoeffding_like_dev(n, eps):
    """Two-sided statistical-fluctuation half-width on a count total n for the
    decoy finite-key bounds (Lim 2014 uses a Chernoff/Hoeffding mixture; we use
    the Chernoff Gaussian-equivalent already adopted in wang.py for consistency)."""
    return chernoff_delta(n, eps)


def composable_key_length(
    n_signal, n_decoy, n_vacuum,
    n_click_sig, n_click_dec, n_click_vac,
    n_err_sig, n_err_dec,
    mu, nu,
    f_ec: float = 1.16,
    eps_sec: float = EPS_SEC,
    eps_cor: float = EPS_COR,
):
    """Composable secure key length (bits) for one pooled window.

    Vectorised over arrays of pooled counts. Returns key length in bits
    (NOT per pulse); divide by the number of sifted signal pulses for a rate.
    """
    n_signal = np.asarray(n_signal, float)
    n_click_sig = np.asarray(n_click_sig, float)
    n_err_sig = np.asarray(n_err_sig, float)

    # --- finite-size decoy bounds on single-photon Z-basis counts ---------- #
    # Gains with Chernoff confidence corrections (worst-case for key).
    eps_pe = eps_sec / 7.0  # split secrecy budget across the estimation steps

    d_sig = chernoff_delta(n_click_sig, eps_pe)
    d_dec = chernoff_delta(n_click_dec, eps_pe)
    d_vac = chernoff_delta(n_click_vac, eps_pe)

    n_signal_safe = np.maximum(n_signal, 1)
    n_decoy_safe = np.maximum(np.asarray(n_decoy, float), 1)
    n_vac_safe = np.maximum(np.asarray(n_vacuum, float), 1)

    # Click yields (per sent pulse) with confidence intervals.
    Q_mu_p = (n_click_sig + d_sig) / n_signal_safe
    Q_mu_m = np.maximum(n_click_sig - d_sig, 0.0) / n_signal_safe
    Q_nu_p = (np.asarray(n_click_dec, float) + d_dec) / n_decoy_safe
    Q_nu_m = np.maximum(np.asarray(n_click_dec, float) - d_dec, 0.0) / n_decoy_safe
    Y0_p = (np.asarray(n_click_vac, float) + d_vac) / n_vac_safe
    Y0_m = np.maximum(np.asarray(n_click_vac, float) - d_vac, 0.0) / n_vac_safe

    # Vacuum secure counts s0: background/dark clicks carry no Eve info.
    # s0 = (total signal clicks) * P(0 photon | signal) lower bound ~ Y0_m term.
    tau0 = np.exp(-mu)  # Poisson P(0) for intensity mu
    s0 = np.maximum(tau0 * Y0_m * n_signal, 0.0)

    # Single-photon secure counts s1 (Lim 2014 eq. via decoy subtraction).
    tau1 = mu * np.exp(-mu)
    # Y1 lower bound (same structure as Ma/Wang, with finite-size gains)
    pref = mu / (mu * nu - nu * nu)
    Y1_L = pref * (Q_nu_m * np.exp(nu)
                   - Q_mu_p * np.exp(mu) * (nu / mu) ** 2
                   - (mu ** 2 - nu ** 2) / mu ** 2 * Y0_p)
    Y1_L = np.maximum(Y1_L, 0.0)
    s1 = np.maximum(tau1 * Y1_L * n_signal, 0.0)

    # Phase error rate upper bound phi1_U from decoy-basis bit errors.
    # Bit error rate of decoy with confidence, then finite-size phase bound.
    n_click_dec_safe = np.maximum(np.asarray(n_click_dec, float), 1)
    E_nu = np.where(np.asarray(n_click_dec, float) > 0,
                    np.asarray(n_err_dec, float) / n_click_dec_safe, 0.5)
    # single-photon bit error (upper) via decoy
    nu_Y1 = nu * Y1_L + 1e-30
    e1_U = np.where(Y1_L > 0,
                    (E_nu * Q_nu_p * np.exp(nu) - 0.5 * Y0_m) / nu_Y1,
                    0.5)
    e1_U = np.clip(e1_U, 0.0, 0.5)
    # finite-size phase-error correction (random-sampling without replacement),
    # Gaussian-equivalent deviation scaled by available single-photon counts.
    s1_safe = np.maximum(s1, 1.0)
    gamma = np.sqrt(np.log(1.0 / eps_pe) / (2.0 * s1_safe))
    phi1_U = np.clip(e1_U + gamma, 0.0, 0.5)

    # --- error correction leakage ----------------------------------------- #
    E_mu = np.where(n_click_sig > 0, n_err_sig / np.maximum(n_click_sig, 1), 0.5)
    n_click_sig_safe = np.maximum(n_click_sig, 1)
    lambda_EC = f_ec * n_click_sig * binary_entropy(E_mu)

    # --- composable key length -------------------------------------------- #
    pa_penalty = 6.0 * np.log2(19.0 / eps_sec)      # privacy amplification
    cor_penalty = np.log2(2.0 / eps_cor)            # correctness
    ell = (s0
           + s1 * (1.0 - binary_entropy(phi1_U))
           - lambda_EC
           - pa_penalty
           - cor_penalty)
    return np.maximum(ell, 0.0)


if __name__ == "__main__":
    # Asymptotic-limit sanity check: as counts -> infinity, the composable
    # key length per pulse should approach the asymptotic GLLP rate.
    import sys; sys.path.insert(0, '.')
    from fso_qkd.protocol.skr import key_rate_asymptotic
    mu, nu, eta, Y0, e_d = 0.5, 0.1, 7.6e-2, 3e-7, 0.015
    for n_pulses in [1e6, 1e8, 1e10, 1e12]:
        ps, pd, pv = 0.5, 0.25, 0.25
        ns, nd, nv = n_pulses*ps, n_pulses*pd, n_pulses*pv
        from fso_qkd.protocol.decoy import signal_gain, signal_qber
        Qmu = signal_gain(mu, eta, Y0); Qnu = signal_gain(nu, eta, Y0)
        Emu = signal_qber(mu, eta, Y0, e_d); Enu = signal_qber(nu, eta, Y0, e_d)
        ncs, ncd, ncv = ns*Qmu, nd*Qnu, nv*Y0
        nes, ned = ncs*Emu, ncd*Enu
        ell = composable_key_length(ns, nd, nv, ncs, ncd, ncv, nes, ned, mu, nu)
        R_comp = ell / n_pulses
        R_asym = key_rate_asymptotic(mu, nu, eta, Y0, e_d)["R"]
        print(f"n={n_pulses:.0e}: R_composable={R_comp:.4e}  R_asymptotic={R_asym:.4e}  "
              f"ratio={R_comp/R_asym:.3f}")
