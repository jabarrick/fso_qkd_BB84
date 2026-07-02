"""
scripts/07_journal_figures_data.py
==================================

Run the journal-version analyses (Sections IV.F-IV.I) on the REAL composite
channel once and cache their results as .npz files, so that
scripts/06_paper_figures.py can re-plot Figures 6-9 without re-running any
physics -- exactly the workflow used for Figures 1-5.

Produces (in data/results/):
    06_finite_key.npz        Wang 2009 finite-block bound (Section IV.F)
    07_ingaas_crossval.npz   InGaAs cross-validation       (Section IV.G)
    08_adaptive_optics.npz   adaptive-optics pre-comp       (Section IV.H)
    09_composable.npz        composable finite-key          (Section IV.I)

Usage
-----
    python scripts/07_journal_figures_data.py             # all four
    python scripts/07_journal_figures_data.py --finite-key
    python scripts/07_journal_figures_data.py --ingaas
    python scripts/07_journal_figures_data.py --ao
    python scripts/07_journal_figures_data.py --composable

Dependencies
------------
Requires the journal-version protocol modules to be installed in the package:
    fso_qkd/protocol/wang.py          (explicit Wang 2009 finite-block bound)
    fso_qkd/protocol/composable.py    (Lim 2014 composable key length)
    fso_qkd/simulation/block_fading.py (with finite_wang / eps parameters)
and the InGaAs scenario + AO model helpers:
    scenario_B_ingaas.py, ao_model.py   (or wherever you place them)

Security parameters: eps = 1e-9 (finite-key), eps_sec = eps_cor = 5e-10
(composable), matching the paper.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "results"
DATA.mkdir(parents=True, exist_ok=True)

from fso_qkd.config.presets import scenario_A, scenario_B
from fso_qkd.channel.composite import build_channel_state, mean_eta_total
from fso_qkd.protocol.decoy import signal_gain, signal_qber
from fso_qkd.protocol.skr import key_rate_asymptotic, binary_entropy
from fso_qkd.protocol.wang import (
    chernoff_delta, y1_lower_finite, e1_upper_finite,
)
from fso_qkd.protocol.composable import composable_key_length
from fso_qkd.simulation.block_fading import simulate_block_fading

PULSE_RATE = 1e8
EPS = 1e-9


# --------------------------------------------------------------------------- #
# 6 - finite-key                                                              #
# --------------------------------------------------------------------------- #
def build_finite_key():
    # (a) analytic Chernoff penalty curves
    clicks = np.logspace(2, 7, 200)
    rel9 = np.sqrt(2 * np.log(1 / 1e-9) / clicks)
    rel10 = np.sqrt(2 * np.log(1 / 1e-10) / clicks)

    # (b) SKR tightening (asymptotic vs finite-block Wang) at 1 km and 2 km
    targets = [10000, 30000, 100000, 300000]
    out = {}
    for L in (1000.0, 2000.0):
        rows = []
        for tgt in targets:
            link = scenario_A(distance_m=L)
            ra = simulate_block_fading(link, n_blocks=12000,
                                       coherence_time_s=5e-3, target_clicks=tgt,
                                       finite_wang=False,
                                       rng=np.random.default_rng(11))
            rf = simulate_block_fading(link, n_blocks=12000,
                                       coherence_time_s=5e-3, target_clicks=tgt,
                                       finite_wang=True,
                                       rng=np.random.default_rng(11))
            Ra, Rf = ra.ergodic_skr * PULSE_RATE, rf.ergodic_skr * PULSE_RATE
            if Ra > 0 and ra.K_blocks_per_window > 1:
                rows.append((tgt, (1 - Rf / Ra) * 100, Ra, Rf))
        out[L] = np.array(rows)

    np.savez(DATA / "06_finite_key.npz",
             clicks=clicks, rel_eps9=rel9, rel_eps10=rel10,
             tighten_1km=out[1000.0], tighten_2km=out[2000.0], eps=EPS)
    print("  wrote 06_finite_key.npz")


# --------------------------------------------------------------------------- #
# 7 - InGaAs cross-validation                                                 #
# --------------------------------------------------------------------------- #
def _scenario_B_ingaas(distance_m=1000.0, Cn2=5e-14):
    base = scenario_B(distance_m=distance_m, Cn2=Cn2)
    rx = replace(base.rx, detector_efficiency=0.20, dark_count_rate_hz=1.0e4)
    return replace(base, rx=rx, name="Bprime_1550nm_InGaAs_day")


def build_ingaas():
    # (a) QBER for 4 configs at 1 km
    cfgs = []
    base = _scenario_B_ingaas(1000.0)
    for link in (scenario_B(distance_m=1000.0),
                 _scenario_B_ingaas(1000.0),
                 replace(base, rx=replace(base.rx, fov_rad=50e-6,
                                          filter_bandwidth_nm=0.1)),
                 replace(base, rx=replace(base.rx, fov_rad=20e-6,
                                          filter_bandwidth_nm=0.01))):
        st = build_channel_state(link)
        em = mean_eta_total(st)
        cfgs.append((signal_qber(0.5, em, st.p_bg, link.rx.intrinsic_qber),
                     st.p_bg))
    cfgs = np.array(cfgs)

    # (b) SKR vs FOV (filter bw scaled with FOV)
    fov_list = np.array([200, 150, 100, 70, 50, 30, 20, 10], float)
    skr, emu = [], []
    for fov in fov_list:
        bw = max(0.01, (fov / 200.0) * 1.0)
        link = replace(base, rx=replace(base.rx, fov_rad=float(fov) * 1e-6,
                                        filter_bandwidth_nm=float(bw)))
        st = build_channel_state(link)
        em = mean_eta_total(st)
        res = simulate_block_fading(link, n_blocks=5000,
                                    rng=np.random.default_rng(7))
        skr.append(res.ergodic_skr * PULSE_RATE)
        emu.append(signal_qber(0.5, em, st.p_bg, link.rx.intrinsic_qber))

    np.savez(DATA / "07_ingaas_crossval.npz",
             config_emu=cfgs[:, 0], config_pbg=cfgs[:, 1],
             fov_urad=fov_list, fov_skr=np.array(skr),
             fov_emu=np.array(emu))
    print("  wrote 07_ingaas_crossval.npz")


# --------------------------------------------------------------------------- #
# 8 - adaptive optics                                                         #
# --------------------------------------------------------------------------- #
def _fried(Cn2, lam, L):
    k = 2 * np.pi / lam
    return (0.423 * k ** 2 * Cn2 * L) ** (-3 / 5)


def _ao_strehl(D, r0, N_act):
    return float(np.exp(-0.34 * (D / N_act / r0) ** (5 / 3)))


def _ao_receiver(link, N_act, seeing_fov=200e-6, seeing_bw=1.0):
    lam, L, Cn2 = link.tx.wavelength_m, link.distance_m, link.atm.Cn2
    D = link.rx.aperture_diameter_m
    r0 = _fried(Cn2, lam, L)
    S = _ao_strehl(D, r0, N_act)
    fov_ao = min(seeing_fov, (lam / D) / S)
    bw_ao = max(0.01, seeing_bw * (fov_ao / seeing_fov))
    rx = replace(link.rx, fov_rad=float(fov_ao), filter_bandwidth_nm=float(bw_ao))
    return replace(link, rx=rx), r0, S


def build_ao():
    base = _scenario_B_ingaas(1000.0)
    # (a) Strehl & SKR vs actuator count at 1 km
    nact = []
    for N in (2, 4, 6, 8, 12, 16, 24):
        link, r0, S = _ao_receiver(base, N)
        R = simulate_block_fading(link, n_blocks=5000,
                                  rng=np.random.default_rng(7)).ergodic_skr * PULSE_RATE
        nact.append((N, S, (link.rx.fov_rad * 1e6), R))
    # (b) E_mu vs distance, no-AO vs AO (N_act=8)
    dist = []
    for L in (300, 500, 1000, 1500, 2000):
        b = _scenario_B_ingaas(float(L))
        st0 = build_channel_state(b)
        em0 = mean_eta_total(st0)
        E0 = signal_qber(0.5, em0, st0.p_bg, b.rx.intrinsic_qber)
        link, r0, S = _ao_receiver(b, 8)
        st = build_channel_state(link)
        em = mean_eta_total(st)
        Emu = signal_qber(0.5, em, st.p_bg, link.rx.intrinsic_qber)
        R = simulate_block_fading(link, n_blocks=4000,
                                  rng=np.random.default_rng(7)).ergodic_skr * PULSE_RATE
        dist.append((L, r0 * 100, S, E0, Emu, R))

    np.savez(DATA / "08_adaptive_optics.npz",
             nact=np.array(nact), dist=np.array(dist))
    print("  wrote 08_adaptive_optics.npz")


# --------------------------------------------------------------------------- #
# 9 - composable                                                              #
# --------------------------------------------------------------------------- #
def build_composable():
    mu, nu = 0.5, 0.1
    link = scenario_A(distance_m=1000.0)
    st = build_channel_state(link)
    eta = mean_eta_total(st)
    Y0, e_d = st.p_bg, link.rx.intrinsic_qber
    ps, pd, pv = 0.5, 0.25, 0.25
    Qmu, Qnu = signal_gain(mu, eta, Y0), signal_gain(nu, eta, Y0)
    Emu, Enu = signal_qber(mu, eta, Y0, e_d), signal_qber(nu, eta, Y0, e_d)
    R_asym = key_rate_asymptotic(mu, nu, eta, Y0, e_d)["R"]

    Ns = np.logspace(4, 11, 30)
    rows = []
    for N in Ns:
        ns, nd, nv = N * ps, N * pd, N * pv
        ncs, ncd, ncv = ns * Qmu, nd * Qnu, nv * Y0
        nes, ned = ncs * Emu, ncd * Enu
        Y1L, _, _ = y1_lower_finite(mu, nu, np.array([ns]), np.array([nd]),
                                    np.array([nv]), np.array([ncs]),
                                    np.array([ncd]), np.array([ncv]), eps=1e-9)
        e1U = e1_upper_finite(nu, Y1L, np.array([nd]), np.array([ncd]),
                              np.array([ned]), np.array([nv]),
                              np.array([ncv]), eps=1e-9)
        Q1L = mu * np.exp(-mu) * Y1L
        priv = Q1L * (1 - binary_entropy(e1U))
        leak = Qmu * 1.16 * binary_entropy(np.array([Emu]))
        R_wang = float(np.maximum(0.5 * (priv - leak), 0)[0])
        ell = composable_key_length(ns, nd, nv, ncs, ncd, ncv, nes, ned, mu, nu)
        R_comp = float(ell / N)
        rows.append((N, R_asym, R_wang, R_comp))

    np.savez(DATA / "09_composable.npz",
             threeway=np.array(rows), pulse_rate_hz=PULSE_RATE,
             eps_sec=5e-10, eps_cor=5e-10)
    print("  wrote 09_composable.npz")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finite-key", action="store_true")
    ap.add_argument("--ingaas", action="store_true")
    ap.add_argument("--ao", action="store_true")
    ap.add_argument("--composable", action="store_true")
    args = ap.parse_args()
    run_all = not any([args.finite_key, args.ingaas, args.ao, args.composable])

    print("Building journal-figure caches (real composite channel)...")
    if run_all or args.finite_key:
        build_finite_key()
    if run_all or args.ingaas:
        build_ingaas()
    if run_all or args.ao:
        build_ao()
    if run_all or args.composable:
        build_composable()
    print("Done. Now run: python scripts/06_paper_figures.py")


if __name__ == "__main__":
    main()
