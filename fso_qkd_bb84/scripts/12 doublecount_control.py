"""
Reviewer #4: control experiment for the orthogonal channel decomposition (C1).

The paper claims its decomposition avoids double-counting beam wander between
the beam radius and the pointing factor. This script quantifies the error a
double-counting model would incur, on the SAME parameters.

Three models, all sharing geometry, atmosphere, protocol:

  ORTHOGONAL (paper):  eta_geo uses the LONG-TERM (pure-diffraction) beam
      radius w_L; beam wander enters ONLY through the pointing factor h_point
      (jitter sigma_p about the boresight). No quantity sees wander twice.

  DOUBLE-COUNT (control): eta_geo uses the SHORT-TERM beam radius w_ST, which
      already contains the turbulence/wander-induced broadening
      (w_ST^2 = w_L^2 [1 + 1.33 sigma_R^2 Lambda^{5/6}]), AND still applies the
      full pointing factor with the same sigma_p computed from the long-term
      equivalent width. Wander broadening is thus counted twice: once in the
      enlarged spot (smaller A_0) and again in the pointing PDF.

  SHORT-TERM-CONSISTENT (reference): uses w_ST for BOTH eta_geo and the
      pointing equivalent width, i.e. a self-consistent short-term model. Shown
      to separate the genuine double-count error from the choice of radius.

Output: outage probability and ergodic SKR for each model across the (L, Cn2)
envelope, and the relative difference the double-count introduces.
"""
import sys, numpy as np
sys.path.insert(0, '.')
from dataclasses import replace
from fso_qkd.channel import geometric as gm
from fso_qkd.channel import pointing as pt
from fso_qkd.channel import turbulence as tb
from fso_qkd.channel.composite import ChannelState, build_channel_state, sample_eta_total
from fso_qkd.config.presets import scenario_A
from fso_qkd.simulation.block_fading import simulate_block_fading


def state_orthogonal(link):
    """Paper's model: long-term radius for eta_geo, wander only in pointing."""
    return build_channel_state(link, use_short_term=False)


def state_short_consistent(link):
    """Self-consistent short-term: w_ST in BOTH eta_geo and pointing width."""
    return build_channel_state(link, use_short_term=True)


def state_double_count(link):
    """Double-counting control: w_ST shrinks A_0 (eta_geo), but the pointing
    factor keeps the LONG-TERM equivalent width -> wander counted twice."""
    g_st = gm.geometric_loss(link, use_short_term=True)    # A_0 from broadened spot
    g_lt = gm.geometric_loss(link, use_short_term=False)   # long-term w_zeq for pointing
    # gamma from the long-term equivalent width (as if beam had not broadened)
    gamma = pt.gamma_pointing(g_lt["w_zeq"], link.pt.sigma_pointing_rad, link.distance_m)
    sigR2 = tb.rytov_variance(link.atm.Cn2, link.tx.wavelength_m, link.distance_m)
    # Build a ChannelState mirroring build_channel_state, but mixing the two.
    base = build_channel_state(link, use_short_term=True)
    return replace(base, eta_geo=g_st["eta_geo"], gamma_pt=gamma)


def run_model(state_fn, link, n_blocks=4000, seed=7):
    st = state_fn(link)
    res = simulate_block_fading(link, n_blocks=n_blocks, state=st,
                                rng=np.random.default_rng(seed))
    return res.outage_rate, res.ergodic_skr


def main():
    Ls = [500, 1000, 1500, 2000]
    Cn2s = [1e-14, 5e-14, 1e-13]
    print(f"{'L':>6} {'Cn2':>8} | {'outage ORTH':>11} {'outage DBL':>10} {'outage STc':>10} "
          f"| {'SKR ORTH':>10} {'SKR DBL':>10} | {'dSKR%':>7}")
    rows = []
    for L in Ls:
        for Cn2 in Cn2s:
            link = scenario_A(distance_m=float(L), Cn2=Cn2)
            o_o, s_o = run_model(state_orthogonal, link)
            o_d, s_d = run_model(state_double_count, link)
            o_s, s_s = run_model(state_short_consistent, link)
            dskr = 100 * (s_d - s_o) / s_o if s_o > 0 else float('nan')
            print(f"{L:>6} {Cn2:>8.0e} | {o_o:>11.3f} {o_d:>10.3f} {o_s:>10.3f} "
                  f"| {s_o:>10.3e} {s_d:>10.3e} | {dskr:>7.1f}")
            rows.append((L, Cn2, o_o, o_d, o_s, s_o, s_d, s_s, dskr))
    np.save('doublecount_control.npy', np.array(rows), allow_pickle=True)
    # Summary
    arr = np.array([r[8] for r in rows if np.isfinite(r[8])])
    print(f"\nDouble-count SKR error: mean {np.mean(arr):.1f}%, "
          f"worst {np.min(arr):.1f}% (most negative), at strong turbulence + long range.")


if __name__ == "__main__":
    main()
