"""
Scenario B' — 1550 nm daylight with InGaAs/InP SPAD (the cross-validation
of journal-version direction (4)).

Detector parameters (literature-typical, cited):
  eta_d           = 0.20    InGaAs/InP SPAD gated-mode efficiency at 1550 nm.
                            Typical 10-25%; 20% is a common operating point.
                            [Comandar et al., J. Appl. Phys. 117, 083109 (2015);
                             Zhang et al., Rev. Sci. Instrum. 86, 071101 (2015)]
  dark_count_rate = 1e4 Hz  InGaAs SPADs run 1-3 orders above Si; gated/cooled
                            devices ~1e3-1e5 Hz. We take 1e4 Hz.
  (afterpulsing not modelled in this first pass -> conservative omission;
   afterpulsing would only RAISE the effective noise, so feasibility
   conclusions are upper-friendly.)

The comparison against Scenario B (same 1550 nm, daylight, but Si-SPAD
eta_d=0.02, dark=200 Hz) isolates the detector-hardware contribution:
  eta_d  : 0.02 -> 0.20   (signal x10)
  dark   : 200 -> 1e4 Hz  (background x50)
"""
import sys; sys.path.insert(0,'.')
from dataclasses import replace
import numpy as np
from fso_qkd.config.presets import scenario_B
from fso_qkd.config.presets import ReceiverParams


def scenario_B_ingaas(distance_m=1000.0, Cn2=5e-14):
    """1550 nm daylight with InGaAs detector instead of Si-SPAD."""
    base = scenario_B(distance_m=distance_m, Cn2=Cn2)
    rx_ingaas = replace(base.rx,
                        detector_efficiency=0.20,      # InGaAs @1550
                        dark_count_rate_hz=1.0e4)      # InGaAs typical
    return replace(base, rx=rx_ingaas, name="Bprime_1550nm_InGaAs_day")


if __name__ == "__main__":
    from fso_qkd.channel.composite import build_channel_state, mean_eta_total
    from fso_qkd.channel.background import background_photon_rate
    from fso_qkd.protocol.decoy import signal_qber, signal_gain
    from fso_qkd.simulation.block_fading import simulate_block_fading

    print("="*78)
    print("InGaAs cross-validation: Scenario B (Si-SPAD) vs B' (InGaAs), 1550nm daylight")
    print("="*78)
    print(f"{'L(m)':>6} {'detector':>10} {'eta_geo':>10} {'p_bg':>10} {'E_mu':>7} {'sim_R(b/s)':>12} {'feasible':>9}")
    for L in [300, 1000, 2000]:
        for tag, linkfn in [("Si-SPAD", scenario_B), ("InGaAs", scenario_B_ingaas)]:
            link = linkfn(distance_m=float(L))
            st = build_channel_state(link)
            em = mean_eta_total(st)
            Emu = signal_qber(0.5, em, st.p_bg, link.rx.intrinsic_qber)
            res = simulate_block_fading(link, n_blocks=4000, rng=np.random.default_rng(7))
            R = res.ergodic_skr * 1e8
            feas = "YES" if R > 0 else "no"
            print(f"{L:>6} {tag:>10} {st.eta_geo:>10.3e} {st.p_bg:>10.3e} {Emu:>7.3f} {R:>12.3e} {feas:>9}")
    print()
    print("Reading: InGaAs lifts eta_d x10 (signal up) but dark x50 (noise up).")
    print("Net effect on E_mu and feasibility is what the comparison reveals.")
