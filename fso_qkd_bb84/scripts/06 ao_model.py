"""
Adaptive-optics residual model for the journal-version direction (3).

Physics chain (all closed-form, literature-standard):

  Fried parameter (plane wave, horizontal path) [Fried, JOSA 56, 1372 (1966)]:
      r0 = (0.423 k^2 Cn2 L)^(-3/5)

  AO fitting error (residual wavefront variance after a deformable mirror with
  subaperture pitch d_sub = D_R / N_act) [Hardy, Adaptive Optics for
  Astronomical Telescopes, OUP 1998, eq. 6.34]:
      sigma_fit^2 = 0.34 (d_sub / r0)^(5/3)   [rad^2]

  Strehl ratio (extended Marechal approximation) [Hardy 1998, eq. 3.28]:
      S = exp(-sigma_fit^2)

KEY LINK-BUDGET EFFECT
----------------------
Without AO, atmospheric turbulence spreads the received focal spot, so the
receiver must use a wide field-of-view (FOV) to capture the signal; that wide
FOV admits proportionally more sky-background photons. AO sharpens the focal
spot toward the diffraction limit (Strehl S), so the signal can be collected
through a FOV reduced by ~S while retaining a fraction S of the on-axis
signal. Because the daytime background scales with the FOV solid angle
(Omega ~ FOV^2), an AO-enabled FOV reduction cuts background quadratically
while costing signal only linearly in S.

We model the AO-enabled receiver by:
  FOV_AO   = FOV_seeing * sqrt(S_target/S)   (tighten FOV as Strehl improves)
We parameterise simply: with AO the achievable FOV is set by the residual
spot size, FOV_AO ~ FOV_diffraction / S, and we let the matched spectral
filter scale with the spatial mode (Delta_lambda_AO ~ FOV_AO/FOV_seeing * bw0).

This is a first-order engineering model; a full treatment would track the
modal overlap integral, left for future work.
"""
import sys; sys.path.insert(0,'.')
import numpy as np
from dataclasses import replace
from fso_qkd.config.presets import scenario_B


def fried_parameter(Cn2, wavelength_m, L):
    k = 2*np.pi/wavelength_m
    return (0.423 * k**2 * Cn2 * L)**(-3/5)


def ao_strehl(D_R, r0, N_act):
    """Strehl ratio after AO with N_act actuators across the pupil."""
    d_sub = D_R / N_act
    sigma_fit2 = 0.34 * (d_sub / r0)**(5/3)
    return float(np.exp(-sigma_fit2)), float(sigma_fit2)


def diffraction_fov(wavelength_m, D_R):
    """Diffraction-limited angular spot (rad), ~ lambda/D."""
    return wavelength_m / D_R


def ao_receiver(link, N_act, seeing_fov_rad=200e-6, seeing_bw_nm=1.0):
    """Return an AO-corrected receiver: tighter FOV and matched filter.

    The AO-enabled FOV is the diffraction limit divided by Strehl (residual
    broadening), floored so it cannot beat the diffraction limit. The matched
    spectral filter narrows in proportion to the spatial-mode reduction.
    """
    lam = link.tx.wavelength_m
    L = link.distance_m
    Cn2 = link.atm.Cn2
    D = link.rx.aperture_diameter_m
    r0 = fried_parameter(Cn2, lam, L)
    S, sig2 = ao_strehl(D, r0, N_act)

    fov_diff = diffraction_fov(lam, D)              # rad
    # AO-enabled FOV: diffraction limit broadened by residual (1/S), but never
    # wider than the uncorrected seeing FOV.
    fov_ao = min(seeing_fov_rad, fov_diff / S)
    # matched spectral filter scales with spatial-mode reduction (clamped)
    bw_ao = max(0.01, seeing_bw_nm * (fov_ao / seeing_fov_rad))

    rx_ao = replace(link.rx, fov_rad=float(fov_ao), filter_bandwidth_nm=float(bw_ao))
    link_ao = replace(link, rx=rx_ao)
    return link_ao, dict(r0=r0, strehl=S, sigma_fit2=sig2,
                         fov_ao_urad=fov_ao*1e6, bw_ao_nm=bw_ao,
                         fov_diff_urad=fov_diff*1e6)


if __name__ == "__main__":
    from scenario_B_ingaas import scenario_B_ingaas
    from fso_qkd.channel.composite import build_channel_state, mean_eta_total
    from fso_qkd.protocol.decoy import signal_qber
    from fso_qkd.simulation.block_fading import simulate_block_fading

    print("="*82)
    print("AO-enabled daytime 1550 nm (Scenario B' InGaAs + AO), L=1 km")
    print("="*82)
    print(f"{'N_act':>6} {'r0(cm)':>7} {'Strehl':>7} {'FOV_AO(urad)':>13} {'bw(nm)':>7} {'E_mu':>7} {'R(b/s)':>11} {'feas':>6}")
    base = scenario_B_ingaas(distance_m=1000.0)
    # no-AO reference
    st0 = build_channel_state(base); em0 = mean_eta_total(st0)
    E0 = signal_qber(0.5, em0, st0.p_bg, base.rx.intrinsic_qber)
    r0_0 = simulate_block_fading(base, n_blocks=4000, rng=np.random.default_rng(7)).ergodic_skr*1e8
    print(f"{'none':>6} {'--':>7} {'--':>7} {200.0:>13.1f} {1.0:>7.2f} {E0:>7.3f} {r0_0:>11.3e} {'no' if r0_0<=0 else 'YES':>6}")
    for N_act in [4, 6, 8, 12, 16]:
        link_ao, info = ao_receiver(base, N_act)
        st = build_channel_state(link_ao); em = mean_eta_total(st)
        Emu = signal_qber(0.5, em, st.p_bg, link_ao.rx.intrinsic_qber)
        R = simulate_block_fading(link_ao, n_blocks=4000, rng=np.random.default_rng(7)).ergodic_skr*1e8
        print(f"{N_act:>6} {info['r0']*100:>7.2f} {info['strehl']:>7.3f} {info['fov_ao_urad']:>13.1f} "
              f"{info['bw_ao_nm']:>7.3f} {Emu:>7.3f} {R:>11.3e} {'no' if R<=0 else 'YES':>6}")
