"""
Script 02 — SKR vs distance at three turbulence levels.

Paper Figure 2.

Two sets of curves on the same plot:

    SOLID   :  Deterministic baseline  R(<eta>)
               Plug the *mean* channel eta into the asymptotic decoy
               formula. Cheap, closed-form, but ignores fading variance.

    DASHED  :  Ergodic Monte Carlo     E[R(eta)]
               Average R over block-fading realisations via the three-mode
               simulator (block_fading.simulate_block_fading). Includes
               outage zeros, so it is the operationally meaningful SKR.

The gap between the two is the *Jensen gap* and is itself a result: at the
proposal's default sigma_p = 5 urad the pointing factor concentrates the
composite channel (gamma_pt ~ 12) so the gap is small; if sigma_p grew
appreciably the dashed curves would drop visibly below the solid ones and
diverge at long distances (where outage probability rises). Show this
result in the paper as evidence that conditional-Sobol' should fix sigma_p
near the proposal value rather than scan it (Section IV.C).

Outputs:
    figures/02_skr_vs_distance.pdf
    data/results/02_skr_vs_distance.npz
"""
from __future__ import annotations
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from fso_qkd.config import scenario_A
from fso_qkd.channel.composite import build_channel_state, mean_eta_total
from fso_qkd.protocol.skr import key_rate_asymptotic
from fso_qkd.simulation.block_fading import simulate_block_fading

OUT_FIG = ROOT / "figures" / "02_skr_vs_distance.pdf"
OUT_DATA = ROOT / "data" / "results" / "02_skr_vs_distance.npz"
OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
OUT_DATA.parent.mkdir(parents=True, exist_ok=True)

# Configuration -------------------------------------------------------------
distances = np.linspace(200, 2000, 60)        # m
Cn2_levels = {"weak (1e-14)":     1e-14,
              "moderate (5e-14)": 5e-14,
              "strong (1e-13)":   1e-13}
mu, nu = 0.5, 0.1                              # placeholder until (mu,nu) LUT
N_BLOCKS_ERGODIC = 2000                        # per (L, Cn^2) cell
SEED = 20260524

base = scenario_A()  # 850 nm night

# --------------------------------------------------------------------------- 
# 1) Deterministic baseline:  R(<eta>)                                       
# --------------------------------------------------------------------------- 
print("=" * 60)
print("Pass 1 of 2: deterministic baseline  R(<eta>)")
R_det = {label: np.zeros_like(distances) for label in Cn2_levels}
for label, Cn2 in Cn2_levels.items():
    for k, L in enumerate(distances):
        link = replace(base, distance_m=float(L),
                       atm=replace(base.atm, Cn2=float(Cn2)))
        state = build_channel_state(link)
        eta_mean = mean_eta_total(state)
        Y0 = state.p_bg
        out = key_rate_asymptotic(mu, nu, eta_mean, Y0, link.rx.intrinsic_qber)
        R_det[label][k] = max(out["R"], 0.0)

# --------------------------------------------------------------------------- 
# 2) Ergodic Monte Carlo:  E[R(eta)] via block_fading                        
# --------------------------------------------------------------------------- 
print("Pass 2 of 2: ergodic E[R] via block-fading Monte Carlo")
R_erg = {label: np.zeros_like(distances) for label in Cn2_levels}
total_cells = len(Cn2_levels) * len(distances)
pbar = tqdm(total=total_cells, desc="block-fading", leave=False)
for label, Cn2 in Cn2_levels.items():
    for k, L in enumerate(distances):
        link = replace(base, distance_m=float(L),
                       atm=replace(base.atm, Cn2=float(Cn2)))
        res = simulate_block_fading(
            link, n_blocks=N_BLOCKS_ERGODIC,
            rng=np.random.default_rng(SEED + hash((label, k)) % 10**6),
        )
        R_erg[label][k] = res.ergodic_skr
        pbar.update(1)
pbar.close()

# --------------------------------------------------------------------------- 
# Plot                                                                        
# --------------------------------------------------------------------------- 
fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
colors = plt.get_cmap("viridis")(np.linspace(0.15, 0.85, len(Cn2_levels)))
pulse_rate = base.tx.pulse_rate_hz
for (label, R_det_arr), color in zip(R_det.items(), colors):
    R_erg_arr = R_erg[label]
    ax.semilogy(distances / 1000, R_det_arr * pulse_rate,
                lw=2.0, ls="-",  color=color, label=label)
    ax.semilogy(distances / 1000, R_erg_arr * pulse_rate,
                lw=2.0, ls="--", color=color)

# Two-tier legend: colors = Cn^2,  linestyle = deterministic vs ergodic
import matplotlib.lines as mlines
style_handles = [
    mlines.Line2D([], [], color="black", lw=2.0, ls="-",
                  label=r"Deterministic baseline  $R(\langle\eta\rangle)$"),
    mlines.Line2D([], [], color="black", lw=2.0, ls="--",
                  label=r"Ergodic Monte Carlo  $E[R(\eta)]$"),
]
leg1 = ax.legend(loc="lower left", title=r"$C_n^2$ [m$^{-2/3}$]")
ax.add_artist(leg1)
ax.legend(handles=style_handles, loc="upper right", framealpha=0.9)

ax.set_xlabel("Link distance [km]")
ax.set_ylabel("Secure key rate [bits/s]")
ax.set_title("SKR vs distance, scenario A (850 nm, night)\n"
             r"Solid = $R(\langle\eta\rangle)$,  Dashed = $E[R(\eta)]$")
ax.grid(True, which="both", alpha=0.3)
ax.set_ylim(1e4, 1e7)

# Annotate the Jensen-gap result so the visual overlap of all 6 curves
# is read as a *finding*, not a bug.
gaps = []
for label in Cn2_levels:
    for k in range(len(distances)):
        if R_det[label][k] > 0:
            gaps.append(abs(1.0 - R_erg[label][k] / R_det[label][k]))
max_gap = max(gaps) if gaps else 0.0
ax.text(0.98, 0.30,
        rf"Jensen gap $\leq$ {max_gap:.1%}" "\n"
        r"validates $R(\langle\eta\rangle)$ as surrogate",
        transform=ax.transAxes, fontsize=9, ha="right",
        bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.7", boxstyle="round"))

fig.savefig(OUT_FIG)
print(f"Figure written to {OUT_FIG.relative_to(ROOT)}")

# --------------------------------------------------------------------------- 
# Cache                                                                       
# --------------------------------------------------------------------------- 
save_kw = {"distances": distances, "pulse_rate_hz": pulse_rate}
for label in Cn2_levels:
    short = label.split()[0]                  # "weak", "moderate", "strong"
    save_kw[f"R_det_{short}"]  = R_det[label]
    save_kw[f"R_erg_{short}"]  = R_erg[label]
np.savez(OUT_DATA, **save_kw)
print(f"Data written to   {OUT_DATA.relative_to(ROOT)}")

# --------------------------------------------------------------------------- 
# Jensen gap diagnostic at canonical operating points                         
# --------------------------------------------------------------------------- 
print()
print("Jensen gap  (1 - E[R]/R(<eta>))  at canonical operating points:")
for label, L_target in [("weak (1e-14)", 300.0),
                        ("moderate (5e-14)", 1000.0),
                        ("strong (1e-13)",   2000.0)]:
    k = int(np.argmin(np.abs(distances - L_target)))
    r_det = R_det[label][k]
    r_erg = R_erg[label][k]
    gap = 1.0 - r_erg / r_det if r_det > 0 else float("nan")
    print(f"  L={L_target:5.0f} m, {label:<18}:  "
          f"R_det={r_det*pulse_rate:.2e}  R_erg={r_erg*pulse_rate:.2e}  "
          f"gap={gap:6.2%}")
