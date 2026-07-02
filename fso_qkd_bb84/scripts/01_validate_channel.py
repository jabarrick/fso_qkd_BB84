"""
Script 01 — Channel-level validation (April milestone).

Purpose
-------
1. Plot sigma_R^2 and sigma_I^2 vs distance for fixed Cn^2, and check that:
     - sigma_R^2 follows the L^(11/6) Andrews-Phillips scaling exactly,
     - the aperture-averaged sigma_I^2 is suppressed relative to the point one
       (aperture averaging at large L).
2. Plot the EW PDF in three regimes (weak / moderate / strong sigma_I^2) and
   visually compare against histograms of 10^5 EW samples (validates the
   inverse-CDF sampler).
3. Print the closed-form geometric quantities (A_0, w_zeq, gamma_pt) for the
   moderate operating point — these are the numbers you cite in the paper.

Run with:
    python scripts/01_validate_channel.py
Outputs:
    figures/01_channel_validation.pdf
    data/results/01_channel_validation.npz
"""
from __future__ import annotations
import sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt

from fso_qkd.config import scenario_A
from fso_qkd.channel import turbulence as tb
from fso_qkd.channel import geometric as gm
from fso_qkd.channel import pointing as pt
from fso_qkd.channel.composite import build_channel_state, sample_eta_total

OUT_FIG = ROOT / "figures" / "01_channel_validation.pdf"
OUT_DATA = ROOT / "data" / "results" / "01_channel_validation.npz"
OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
OUT_DATA.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# 1. sigma_R^2 and sigma_I^2 vs distance
# --------------------------------------------------------------------------- #
distances = np.linspace(200, 2000, 50)
Cn2 = 5e-14
lam = 850e-9
D_R = 0.10

sigma_R2 = np.array([tb.rytov_variance(Cn2, lam, L) for L in distances])
sigma_I2_point = np.array([tb.scintillation_index_point(s) for s in sigma_R2])
sigma_I2_aperture = np.array([tb.scintillation_index_aperture(Cn2, lam, L, D_R)
                              for L in distances])

# --------------------------------------------------------------------------- #
# 2. EW samples vs analytic PDF, three regimes
# --------------------------------------------------------------------------- #
regimes = {
    "weak":     0.10,   # sigma_I^2
    "moderate": 1.00,
    "strong":   4.00,
}
rng = np.random.default_rng(42)
ew_panels = {}
for name, sI2 in regimes.items():
    a, b, eta = tb.ew_parameters(sI2)
    samples = tb.ew_sample(a, b, eta, 100_000, rng)
    grid = np.linspace(1e-3, samples.max() * 1.05, 400)
    pdf = tb.ew_pdf(grid, a, b, eta)
    ew_panels[name] = dict(a=a, b=b, eta=eta, samples=samples, grid=grid, pdf=pdf)

# --------------------------------------------------------------------------- #
# 3. Numerical readout at the moderate operating point
# --------------------------------------------------------------------------- #
link = scenario_A(distance_m=1000.0, Cn2=5e-14)
state = build_channel_state(link)
print("=" * 64)
print(f"Scenario A, L=1 km, Cn2=5e-14, lambda=850 nm")
print("=" * 64)
print(f"  Rytov variance         sigma_R^2 = {state.sigma_R2:.3f}")
print(f"  Aperture-avg scint.    sigma_I^2 = {state.sigma_I2:.3f}")
print(f"  EW (alpha, beta, eta)  = ({state.alpha_ew:.3f}, "
      f"{state.beta_ew:.3f}, {state.eta_ew:.3f})")
print(f"  Capture efficiency     A_0       = {state.A_0:.3e}")
print(f"  Equivalent beamwidth   w_zeq     = {state.w_zeq:.3f} m")
print(f"  Pointing gamma                   = {state.gamma_pt:.3f}")
print(f"  Geometric block        eta_geo   = {state.eta_geo:.3e}")
print(f"  Background per pulse   p_bg      = {state.p_bg:.3e}")

# Spot-check the moment normalisation (<h_turb> should be 1)
h_samples = tb.ew_sample(state.alpha_ew, state.beta_ew, state.eta_ew, 100_000, rng)
print(f"  EW first-moment check  <h_turb> = {h_samples.mean():.4f}  (target 1.0)")

eta_samples = sample_eta_total(state, 50_000, rng)
print(f"  Composite samples      mean      = {eta_samples.mean():.3e}")
print(f"                         std       = {eta_samples.std():.3e}")

# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)

ax = axes[0, 0]
ax.loglog(distances, sigma_R2, label=r"$\sigma_R^2$ (Rytov, plane-wave)")
ax.loglog(distances, sigma_I2_point, label=r"$\sigma_I^2$ (point receiver)")
ax.loglog(distances, sigma_I2_aperture, label=fr"$\sigma_I^2$ ($D_R$={D_R*100:.0f} cm)")
ax.set_xlabel("Distance L [m]")
ax.set_ylabel("Variance")
ax.set_title(r"Scintillation vs distance, $C_n^2 = 5\times10^{-14}$")
ax.legend()
ax.grid(True, which="both", alpha=0.3)

for ax_, (name, panel) in zip(axes.flatten()[1:], ew_panels.items()):
    ax_.hist(panel["samples"], bins=80, density=True, alpha=0.4,
             label="MC samples (10^5)")
    ax_.plot(panel["grid"], panel["pdf"], lw=2, label="EW PDF (analytic)")
    ax_.set_xlabel(r"$h_\mathrm{turb}$")
    ax_.set_ylabel("density")
    ax_.set_title(fr"EW, $\sigma_I^2$ = {regimes[name]:.2f} "
                  fr"($\alpha$={panel['a']:.2f}, $\beta$={panel['b']:.2f})")
    ax_.legend()
    ax_.grid(True, alpha=0.3)

fig.suptitle("Channel-model validation (Script 01)", fontsize=13)
fig.savefig(OUT_FIG)
print(f"\nFigure written to  {OUT_FIG.relative_to(ROOT)}")

# Save raw arrays for later reuse (paper figure regeneration).
np.savez(
    OUT_DATA,
    distances=distances,
    sigma_R2=sigma_R2,
    sigma_I2_point=sigma_I2_point,
    sigma_I2_aperture=sigma_I2_aperture,
    eta_samples=eta_samples,
)
print(f"Data written to    {OUT_DATA.relative_to(ROOT)}")
