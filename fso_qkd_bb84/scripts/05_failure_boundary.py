"""
scripts/05_failure_boundary.py
==============================

Paper Figure 5: closed-form failure boundary, validated against
Monte-Carlo outage data.

This script is the visual deliverable of C4 contribution. Three panels:

  (a) Scenario A at nominal parameters (clean atmosphere):
        - Background: outage probability heatmap from block_fading.
        - Foreground: closed-form failure boundary L_max(Cn^2).
        - At nominal params A is feasible across the entire grid, so
          the boundary lies outside (or at the edge of) the plot. This
          panel proves "A passes the C4 boundary".

  (b) Scenario A with heavy fog (20 dB/km, ~1 km visibility):
        - Same overlay as (a) but the boundary now bisects the grid.
        - The closed-form curve should track the 50% outage contour
          of the Monte-Carlo heatmap. This is the publishable
          quantitative cross-check.

  (c) Boundary family vs sigma_p:
        - Five curves of L_max(Cn^2) for sigma_p in {5, 30, 80, 150, 300} urad.
        - Shows the sensitivity of feasibility to pointing jitter, a
          visual preview of Sobol' analysis.

Inputs:
    Loads data/results/03_outage_map.npz if it exists (for panel (a)
    background). For panel (b) we re-run a small MC sweep specifically
    at the fog-stressed parameters (~5 s).

Outputs:
    figures/05_failure_boundary.pdf
    data/results/05_failure_boundary.npz
"""
from __future__ import annotations

import os
import time
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from fso_qkd.config.presets import scenario_A, PointingParams
from fso_qkd.analysis.boundary import failure_boundary_curve
from fso_qkd.simulation.block_fading import simulate_block_fading

# --------------------------------------------------------------------------- #
# Configuration                                                               
# --------------------------------------------------------------------------- #
SEED = 20260524
PULSE_RATE_HZ = 1e8

# Boundary curve grid -- denser than the MC grid; closed-form is cheap
CN2_GRID_FINE = np.logspace(-15, -13, 100)

# MC heatmap grid for panel (b)
N_GRID_MC = 24
L_MC = np.logspace(np.log10(200), np.log10(2000), N_GRID_MC)
CN2_MC = np.logspace(-15, -13, N_GRID_MC)
N_BLOCKS = 1500     # smaller than Script 03 because this is panel-(b) only


# --------------------------------------------------------------------------- #
# MC sweep helper (only for panel b)                                          
# --------------------------------------------------------------------------- #
def mc_outage_map(link_template) -> np.ndarray:
    """Sweep (L, Cn^2) for a given link template, return outage_rate."""
    outage = np.zeros((N_GRID_MC, N_GRID_MC))
    pbar = tqdm(total=N_GRID_MC * N_GRID_MC, desc="MC sweep (stressed)", leave=False)
    for i, L in enumerate(L_MC):
        for j, Cn2 in enumerate(CN2_MC):
            link = replace(
                link_template,
                distance_m=float(L),
                atm=replace(link_template.atm, Cn2=float(Cn2)),
            )
            res = simulate_block_fading(
                link, n_blocks=N_BLOCKS,
                rng=np.random.default_rng(SEED + i * N_GRID_MC + j),
            )
            outage[i, j] = res.outage_rate
            pbar.update(1)
    pbar.close()
    return outage


# --------------------------------------------------------------------------- #
# Plotting helpers                                                            
# --------------------------------------------------------------------------- #
def draw_outage_heatmap(ax, L_grid, Cn2_grid, outage_map):
    """pcolormesh of outage probability on log-log axes."""
    pcm = ax.pcolormesh(
        L_grid, Cn2_grid, outage_map.T,
        shading="auto", cmap="viridis", vmin=0.0, vmax=1.0,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Link distance  $L$  [m]")
    ax.set_ylabel(r"$C_n^2$  [m$^{-2/3}$]")
    cb = plt.colorbar(pcm, ax=ax)
    cb.set_label(r"MC outage probability $P_{\mathrm{out}}$")
    return pcm


def overlay_boundary(ax, L_curve, Cn2_grid, label, color="red", linestyle="-"):
    """Overlay the failure boundary as L_max vs Cn^2 (with Cn^2 on y-axis)."""
    # We have L_max(Cn^2). Plot Cn^2 vs L_max so it sits on the heatmap axes.
    ax.plot(L_curve, Cn2_grid, color=color, linestyle=linestyle, lw=2.2,
            label=label)


# --------------------------------------------------------------------------- #
# Main                                                                        
# --------------------------------------------------------------------------- #
def main():
    print("=" * 70)
    print("Script 05  -  Closed-form failure boundary (C4 contribution)")
    print("=" * 70)

    t0 = time.time()

    # -------- Panel (a) data: load Script 03 cache for A outage map ------ #
    cache_path = "data/results/03_outage_map.npz"
    if os.path.exists(cache_path):
        cache = np.load(cache_path)
        L_grid_a = cache["L_grid"]
        Cn2_grid_a = cache["Cn2_grid"]
        outage_a = cache["outage_A"]
        print(f"Loaded Script 03 outage cache from {cache_path}")
    else:
        raise FileNotFoundError(
            f"Cannot find {cache_path}. Run scripts/03_outage_map.py first."
        )

    # -------- Panel (a) closed-form boundary at nominal A -------- #
    print("Computing closed-form boundary at nominal A...")
    link_nominal = scenario_A()
    L_max_nominal = failure_boundary_curve(
        link_nominal, CN2_GRID_FINE, L_search=(100.0, 5000.0)
    )

    # -------- Panel (b): A + 20 dB/km fog -------- #
    print("Stressed A: 20 dB/km fog ...")
    link_fog = scenario_A()
    link_fog = replace(link_fog, atm=replace(link_fog.atm, attenuation_db_per_km=20.0))
    outage_b = mc_outage_map(link_fog)
    L_max_fog = failure_boundary_curve(
        link_fog, CN2_GRID_FINE, L_search=(100.0, 5000.0)
    )

    # -------- Panel (c): boundary family vs sigma_p -------- #
    print("Boundary family over sigma_p ...")
    sigma_p_values_urad = [5, 30, 80, 150, 300]
    L_curves_sigp = []
    for sp_urad in sigma_p_values_urad:
        link_sp = scenario_A()
        link_sp = replace(link_sp, pt=PointingParams(sigma_pointing_rad=sp_urad * 1e-6))
        # Use heavier fog so curves stay in plot range
        link_sp = replace(link_sp, atm=replace(link_sp.atm, attenuation_db_per_km=20.0))
        L_curves_sigp.append(
            failure_boundary_curve(link_sp, CN2_GRID_FINE, L_search=(50.0, 5000.0))
        )

    t_total = time.time() - t0
    print(f"All sweeps complete in {t_total:.1f} s")

    # ---- Figure ---- #
    fig = plt.figure(figsize=(14, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0])

    # Top-left: panel (a)
    ax_a = fig.add_subplot(gs[0, 0])
    draw_outage_heatmap(ax_a, L_grid_a, Cn2_grid_a, outage_a)
    overlay_boundary(ax_a, L_max_nominal, CN2_GRID_FINE,
                     label="Closed-form $L_{\\max}$", color="red")
    ax_a.set_title("(a) Scenario A, nominal\n"
                   "MC outage + closed-form boundary")
    ax_a.legend(loc="lower left", framealpha=0.85)
    ax_a.set_xlim(L_grid_a.min(), L_grid_a.max())
    ax_a.set_ylim(Cn2_grid_a.min(), Cn2_grid_a.max())

    # Top-right: panel (b)
    ax_b = fig.add_subplot(gs[0, 1])
    draw_outage_heatmap(ax_b, L_MC, CN2_MC, outage_b)
    overlay_boundary(ax_b, L_max_fog, CN2_GRID_FINE,
                     label="Closed-form $L_{\\max}$", color="red")
    ax_b.set_title("(b) Scenario A + 20 dB/km fog\n"
                   "Boundary tracks the 50% outage contour")
    ax_b.legend(loc="lower left", framealpha=0.85)
    ax_b.set_xlim(L_MC.min(), L_MC.max())
    ax_b.set_ylim(CN2_MC.min(), CN2_MC.max())

    # Bottom: panel (c) - full width
    ax_c = fig.add_subplot(gs[1, :])
    colors = plt.get_cmap("viridis")(np.linspace(0.15, 0.85, len(sigma_p_values_urad)))
    for sp_urad, L_curve, color in zip(sigma_p_values_urad, L_curves_sigp, colors):
        ax_c.plot(CN2_GRID_FINE, L_curve, lw=2.2, color=color,
                  label=rf"$\sigma_p = {sp_urad}\,\mu$rad")
    ax_c.set_xscale("log")
    ax_c.set_xlabel(r"$C_n^2$  [m$^{-2/3}$]")
    ax_c.set_ylabel(r"Failure distance  $L_{\max}$  [m]")
    ax_c.set_title("(c) Failure boundary $L_{\\max}(C_n^2)$ at varying pointing jitter\n"
                   r"(scenario A + 20 dB/km fog;  $\sigma_p$ traces pointing-budget sensitivity)")
    ax_c.legend(loc="upper right", framealpha=0.85, ncol=3)
    ax_c.grid(True, which="both", alpha=0.3)
    ax_c.set_ylim(0, None)

    fig.suptitle(
        "Closed-form failure boundary  (C4 contribution)  -  "
        "validated against Monte-Carlo outage",
        fontsize=12,
    )

    # ---- Save ---- #
    os.makedirs("figures", exist_ok=True)
    fig_path = "figures/05_failure_boundary.pdf"
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"Figure written to {fig_path}")

    os.makedirs("data/results", exist_ok=True)
    npz_path = "data/results/05_failure_boundary.npz"
    np.savez(
        npz_path,
        Cn2_grid_fine=CN2_GRID_FINE,
        L_max_nominal=L_max_nominal,
        L_max_fog=L_max_fog,
        outage_b=outage_b, L_MC=L_MC, CN2_MC=CN2_MC,
        sigma_p_values_urad=np.array(sigma_p_values_urad),
        L_curves_sigp=np.array(L_curves_sigp),
        seed=SEED, n_blocks=N_BLOCKS,
    )
    print(f"Data written to    {npz_path}")

    # ---- Terminal summary: quantitative cross-validation ---- #
    print()
    print("Cross-validation at panel-(b) operating points (stressed A, 20 dB/km fog):")
    print(f"  {'Cn^2':>10} | {'L_closed [m]':>14} | "
          f"{'P_out(L=0.8 L_max)':>20} | {'P_out(L=1.2 L_max)':>20}")
    print("  " + "-" * 78)
    for Cn2_target in [1e-15, 1e-14, 5e-14, 1e-13]:
        idx = int(np.argmin(np.abs(CN2_GRID_FINE - Cn2_target)))
        L_c = L_max_fog[idx]
        # Pick nearest grid points in the MC heatmap for two probes
        if 200 < 0.8 * L_c < 2000:
            i_below = int(np.argmin(np.abs(L_MC - 0.8 * L_c)))
            j = int(np.argmin(np.abs(CN2_MC - Cn2_target)))
            p_below = outage_b[i_below, j]
        else:
            p_below = float("nan")
        if 200 < 1.2 * L_c < 2000:
            i_above = int(np.argmin(np.abs(L_MC - 1.2 * L_c)))
            j = int(np.argmin(np.abs(CN2_MC - Cn2_target)))
            p_above = outage_b[i_above, j]
        else:
            p_above = float("nan")
        print(f"  {Cn2_target:>10.0e} | {L_c:>14.1f} | "
              f"{p_below:>19.1%}  | {p_above:>19.1%}")


if __name__ == "__main__":
    main()
