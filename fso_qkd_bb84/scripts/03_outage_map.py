"""
scripts/03_outage_map.py
========================

Paper Figure 3: outage probability and ergodic SKR over the (L, Cn^2)
operating plane for both scenarios.

The 2x2 panel layout encodes the controlled-comparison finding:

    Top row    : P_out(L, Cn^2)  with vmin=0, vmax=1
                 - A (850 nm night) is mostly blue: feasible across the grid.
                 - B (1550 nm day) is mostly yellow: infeasible across the
                   grid because the Si-SPAD at 1550 nm has eta_d ~ 0.02 while
                   daylight sky background dominates the signal (p_bg / mu*eta
                   ~ 18 at L=1 km). This is the proposal's deliberate penalty
                   for keeping the SAME detector across wavelengths.

    Bottom row : E[R](L, Cn^2)  in bit/s, log color scale.
                 - A: smooth decrease from ~10^7 to ~10^5 bit/s.
                 - B: essentially zero everywhere (consistent with the
                   100 % outage shown above).

Cache file `data/results/03_outage_map.npz` carries the full grid so
Script 06 (paper-figure regeneration) can rebuild the PDF without
re-running the Monte Carlo sweep.

Runtime: ~1-3 min on a single i7-12700 core for the default 30x30 grid
with n_blocks=2000 per cell.
"""
from __future__ import annotations

import os
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from tqdm import tqdm

from fso_qkd.config.presets import scenario_A, scenario_B
from fso_qkd.simulation.block_fading import simulate_block_fading

# --------------------------------------------------------------------------- #
# Grid configuration                                                          
# --------------------------------------------------------------------------- #
N_GRID = 30                   # 30x30 grid per scenario
L_MIN, L_MAX = 200.0, 2000.0  # m
CN2_MIN, CN2_MAX = 1e-15, 1e-13  # m^(-2/3)
N_BLOCKS = 2000               # per cell — coarse first pass; bump to 1e4 for paper
SEED = 20260524

L_grid   = np.logspace(np.log10(L_MIN),   np.log10(L_MAX),   N_GRID)
Cn2_grid = np.logspace(np.log10(CN2_MIN), np.log10(CN2_MAX), N_GRID)
PULSE_RATE_HZ = 1e8           # both scenarios use the proposal's 100 MHz clock


# --------------------------------------------------------------------------- #
# Sweep                                                                       
# --------------------------------------------------------------------------- #
def sweep(scenario_fn, label: str) -> dict:
    """Run block_fading over the (L, Cn^2) grid for one scenario.

    Returns three (N_GRID, N_GRID) arrays:
        outage      : outage probability
        R_ergodic   : ergodic SKR in bit/pulse  (includes outage zeros)
        R_cond      : conditional SKR (E[R | not outage])
    """
    outage = np.zeros((N_GRID, N_GRID))
    R_erg = np.zeros((N_GRID, N_GRID))
    R_cond = np.zeros((N_GRID, N_GRID))

    pbar = tqdm(total=N_GRID * N_GRID, desc=f"scenario {label}", leave=False)
    for i, L in enumerate(L_grid):
        for j, Cn2 in enumerate(Cn2_grid):
            link = scenario_fn(distance_m=float(L), Cn2=float(Cn2))
            res = simulate_block_fading(
                link, n_blocks=N_BLOCKS,
                rng=np.random.default_rng(SEED + i * N_GRID + j),
            )
            outage[i, j] = res.outage_rate
            R_erg[i, j] = res.ergodic_skr
            R_cond[i, j] = res.conditional_skr
            pbar.update(1)
    pbar.close()
    return dict(outage=outage, R_ergodic=R_erg, R_cond=R_cond)


# --------------------------------------------------------------------------- #
# Plotting                                                                    
# --------------------------------------------------------------------------- #
def _panel(ax, Z, title, cbar_label, *, log_z, vmin=None, vmax=None):
    """One pcolormesh panel on log-log (L, Cn^2) axes."""
    if log_z:
        Z = np.maximum(Z, 1.0)
        norm = LogNorm(vmin=vmin, vmax=vmax)
        pcm = ax.pcolormesh(L_grid, Cn2_grid, Z.T,
                            shading="auto", cmap="viridis", norm=norm)
    else:
        pcm = ax.pcolormesh(L_grid, Cn2_grid, Z.T,
                            shading="auto", cmap="viridis",
                            vmin=vmin, vmax=vmax)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Link distance  $L$  [m]")
    ax.set_ylabel(r"$C_n^2$  [m$^{-2/3}$]")
    ax.set_title(title)
    cb = plt.colorbar(pcm, ax=ax)
    cb.set_label(cbar_label)
    return pcm


def make_figure(A, B, fig_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), constrained_layout=True)

    _panel(axes[0, 0], A["outage"],
           "Scenario A  (850 nm, night)\nOutage probability $P_{\\mathrm{out}}$",
           "$P_{\\mathrm{out}}$",
           log_z=False, vmin=0.0, vmax=1.0)
    _panel(axes[0, 1], B["outage"],
           "Scenario B  (1550 nm, daylight)\nOutage probability $P_{\\mathrm{out}}$",
           "$P_{\\mathrm{out}}$",
           log_z=False, vmin=0.0, vmax=1.0)

    A_bps = A["R_ergodic"] * PULSE_RATE_HZ
    B_bps = B["R_ergodic"] * PULSE_RATE_HZ
    R_max = max(A_bps.max(), B_bps.max(), 10.0)
    R_min = 1.0
    _panel(axes[1, 0], A_bps,
           "Scenario A  —  Ergodic SKR",
           "$E[R]$  [bit/s]",
           log_z=True, vmin=R_min, vmax=R_max)
    _panel(axes[1, 1], B_bps,
           "Scenario B  —  Ergodic SKR",
           "$E[R]$  [bit/s]",
           log_z=True, vmin=R_min, vmax=R_max)

    fig.suptitle(
        f"Operating envelope:  outage and SKR over (L, $C_n^2$)\n"
        f"{N_GRID}×{N_GRID} grid, {N_BLOCKS} block-fading realisations per cell",
        fontsize=12,
    )
    fig.savefig(fig_path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main                                                                        
# --------------------------------------------------------------------------- #
def main():
    print("=" * 70)
    print(f"Script 03  —  Outage map  ({N_GRID}x{N_GRID}, n_blocks={N_BLOCKS})")
    print(f"  L   in [{L_MIN:6.0f}, {L_MAX:6.0f}] m")
    print(f"  Cn2 in [{CN2_MIN:.0e}, {CN2_MAX:.0e}]")
    print("=" * 70)

    t0 = time.time()
    A = sweep(scenario_A, "A (850 nm, night)")
    B = sweep(scenario_B, "B (1550 nm, daylight)")
    print(f"Sweep complete in {time.time() - t0:.1f} s")

    os.makedirs("figures", exist_ok=True)
    fig_path = "figures/03_outage_map.pdf"
    make_figure(A, B, fig_path)
    print(f"Figure written to {fig_path}")

    os.makedirs("data/results", exist_ok=True)
    npz_path = "data/results/03_outage_map.npz"
    np.savez(
        npz_path,
        L_grid=L_grid, Cn2_grid=Cn2_grid,
        outage_A=A["outage"], outage_B=B["outage"],
        R_ergodic_A=A["R_ergodic"], R_ergodic_B=B["R_ergodic"],
        R_cond_A=A["R_cond"],       R_cond_B=B["R_cond"],
        n_blocks=N_BLOCKS, seed=SEED, pulse_rate_hz=PULSE_RATE_HZ,
    )
    print(f"Data written to    {npz_path}")

    print()
    print("Outage and SKR at canonical operating points:")
    hdr = f"  {'point':<10} | {'L [m]':>7}  {'Cn^2':>8} | "
    hdr += f"{'A: P_out':>10} {'A: R [bps]':>12} | "
    hdr += f"{'B: P_out':>10} {'B: R [bps]':>12}"
    print(hdr)
    print("  " + "-" * 88)
    for label, kw in [
        ("weak",     {"distance_m":  300.0, "Cn2": 1e-14}),
        ("moderate", {"distance_m": 1000.0, "Cn2": 5e-14}),
        ("strong",   {"distance_m": 2000.0, "Cn2": 1e-13}),
    ]:
        i = int(np.argmin(np.abs(L_grid   - kw["distance_m"])))
        j = int(np.argmin(np.abs(Cn2_grid - kw["Cn2"])))
        Pa, Pb = A["outage"][i, j], B["outage"][i, j]
        Ra = A["R_ergodic"][i, j] * PULSE_RATE_HZ
        Rb = B["R_ergodic"][i, j] * PULSE_RATE_HZ
        print(f"  {label:<10} | {kw['distance_m']:>7.0f}  {kw['Cn2']:>8.0e} | "
              f"{Pa:>10.2%} {Ra:>12.2e} | {Pb:>10.2%} {Rb:>12.2e}")


if __name__ == "__main__":
    main()
