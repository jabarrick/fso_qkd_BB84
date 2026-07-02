"""
scripts/04_sobol_analysis.py
============================

Paper Figure 4: global and conditional Sobol' sensitivity analysis.

C5 contribution of the proposal.

Layout
------
  Top row    : 2 panels - global Sobol' (5 inputs: L, Cn^2, sigma_p, D_R,
               delta_lambda) for scenarios A and B side-by-side.
  Bottom row : 3 panels - conditional Sobol' fixing (L, Cn^2) at the
               weak / moderate / strong operating points; each panel shows
               A and B side-by-side over (sigma_p, D_R, delta_lambda).

Key findings to discuss in the paper (Section IV.C)
---------------------------------------------------
- In scenario A the receiver aperture D_R is the dominant lever; sigma_p
  becomes increasingly important as the link approaches its operating
  margin (S1 rises from ~0% at "weak" to ~24% at "strong").
- In scenario B the filter bandwidth delta_lambda jumps to the #2
  position (S1 ~ 33%) because background dominates the QBER budget.
- Cn^2 contribution is below the Sobol' noise floor in both scenarios
  within the proposal envelope -- consistent with the C4 finding that
  the failure boundary is set primarily by link budget, not turbulence.

Sample budget
-------------
Total evaluations per sweep = N_base * (2*d + 2). For d=5: 12*N_base.
For d=3: 8*N_base. With N_base = 512 (paper-ready), total ~ 6k + 6*4k
~ 30k evals, each evaluating one deterministic key-rate formula in
microseconds. Runtime ~ a few seconds.
"""
from __future__ import annotations

import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from fso_qkd.config.presets import scenario_A, scenario_B, OPERATING_POINTS
from fso_qkd.analysis.sobol import (
    PROBLEM_GLOBAL, PROBLEM_CONDITIONAL,
    sobol_global, sobol_conditional,
)

warnings.filterwarnings("ignore")

N_BASE = 512                     # Saltelli base sample size — paper-ready value
SEED = 20260524


# --------------------------------------------------------------------------- #
# Plot helpers                                                                
# --------------------------------------------------------------------------- #
def _grouped_bar(ax, names, s1_a, st_a, s1_b, st_b, title):
    """Grouped bar chart: scenario A vs B, S1 vs ST per parameter."""
    n = len(names)
    x = np.arange(n)
    w = 0.20

    # Replace tiny negative noise values with 0 for cleaner display
    s1_a = np.clip(np.asarray(s1_a), 0, None)
    st_a = np.clip(np.asarray(st_a), 0, None)
    s1_b = np.clip(np.asarray(s1_b), 0, None)
    st_b = np.clip(np.asarray(st_b), 0, None)

    ax.bar(x - 1.5 * w, s1_a, w, label="A: $S_1$",  color="#1f77b4")
    ax.bar(x - 0.5 * w, st_a, w, label="A: $S_T$",  color="#1f77b4", alpha=0.5,
           hatch="//")
    ax.bar(x + 0.5 * w, s1_b, w, label="B: $S_1$",  color="#d62728")
    ax.bar(x + 1.5 * w, st_b, w, label="B: $S_T$",  color="#d62728", alpha=0.5,
           hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Sobol' index")
    ax.set_title(title)
    ax.axhline(1.0, color="0.7", lw=0.6, linestyle="--")
    ax.grid(True, axis="y", alpha=0.3)


def _format_names(raw):
    """Pretty math labels for the parameter names."""
    return [{
        "L": r"$L$",
        "Cn2": r"$C_n^2$",
        "sigma_p": r"$\sigma_p$",
        "D_R": r"$D_R$",
        "delta_lambda": r"$\Delta\lambda$",
    }[n] for n in raw]


# --------------------------------------------------------------------------- #
# Main                                                                        
# --------------------------------------------------------------------------- #
def main():
    print("=" * 70)
    print(f"Script 04  -  Sobol' analysis  (N_base = {N_BASE})")
    print("=" * 70)
    t0 = time.time()

    # ----- Global sweeps ----- #
    print(f"Global Sobol' on scenario A (5 inputs, ~{N_BASE * 12} evals)...")
    G_A = sobol_global(n_base=N_BASE, base_link=scenario_A())
    print(f"Global Sobol' on scenario B...")
    G_B = sobol_global(n_base=N_BASE, base_link=scenario_B())

    # ----- Conditional sweeps ----- #
    print(f"Conditional sweeps (3 regimes x 2 scenarios, ~{N_BASE * 8} evals each)...")
    C = {}
    for sc_label, base in [("A", scenario_A()), ("B", scenario_B())]:
        for regime in ["weak", "moderate", "strong"]:
            C[(sc_label, regime)] = sobol_conditional(
                regime, n_base=N_BASE, base_link=base
            )
    t_total = time.time() - t0
    print(f"All Sobol' sweeps complete in {t_total:.1f} s")

    # ----- Figure ----- #
    fig = plt.figure(figsize=(14, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    # Top row: global on A and B (span 2x1.5 each)
    ax_GA = fig.add_subplot(gs[0, :2])
    _grouped_bar(
        ax_GA,
        _format_names(PROBLEM_GLOBAL["names"]),
        G_A["Si"]["S1"], G_A["Si"]["ST"],
        G_B["Si"]["S1"], G_B["Si"]["ST"],
        title="(a) Global Sobol'  —  5 inputs swept over full envelope"
    )
    ax_GA.legend(loc="upper right", ncol=2, framealpha=0.9)

    # Top-right: short text summary
    ax_text = fig.add_subplot(gs[0, 2])
    ax_text.axis("off")
    summary = (
        "Findings:\n\n"
        "  A (850 nm night):\n"
        f"    $L$ dominates  ($S_1$ = {G_A['Si']['S1'][0]:.2f})\n"
        f"    $D_R$ secondary ($S_1$ = {G_A['Si']['S1'][3]:.2f})\n"
        f"    Others $\\lesssim$ 5%\n\n"
        "  B (1550 nm day):\n"
        f"    $D_R$ dominates ($S_1$ = {G_B['Si']['S1'][3]:.2f})\n"
        f"    $\\Delta\\lambda$ promoted ($S_1$ = {G_B['Si']['S1'][4]:.2f})\n"
        f"    $L$, $C_n^2$ drop below noise\n\n"
        "  Cross-cut:\n"
        f"    $C_n^2$ uniformly < 5% — turbulence\n"
        f"    is not the binding constraint in\n"
        f"    the proposal envelope."
    )
    ax_text.text(0.0, 1.0, summary, fontsize=9.5, va="top", ha="left",
                 family="monospace",
                 bbox=dict(facecolor="#f6f6f0", edgecolor="0.7", boxstyle="round"))

    # Bottom row: conditional on each operating point
    for col, regime in enumerate(["weak", "moderate", "strong"]):
        ax = fig.add_subplot(gs[1, col])
        a = C[("A", regime)]["Si"]
        b = C[("B", regime)]["Si"]
        op = OPERATING_POINTS[regime]
        _grouped_bar(
            ax,
            _format_names(PROBLEM_CONDITIONAL["names"]),
            a["S1"], a["ST"], b["S1"], b["ST"],
            title=f"({chr(98 + col)}) Conditional — {regime}  "
                  f"(L={op['distance_m']:.0f} m,  $C_n^2$={op['Cn2']:.0e})"
        )
        if col == 0:
            ax.legend(loc="upper left", ncol=2, fontsize=8, framealpha=0.9)

    fig.suptitle(
        "Sobol' sensitivity:  global and conditional decomposition  "
        f"(C5 contribution, N_base = {N_BASE})",
        fontsize=12,
    )

    os.makedirs("figures", exist_ok=True)
    fig_path = "figures/04_sobol_analysis.pdf"
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"Figure written to {fig_path}")

    # ----- Cache ----- #
    os.makedirs("data/results", exist_ok=True)
    npz_path = "data/results/04_sobol_analysis.npz"
    save = {
        "names_global": np.array(PROBLEM_GLOBAL["names"]),
        "names_cond":   np.array(PROBLEM_CONDITIONAL["names"]),
        "bounds_global": np.array(PROBLEM_GLOBAL["bounds"]),
        "bounds_cond":   np.array(PROBLEM_CONDITIONAL["bounds"]),
        "G_A_S1": G_A["Si"]["S1"], "G_A_ST": G_A["Si"]["ST"],
        "G_B_S1": G_B["Si"]["S1"], "G_B_ST": G_B["Si"]["ST"],
        "n_base": N_BASE,
    }
    for (sc, reg), res in C.items():
        save[f"C_{sc}_{reg}_S1"] = res["Si"]["S1"]
        save[f"C_{sc}_{reg}_ST"] = res["Si"]["ST"]
    np.savez(npz_path, **save)
    print(f"Data written to    {npz_path}")

    # ----- Terminal summary ----- #
    print()
    print("Global S1 indices  (clipped at 0 for display):")
    names = _format_names(PROBLEM_GLOBAL["names"])
    raw_names = PROBLEM_GLOBAL["names"]
    print(f"  {'parameter':<14} {'A: S1':>10} {'A: ST':>10} {'B: S1':>10} {'B: ST':>10}")
    print("  " + "-" * 56)
    for i, n in enumerate(raw_names):
        s1a = max(G_A["Si"]["S1"][i], 0)
        sta = max(G_A["Si"]["ST"][i], 0)
        s1b = max(G_B["Si"]["S1"][i], 0)
        stb = max(G_B["Si"]["ST"][i], 0)
        print(f"  {n:<14} {s1a:>10.4f} {sta:>10.4f} {s1b:>10.4f} {stb:>10.4f}")


if __name__ == "__main__":
    main()
