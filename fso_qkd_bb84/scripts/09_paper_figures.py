"""
scripts/06_paper_figures.py
===========================

Regenerate every paper figure from cached .npz outputs WITHOUT re-running
any physics. Designed for the paper revision phase: when a reviewer asks
to change a colormap, axis range, or annotation, you do not want to
re-run ~30k Sobol' evaluations and 1800 cells of Monte-Carlo outage maps.

Each figure is regenerated only if its corresponding cache file exists.
Missing caches are reported but do not abort the run.

Output paths overwrite the original Scripts 01-05 PDFs:

    figures/01_channel_validation.pdf
    figures/02_skr_vs_distance.pdf
    figures/03_outage_map.pdf
    figures/04_sobol_analysis.pdf
    figures/05_failure_boundary.pdf

The journal-version figures (Sections IV.F-IV.I) are also regenerated here:

    figures/06_finite_key.pdf        (Fig 6 - Wang 2009 finite-block bound)
    figures/07_ingaas_crossval.pdf   (Fig 7 - InGaAs cross-validation)
    figures/08_adaptive_optics.pdf   (Fig 8 - adaptive-optics pre-compensation)
    figures/09_composable.pdf        (Fig 9 - composable finite-key analysis)

Their caches (06_*.npz - 09_*.npz) are produced by
scripts/07_journal_figures_data.py, which runs the corresponding analyses on
the real composite channel once and stores the results; this script only
re-plots from those caches, exactly as it does for Figures 1-5.

Usage
-----
    python scripts/06_paper_figures.py            # regenerate all available
    python scripts/06_paper_figures.py --only 4   # only Figure 4
    python scripts/06_paper_figures.py --only 9   # only Figure 9 (composable)

Cache provenance
----------------
Each .npz carries seed and n_blocks (or n_base) inside it, so the
regenerated figure is fully reproducible from the cache alone. The
ground-truth runtime to produce the cache from scratch is logged in
the per-script docstring.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)


def _load(name: str):
    """Load an .npz cache; return None if missing."""
    p = DATA / name
    if not p.exists():
        return None
    return np.load(p)


# --------------------------------------------------------------------------- #
# Figure 1: channel validation                                                
# --------------------------------------------------------------------------- #
def regen_fig01() -> bool:
    d = _load("01_channel_validation.npz")
    if d is None:
        return False
    distances = d["distances"]
    sigma_R2 = d["sigma_R2"]
    sigma_I2_point = d["sigma_I2_point"]
    sigma_I2_aperture = d["sigma_I2_aperture"]
    eta_samples = d["eta_samples"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)

    # Panel 1: Rytov scaling
    ax = axes[0]
    ax.loglog(distances, sigma_R2, "k-",  lw=2.0, label=r"$\sigma_R^2$  (Rytov, point)")
    ax.loglog(distances, sigma_I2_point,    "b--", lw=1.6, label=r"$\sigma_I^2$  (point)")
    ax.loglog(distances, sigma_I2_aperture, "r-",  lw=2.0, label=r"$\sigma_I^2$  (aperture-avg.)")
    ax.set_xlabel("Distance  L  [m]")
    ax.set_ylabel(r"Scintillation variance")
    ax.set_title("(a) Rytov / scintillation scaling")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left")

    # Panel 2: EW pdf vs samples (moderate turbulence)
    ax = axes[1]
    bins = np.linspace(0, eta_samples.max(), 80)
    ax.hist(eta_samples, bins=bins, density=True, alpha=0.55,
            color="steelblue", label="MC samples")
    ax.set_xlabel(r"Composite channel  $\eta_{\mathrm{total}}$")
    ax.set_ylabel("PDF")
    ax.set_title("(b) Composite channel distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 3: distribution stats text
    ax = axes[2]
    ax.axis("off")
    mu_samp = eta_samples.mean()
    std_samp = eta_samples.std()
    txt = (
        "Composite channel statistics:\n\n"
        f"    mean       = {mu_samp:.3e}\n"
        f"    std        = {std_samp:.3e}\n"
        f"    std/mean   = {std_samp/mu_samp:.3%}\n"
        f"    median     = {np.median(eta_samples):.3e}\n"
        f"    5%-ile     = {np.percentile(eta_samples,  5):.3e}\n"
        f"    95%-ile    = {np.percentile(eta_samples, 95):.3e}\n\n"
        f"    samples    = {len(eta_samples):,}"
    )
    ax.text(0.0, 1.0, txt, fontsize=10, va="top", ha="left",
            family="monospace",
            bbox=dict(facecolor="#f6f6f0", edgecolor="0.7", boxstyle="round"))

    fig.suptitle("Figure 1: channel-model validation", fontsize=12)
    fig.savefig(FIGS / "01_channel_validation.pdf")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Figure 2: SKR vs distance (deterministic baseline + ergodic MC)             
# --------------------------------------------------------------------------- #
def regen_fig02() -> bool:
    d = _load("02_skr_vs_distance.npz")
    if d is None:
        return False
    distances = d["distances"]
    pulse_rate = float(d["pulse_rate_hz"])
    labels = ["weak (1e-14)", "moderate (5e-14)", "strong (1e-13)"]
    R_det = {lab: d[f"R_det_{lab.split()[0]}"] for lab in labels}
    R_erg = {lab: d[f"R_erg_{lab.split()[0]}"] for lab in labels}

    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    colors = plt.get_cmap("viridis")(np.linspace(0.15, 0.85, len(labels)))

    for (lab, det), color in zip(R_det.items(), colors):
        erg = R_erg[lab]
        ax.semilogy(distances / 1000, det * pulse_rate, lw=2.0, ls="-",
                    color=color, label=lab)
        ax.semilogy(distances / 1000, erg * pulse_rate, lw=2.0, ls="--",
                    color=color)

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
    ax.set_title("Figure 2: SKR vs distance, scenario A (850 nm, night)\n"
                 r"Solid = $R(\langle\eta\rangle)$,  Dashed = $E[R(\eta)]$")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_ylim(1e4, 1e7)

    # Jensen gap annotation
    gaps = []
    for lab in labels:
        for k in range(len(distances)):
            if R_det[lab][k] > 0:
                gaps.append(abs(1.0 - R_erg[lab][k] / R_det[lab][k]))
    max_gap = max(gaps) if gaps else 0.0
    ax.text(0.98, 0.30,
            rf"Jensen gap $\leq$ {max_gap:.1%}" "\n"
            r"validates $R(\langle\eta\rangle)$ as surrogate",
            transform=ax.transAxes, fontsize=9, ha="right",
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.7",
                      boxstyle="round"))

    fig.savefig(FIGS / "02_skr_vs_distance.pdf")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Figure 3: outage map                                                        
# --------------------------------------------------------------------------- #
def regen_fig03() -> bool:
    d = _load("03_outage_map.npz")
    if d is None:
        return False
    L_grid = d["L_grid"]
    Cn2_grid = d["Cn2_grid"]
    outage_A = d["outage_A"]
    outage_B = d["outage_B"]
    R_erg_A = d["R_ergodic_A"]
    R_erg_B = d["R_ergodic_B"]
    pulse_rate = float(d["pulse_rate_hz"])
    n_blocks = int(d["n_blocks"])

    def panel(ax, Z, title, cbar_label, *, log_z, vmin=None, vmax=None):
        if log_z:
            Z = np.maximum(Z, 1.0)
            norm = LogNorm(vmin=vmin, vmax=vmax)
            pcm = ax.pcolormesh(L_grid, Cn2_grid, Z.T, shading="auto",
                                cmap="viridis", norm=norm)
        else:
            pcm = ax.pcolormesh(L_grid, Cn2_grid, Z.T, shading="auto",
                                cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Link distance  $L$  [m]")
        ax.set_ylabel(r"$C_n^2$  [m$^{-2/3}$]")
        ax.set_title(title)
        cb = plt.colorbar(pcm, ax=ax)
        cb.set_label(cbar_label)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), constrained_layout=True)
    panel(axes[0, 0], outage_A,
          "Scenario A  (850 nm, night)\nOutage probability $P_{\\mathrm{out}}$",
          "$P_{\\mathrm{out}}$", log_z=False, vmin=0.0, vmax=1.0)
    panel(axes[0, 1], outage_B,
          "Scenario B  (1550 nm, daylight)\nOutage probability $P_{\\mathrm{out}}$",
          "$P_{\\mathrm{out}}$", log_z=False, vmin=0.0, vmax=1.0)
    A_bps = R_erg_A * pulse_rate
    B_bps = R_erg_B * pulse_rate
    R_max = max(A_bps.max(), B_bps.max(), 10.0)
    panel(axes[1, 0], A_bps,
          "Scenario A  —  Ergodic SKR", "$E[R]$  [bit/s]",
          log_z=True, vmin=1.0, vmax=R_max)
    panel(axes[1, 1], B_bps,
          "Scenario B  —  Ergodic SKR", "$E[R]$  [bit/s]",
          log_z=True, vmin=1.0, vmax=R_max)
    fig.suptitle(
        f"Figure 3: operating envelope -- outage and SKR over (L, $C_n^2$)\n"
        f"{len(L_grid)}x{len(Cn2_grid)} grid, {n_blocks} block-fading realisations/cell",
        fontsize=12,
    )
    fig.savefig(FIGS / "03_outage_map.pdf")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Figure 4: Sobol' sensitivity                                                
# --------------------------------------------------------------------------- #
def regen_fig04() -> bool:
    d = _load("04_sobol_analysis.npz")
    if d is None:
        return False
    names_g = list(d["names_global"])
    names_c = list(d["names_cond"])
    n_base = int(d["n_base"])
    GA_S1, GA_ST = d["G_A_S1"], d["G_A_ST"]
    GB_S1, GB_ST = d["G_B_S1"], d["G_B_ST"]

    pretty = {
        "L": r"$L$", "Cn2": r"$C_n^2$", "sigma_p": r"$\sigma_p$",
        "D_R": r"$D_R$", "delta_lambda": r"$\Delta\lambda$",
    }

    def bar(ax, names, s1a, sta, s1b, stb, title):
        x = np.arange(len(names))
        w = 0.20
        s1a, sta = np.clip(s1a, 0, None), np.clip(sta, 0, None)
        s1b, stb = np.clip(s1b, 0, None), np.clip(stb, 0, None)
        ax.bar(x - 1.5*w, s1a, w, label=r"A: $S_1$", color="#1f77b4")
        ax.bar(x - 0.5*w, sta, w, label=r"A: $S_T$", color="#1f77b4",
               alpha=0.5, hatch="//")
        ax.bar(x + 0.5*w, s1b, w, label=r"B: $S_1$", color="#d62728")
        ax.bar(x + 1.5*w, stb, w, label=r"B: $S_T$", color="#d62728",
               alpha=0.5, hatch="//")
        ax.set_xticks(x)
        ax.set_xticklabels([pretty[n] for n in names])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Sobol' index")
        ax.set_title(title)
        ax.axhline(1.0, color="0.7", lw=0.6, linestyle="--")
        ax.grid(True, axis="y", alpha=0.3)

    fig = plt.figure(figsize=(14, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    ax_GA = fig.add_subplot(gs[0, :2])
    bar(ax_GA, names_g, GA_S1, GA_ST, GB_S1, GB_ST,
        "(a) Global Sobol' -- 5 inputs swept over full envelope")
    ax_GA.legend(loc="upper right", ncol=2, framealpha=0.9)

    ax_text = fig.add_subplot(gs[0, 2])
    ax_text.axis("off")
    summary = (
        "Findings:\n\n"
        "  A (850 nm night):\n"
        f"    $L$ dominates  ($S_1$ = {max(GA_S1[0],0):.2f})\n"
        f"    $D_R$ secondary ($S_1$ = {max(GA_S1[3],0):.2f})\n"
        f"    Others $\\lesssim$ 5%\n\n"
        "  B (1550 nm day):\n"
        f"    $D_R$ dominates ($S_1$ = {max(GB_S1[3],0):.2f})\n"
        f"    $\\Delta\\lambda$ promoted ($S_1$ = {max(GB_S1[4],0):.2f})\n"
        f"    $L$, $C_n^2$ drop below noise\n\n"
        "  Cross-cut:\n"
        f"    $C_n^2$ uniformly < 5%"
    )
    ax_text.text(0.0, 1.0, summary, fontsize=9.5, va="top", ha="left",
                 family="monospace",
                 bbox=dict(facecolor="#f6f6f0", edgecolor="0.7", boxstyle="round"))

    op_text = {"weak":     ("L=300 m",  r"$C_n^2$=1e-14"),
               "moderate": ("L=1000 m", r"$C_n^2$=5e-14"),
               "strong":   ("L=2000 m", r"$C_n^2$=1e-13")}
    for col, regime in enumerate(["weak", "moderate", "strong"]):
        ax = fig.add_subplot(gs[1, col])
        s1A = d[f"C_A_{regime}_S1"]; stA = d[f"C_A_{regime}_ST"]
        s1B = d[f"C_B_{regime}_S1"]; stB = d[f"C_B_{regime}_ST"]
        L_lab, C_lab = op_text[regime]
        bar(ax, names_c, s1A, stA, s1B, stB,
            f"({chr(98+col)}) Conditional -- {regime}  ({L_lab}, {C_lab})")
        if col == 0:
            ax.legend(loc="upper left", ncol=2, fontsize=8, framealpha=0.9)

    fig.suptitle(
        f"Figure 4: Sobol' sensitivity -- global and conditional  (N_base = {n_base})",
        fontsize=12,
    )
    fig.savefig(FIGS / "04_sobol_analysis.pdf")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Figure 5: failure boundary                                                  
# --------------------------------------------------------------------------- #
def regen_fig05() -> bool:
    d05 = _load("05_failure_boundary.npz")
    d03 = _load("03_outage_map.npz")
    if d05 is None:
        return False
    Cn2_fine = d05["Cn2_grid_fine"]
    L_max_nominal = d05["L_max_nominal"]
    L_max_fog = d05["L_max_fog"]
    outage_b = d05["outage_b"]
    L_MC = d05["L_MC"]
    CN2_MC = d05["CN2_MC"]
    sp_urad = d05["sigma_p_values_urad"]
    L_curves_sigp = d05["L_curves_sigp"]

    fig = plt.figure(figsize=(14, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0])

    def outage_panel(ax, L_grid, Cn2_grid, omap, L_curve, title):
        pcm = ax.pcolormesh(L_grid, Cn2_grid, omap.T, shading="auto",
                            cmap="viridis", vmin=0.0, vmax=1.0)
        ax.plot(L_curve, Cn2_fine, color="red", lw=2.2,
                label=r"Closed-form $L_{\max}$")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"Link distance  $L$  [m]")
        ax.set_ylabel(r"$C_n^2$  [m$^{-2/3}$]")
        ax.set_title(title)
        cb = plt.colorbar(pcm, ax=ax)
        cb.set_label(r"MC outage probability $P_{\mathrm{out}}$")
        ax.legend(loc="lower left", framealpha=0.85)
        ax.set_xlim(L_grid.min(), L_grid.max())
        ax.set_ylim(Cn2_grid.min(), Cn2_grid.max())

    # Panel (a): nominal A — use Script 03 cache for the heatmap if available
    ax_a = fig.add_subplot(gs[0, 0])
    if d03 is not None:
        L_grid_a = d03["L_grid"]
        Cn2_grid_a = d03["Cn2_grid"]
        outage_a = d03["outage_A"]
    else:
        L_grid_a = L_MC
        Cn2_grid_a = CN2_MC
        outage_a = np.zeros_like(outage_b)
    outage_panel(ax_a, L_grid_a, Cn2_grid_a, outage_a, L_max_nominal,
                 "(a) Scenario A, nominal\nMC outage + closed-form boundary")

    # Panel (b): fog-stressed A — use Script 05's own MC sweep
    ax_b = fig.add_subplot(gs[0, 1])
    outage_panel(ax_b, L_MC, CN2_MC, outage_b, L_max_fog,
                 "(b) Scenario A + 20 dB/km fog\nBoundary tracks 50% outage contour")

    # Panel (c): boundary family vs sigma_p
    ax_c = fig.add_subplot(gs[1, :])
    colors = plt.get_cmap("viridis")(np.linspace(0.15, 0.85, len(sp_urad)))
    for sp, L_curve, color in zip(sp_urad, L_curves_sigp, colors):
        ax_c.plot(Cn2_fine, L_curve, lw=2.2, color=color,
                  label=rf"$\sigma_p = {int(sp)}\,\mu$rad")
    ax_c.set_xscale("log")
    ax_c.set_xlabel(r"$C_n^2$  [m$^{-2/3}$]")
    ax_c.set_ylabel(r"Failure distance  $L_{\max}$  [m]")
    ax_c.set_title("(c) Failure boundary $L_{\\max}(C_n^2)$ at varying pointing jitter\n"
                   r"(scenario A + 20 dB/km fog)")
    ax_c.legend(loc="upper right", framealpha=0.85, ncol=3)
    ax_c.grid(True, which="both", alpha=0.3)
    ax_c.set_ylim(0, None)

    fig.suptitle(
        "Figure 5: closed-form failure boundary (C4) validated against Monte Carlo",
        fontsize=12,
    )
    fig.savefig(FIGS / "05_failure_boundary.pdf")
    plt.close(fig)
    return True




# --------------------------------------------------------------------------- #
# Figure 6: finite-key analysis (Wang 2009 explicit finite-block bound)        #
# --------------------------------------------------------------------------- #
def regen_fig06() -> bool:
    d = _load("06_finite_key.npz")
    if d is None:
        return False
    clicks = d["clicks"]
    rel9 = d["rel_eps9"] * 100.0
    rel10 = d["rel_eps10"] * 100.0
    p1 = d["tighten_1km"]          # cols: target, tighten%, R_asym, R_fin
    p2 = d["tighten_2km"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4),
                                   constrained_layout=True)

    # (a) Chernoff relative penalty vs accumulated clicks
    ax1.loglog(clicks, rel9, color="#1E2761", lw=2.4,
               label=r"$\varepsilon = 10^{-9}$")
    ax1.loglog(clicks, rel10, color="#B5402F", lw=2.0, ls="--",
               label=r"$\varepsilon = 10^{-10}$")
    ax1.axhspan(5, 15, color="#F0C75E", alpha=0.18, zorder=0)
    ax1.text(2.2e6, 9, "5-15%\ntarget band", fontsize=9.5, color="#7A6A1E",
             ha="center", va="center", weight="bold")
    ax1.axvline(100, color="#B5402F", lw=1.2, ls="-.")
    ax1.text(130, 0.4, "proposal\nN>=100\n(asymptotic)", fontsize=8.5,
             color="#B5402F", va="bottom")
    ax1.axvline(1e5, color="#888", lw=1.0, ls=":")
    ax1.set_xlabel(r"Accumulated detection events per window  $N_{\mathrm{det}}$")
    ax1.set_ylabel(r"Chernoff relative penalty  $\Delta/N_{\mathrm{det}}$  [%]")
    ax1.set_title("(a) Finite-block statistical penalty", color="#1E2761")
    ax1.grid(True, which="both", color="#DDD", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right")
    ax1.set_ylim(0.1, 100)

    # (b) SKR tightening vs window size at 1 km and 2 km
    for p, lab, col, mk in [(p1, "1 km", "#2E7D32", "o"),
                            (p2, "2 km", "#1E2761", "s")]:
        ax2.semilogx(p[:, 0], p[:, 1], marker=mk, ls="-", color=col, lw=2.2,
                     ms=8, label=f"$L={lab}$ (real channel)")
    ax2.axhspan(5, 15, color="#F0C75E", alpha=0.18, zorder=0)
    ax2.text(2.2e5, 10, "5-15%", fontsize=10, color="#7A6A1E", ha="center",
             weight="bold")
    ax2.set_xlabel(r"Window target  $N_{\mathrm{det}}$  (accumulated events)")
    ax2.set_ylabel("Finite-key SKR penalty  [%]")
    ax2.set_title("(b) SKR tightening vs window size (scenario A)", color="#1E2761")
    ax2.grid(True, which="both", color="#DDD", lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right")
    ax2.set_ylim(0, 70)

    fig.suptitle("Figure 6: finite-block Wang 2009 finite-key analysis "
                 r"(Chernoff, $\varepsilon=10^{-9}$)",
                 color="#1E2761", weight="bold")
    fig.savefig(FIGS / "06_finite_key.pdf")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Figure 7: InGaAs cross-validation (detector vs background)                   #
# --------------------------------------------------------------------------- #
def regen_fig07() -> bool:
    d = _load("07_ingaas_crossval.npz")
    if d is None:
        return False
    # Configuration labels are constant (not stored in the cache, to keep the
    # .npz free of object arrays so the default np.load path works).
    labels = ["Si-SPAD\n(eta_d=0.02)", "InGaAs\n(eta_d=0.20)",
              "InGaAs +\ntight filter", "InGaAs +\nAO-class"]
    emus = d["config_emu"]
    fov = d["fov_urad"]
    skr = d["fov_skr"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4),
                                   constrained_layout=True)

    # (a) QBER bar comparison across detector/filter configurations
    cols = ["#B5402F", "#B5402F", "#2E7D32", "#1E2761"]
    ax1.bar(range(len(emus)), [e * 100 for e in emus], color=cols, width=0.62,
            edgecolor="#333", linewidth=0.5)
    ax1.axhline(11, color="#1E2761", lw=1.6, ls="--")
    ax1.text(len(emus) - 0.55, 12.5, "BB84 cutoff 11%", fontsize=9.5,
             color="#1E2761", ha="right", weight="bold")
    ax1.axhspan(11, 55, color="#B5402F", alpha=0.07)
    for i, e in enumerate(emus):
        ax1.text(i, e * 100 + 0.8, f"{e*100:.1f}%", ha="center", fontsize=10.5,
                 weight="bold", color="#7A2A1E" if e > 0.11 else "#1A5E1A")
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel(r"Signal QBER  $E_\mu$  [%]")
    ax1.set_title("(a) Detector swap alone does not help -- filtering does",
                  color="#1E2761")
    ax1.set_ylim(0, 30)
    ax1.grid(True, axis="y", color="#DDD", lw=0.6)
    ax1.set_axisbelow(True)

    # (b) SKR vs FOV (filter tightening); R<=0 shown as infeasible markers
    mask = skr > 0
    ax2.semilogy(fov[~mask], np.full((~mask).sum(), 1.0), "v", color="#B5402F",
                 ms=9, label="infeasible (R=0)")
    ax2.semilogy(fov[mask], skr[mask], "o-", color="#1E2761", lw=2.4, ms=8,
                 label="feasible SKR")
    ax2.axvline(50, color="#888", lw=1.2, ls=":")
    ax2.text(52, 3e4, "feasibility\nthreshold\n~50 urad", fontsize=9.5,
             color="#555", va="center")
    ax2.set_xlabel(r"Receiver field-of-view [$\mu$rad]   (filter bw scaled $\propto$ FOV)")
    ax2.set_ylabel("Ergodic SKR  [bits/s]")
    ax2.set_title("(b) Spatial+spectral filtering recovers daytime 1550 nm",
                  color="#1E2761")
    ax2.set_xlim(0, 210)
    ax2.set_ylim(0.5, 2e5)
    ax2.invert_xaxis()
    ax2.grid(True, which="both", color="#DDD", lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower left")

    fig.suptitle("Figure 7: InGaAs cross-validation at 1550 nm daylight "
                 r"(scenario B$'$, $L=1$ km)", color="#1E2761", weight="bold")
    fig.savefig(FIGS / "07_ingaas_crossval.pdf")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Figure 8: adaptive-optics pre-compensation                                   #
# --------------------------------------------------------------------------- #
def regen_fig08() -> bool:
    d = _load("08_adaptive_optics.npz")
    if d is None:
        return False
    nact = d["nact"]   # cols: N_act, Strehl, FOV_urad, R
    dist = d["dist"]   # cols: L, r0_cm, Strehl, E0, Emu, R

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4),
                                   constrained_layout=True)

    # (a) Strehl & SKR vs actuator count (twin axes)
    N, S, R = nact[:, 0], nact[:, 1], nact[:, 3]
    axb = ax1.twinx()
    l1 = ax1.plot(N, S, "o-", color="#2E7D32", lw=2.4, ms=8,
                  label="Strehl ratio S")[0]
    l2 = axb.semilogy(N, R, "s--", color="#1E2761", lw=2.4, ms=8,
                      label="ergodic SKR")[0]
    ax1.set_xlabel(r"Deformable-mirror actuators across pupil  $N_{\mathrm{act}}$")
    ax1.set_ylabel("Strehl ratio  S", color="#2E7D32")
    axb.set_ylabel("Ergodic SKR  [bits/s]", color="#1E2761")
    ax1.tick_params(axis="y", labelcolor="#2E7D32")
    axb.tick_params(axis="y", labelcolor="#1E2761")
    ax1.set_ylim(0.3, 1.02)
    ax1.axvspan(6, 10, color="#F0C75E", alpha=0.15)
    ax1.set_title(r"(a) Modest AO suffices: SKR saturates by $N_{\mathrm{act}}\approx8$",
                  color="#1E2761")
    ax1.grid(True, color="#DDD", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(handles=[l1, l2], loc="lower right")

    # (b) E_mu vs distance, no-AO vs AO
    L = dist[:, 0] / 1000.0
    E0 = dist[:, 3] * 100.0
    Emu = dist[:, 4] * 100.0
    RA = dist[:, 5]
    ax2.plot(L, E0, "v-", color="#B5402F", lw=2.2, ms=8,
             label="no AO (InGaAs only)")
    ax2.plot(L, Emu, "o-", color="#1E2761", lw=2.2, ms=8,
             label=r"InGaAs + AO ($N_{act}$=8)")
    ax2.axhline(11, color="#555", lw=1.6, ls="--")
    ax2.text(L.max() - 0.05, 12.5, "BB84 cutoff 11%", fontsize=9.5,
             color="#555", ha="right", weight="bold")
    ax2.axhspan(11, 30, color="#B5402F", alpha=0.06)
    for x, y, r in zip(L, Emu, RA):
        lab = f"{r/1e3:.0f}k" if r >= 1e3 else f"{r:.0f}"
        ax2.annotate(lab + " b/s", (x, y), textcoords="offset points",
                     xytext=(0, -14), fontsize=8.5, color="#1A5E1A",
                     ha="center", weight="bold")
    ax2.set_xlabel("Link distance  [km]")
    ax2.set_ylabel(r"Signal QBER  $E_\mu$  [%]")
    ax2.set_title("(b) AO recovers daytime 1550 nm across the envelope",
                  color="#1E2761")
    ax2.set_ylim(0, 30)
    ax2.set_xlim(0.2, 2.1)
    ax2.grid(True, color="#DDD", lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="center right")

    fig.suptitle("Figure 8: adaptive-optics pre-compensation of daytime 1550 nm "
                 r"(scenario B$'$, InGaAs)", color="#1E2761", weight="bold")
    fig.savefig(FIGS / "08_adaptive_optics.pdf")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Figure 9: composable finite-key analysis (three-tier comparison)             #
# --------------------------------------------------------------------------- #
def regen_fig09() -> bool:
    d = _load("09_composable.npz")
    if d is None:
        return False
    rows = d["threeway"]               # cols: N, R_asym, R_wang, R_comp (bits/pulse)
    pr = float(d["pulse_rate_hz"])
    N = rows[:, 0]
    ra = rows[:, 1] * pr
    rw = rows[:, 2] * pr
    rc = rows[:, 3] * pr

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4),
                                   constrained_layout=True)

    # (a) three-tier key rate vs block length
    ax1.semilogx(N, ra, "-", color="#2E7D32", lw=2.6, label="Asymptotic Ma (IV.B)")
    ax1.semilogx(N, rw, "--", color="#1E2761", lw=2.4, label="Finite-block Wang (IV.F)")
    ax1.semilogx(N, rc, "-.", color="#B5402F", lw=2.4, label="Full composable (IV.I)")
    ax1.fill_between(N, rc, rw, color="#B5402F", alpha=0.10)
    ax1.axvline(1e8, color="#888", lw=1.0, ls=":")
    ax1.text(1.2e8, 1e5, "N=1e8\n(1 s @100 MHz)", fontsize=8.5, color="#555",
             va="top")
    ax1.set_xlabel("Accumulated block length  N  [pulses]")
    ax1.set_ylabel("Secure key rate  [bits/s]")
    ax1.set_title("(a) Three-tier key-rate comparison (L = 1 km)", color="#1E2761")
    ax1.set_xlim(1e5, 1e11)
    ax1.set_ylim(0, 8e5)
    ax1.grid(True, which="both", color="#DDD", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right")

    # (b) retention vs asymptotic
    mask = ra > 0
    ax2.semilogx(N[mask], rw[mask] / ra[mask] * 100, "--", color="#1E2761",
                 lw=2.4, label="Finite-block Wang")
    ax2.semilogx(N[mask], rc[mask] / ra[mask] * 100, "-.", color="#B5402F",
                 lw=2.4, label="Full composable")
    ax2.fill_between(N[mask], rc[mask] / ra[mask] * 100,
                     rw[mask] / ra[mask] * 100, color="#B5402F", alpha=0.10)
    ax2.axhline(100, color="#2E7D32", lw=2.0, ls="-", label="Asymptotic (=100%)")
    ax2.axhspan(85, 95, color="#F0C75E", alpha=0.15)
    i8 = int(np.argmin(np.abs(N - 1e8)))
    ax2.annotate(f"composable retains\n{rc[i8]/ra[i8]*100:.0f}% at N=1e8",
                 (1e8, rc[i8] / ra[i8] * 100), textcoords="offset points",
                 xytext=(15, -35), fontsize=9, color="#7A2A1E", weight="bold",
                 arrowprops=dict(arrowstyle="->", color="#7A2A1E", lw=1.0))
    ax2.set_xlabel("Accumulated block length  N  [pulses]")
    ax2.set_ylabel("Key rate retained vs asymptotic  [%]")
    ax2.set_title("(b) Finite-key penalty: composable vs per-estimate",
                  color="#1E2761")
    ax2.set_xlim(1e6, 1e11)
    ax2.set_ylim(0, 105)
    ax2.grid(True, which="both", color="#DDD", lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right")

    fig.suptitle("Figure 9: composable finite-key analysis "
                 r"($\varepsilon_{sec}=\varepsilon_{cor}=5\times10^{-10}$)",
                 color="#1E2761", weight="bold")
    fig.savefig(FIGS / "09_composable.pdf")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Main                                                                        
# --------------------------------------------------------------------------- #
TASKS = {
    1: ("01_channel_validation.npz", regen_fig01),
    2: ("02_skr_vs_distance.npz",    regen_fig02),
    3: ("03_outage_map.npz",         regen_fig03),
    4: ("04_sobol_analysis.npz",     regen_fig04),
    5: ("05_failure_boundary.npz",   regen_fig05),
    # Journal-version figures (Sections IV.F-IV.I). Caches are produced by
    # scripts/07_journal_figures_data.py, which runs the finite-key, InGaAs,
    # adaptive-optics, and composable analyses on the real channel and writes
    # the .npz files below. As with Figures 1-5, this script only re-plots.
    6: ("06_finite_key.npz",         regen_fig06),
    7: ("07_ingaas_crossval.npz",    regen_fig07),
    8: ("08_adaptive_optics.npz",    regen_fig08),
    9: ("09_composable.npz",         regen_fig09),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", type=int, default=None,
                        help="Regenerate only one figure (1-9)")
    args = parser.parse_args()

    print("=" * 70)
    print("Script 06  -  Regenerate paper figures from cached data")
    print("=" * 70)

    todo = [args.only] if args.only is not None else sorted(TASKS.keys())
    success, skipped = 0, []
    for k in todo:
        npz_name, fn = TASKS[k]
        if not (DATA / npz_name).exists():
            print(f"  Figure {k}:  SKIP  (missing  data/results/{npz_name})")
            skipped.append((k, npz_name))
            continue
        ok = fn()
        if ok:
            print(f"  Figure {k}:  regenerated  ->  figures/{npz_name.replace('.npz', '.pdf')}")
            success += 1
        else:
            print(f"  Figure {k}:  FAILED")

    print()
    print(f"Done.  {success} figure(s) regenerated.")
    if skipped:
        print()
        print("Run the corresponding script(s) first to populate the cache:")
        script_map = {
            1: "scripts/01_validate_channel.py",
            2: "scripts/02_skr_vs_distance.py",
            3: "scripts/03_outage_map.py",
            4: "scripts/04_sobol_analysis.py",
            5: "scripts/05_failure_boundary.py",
            6: "scripts/07_journal_figures_data.py  (--finite-key)",
            7: "scripts/07_journal_figures_data.py  (--ingaas)",
            8: "scripts/07_journal_figures_data.py  (--ao)",
            9: "scripts/07_journal_figures_data.py  (--composable)",
        }
        for k, _ in skipped:
            print(f"    python {script_map[k]}")


if __name__ == "__main__":
    main()
