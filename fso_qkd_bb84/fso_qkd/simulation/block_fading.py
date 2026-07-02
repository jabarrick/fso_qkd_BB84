"""
Block-fading SKR simulation.

The atmospheric coherence time tau_c ~ 1-10 ms is far longer than the pulse
interval at 100 MHz (10 ns), so the channel coefficient eta is *constant*
within one coherence block and independent across blocks.  Asymptotic decoy
estimators (Ma 2005) need a stable click count to give meaningful Y_1^L /
e_1^U bounds; the proposal commits to a target of N_det >= 100 detection
events per estimation.

This module implements the three-mode strategy in the proposal:

  PER_BLOCK  -- A single coherence block already yields an expected click
                count >= target. Each block runs its own empirical decoy
                estimator. If the realised click count is < target, the
                block is marked OUTAGE (probabilistic outage).

  WANG       -- A single block's expected click count is < target, but the
                pre-scheduled K-block window (K * pulses_per_block) fits
                within max_seconds. K is fixed *in advance* from the
                expected click rate so window length is basis-independent
                (a security requirement). Pooled counts feed the Wang
                estimator. If the window-level R <= 0, all K blocks in
                that window are marked OUTAGE.

  OUTAGE     -- schedule_window_size returns 0: even with the full
                1-second cap the expected click count cannot reach the
                target. The link is fundamentally infeasible
                (deterministic outage).

The output BlockResult exposes per-block SKR samples, per-block channel
realisations, and per-block mode labels so that downstream code (Script
03 outage maps, Sobol' analysis) can compute ergodic SKR, conditional
SKR, and outage probability without re-running the simulation.

Performance: 1e4 blocks completes in < 1 s on a single i7-12700 core via
full vectorisation across blocks.  The inner Wang-window pooling uses
numpy reshape, no Python loops.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from ..channel.composite import (
    ChannelState,
    build_channel_state,
    mean_eta_total,
    sample_eta_total,
)
from ..config.presets import LinkParams
from ..protocol.decoy import e1_upper, q1_lower, y1_lower
from ..protocol.skr import binary_entropy
from ..protocol.wang import WangWindow, schedule_window_size, y1_lower_wang


# --------------------------------------------------------------------------- #
# Public types
# --------------------------------------------------------------------------- #

class BlockMode(IntEnum):
    """Per-block mode label."""
    PER_BLOCK = 0    # individual block produced a positive R
    WANG = 1         # block was part of a Wang window producing R > 0
    OUTAGE = 2       # block produced no key


@dataclass(frozen=True)
class BlockResult:
    """Diagnostics from one block-fading run.

    Attributes
    ----------
    n_blocks : int
        Number of coherence blocks simulated.
    skr_per_block : np.ndarray, shape (n_blocks,)
        Per-block secure-key rate in bit/pulse.  Zero on outage blocks.
        For Wang-mode blocks, all K blocks in a window carry the same
        per-pulse rate (correct accounting for ergodic averaging).
    eta_per_block : np.ndarray, shape (n_blocks,)
        Composite channel coefficient for each block (for diagnostics
        and to overlay PDF on the outage map).
    mode_per_block : np.ndarray of int8, shape (n_blocks,)
        BlockMode label per block.
    K_scheduled : int
        Pre-scheduled Wang window size in pulses (0 == deterministic outage).
    K_blocks_per_window : int
        Number of blocks per Wang window (1 == per-block mode).
    pulses_per_block : int
        Pulses per coherence block = coherence_time_s * pulse_rate_hz.
    """
    n_blocks: int
    skr_per_block: np.ndarray
    eta_per_block: np.ndarray
    mode_per_block: np.ndarray
    K_scheduled: int
    K_blocks_per_window: int
    pulses_per_block: int

    @property
    def outage_rate(self) -> float:
        """P(block in outage) — the empirical outage probability."""
        return float(np.mean(self.mode_per_block == int(BlockMode.OUTAGE)))

    @property
    def ergodic_skr(self) -> float:
        """E[R] in bit/pulse, averaged over all blocks (outage contributes 0)."""
        return float(np.mean(self.skr_per_block))

    @property
    def conditional_skr(self) -> float:
        """E[R | not in outage] in bit/pulse."""
        mask = self.mode_per_block != int(BlockMode.OUTAGE)
        if not mask.any():
            return 0.0
        return float(np.mean(self.skr_per_block[mask]))

    @property
    def dominant_mode(self) -> BlockMode:
        """The mode that appears in the majority of blocks (excluding outage)."""
        per_block = int(np.sum(self.mode_per_block == int(BlockMode.PER_BLOCK)))
        wang = int(np.sum(self.mode_per_block == int(BlockMode.WANG)))
        if per_block == 0 and wang == 0:
            return BlockMode.OUTAGE
        return BlockMode.PER_BLOCK if per_block >= wang else BlockMode.WANG


# --------------------------------------------------------------------------- #
# Internals (vectorised across blocks)
# --------------------------------------------------------------------------- #

def _sample_block_counts(
    eta_arr: np.ndarray,
    mu: float, nu: float,
    p_bg: float, e_d: float,
    pulses_per_block: int,
    p_signal: float, p_decoy: float,
    rng: np.random.Generator,
) -> dict:
    """Vectorised per-block count sampling.

    Returns a dict of arrays, each of shape (n_blocks,).
    """
    n_blocks = eta_arr.shape[0]
    p_vac = 1.0 - p_signal - p_decoy
    if p_vac < 0:
        raise ValueError("p_signal + p_decoy must be <= 1.")

    # 1) Multinomial pulse-intensity split, vectorised across blocks.
    n_split = rng.multinomial(
        pulses_per_block, [p_signal, p_decoy, p_vac], size=n_blocks
    )  # shape (n_blocks, 3)
    n_signal = n_split[:, 0]
    n_decoy = n_split[:, 1]
    n_vacuum = n_split[:, 2]

    # 2) Per-block click probabilities.
    p_click_sig = 1.0 - (1.0 - p_bg) * np.exp(-mu * eta_arr)
    p_click_dec = 1.0 - (1.0 - p_bg) * np.exp(-nu * eta_arr)
    # Vacuum click prob = p_bg (constant, independent of eta).

    # 3) Click counts via Binomial with vector n and vector p.
    n_click_sig = rng.binomial(n_signal, p_click_sig)
    n_click_dec = rng.binomial(n_decoy, p_click_dec)
    n_click_vac = rng.binomial(n_vacuum, p_bg)

    # 4) Error counts conditional on click. p_err|click formula matches
    #    monte_carlo.simulate_clicks for consistency.
    eps = 1e-30
    p_err_sig = (0.5 * p_bg + e_d * (p_click_sig - p_bg)) / (p_click_sig + eps)
    p_err_dec = (0.5 * p_bg + e_d * (p_click_dec - p_bg)) / (p_click_dec + eps)
    n_err_sig = rng.binomial(n_click_sig, p_err_sig)
    n_err_dec = rng.binomial(n_click_dec, p_err_dec)

    return dict(
        n_signal=n_signal, n_decoy=n_decoy, n_vacuum=n_vacuum,
        n_click_sig=n_click_sig, n_click_dec=n_click_dec, n_click_vac=n_click_vac,
        n_err_sig=n_err_sig, n_err_dec=n_err_dec,
    )


def _empirical_skr_vec(
    n_signal, n_decoy, n_vacuum,
    n_click_sig, n_click_dec, n_click_vac,
    n_err_sig, n_err_dec,
    mu: float, nu: float,
    f_ec: float = 1.16, q: float = 0.5,
) -> np.ndarray:
    """Vectorised empirical decoy → SKR.

    All inputs are 1D arrays of equal length (one entry per pooled window;
    for per-block mode each "window" is one block, for Wang mode each entry
    is a sum over K blocks).  Returns R in bit/pulse, clamped at zero.
    """
    n = n_signal.shape[0]

    # Gains and QBERs (safe against zero sends / zero clicks).
    n_signal_safe = np.maximum(n_signal, 1)
    n_decoy_safe = np.maximum(n_decoy, 1)
    n_vacuum_safe = np.maximum(n_vacuum, 1)
    n_click_sig_safe = np.maximum(n_click_sig, 1)
    n_click_dec_safe = np.maximum(n_click_dec, 1)

    Q_mu = n_click_sig / n_signal_safe
    Q_nu = n_click_dec / n_decoy_safe
    Y_0 = n_click_vac / n_vacuum_safe
    E_mu = np.where(n_click_sig > 0, n_err_sig / n_click_sig_safe, 0.5)
    E_nu = np.where(n_click_dec > 0, n_err_dec / n_click_dec_safe, 0.5)

    # Ma 2005 eq. 34 — vectorised Y_1 lower bound.
    pref = mu / (mu * nu - nu * nu)
    Y1L = pref * (
        Q_nu * np.exp(nu)
        - Q_mu * np.exp(mu) * (nu / mu) ** 2
        - (mu ** 2 - nu ** 2) / mu ** 2 * Y_0
    )
    Y1L = np.maximum(Y1L, 0.0)

    # Ma 2005 eq. 37 — e_1 upper bound.
    nu_Y1L = nu * Y1L + 1e-30
    e1U = np.where(
        Y1L > 0,
        (E_nu * Q_nu * np.exp(nu) - 0.5 * Y_0) / nu_Y1L,
        0.5,
    )
    e1U = np.clip(e1U, 0.0, 0.5)

    Q1L = mu * np.exp(-mu) * Y1L

    # GLLP key rate.
    h_e1 = binary_entropy(e1U)
    h_Em = binary_entropy(E_mu)
    privacy = Q1L * (1.0 - h_e1)
    leakage = Q_mu * f_ec * h_Em
    R = q * (privacy - leakage)
    return np.maximum(R, 0.0)


def _wang_skr_vec(
    pooled: dict,
    mu: float, nu: float,
    f_ec: float = 1.16, q: float = 0.5,
    finite: bool = True,
    eps: float = None,
) -> np.ndarray:
    """Vectorised Wang SKR for many pooled windows.

    finite=True  -> explicit Wang 2009 finite-block bound (Chernoff penalty
                    on every count; default for the journal version).
    finite=False -> asymptotic Ma estimator on pooled counts (the original
                    Phase-1 behaviour; used for the asymptotic-vs-finite
                    comparison figure).
    """
    if not finite:
        return _empirical_skr_vec(
            pooled["n_signal"], pooled["n_decoy"], pooled["n_vacuum"],
            pooled["n_click_sig"], pooled["n_click_dec"], pooled["n_click_vac"],
            pooled["n_err_sig"], pooled["n_err_dec"],
            mu, nu, f_ec, q,
        )

    from ..protocol.wang import (
        EPS_SEC, y1_lower_finite, e1_upper_finite,
    )
    if eps is None:
        eps = EPS_SEC

    n_signal = pooled["n_signal"]; n_decoy = pooled["n_decoy"]
    n_vacuum = pooled["n_vacuum"]
    n_click_sig = pooled["n_click_sig"]; n_click_dec = pooled["n_click_dec"]
    n_click_vac = pooled["n_click_vac"]
    n_err_sig = pooled["n_err_sig"]

    # Finite-block single-photon yield lower bound + corrected signal gains.
    Y1L, Qmu_m, Qmu_p = y1_lower_finite(
        mu, nu, n_signal, n_decoy, n_vacuum,
        n_click_sig, n_click_dec, n_click_vac, eps,
    )
    # Finite-block single-photon QBER upper bound.
    e1U = e1_upper_finite(
        nu, Y1L, n_decoy, n_click_dec, pooled["n_err_dec"],
        n_vacuum, n_click_vac, eps,
    )
    Q1L = mu * np.exp(-mu) * Y1L

    # Signal QBER E_mu measured (its EC leakage uses the observed mean; the
    # privacy term already carries the finite-key penalty via Y1L and e1U).
    n_signal_safe = np.maximum(n_signal, 1)
    n_click_sig_safe = np.maximum(n_click_sig, 1)
    Q_mu = n_click_sig / n_signal_safe
    E_mu = np.where(n_click_sig > 0, n_err_sig / n_click_sig_safe, 0.5)

    privacy = Q1L * (1.0 - binary_entropy(e1U))
    leakage = Q_mu * f_ec * binary_entropy(E_mu)
    R = q * (privacy - leakage)
    return np.maximum(R, 0.0)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #

def simulate_block_fading(
    link: LinkParams,
    n_blocks: int = 10_000,
    coherence_time_s: float = 5e-3,
    target_clicks: int = 100,
    max_seconds: float = 1.0,
    rng: np.random.Generator | None = None,
    state: ChannelState | None = None,
    finite_wang: bool = True,
    eps: float | None = None,
) -> BlockResult:
    """Run a block-fading SKR simulation.

    Parameters
    ----------
    link : LinkParams
        Link configuration. mu and nu are taken from link.tx.
    n_blocks : int
        Number of coherence blocks to simulate.
    coherence_time_s : float
        Atmospheric coherence time (default 5 ms, mid-range of 1-10 ms).
    target_clicks : int
        Per-window target click count (default 100, matches proposal).
    max_seconds : float
        Maximum real-time accumulation per Wang window (default 1 s).
    rng : np.random.Generator, optional
        Random source. A fresh default_rng() is created if None.
    state : ChannelState, optional
        Pre-computed channel state. Build skipped if supplied (save 10s of ms).

    Returns
    -------
    BlockResult
    """
    rng = rng or np.random.default_rng()
    if state is None:
        state = build_channel_state(link)

    # --- Protocol parameters from the link ------------------------------ #
    mu = link.tx.mu_signal
    nu = link.tx.nu_decoy
    p_signal = link.tx.p_signal
    p_decoy = (1.0 - p_signal) / 2.0   # vacuum gets the same
    e_d = link.rx.intrinsic_qber
    p_bg = state.p_bg
    pulse_rate = link.tx.pulse_rate_hz

    pulses_per_block = int(coherence_time_s * pulse_rate)
    if pulses_per_block < target_clicks:
        raise ValueError(
            f"pulses_per_block={pulses_per_block} < target_clicks={target_clicks}; "
            "increase coherence_time_s or pulse_rate."
        )

    # --- Pre-schedule the Wang window from EXPECTED click rate ---------- #
    # Security: window length is fixed before sampling, basis-independent.
    eta_mean = mean_eta_total(state)
    p_click_mean = 1.0 - (1.0 - p_bg) * np.exp(-mu * eta_mean)
    click_rate_mean_hz = p_signal * p_click_mean * pulse_rate
    K_pulses = schedule_window_size(
        click_rate_basis_independent=click_rate_mean_hz,
        target_clicks=target_clicks,
        max_seconds=max_seconds,
        pulse_rate_hz=pulse_rate,
    )

    # --- Sample channel realisations once for all blocks ---------------- #
    eta_per_block = sample_eta_total(state, n_blocks, rng)

    # --- Mode dispatch -------------------------------------------------- #

    # Case 0: Deterministic outage (link is infeasible even with 1-s cap).
    if K_pulses == 0:
        return BlockResult(
            n_blocks=n_blocks,
            skr_per_block=np.zeros(n_blocks),
            eta_per_block=eta_per_block,
            mode_per_block=np.full(n_blocks, int(BlockMode.OUTAGE), dtype=np.int8),
            K_scheduled=0,
            K_blocks_per_window=0,
            pulses_per_block=pulses_per_block,
        )

    K_blocks_per_window = max(1, int(np.ceil(K_pulses / pulses_per_block)))

    # Sample counts for all blocks (vectorised, no Python loop).
    counts = _sample_block_counts(
        eta_per_block, mu, nu, p_bg, e_d,
        pulses_per_block, p_signal, p_decoy, rng,
    )

    skr_per_block = np.zeros(n_blocks, dtype=np.float64)
    mode_per_block = np.full(n_blocks, int(BlockMode.OUTAGE), dtype=np.int8)

    if K_blocks_per_window == 1:
        # --- Case 1: PER_BLOCK mode ------------------------------------ #
        R_per_block = _empirical_skr_vec(
            counts["n_signal"], counts["n_decoy"], counts["n_vacuum"],
            counts["n_click_sig"], counts["n_click_dec"], counts["n_click_vac"],
            counts["n_err_sig"], counts["n_err_dec"],
            mu, nu,
        )
        # Total clicks per block; outage if realised clicks < target.
        n_click_total = counts["n_click_sig"] + counts["n_click_dec"] + counts["n_click_vac"]
        keep = (R_per_block > 0) & (n_click_total >= target_clicks)
        skr_per_block[keep] = R_per_block[keep]
        mode_per_block[keep] = int(BlockMode.PER_BLOCK)
        # everything else stays at OUTAGE / 0.
    else:
        # --- Case 2: WANG accumulation mode ---------------------------- #
        K = K_blocks_per_window
        n_complete = n_blocks // K
        trimmed = n_complete * K

        # Pool counts across each window via reshape-and-sum.
        def _pool(arr):
            return arr[:trimmed].reshape(n_complete, K).sum(axis=1)

        pooled = {k: _pool(v) for k, v in counts.items()}
        R_window = _wang_skr_vec(pooled, mu, nu,
                                 finite=finite_wang, eps=eps)   # shape (n_complete,)

        # Outage on window if R <= 0 OR pooled clicks below target.
        n_click_pool = (
            pooled["n_click_sig"] + pooled["n_click_dec"] + pooled["n_click_vac"]
        )
        keep_window = (R_window > 0) & (n_click_pool >= target_clicks)

        # Broadcast window result back to each block.
        R_per_block_full = np.repeat(R_window, K)              # shape (trimmed,)
        keep_per_block = np.repeat(keep_window, K)             # shape (trimmed,)
        skr_per_block[:trimmed][keep_per_block] = R_per_block_full[keep_per_block]
        mode_per_block[:trimmed][keep_per_block] = int(BlockMode.WANG)
        # Trailing blocks (n_blocks - trimmed < K) treated as outage:
        # they cannot complete a window so they cannot produce key.
        # (mode_per_block already initialised to OUTAGE.)

    return BlockResult(
        n_blocks=n_blocks,
        skr_per_block=skr_per_block,
        eta_per_block=eta_per_block,
        mode_per_block=mode_per_block,
        K_scheduled=K_pulses,
        K_blocks_per_window=K_blocks_per_window,
        pulses_per_block=pulses_per_block,
    )
