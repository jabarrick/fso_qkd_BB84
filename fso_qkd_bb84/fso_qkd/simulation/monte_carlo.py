"""
Monte-Carlo simulation of the fading channel + click statistics.

For a given LinkParams and a chosen number of pulses N_pulse, we
1) draw eta_total samples from the composite channel,
2) compute per-pulse detection probabilities for signal & decoy intensities,
3) draw Bernoulli clicks and (independently) QBER bit-flips.

The output is what the protocol layer consumes:
    n_signal_sent, n_signal_clicks, n_signal_errors,
    n_decoy_sent,  n_decoy_clicks,  n_decoy_errors,
    n_vacuum_sent, n_vacuum_clicks
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

from ..channel.composite import ChannelState, sample_eta_total


@dataclass
class ClickStats:
    """Per-intensity counts over an N-pulse run."""
    n_sent: int
    n_click: int
    n_error: int

    @property
    def gain(self) -> float:
        return self.n_click / self.n_sent if self.n_sent else 0.0

    @property
    def qber(self) -> float:
        return self.n_error / self.n_click if self.n_click else 0.0


@dataclass
class MCResult:
    signal: ClickStats
    decoy: ClickStats
    vacuum: ClickStats
    eta_samples: np.ndarray  # for diagnostics


def click_prob(mu: float, eta: np.ndarray, p_bg: float) -> np.ndarray:
    """Per-pulse click probability for intensity mu, given channel eta.

    Standard model: detector clicks if at least one signal photon arrives or a
    background/dark event occurs.
        p_click = 1 - (1 - p_bg) * exp(-mu * eta)
    """
    return 1.0 - (1.0 - p_bg) * np.exp(-mu * eta)


def simulate_clicks(state: ChannelState,
                    mu: float, nu: float,
                    n_pulses: int,
                    p_signal: float = 0.5,
                    p_decoy: float = 0.25,
                    e_d: float | None = None,
                    rng: np.random.Generator | None = None) -> MCResult:
    """One Monte-Carlo run. Pulse intensities chosen iid from (mu, nu, 0).

    Parameters
    ----------
    p_signal, p_decoy : float
        Probabilities of choosing signal / decoy intensity. Vacuum gets the
        remainder.
    e_d : float, optional
        Intrinsic QBER floor. Defaults to link.rx.intrinsic_qber.
    """
    rng = rng or np.random.default_rng()
    if e_d is None:
        e_d = state.link.rx.intrinsic_qber
    p_vac = 1.0 - p_signal - p_decoy
    if p_vac < 0:
        raise ValueError("p_signal + p_decoy must be <= 1.")

    # 1. Sample channel realisations (one per pulse — fast-fading limit).
    eta = sample_eta_total(state, n_pulses, rng)

    # 2. Intensity assignment.
    u = rng.random(n_pulses)
    is_signal = u < p_signal
    is_decoy = (u >= p_signal) & (u < p_signal + p_decoy)
    is_vacuum = ~(is_signal | is_decoy)

    # 3. Click probabilities.
    p_click_sig = click_prob(mu, eta, state.p_bg)
    p_click_dec = click_prob(nu, eta, state.p_bg)
    p_click_vac = np.full_like(eta, state.p_bg)  # only background+dark

    clicks_sig = (rng.random(n_pulses) < p_click_sig) & is_signal
    clicks_dec = (rng.random(n_pulses) < p_click_dec) & is_decoy
    clicks_vac = (rng.random(n_pulses) < p_click_vac) & is_vacuum

    # 4. Errors. Each click is an error with probability E(eta, mu).
    #    Use the population formula: E*Q = 0.5 * Y_0_per_pulse + e_d * signal_part
    #    Cleaner: per-pulse error prob given click:
    #       p_err | click = (0.5 * p_bg + e_d * (p_click - p_bg)) / p_click
    eps = 1e-30
    p_err_sig = (0.5 * state.p_bg + e_d * (p_click_sig - state.p_bg)) / (p_click_sig + eps)
    p_err_dec = (0.5 * state.p_bg + e_d * (p_click_dec - state.p_bg)) / (p_click_dec + eps)
    err_sig = (rng.random(n_pulses) < p_err_sig) & clicks_sig
    err_dec = (rng.random(n_pulses) < p_err_dec) & clicks_dec

    return MCResult(
        signal=ClickStats(int(is_signal.sum()), int(clicks_sig.sum()), int(err_sig.sum())),
        decoy=ClickStats(int(is_decoy.sum()), int(clicks_dec.sum()), int(err_dec.sum())),
        vacuum=ClickStats(int(is_vacuum.sum()), int(clicks_vac.sum()), 0),
        eta_samples=eta,
    )
