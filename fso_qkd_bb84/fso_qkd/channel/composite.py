"""
Top-level composite channel:

    eta_total(t) = eta_geo  *  h_turb(t)  *  h_point(t)

where the three factors are statistically independent by construction
(the orthogonal decomposition committed to in the proposal).

Background dark+stray light enters separately as Y_0 in the protocol layer.

This module is purely glue — no new physics here, just the bookkeeping that
the rest of the codebase calls into.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

from . import turbulence as tb
from . import geometric as gm
from . import pointing as pt
from . import background as bg


@dataclass(frozen=True)
class ChannelState:
    """Pre-computed (deterministic) channel descriptors at a fixed link config.

    Anything that does NOT change with the random realisation lives here.
    """
    # Geometric
    A_0: float
    eta_geo: float       # already includes A_0, eta_atm, eta_optics, eta_d
    w_zeq: float
    # Turbulence
    sigma_R2: float
    sigma_I2: float
    alpha_ew: float
    beta_ew: float
    eta_ew: float
    # Pointing
    gamma_pt: float
    # Background
    p_bg: float          # per-pulse background+dark probability
    # Echo of the link for downstream code
    link: object


def build_channel_state(link, use_short_term: bool = False) -> ChannelState:
    """Pre-compute everything that does not depend on the random draw."""
    g = gm.geometric_loss(link, use_short_term=use_short_term)
    t = tb.turbulence_state(link)
    gamma = pt.gamma_pointing(g["w_zeq"], link.pt.sigma_pointing_rad, link.distance_m)
    p_bg = bg.background_per_pulse(link)
    return ChannelState(
        A_0=g["A_0"], eta_geo=g["eta_geo"], w_zeq=g["w_zeq"],
        sigma_R2=t["sigma_R2"], sigma_I2=t["sigma_I2"],
        alpha_ew=t["alpha"], beta_ew=t["beta"], eta_ew=t["eta"],
        gamma_pt=gamma,
        p_bg=p_bg,
        link=link,
    )


def sample_eta_total(state: ChannelState, n: int,
                     rng: np.random.Generator | None = None) -> np.ndarray:
    """Draw n iid samples of the composite channel coefficient eta_total.

    eta_total = eta_geo * h_turb * h_point_tilde

    Note: h_point_tilde is already normalised so A_0 is NOT re-applied
    (A_0 is baked into eta_geo).
    """
    rng = rng or np.random.default_rng()
    h_turb = tb.ew_sample(state.alpha_ew, state.beta_ew, state.eta_ew, n, rng)
    h_pt = pt.pointing_sample(state.gamma_pt, n, rng)
    return state.eta_geo * h_turb * h_pt


def mean_eta_total(state: ChannelState) -> float:
    """Closed-form expectation of eta_total (used by the (mu,nu) LUT keys)."""
    # <h_turb> = 1 by construction of eta_ew.  <h_p_tilde> = gamma^2/(gamma^2+1).
    return state.eta_geo * pt.mean_pointing(state.gamma_pt)
