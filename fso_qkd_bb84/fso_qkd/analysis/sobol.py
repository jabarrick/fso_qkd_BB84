"""
Global and conditional Sobol' sensitivity analysis (SALib).

Five inputs as committed in the proposal:
    L         distance               [m]
    Cn2       turbulence strength    [m^(-2/3)]
    sigma_p   pointing jitter        [rad]
    D_R       receiver aperture      [m]
    delta_lambda  filter bandwidth   [nm]

Conditional sweeps fix (L, Cn2) at the three operating points (weak/moderate/
strong) and vary only the remaining three inputs.
"""
from __future__ import annotations
import numpy as np
from dataclasses import replace
from SALib.sample import saltelli
from SALib.analyze import sobol

from ..config import scenario_A, OPERATING_POINTS
from ..channel.composite import build_channel_state, mean_eta_total
from ..protocol.skr import key_rate_asymptotic


# Five-input "problem" for the global sweep.
# Bounds chosen to match the proposal's urban horizontal-link envelope.
PROBLEM_GLOBAL = {
    "num_vars": 5,
    "names": ["L", "Cn2", "sigma_p", "D_R", "delta_lambda"],
    "bounds": [
        [200.0, 2000.0],     # m
        [1e-15, 1e-13],      # m^(-2/3)
        [1e-6, 1e-4],        # rad   — 1 to 100 urad, engineering-realistic PAT
        [0.05, 0.30],        # m     — 5 to 30 cm rooftop telescope
        [0.5, 10.0],         # nm    — narrow to broad spectral filter
    ],
}

# Conditional sub-problems (fix L, Cn2; vary the other three).
# Same bounds as the corresponding sub-block of PROBLEM_GLOBAL so that
# conditional indices are comparable to the global ones.
PROBLEM_CONDITIONAL = {
    "num_vars": 3,
    "names": ["sigma_p", "D_R", "delta_lambda"],
    "bounds": [
        [1e-6, 1e-4],
        [0.05, 0.30],
        [0.5, 10.0],
    ],
}


def _evaluate_skr_row(L, Cn2, sigma_p, D_R, delta_lambda,
                      base_link=None,
                      mu=0.5, nu=0.1) -> float:
    base_link = base_link or scenario_A()
    link = replace(
        base_link,
        distance_m=float(L),
        atm=replace(base_link.atm, Cn2=float(Cn2)),
        rx=replace(base_link.rx,
                   aperture_diameter_m=float(D_R),
                   filter_bandwidth_nm=float(delta_lambda)),
        pt=replace(base_link.pt, sigma_pointing_rad=float(sigma_p)),
    )
    state = build_channel_state(link)
    eta_mean = mean_eta_total(state)
    Y0 = state.p_bg
    out = key_rate_asymptotic(mu, nu, eta_mean, Y0, link.rx.intrinsic_qber)
    return max(out["R"], 0.0)   # negative R is reported as 0 (outage)


def sobol_global(n_base: int = 1024, base_link=None,
                 calc_second_order: bool = True) -> dict:
    """Run a global Sobol' sweep. Total evaluations = n_base * (2*d + 2)."""
    X = saltelli.sample(PROBLEM_GLOBAL, n_base, calc_second_order=calc_second_order)
    Y = np.fromiter(
        (_evaluate_skr_row(*row, base_link=base_link) for row in X),
        dtype=float, count=len(X),
    )
    Si = sobol.analyze(PROBLEM_GLOBAL, Y, calc_second_order=calc_second_order,
                       print_to_console=False)
    return {"X": X, "Y": Y, "Si": Si}


def sobol_conditional(regime: str, n_base: int = 1024, base_link=None,
                      calc_second_order: bool = True) -> dict:
    """Conditional sweep: fix (L, Cn2) at one of weak/moderate/strong."""
    op = OPERATING_POINTS[regime]
    X = saltelli.sample(PROBLEM_CONDITIONAL, n_base,
                        calc_second_order=calc_second_order)
    Y = np.fromiter(
        (_evaluate_skr_row(op["distance_m"], op["Cn2"], *row, base_link=base_link)
         for row in X),
        dtype=float, count=len(X),
    )
    Si = sobol.analyze(PROBLEM_CONDITIONAL, Y, calc_second_order=calc_second_order,
                       print_to_console=False)
    return {"regime": regime, "X": X, "Y": Y, "Si": Si}
