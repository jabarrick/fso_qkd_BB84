"""
Regression tests for fso_qkd.analysis.boundary.

These tests lock in the closed-form failure-boundary results and
cross-validate them against the Monte-Carlo block_fading simulator
(the C4 contribution of the proposal hinges on these two giving the
same answer).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fso_qkd.config.presets import scenario_A, scenario_B, PointingParams
from fso_qkd.analysis.boundary import (
    critical_x,
    critical_eta,
    failure_distance,
    failure_boundary_curve,
)
from fso_qkd.simulation.block_fading import simulate_block_fading


# --------------------------------------------------------------------------- #
# 1. critical_x: monotone in e_d                                              
# --------------------------------------------------------------------------- #
def test_critical_x_monotone_in_ed():
    """Larger intrinsic QBER -> a stiffer requirement on signal-to-background.

    Test bounded at e_d=0.05 because beyond that the asymptotic SKR
    can be infeasible at any x (privacy < leakage from EC alone).
    """
    mu = 0.5
    xs = [critical_x(mu, e_d) for e_d in (0.005, 0.01, 0.03, 0.05)]
    for a, b in zip(xs, xs[1:]):
        assert a < b, f"x_c should be monotone in e_d but got {xs}"


def test_critical_x_reasonable_at_proposal_params():
    """At proposal-spec mu=0.5, e_d=0.03, x_c should be O(10)."""
    x_c = critical_x(0.5, 0.03)
    assert 5.0 < x_c < 20.0


def test_critical_x_raises_when_link_is_unconditionally_infeasible():
    """If e_d alone gives R <= 0 even at infinite SNR, raise."""
    # At very high e_d, h(e_d) > exp(-mu)*(1-h(e_d))/f_ec for any reasonable mu
    with pytest.raises(ValueError):
        critical_x(0.5, 0.20)


# --------------------------------------------------------------------------- #
# 2. critical_eta: linear in Y_0                                              
# --------------------------------------------------------------------------- #
def test_critical_eta_linear_in_Y0():
    """eta_c = x_c * Y_0 / mu, so it must scale linearly with Y_0."""
    mu, e_d = 0.5, 0.03
    eta1 = critical_eta(mu, 1e-6, e_d)
    eta2 = critical_eta(mu, 2e-6, e_d)
    eta3 = critical_eta(mu, 1e-5, e_d)
    assert abs(eta2 / eta1 - 2.0) < 1e-6
    assert abs(eta3 / eta1 - 10.0) < 1e-6


# --------------------------------------------------------------------------- #
# 3. Cross-validation against block_fading                                    
# --------------------------------------------------------------------------- #
def test_scenario_A_is_feasible_across_proposal_grid():
    """Scenario A's failure distance must exceed 2 km at all Cn^2 we care about.

    This is the closed-form analogue of the Monte-Carlo finding that A's
    outage probability is ~ 0 % across the entire (200 m, 2 km) x
    (1e-15, 1e-13) grid.
    """
    link = scenario_A()
    for Cn2 in [1e-15, 1e-14, 5e-14, 1e-13]:
        L_max = failure_distance(link, Cn2)
        assert L_max >= 2000.0, (
            f"Scenario A failed prematurely at Cn^2 = {Cn2:.0e}: L_max = {L_max:.1f} m"
        )


def test_scenario_B_is_infeasible_across_proposal_grid():
    """Scenario B should fail before the proposal's minimum 200 m.

    Closed-form analogue of the Monte-Carlo finding that B's outage is
    ~ 100 % across the grid (Si-SPAD at 1550 nm in daylight is
    background-dominated).
    """
    link = scenario_B()
    for Cn2 in [1e-15, 1e-14, 5e-14, 1e-13]:
        L_max = failure_distance(link, Cn2)
        assert L_max <= 200.0, (
            f"Scenario B should be infeasible at proposal range but got "
            f"L_max = {L_max:.1f} m at Cn^2 = {Cn2:.0e}"
        )


def test_boundary_matches_block_fading_at_transition():
    """The most important cross-check: in a regime where the boundary falls
    *inside* the (200m, 2km) range, the closed-form L_max must agree with
    the Monte-Carlo outage transition.

    To force the boundary inside our grid we add a heavy-fog attenuation
    (20 dB/km, corresponding to ~ 1 km visibility) to scenario A; the
    failure distance then drops below 2 km.
    """
    Cn2 = 5e-14
    link = scenario_A()
    link = replace(link, atm=replace(link.atm, attenuation_db_per_km=20.0))

    # Closed-form prediction
    L_max_predicted = failure_distance(link, Cn2, L_search=(100.0, 3000.0))
    assert 200.0 < L_max_predicted < 3000.0, (
        f"Stressed-link boundary should fall inside grid; got {L_max_predicted}"
    )

    # MC at L just below predicted boundary: outage should be moderate (< 50 %)
    L_below = 0.80 * L_max_predicted
    link_below = replace(
        link,
        distance_m=float(L_below),
        atm=replace(link.atm, Cn2=float(Cn2)),
    )
    res_below = simulate_block_fading(
        link_below, n_blocks=2000, rng=np.random.default_rng(0)
    )

    # MC at L just above predicted boundary: outage should be high (> 50 %)
    L_above = 1.20 * L_max_predicted
    link_above = replace(
        link,
        distance_m=float(L_above),
        atm=replace(link.atm, Cn2=float(Cn2)),
    )
    res_above = simulate_block_fading(
        link_above, n_blocks=2000, rng=np.random.default_rng(0)
    )

    # The boundary should bracket the outage transition sensibly
    assert res_below.outage_rate < 0.6, (
        f"Just inside the predicted boundary (L={L_below:.0f}), outage = "
        f"{res_below.outage_rate:.2%} (expected < 60%)"
    )
    assert res_above.outage_rate > 0.4, (
        f"Just outside the predicted boundary (L={L_above:.0f}), outage = "
        f"{res_above.outage_rate:.2%} (expected > 40%)"
    )


# --------------------------------------------------------------------------- #
# 4. failure_boundary_curve is a vectorised wrapper                           
# --------------------------------------------------------------------------- #
def test_failure_boundary_curve_shape_and_monotonicity():
    """The boundary curve over a Cn^2 grid must match shape and be
    (weakly) monotone-decreasing in Cn^2 -- higher turbulence means
    shorter feasible distance.
    """
    link = scenario_A()
    link = replace(link, atm=replace(link.atm, attenuation_db_per_km=20.0))
    Cn2_grid = np.logspace(-15, -13, 8)
    L_curve = failure_boundary_curve(link, Cn2_grid, L_search=(100.0, 5000.0))

    assert L_curve.shape == Cn2_grid.shape
    # Weakly monotone-decreasing (allow tiny non-monotonicities at the
    # plateau where L_max hits the search bracket)
    for a, b in zip(L_curve, L_curve[1:]):
        assert b <= a + 1.0
