"""
Regression tests for fso_qkd.analysis.sobol.

These tests are minimal — Sobol' indices have intrinsic Monte-Carlo
noise, so we lock in qualitative properties only.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from fso_qkd.config.presets import scenario_A, scenario_B
from fso_qkd.analysis.sobol import (
    PROBLEM_GLOBAL,
    PROBLEM_CONDITIONAL,
    sobol_global,
    sobol_conditional,
)

# SALib emits FutureWarnings in v1.5; suppress so test output stays clean
pytestmark = pytest.mark.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
# 1. Smoke: API runs and returns expected shapes                              
# --------------------------------------------------------------------------- #
def test_sobol_global_returns_expected_shapes():
    """Global sweep: Si should contain S1, ST arrays of length 5."""
    res = sobol_global(n_base=32)
    assert res["X"].shape[1] == 5
    assert res["X"].shape[0] == res["Y"].shape[0]
    assert len(res["Si"]["S1"]) == 5
    assert len(res["Si"]["ST"]) == 5


def test_sobol_conditional_returns_expected_shapes():
    """Conditional sweep on each regime should return 3 indices."""
    for regime in ("weak", "moderate", "strong"):
        res = sobol_conditional(regime, n_base=32)
        assert len(res["Si"]["S1"]) == 3
        assert len(res["Si"]["ST"]) == 3


# --------------------------------------------------------------------------- #
# 2. Theoretical inequality: ST >= S1 for every parameter                     
# --------------------------------------------------------------------------- #
def test_total_index_dominates_first_order():
    """ST_i >= S1_i always (theoretical property of Sobol' indices).

    We allow a small slack for Monte-Carlo sampling noise.
    """
    res = sobol_global(n_base=128, base_link=scenario_A())
    S1 = np.clip(res["Si"]["S1"], 0, None)
    ST = np.clip(res["Si"]["ST"], 0, None)
    slack = 0.05
    for i in range(len(S1)):
        assert ST[i] >= S1[i] - slack, (
            f"Parameter {PROBLEM_GLOBAL['names'][i]}: "
            f"ST={ST[i]:.4f} < S1={S1[i]:.4f} (violates ST >= S1)"
        )


# --------------------------------------------------------------------------- #
# 3. Physical sanity: Cn^2 should be < 10% in both scenarios                  
# --------------------------------------------------------------------------- #
def test_cn2_sensitivity_is_small_in_proposal_envelope():
    """The C4 closed-form result says the failure boundary is dominated by
    link budget rather than turbulence. The Sobol' analysis should confirm
    this with a small Cn^2 sensitivity.
    """
    res_A = sobol_global(n_base=128, base_link=scenario_A())
    res_B = sobol_global(n_base=128, base_link=scenario_B())
    cn2_idx = PROBLEM_GLOBAL["names"].index("Cn2")
    s1_A = max(res_A["Si"]["S1"][cn2_idx], 0)
    s1_B = max(res_B["Si"]["S1"][cn2_idx], 0)
    assert s1_A < 0.10, f"Cn^2 S1 in scenario A is unexpectedly large: {s1_A:.4f}"
    assert s1_B < 0.10, f"Cn^2 S1 in scenario B is unexpectedly large: {s1_B:.4f}"


# --------------------------------------------------------------------------- #
# 4. Physical sanity: D_R dominates conditional sweep in scenario A           
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("regime", ["weak", "moderate", "strong"])
def test_DR_is_largest_conditional_index_in_A(regime):
    """In scenario A's conditional analysis, D_R is consistently the most
    important parameter — locks in the qualitative finding of paper Fig 4.
    """
    res = sobol_conditional(regime, n_base=128, base_link=scenario_A())
    S1 = np.clip(res["Si"]["S1"], 0, None)
    dr_idx = PROBLEM_CONDITIONAL["names"].index("D_R")
    assert S1[dr_idx] == S1.max(), (
        f"In scenario A at {regime}, D_R is not the largest index: S1 = {S1}"
    )


# --------------------------------------------------------------------------- #
# 5. Physical sanity: Delta-lambda is promoted in scenario B                  
# --------------------------------------------------------------------------- #
def test_delta_lambda_matters_in_scenario_B():
    """In scenario B (1550 nm daylight, background-dominated), the filter
    bandwidth should jump to a significant S1 contribution — this is one
    of the paper's main contrast findings.
    """
    res = sobol_conditional("moderate", n_base=128, base_link=scenario_B())
    dl_idx = PROBLEM_CONDITIONAL["names"].index("delta_lambda")
    s1_dl = max(res["Si"]["S1"][dl_idx], 0)
    assert s1_dl > 0.15, (
        f"Delta-lambda S1 in scenario B at moderate is too small: {s1_dl:.4f} "
        f"(expected > 0.15)"
    )
