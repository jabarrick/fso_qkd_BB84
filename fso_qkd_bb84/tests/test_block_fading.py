"""
Regression tests for fso_qkd.simulation.block_fading.

These tests lock in the qualitative behaviour of the block-fading
simulator across the operating regimes used in the proposal:

  1. Shape / dtype contract                                       (test_shapes)
  2. Reproducibility under fixed RNG seed                        (test_reproducible)
  3. Per-block mode at default operating points                  (test_per_block_default)
  4. Probabilistic outage rises monotonically with sigma_p       (test_outage_increases_with_pointing)
  5. Wang mode triggers when coherence time is short             (test_wang_mode_triggers_on_short_tau)
  6. Ergodic SKR is approximately invariant to tau_c (slicing)   (test_ergodic_skr_invariant_under_slicing)
  7. SKR monotonically degrades with distance                    (test_skr_monotone_in_distance)

Any future change to block_fading.py must keep these tests green.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fso_qkd.config.presets import scenario_A, PointingParams, OPERATING_POINTS
from fso_qkd.simulation.block_fading import (
    BlockMode,
    simulate_block_fading,
)


# --------------------------------------------------------------------------- #
# Test fixtures                                                                
# --------------------------------------------------------------------------- #

@pytest.fixture
def rng():
    """Deterministic RNG for reproducible tests."""
    return np.random.default_rng(20260524)


@pytest.fixture
def default_link():
    """Moderate operating point used as the baseline."""
    return scenario_A(**OPERATING_POINTS["moderate"])


# --------------------------------------------------------------------------- #
# 1. Shape / dtype contract                                                    
# --------------------------------------------------------------------------- #

def test_shapes(default_link, rng):
    """BlockResult arrays must match n_blocks in length and have correct dtypes."""
    n_blocks = 500
    res = simulate_block_fading(default_link, n_blocks=n_blocks, rng=rng)

    assert res.n_blocks == n_blocks
    assert res.skr_per_block.shape == (n_blocks,)
    assert res.eta_per_block.shape == (n_blocks,)
    assert res.mode_per_block.shape == (n_blocks,)

    assert res.skr_per_block.dtype == np.float64
    assert res.mode_per_block.dtype == np.int8

    # SKR is non-negative bits/pulse
    assert np.all(res.skr_per_block >= 0.0)
    # eta is a transmittance in [0, 1]
    assert np.all(res.eta_per_block >= 0.0)
    assert np.all(res.eta_per_block <= 1.0)
    # mode labels are well-defined
    assert set(np.unique(res.mode_per_block)).issubset(
        {int(BlockMode.PER_BLOCK), int(BlockMode.WANG), int(BlockMode.OUTAGE)}
    )


# --------------------------------------------------------------------------- #
# 2. Reproducibility under fixed seed                                          
# --------------------------------------------------------------------------- #

def test_reproducible(default_link):
    """Same seed must give bit-for-bit identical results."""
    res1 = simulate_block_fading(
        default_link, n_blocks=500, rng=np.random.default_rng(42)
    )
    res2 = simulate_block_fading(
        default_link, n_blocks=500, rng=np.random.default_rng(42)
    )
    np.testing.assert_array_equal(res1.skr_per_block, res2.skr_per_block)
    np.testing.assert_array_equal(res1.eta_per_block, res2.eta_per_block)
    np.testing.assert_array_equal(res1.mode_per_block, res2.mode_per_block)


# --------------------------------------------------------------------------- #
# 3. Per-block mode at default operating points                                
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("label", list(OPERATING_POINTS.keys()))
def test_per_block_default(label, rng):
    """At default sigma_p=5 urad, coherence_time=5 ms, all three OPERATING_POINTS
    should land in PER_BLOCK mode with outage well below 5%.

    This locks in the calibration of the baseline: scenario A is 'easy'
    enough at all three default points that no Wang pooling is needed.
    """
    link = scenario_A(**OPERATING_POINTS[label])
    res = simulate_block_fading(link, n_blocks=1000, rng=rng)

    assert res.K_blocks_per_window == 1, (
        f"Expected per-block window at default '{label}'; "
        f"got K_blocks_per_window = {res.K_blocks_per_window}"
    )
    assert res.outage_rate < 0.05, (
        f"Expected outage < 5% at default '{label}'; got {res.outage_rate:.2%}"
    )
    assert res.ergodic_skr > 0.0


# --------------------------------------------------------------------------- #
# 4. Probabilistic outage rises with sigma_p                                   
# --------------------------------------------------------------------------- #

def test_outage_increases_with_pointing(rng):
    """As sigma_pointing grows, the outage rate must increase monotonically.

    Physical reason: larger pointing jitter -> wider Beta(gamma^2, 1)
    pointing factor -> more frequent deep fades -> more blocks below
    target_clicks even with the same coherence time.
    """
    base = scenario_A(distance_m=2000.0, Cn2=1e-13)
    sigma_p_values = [5e-6, 50e-6, 100e-6, 200e-6]
    outage_rates = []
    skr_values = []

    for sigma_p in sigma_p_values:
        link = replace(base, pt=PointingParams(sigma_pointing_rad=sigma_p))
        # Fresh rng per call so they're independent samples (not nested)
        res = simulate_block_fading(
            link, n_blocks=2000, rng=np.random.default_rng(int(sigma_p * 1e9))
        )
        outage_rates.append(res.outage_rate)
        skr_values.append(res.ergodic_skr)

    # Outage rate is weakly monotonic in sigma_p
    for i in range(len(outage_rates) - 1):
        assert outage_rates[i] <= outage_rates[i + 1] + 0.02, (
            f"Outage not monotone: sigma_p={sigma_p_values[i]:.0e} -> "
            f"{outage_rates[i]:.2%}, but sigma_p={sigma_p_values[i+1]:.0e} -> "
            f"{outage_rates[i+1]:.2%}"
        )

    # Ergodic SKR is weakly monotonically decreasing
    for i in range(len(skr_values) - 1):
        assert skr_values[i] >= skr_values[i + 1] - 1e-5

    # The largest sigma_p should produce a clearly non-trivial outage
    assert outage_rates[-1] > 0.3, (
        f"At sigma_p=200 urad expected outage > 30%; got {outage_rates[-1]:.2%}"
    )


# --------------------------------------------------------------------------- #
# 5. Wang mode triggers when coherence time is short                           
# --------------------------------------------------------------------------- #

def test_wang_mode_triggers_on_short_tau(rng):
    """At tau_c = 0.1 ms (=> 10 000 pulses/block) and harsh conditions,
    a single block contains too few clicks and WANG accumulation is required.
    """
    link = scenario_A(distance_m=2000.0, Cn2=1e-13)
    link = replace(link, pt=PointingParams(sigma_pointing_rad=50e-6))

    res = simulate_block_fading(
        link, n_blocks=3000, coherence_time_s=1e-4, rng=rng
    )
    assert res.K_blocks_per_window > 1, (
        f"Expected K_blocks_per_window > 1 at tau_c = 0.1 ms; "
        f"got {res.K_blocks_per_window}"
    )
    assert res.dominant_mode == BlockMode.WANG


# --------------------------------------------------------------------------- #
# 6. Ergodic SKR is approximately invariant to coherence-time slicing          
# --------------------------------------------------------------------------- #

def test_ergodic_skr_invariant_under_slicing():
    """Slicing the same channel into shorter or longer blocks should give the
    same long-run ergodic SKR, to within sampling noise.

    This is a consistency check on the three-mode dispatcher: switching from
    PER_BLOCK to WANG must not change the ergodic average.
    """
    link = scenario_A(distance_m=2000.0, Cn2=1e-13)
    link = replace(link, pt=PointingParams(sigma_pointing_rad=50e-6))

    skr_values = []
    for tau_c in [5e-3, 1e-3, 5e-4, 1e-4]:
        res = simulate_block_fading(
            link, n_blocks=5000, coherence_time_s=tau_c,
            rng=np.random.default_rng(0),
        )
        skr_values.append(res.ergodic_skr)

    # All four ergodic R values should agree within 30% (loose MC-noise band).
    skr_arr = np.array(skr_values)
    rel_spread = (skr_arr.max() - skr_arr.min()) / skr_arr.mean()
    assert rel_spread < 0.30, (
        f"Ergodic SKR not invariant under tau_c slicing: values={skr_values}, "
        f"relative spread={rel_spread:.2%}"
    )


# --------------------------------------------------------------------------- #
# 7. SKR monotonically degrades with distance                                  
# --------------------------------------------------------------------------- #

def test_skr_monotone_in_distance(rng):
    """At fixed Cn2 and sigma_p, the ergodic SKR must decrease (weakly)
    with link distance. This is a sanity check on the channel composition,
    not on block_fading itself, but it falls out for free here.
    """
    distances = [300.0, 750.0, 1500.0, 2000.0]
    skr_values = []
    for L in distances:
        link = scenario_A(distance_m=L, Cn2=5e-14)
        res = simulate_block_fading(
            link, n_blocks=1000, rng=np.random.default_rng(int(L))
        )
        skr_values.append(res.ergodic_skr)

    for i in range(len(skr_values) - 1):
        # Allow a tiny tolerance for MC noise; in practice the gap is huge.
        assert skr_values[i] >= skr_values[i + 1] - 1e-5, (
            f"SKR not monotone in L: L={distances[i]} -> {skr_values[i]:.3e}, "
            f"L={distances[i+1]} -> {skr_values[i+1]:.3e}"
        )
