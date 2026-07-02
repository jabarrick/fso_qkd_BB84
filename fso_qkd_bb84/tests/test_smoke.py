"""
Smoke tests — keep these fast (< 1 s total). They fail loudly if any of
the physics modules return clearly unphysical numbers.

Run:  pytest tests/ -q
"""
import numpy as np
from fso_qkd.config import scenario_A
from fso_qkd.channel import turbulence as tb
from fso_qkd.channel.composite import build_channel_state, sample_eta_total, mean_eta_total
from fso_qkd.protocol.skr import key_rate_asymptotic, binary_entropy


def test_rytov_scaling():
    """Doubling the distance must multiply sigma_R^2 by 2^(11/6)."""
    s1 = tb.rytov_variance(5e-14, 850e-9, 1000)
    s2 = tb.rytov_variance(5e-14, 850e-9, 2000)
    assert np.isclose(s2 / s1, 2 ** (11 / 6), rtol=1e-12)


def test_ew_mean_unity():
    """The EW eta normaliser must give <h_turb> ≈ 1 for any sigma_I^2."""
    rng = np.random.default_rng(0)
    for sI2 in [0.1, 0.5, 1.0, 3.0]:
        a, b, eta = tb.ew_parameters(sI2)
        s = tb.ew_sample(a, b, eta, 50_000, rng)
        assert 0.9 < s.mean() < 1.1, f"sigma_I^2 = {sI2} -> mean = {s.mean()}"


def test_aperture_averaging():
    """A 30 cm aperture should suppress sigma_I^2 relative to a point one."""
    s_point = tb.scintillation_index_point(tb.rytov_variance(5e-14, 850e-9, 1500))
    s_aper = tb.scintillation_index_aperture(5e-14, 850e-9, 1500, 0.30)
    assert s_aper < s_point


def test_binary_entropy_endpoints():
    assert binary_entropy(0.0) == 0.0
    assert binary_entropy(1.0) == 0.0
    assert np.isclose(binary_entropy(0.5), 1.0)


def test_channel_state_smoke():
    link = scenario_A(distance_m=1000.0)
    state = build_channel_state(link)
    assert 0 < state.eta_geo < 1
    assert 0 < state.A_0 <= 1
    assert state.sigma_I2 > 0
    assert mean_eta_total(state) <= state.eta_geo  # pointing only reduces it


def test_skr_short_link_positive():
    """At 300 m with weak turbulence, R must be positive."""
    from dataclasses import replace
    link = scenario_A(distance_m=300.0, Cn2=1e-14)
    state = build_channel_state(link)
    out = key_rate_asymptotic(0.5, 0.1, mean_eta_total(state),
                              state.p_bg, link.rx.intrinsic_qber)
    assert out["R"] > 0
