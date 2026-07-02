"""
Reviewer #6: Sobol' sensitivity with bootstrap confidence intervals.

Addresses both halves of the reviewer's objection:
 (1) report 95% bootstrap CIs on S1 and S_T so "turbulence below the noise
     floor" is a quantitative statement, not an assertion;
 (2) handle the hard feasible/infeasible boundary (output = 0 in the
     infeasible region creates a probability mass point) explicitly, and
     report how it is treated.

Model: deterministic ergodic-SKR surrogate R(<eta>) in bit/s (the fast
estimator validated to 1.2% against the block-fading sim in IV.B), as a
function of the 5 design/environment inputs:
    L      link distance            [200 m, 2 km]
    Cn2    turbulence strength       [1e-15, 1e-13]
    D_R    receiver aperture         [5 cm, 20 cm]
    sigma  pointing jitter           [1, 10] urad
    dlam   optical filter bandwidth  [0.1, 2.0] nm
"""
import sys, numpy as np
sys.path.insert(0, '.')
from dataclasses import replace
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze

from fso_qkd.config.presets import scenario_A, scenario_B
from fso_qkd.channel.composite import build_channel_state, mean_eta_total
from fso_qkd.protocol.skr import key_rate_bps
from fso_qkd.simulation.block_fading import simulate_block_fading

NIGHT = dict(name="A", preset=scenario_A)
DAY   = dict(name="B", preset=scenario_B)

PROBLEM = {
    'num_vars': 5,
    'names': ['L', 'Cn2', 'D_R', 'sigma_p', 'dlam'],
    'bounds': [[200.0, 2000.0],     # L  [m]
               [1e-15, 1e-13],      # Cn2
               [0.05, 0.20],        # D_R [m]
               [1e-6, 1e-5],        # sigma_p [rad]
               [0.1, 2.0]],         # dlam [nm]
}

def make_model(preset, n_blocks=1500, seed0=2024):
    """Model = block-fading ergodic SKR (bit/pulse). This is the correct
    feasibility judge: it applies the per-block 11% QBER cutoff and counts
    outage realisations as zero, unlike the asymptotic mean-eta surrogate
    which spuriously returns R>0 above the security threshold."""
    def model(X):
        out = np.empty(X.shape[0])
        for i, (L, Cn2, D_R, sigma, dlam) in enumerate(X):
            link = preset(distance_m=float(L), Cn2=float(Cn2))
            link = replace(link,
                rx=replace(link.rx, aperture_diameter_m=float(D_R), filter_bandwidth_nm=float(dlam)),
                pt=replace(link.pt, sigma_pointing_rad=float(sigma)))
            # fixed RNG seed per evaluation -> deterministic model (Sobol' requires it)
            rng = np.random.default_rng(seed0 + i)
            res = simulate_block_fading(link, n_blocks=n_blocks, rng=rng)
            out[i] = res.ergodic_skr   # already >= 0; 0 in outage
        return out
    return model

def run(scenario, N=2048, seed=12345):
    name, preset = scenario['name'], scenario['preset']
    model = make_model(preset)
    X = sobol_sample.sample(PROBLEM, N, calc_second_order=False, seed=seed)
    Y = model(X)
    feasible = np.mean(Y > 0)
    ymean, ystd = float(np.mean(Y)), float(np.std(Y))
    print(f"\n===== Scenario {name}: N={N}, total evals={X.shape[0]} =====")
    print(f"  feasible fraction = {feasible:.4f},  mean(Y) = {ymean:.3e},  std(Y) = {ystd:.3e}")

    # Degenerate-output guard: if the output is (near-)constant the variance
    # decomposition is undefined. This is exactly the mass-point pathology the
    # reviewer raised; we report it rather than printing meaningless indices.
    if ystd < 1e-12 or feasible < 1e-6:
        print("  -> Output is degenerate (uniformly infeasible / zero variance).")
        print("     Sobol' indices are undefined here; feasibility is governed by the")
        print("     link-budget analysis (IV.C/IV.G), not by a variance decomposition.")
        return name, None, feasible, X.shape[0], (ymean, ystd)

    Si = sobol_analyze.analyze(PROBLEM, Y, calc_second_order=False,
                               num_resamples=1000, conf_level=0.95, seed=seed)
    print(f"{'param':>8} | {'S1':>8} {'95% CI':>18} | {'ST':>8} {'95% CI':>18}")
    for j, nm in enumerate(PROBLEM['names']):
        s1, s1c = Si['S1'][j], Si['S1_conf'][j]
        st, stc = Si['ST'][j], Si['ST_conf'][j]
        print(f"{nm:>8} | {s1:8.4f} [{s1-s1c:6.3f},{s1+s1c:6.3f}] | {st:8.4f} [{st-stc:6.3f},{st+stc:6.3f}]")
    return name, Si, feasible, X.shape[0], (ymean, ystd)

if __name__ == "__main__":
    results = {}
    for sc in (NIGHT, DAY):
        nm, Si, feas, nev, (ym, ys) = run(sc, N=2048)
        if Si is None:
            results[nm] = dict(degenerate=True, feasible=feas, n_eval=nev,
                               ymean=ym, ystd=ys)
        else:
            results[nm] = dict(
                S1=Si['S1'].tolist(), S1_conf=Si['S1_conf'].tolist(),
                ST=Si['ST'].tolist(), ST_conf=Si['ST_conf'].tolist(),
                feasible=feas, n_eval=nev, ymean=ym, ystd=ys, degenerate=False)
    np.save('sobol_bootstrap_results.npy', results, allow_pickle=True)
    print("\nSaved sobol_bootstrap_results.npy")
