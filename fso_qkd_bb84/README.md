# FSO-QKD-BB84

**Performance analysis of decoy-state BB84 QKD over urban free-space optical channels with composite atmospheric fading.**

PDEEC 2025/2026 — Wireless Networks course project. Reduced-order stochastic
simulation framework targeting a 6-page IEEE paper (17 Jul 2026) and a journal
extension (Aug–Oct 2026).

---

## 1. What this codebase computes

Given a horizontal urban FSO link (200 m – 2 km, both terminals with PAT), the
codebase produces:

1. **Composite-fading channel statistics** — `(η_geo · h_turb · h_point)`
   with EW turbulence (Andrews-Phillips → Barrios-Dios) and Rayleigh pointing,
   together with the per-pulse background `p_bg`.
2. **Asymptotic decoy-state BB84 SKR** — Ma 2005 estimates of `Y₁ᴸ` and `e₁ᵁ`,
   GLLP key-rate formula, two intensities (signal μ, weak decoy ν, vacuum).
3. **Outage analysis** — `P_out = Pr(R ≤ 0)` over the fading distribution.
4. **Sobol' sensitivity** — global plus three regime-restricted conditional
   sweeps (weak / moderate / strong turbulence).
5. **Wavelength comparison** — scenario A (850 nm / night) vs scenario B
   (1550 nm / daylight) with the same Si-SPAD (controlled comparison).

---

## 2. Repository layout

```
fso_qkd_bb84/
├── pyproject.toml
├── README.md                ← you are here
├── fso_qkd/                 ← importable package
│   ├── config/              ← scenarios, constants, presets
│   ├── channel/             ← η_geo, h_turb, h_point, background, composite
│   ├── protocol/            ← decoy estimates (Ma 2005), SKR (GLLP),
│   │                          Wang accumulation (stub falling back to Ma)
│   ├── simulation/          ← per-pulse MC (monte_carlo.py)
│   │                          + block-fading three-mode dispatcher
│   ├── analysis/            ← Sobol' sweeps + closed-form failure boundary
│   └── plotting/, utils/    ← (stubs; not on critical path)
├── scripts/                 ← reproducible figure scripts
│   ├── 01_validate_channel.py        ✅ Fig 1: channel-model validation
│   ├── 02_skr_vs_distance.py         ✅ Fig 2: SKR(L) + ergodic overlay
│   ├── 03_outage_map.py              ✅ Fig 3: outage envelope A vs B
│   ├── 04_sobol_analysis.py          ✅ Fig 4: global + conditional Sobol'
│   ├── 05_failure_boundary.py        ✅ Fig 5: closed-form L_max (C4)
│   └── 06_paper_figures.py           ✅ Regenerate all figures from .npz
├── tests/                   ← 31 pytest cases (smoke + regression)
├── data/results/            ← .npz caches keyed to figures
└── figures/                 ← .pdf outputs
```

The data flow is strictly one-directional:

```
config ─► channel ─► (protocol | simulation) ─► analysis ─► plotting
```

Anything in `channel/` knows nothing about the protocol layer; anything in
`protocol/` knows nothing about Monte-Carlo. This lets you unit-test each
layer independently and swap implementations (e.g. EW → Gamma-Gamma) by
editing one file.

---

## 3. Quickstart

```bash
# 1. Clone and enter the project directory
cd fso_qkd_bb84

# 2. Create a fresh virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .\.venv\Scripts\activate         # Windows PowerShell

# 3. Install in editable mode + dev deps
pip install -e ".[dev]"

# 4. Run the smoke tests (~2 s, all six should pass)
pytest tests/ -v

# 5. Reproduce the April-milestone figure
python scripts/01_validate_channel.py
# → figures/01_channel_validation.pdf

# 6. Reproduce the SKR-vs-distance baseline
python scripts/02_skr_vs_distance.py
# → figures/02_skr_vs_distance.pdf
```

If `pytest` is green and both scripts produce non-trivial PDF figures, the
physics chain is wired up correctly.

---

## 3.5. Reproducing all paper figures from scratch

Total wall-clock ~25 s on a current laptop. Order matters: Scripts 03/04/05
each produce a `.npz` cache that Script 06 reads.

```bash
pytest -q                                   # 31 passed                 ~3 s
python scripts/01_validate_channel.py       # → Fig 1                  ~5 s
python scripts/02_skr_vs_distance.py        # → Fig 2                  ~3 s
python scripts/03_outage_map.py             # → Fig 3                  ~3 s
python scripts/04_sobol_analysis.py         # → Fig 4                  ~9 s
python scripts/05_failure_boundary.py       # → Fig 5                  ~2 s
python scripts/06_paper_figures.py          # re-render from .npz      ~6 s
```

The git tag `v1.0-paper-ready` snapshots the state after all six scripts
have been run end-to-end with the bundled seeds. Checkout:

```bash
git checkout v1.0-paper-ready
```

to return to the canonical paper-ready snapshot.

---

## 4. The first 30 minutes — orient yourself

These three reads in this order will get you fluent:

1. **`fso_qkd/config/presets.py`** — see the five immutable dataclasses that
   describe every link. `scenario_A()` is your default; `scenario_B()` is the
   1550-nm controlled comparison.

2. **`fso_qkd/channel/turbulence.py`** — the physics core. Trace one call:
   `rytov_variance` → `scintillation_index_aperture` → `ew_parameters` →
   `ew_sample`. Each step is one closed-form formula with the reference cited
   in the docstring.

3. **`scripts/01_validate_channel.py`** — see how the package is consumed
   from the outside. It also illustrates the convention: every script writes
   both `figures/NN_*.pdf` *and* `data/results/NN_*.npz`, so plots can be
   regenerated without recomputing.

Then open `fso_qkd/protocol/decoy.py` and confirm that `decoy_estimates(...)`
matches eqs. (34) and (37) of Ma et al. 2005.

---

## 5. Project status (paper-writing phase)

All five proposal contributions are implemented and validated against
each other. The project is in the paper-writing phase as of late May 2026.

| Contribution                              | Module                                       | Status |
| ----------------------------------------- | -------------------------------------------- | ------ |
| C1 Composite-channel decomposition        | `channel/*.py`                               | ✅     |
| C2 Block-fading SKR with three-mode decoy | `simulation/block_fading.py`                 | ✅     |
| C3 Asymptotic decoy + GLLP key rate       | `protocol/decoy.py`, `protocol/skr.py`       | ✅     |
| C4 Closed-form failure boundary           | `analysis/boundary.py`                       | ✅     |
| C5 Global + conditional Sobol' analysis   | `analysis/sobol.py`                          | ✅     |

| Date         | Milestone                                      | Status   |
| ------------ | ---------------------------------------------- | -------- |
| Apr 2026     | Channel model (Fig 1)                          | ✅ v0.1  |
| May 2026     | Block-fading + outage envelope (Figs 2, 3)     | ✅ v0.2  |
| Late May     | Closed-form boundary (Fig 5, C4)               | ✅ v0.3  |
| Late May     | Sobol' analysis (Fig 4, C5)                    | ✅ v0.4  |
| Late May     | Paper-figure regenerator (Script 06)           | ✅ v1.0  |
| **Now → 17 Jul** | **6-page IEEE paper writing**              | **🎯**  |
| Aug–Oct 2026 | Journal extension                              | ⌛       |

### Headline numerical findings (writable into the paper as-is)

1. **Jensen gap ≤ 1.2 %** across the (200 m, 2 km) × (10⁻¹⁵, 10⁻¹³) envelope
   at σ_p = 5 μrad (Fig 2). The deterministic `R(⟨η⟩)` is a tight surrogate
   for the ergodic SKR, justifying its use as the fast surrogate in C4/C5.
2. **Scenario A is feasible across the entire envelope** with `R = 2.4 Mbps`
   at 300 m, 770 kbps at 1 km, 190 kbps at 2 km (Figs 2, 3).
3. **Scenario B is infeasible across the entire envelope** at the proposal's
   Si-SPAD penalty (η_d = 0.02 at 1550 nm) — background dominates signal by
   a factor of ~18 (Fig 3). This is the controlled-comparison finding.
4. **Closed-form failure boundary agrees with MC within ±20 %** at the
   fog-stressed cross-validation point (Fig 5b). At nominal A the boundary
   lies outside the studied envelope (L_max ≥ 5 km).
5. **Global Sobol' (scenario A):** `L` dominates (S₁ = 0.63), `D_R` is
   secondary (S₁ = 0.31), `σ_p` contributes ~5 %, `C_n²` and `Δλ` fall
   below the noise floor (Fig 4a).
6. **Global Sobol' (scenario B):** `D_R` dominates (S₁ = 0.56), `Δλ` is
   promoted to a strong second (S₁ = 0.30); `L` and `C_n²` drop below noise
   because the link is mostly background-limited (Fig 4a). **The dominant
   engineering lever shifts from link geometry to detector hardware.**
7. **Conditional Sobol' (A, strong regime):** `σ_p` rises from negligible
   (weak) to S₁ = 0.24 (strong) — pointing budget becomes increasingly
   important as the link approaches its operating margin (Fig 4d).

### Remaining (non-blocking) refinements

These do not block paper submission; they are quality-of-life and
journal-version items.

- **Wang 2009 explicit bound** in `protocol/wang.py`. The stub falls back
  to Ma on pooled counts — this is *sound* (conservative) but loose. The
  Wang formulation tightens R in the WANG mode of block-fading by ~5–15 %.
  Recommended for the journal version.
- **(μ, ν) LUT optimisation** in `analysis/optimization.py` (to be written).
  Current scripts use the proposal default (μ = 0.5, ν = 0.1). A per-cell
  LUT could lift R by a few percent; not worth the work for the 6-page
  paper.
- **EW vs Gamma-Gamma cross-check** at extreme σ²_I — see §7 validation
  matrix below. Recommended for the journal version's appendix.

### Strict no-go (scope discipline)

These were explicitly closed off in the proposal — keep them shut:

- CV-QKD (continuous-variable). DV-BB84 only.
- Satellite or slant geometries. Horizontal rooftop only.
- Finite-key bounds. Asymptotic regime only.

If a reviewer or interlocutor pushes on these, mention them in
**§ "Future work"** of the paper, not in the codebase.

---

## 6. Conventions

- **Units: SI everywhere.** Lengths in metres, times in seconds, photon
  energies in joules. Wavelength in metres (use `LAMBDA_850`, `LAMBDA_1550`
  from `fso_qkd.config.constants`). The *only* exception is filter
  bandwidth in nm (because that's how vendors list them).
- **Frozen dataclasses for parameters.** `LinkParams` and its sub-parts are
  hashable, so they can be cached and used as LUT keys. Always create
  modified copies with `dataclasses.replace(...)`, never mutate.
- **One script ↔ one figure.** Numbered prefix = order of appearance in the
  paper. The script writes both the figure *and* the underlying `.npz`, so
  `scripts/06_paper_figures.py` can regenerate the final PDFs from cached
  data without rerunning long sweeps.
- **All randomness uses `np.random.default_rng(seed)`.** Pass an explicit
  generator into any sampler you call. Reproducibility is non-negotiable
  for a paper.
- **Cite the source in the docstring.** Every closed-form expression has its
  equation number from Ma 2005 / Andrews-Phillips / Barrios-Dios / Farid-
  Hranilovic noted. Reviewers will check.

---

## 7. Validation matrix

31 pytest cases automate the cross-checks below. `pytest -q` runs all of
them in ~3 s on a current laptop.

| Layer / Property                                  | Test                                                    | Status |
| ------------------------------------------------- | ------------------------------------------------------- | ------ |
| Rytov scaling L^(11/6)                            | `test_smoke.py::test_rytov_scaling`                     | ✅     |
| EW first-moment ⟨h_turb⟩ = 1 across σ²_I          | `test_smoke.py::test_ew_mean_unity`                     | ✅     |
| Aperture-averaging reduction                      | `test_smoke.py::test_aperture_averaging`                | ✅     |
| Binary entropy edge cases                         | `test_smoke.py::test_binary_entropy_endpoints`          | ✅     |
| End-to-end channel smoke                          | `test_smoke.py::test_channel_state_smoke`               | ✅     |
| SKR positive at short link                        | `test_smoke.py::test_skr_short_link_positive`           | ✅     |
| Block-fading shape / dtype contract               | `test_block_fading.py::test_shapes`                     | ✅     |
| Reproducibility under fixed seed                  | `test_block_fading.py::test_reproducible`               | ✅     |
| Per-block mode at all OPERATING_POINTS            | `test_block_fading.py::test_per_block_default[w/m/s]`   | ✅     |
| Outage monotone in σ_p                            | `test_block_fading.py::test_outage_increases_*`         | ✅     |
| WANG mode triggers at short τ_c                   | `test_block_fading.py::test_wang_mode_triggers_*`       | ✅     |
| Ergodic SKR invariant under τ_c slicing           | `test_block_fading.py::test_ergodic_skr_invariant_*`    | ✅     |
| SKR monotone in distance                          | `test_block_fading.py::test_skr_monotone_in_distance`   | ✅     |
| Critical x monotone in e_d                        | `test_boundary.py::test_critical_x_monotone_in_ed`      | ✅     |
| Critical η linear in Y₀                           | `test_boundary.py::test_critical_eta_linear_in_Y0`      | ✅     |
| Closed-form vs MC at boundary transition          | `test_boundary.py::test_boundary_matches_block_fading_*`| ✅     |
| Boundary curve monotone in Cn²                    | `test_boundary.py::test_failure_boundary_curve_*`       | ✅     |
| Sobol' indices have correct shapes                | `test_sobol.py::test_sobol_global_returns_*`            | ✅     |
| Total-effect index dominates first-order          | `test_sobol.py::test_total_index_dominates_*`           | ✅     |
| Cn² sensitivity is small (cross-checks C4)        | `test_sobol.py::test_cn2_sensitivity_is_small_*`        | ✅     |
| D_R largest conditional index in scenario A       | `test_sobol.py::test_DR_is_largest_*[w/m/s]`            | ✅     |
| Δλ promoted in scenario B                         | `test_sobol.py::test_delta_lambda_matters_in_B`         | ✅     |
| EW tail vs Gamma-Gamma at strong σ²_I             | TODO `tests/test_ew_vs_gg.py`                           | journal-version |
| Quantitative anchor vs Cao et al. 2020            | TODO `scripts/cross_check_cao2020.py`                   | journal-version |

---

## 8. Risks and mitigations (from the proposal, kept here as a checklist)

- **EW tail accuracy at extreme σ²_I** → cross-check vs Gamma-Gamma at both
  PDF and SKR level.
- **Aperture-averaging shape bias** → same Gamma-Gamma cross-check.
- **Scope creep** → see § 5, "Strict no-go".

---

## 9. Key references

- Ma, Qi, Zhao, Lo. *Phys. Rev. A* **72**, 012326 (2005). Decoy-state BB84.
- Andrews & Phillips. *Laser Beam Propagation through Random Media*, 2nd ed., SPIE (2005). σ²_I.
- Barrios & Dios. *Appl. Opt.* **51**, 6442 (2012). EW analytical fit.
- Farid & Hranilovic. *JLT* **25**, 1702 (2007). Pointing model.
- Wang. *Phys. Rev. A* **79**, 062320 (2009). Multi-block accumulation.
- Cao et al. *Opt. Express* **28**, 17383 (2020). Quantitative anchor (urban sub-km FSO-QKD).
- Hughes et al. *New J. Phys.* **4**, 43 (2002). Qualitative consistency.
- Kim et al. *SPIE* **4214** (2001). Sky-background baseline numbers.
