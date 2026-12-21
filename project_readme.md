<div align="center">

<!-- Optional: add your custom pale-green / charcoal banner SVG at assets/banner.svg -->
# Smart Radar Adaptive Scanning

**Causal, pre-registered evaluation of calibrated arrival-window dwell scheduling for wideband ESM receivers on TSRD v1.4.1**

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.x-20262D?style=flat-square&logo=python&logoColor=DDF3E5" alt="Python"></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/NumPy-2.2.6-20262D?style=flat-square&logo=numpy&logoColor=91CDA8" alt="NumPy"></a>
  <a href="https://www.h5py.org/"><img src="https://img.shields.io/badge/h5py-3.16.0-20262D?style=flat-square" alt="h5py"></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-pinned-20262D?style=flat-square&logo=scikit-learn&logoColor=91CDA8" alt="scikit-learn"></a>
  <a href="https://huggingface.co/datasets/alan-turing-institute/turing-synthetic-radar-dataset"><img src="https://img.shields.io/badge/TSRD-v1.4.1-20262D?style=flat-square" alt="TSRD v1.4.1"></a>
  <a href="https://docs.pytest.org/"><img src="https://img.shields.io/badge/pytest-182%20passed-91CDA8?style=flat-square&labelColor=20262D" alt="pytest 182 passed"></a>
  <img src="https://img.shields.io/badge/Protocol-SHA--256%20Locked-DDF3E5?style=flat-square&labelColor=20262D" alt="SHA-256 Locked">
  <img src="https://img.shields.io/badge/Primary%20Result-K2%20Falsified%20%7C%20Honest%20Null-F9E4EB?style=flat-square&labelColor=20262D" alt="Honest Null Result">
</p>

<p>
  <a href="#overview">Overview</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#working-principle">Working Principle</a> •
  <a href="#software-and-implementation">Software</a> •
  <a href="#features-and-capabilities">Features</a> •
  <a href="#results-and-verification">Results & Verification</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#engineering-decisions">Engineering Decisions</a> •
  <a href="#limitations-and-disclosures">Limitations</a> •
  <a href="#roadmap">Roadmap</a> •
  <a href="#references">References</a>
</p>

</div>

---

## Visual Identity & Key Finding

> **Bottom line (pre-registered, locked evaluation on 29 held-out TSRD test scenes):**
> Significant oracle headroom exists (**J(S6) − J(S0) = +0.094 [+0.074, +0.116]**), yet the locked causal timing scheduler **S8 (Rung 1)** does **not** beat the native periodic sweep **S0** (**J(S8) − J(S0) = −0.036 [−0.071, −0.005]**, falsification rule **K2 met**). Regret decomposition (**D1**) shows **72%** of `J(S6) − J(S8)` comes from future knowledge rather than emitter association (**9%**) or algorithm choice (**19%**). Synthetic checks (**E5**) confirm that S8 *does* exploit high-predictability forecasts (**J = 0.97–0.99** under a clairvoyant forecaster with Π = 7.5–13.8), proving the null result is not a harness or scheduler-logic bug.

| Metric | S0 (Native Sweep) | S8 v2 (Rung 1, Locked) | S6 (Beam-Search Oracle) |
| :--- | :---: | :---: | :---: |
| **Utility `J`** | `0.899 [0.878, 0.919]` | `0.864 [0.826, 0.897]` | `0.994 [0.988, 0.998]` |
| **Emitter POI** | `0.910 [0.875, 0.942]` | `0.894 [0.839, 0.941]` | `0.997 [0.991, 1.000]` |
| **Mean TTFI (s)** | `3.02 [2.43, 3.65]` | `4.08 [3.10, 5.23]` | `0.19 [0.06, 0.35]` |
| **Dwell Efficiency** | `0.65` | `0.88` | `19.33` |
| **Regret vs. S6** | `0.094 [0.074, 0.116]` | `0.130 [0.097, 0.169]` | `0.000` |

---

## Overview

### Problem Statement
A wideband Electronic Support Measures (ESM) receiver with a single narrowband channel ($K = 1$) must sequentially dwell across 36 frequency bands (500 MHz each, spanning 0–18 GHz). Fixed periodic sweeps (`S0`) achieve broad emitter coverage but ignore receiver retune costs and emitter arrival timing. Conversely, greedy rate-based schedulers (`S3`) maximize raw pulse counts by camping on a few busy bands—starving quieter, low-duty emitters.

### Motivation & Contribution
This repository implements a **strictly causal, intercept-only, pre-registered evaluation** for the I2CWN Track 1 study (*"Forecast the decision, not the arrival..."*). Rather than tuning schedulers against held-out data, the study:

1. **Audits TSRD v1.4.1** before writing forecaster code—establishing that `scan` and `stare` captures are independent realizations and locking a stare-only replay world.
2. **Enforces zero-leakage closed-loop replay** verified by structural checks and counterfactual world-perturbation tests.
3. **Pre-registers and SHA-256 locks** the experimental protocol, baselines (`S0`–`S7`), falsification rules (`K1`–`K5`), and the `S8` amendment *before* touching any test file.
4. **Honesty-first empirical reporting:** validates where calibrated timing forecasts work, where they fail, and why—separating future-knowledge regret, emitter-association regret, and forecaster limitations.

---

## Architecture

### Closed-Loop Replay & Evaluation Pipeline

```mermaid
flowchart LR
    subgraph World["StareWorld (TSRD v1.4.1 .h5)"]
        PDW["PDW Stream (ToA, Freq, ...)"]
        LBL["Private Emitter Labels (hidden)"]
    end

    subgraph Env["ReplayEnv (K = 1 or K = 2)"]
        RET["RetuneCost: ρ(b, b')"]
        WIN["Strict Window Filter [s, s+τ) × band"]
    end

    subgraph Policy["Causal Policy (S0–S5, S8)"]
        CTX["PolicyContext (public receiver state)"]
        OBS["Read-Only Observations"]
        LOG["InterceptLogger + ε-Probes"]
        FC["Forecaster Ladder (Rung 0/1/2)"]
        ACT["Action(band, start_s, tau_s, channel)"]
    end

    subgraph Eval["PostHocScorer (offline only)"]
        SC["De-duplicated POI, TTFI, Yield, J, ECE"]
    end

    PDW --> WIN
    RET --> WIN
    WIN --> OBS
    CTX --> Policy
    OBS --> LOG --> FC --> ACT --> Env
    LBL -.-> SC
    ENV_TRACE["Executed Dwell Transcript"] --> SC
```

### Key Isolation Boundary
* **Policy-facing objects** (`PolicyContext`, `Observations`) are read-only copies containing only pulses whose leading edge falls inside $[s, s+\tau)$ and within the tuned band. Ground-truth emitter IDs, true PRI periods, and future pulses are unreachable.
* **`PostHocScorer`** is the sole component permitted to read private emitter labels for computing POI, mean time to first intercept (TTFI), utility $J$, and calibration diagnostics. For $K=2$, per-channel observations stay independent while `PostHocScorer` de-duplicates pulses across channels.

---

## Working Principle

1. **Startup & Pre-Registration Verification** — Runners verify byte-exact SHA-256 locks for `docs/preregistration.md`, `docs/preregistration_amendment_s8.md`, and the frozen Rung 1 isotonic calibrator before executing evaluation passes.
2. **Receiver Action & Retune Accounting** — Each action specifies `(band, start_s, tau_s, channel)`. The first tune at $t = 0$ is free; subsequent tunes incur `base_s + per_band_s · |Δb|`. Any action starting before `free_time + retune_cost` raises `InfeasibleAction` (no silent delays).
3. **Forecasting & Calibration Ladder**
   * **Rung 0:** Classical renewal-comb hazard $\lambda_b(u \mid \mathcal{H}_t) \rightarrow P_b(s,\tau) = 1 - \exp(-\int \lambda_b)$.
   * **Rung 1 (Locked Primary):** Rung 0 + out-of-fold isotonic calibration (`cfd846eb…11b1`).
   * **Rung 2 (Challenger):** Gradient-boosted tree residual model (retained for ablation; persistence-only and timing-only trees achieve similar Brier scores, so Rung 1 ships as primary).
4. **Dwell Scoring & Selection (`S8 v2`, Locked)**
   $$G_b(s, \tau) = \frac{v_b(t) \cdot P_b(s, \tau) + \nu \cdot \mathbb{1}[\text{never visited}]}{\tau + \rho(b, b')}$$
   where $v_b(t) = 1 + \eta \cdot (t - L_b) / 2.15$ (unbounded staleness), $\eta = 5.0$, and $\nu = 1.0$.
5. **Balanced $\varepsilon$-Probe Logging** — Executes $\mu = (1 - \varepsilon)\mu_0 + \varepsilon\pi$ for $\varepsilon \in \{0\%, 2\%, 5\%, 100\%\}$, recording exact propensities for clipped IPW diagnostics and keeping nested sub-window labels separate from the executed-dwell binary audit set.
6. **Offline Scoring & Statistical Testing** — Evaluates $J = 1 - \text{latency}/30\text{ s}$ averaged over emitters, emitter-level POI, pulse yield, dwell efficiency, ECE vs. Monte Carlo null floor, and 10,000-resample paired bootstrap 95% CIs with Holm correction.

---

## Software and Implementation

### Repository Layout

```text
smart-radar-adaptive-scanning/
├── src/
│   └── radar_replay/
│       ├── actions.py          # Action(band, start_s, tau_s, channel), 250/500/1000 MHz, RetuneCost
│       ├── world.py            # StareWorld loader (.h5 -> seconds, private labels)
│       └── env.py              # ReplayEnv (K=1/2, strict timing), PostHocScorer
├── docs/
│   ├── preregistration.md                  # Byte-exact SHA-256 locked protocol
│   ├── preregistration.sha256
│   ├── preregistration_amendment_s8.md     # Locked S8 v2 amendment (Rung 1 primary)
│   ├── preregistration_amendment_s8.sha256
│   ├── e1_protocol.md                      # Held-out test protocol + config_162 rule
│   ├── e3_protocol.md                      # Coupling, retune sweep & LOO protocol
│   ├── e4_protocol.md                      # ε-probe & Theorem 1–2 protocol
│   └── e5_d1_protocol.md                   # Synthetic check & association-gap protocol
├── data/
│   └── splits/                 # Tracked SHA-256 split manifests (raw .h5 stays gitignored)
├── results/
│   ├── p0_metadata_audit.md    # TSRD v1.4.1 audit
│   ├── p0_report.md            # Gates 1–3 summary
│   ├── phase3.json             # Ladder, ablation, S8 v1/v2 dev metrics
│   ├── e1_test_manifest.json   # 30 held-out test scenes (SHA-256 per file)
│   ├── e1_headline.csv         # Headline E1 results
│   ├── e2_shuffle.csv          # Mechanism-isolate shuffle & Poisson controls
│   ├── e3_coupling.csv         # Coupling ablations, ρ sweep, LOO folds
│   ├── e4_calibration.csv      # ε-sweep, ECE vs. null floor, Theorems 1–2
│   ├── e5_synthetic.csv        # Synthetic periodic-emitter benchmark
│   └── d1_association_gap.csv  # Regret decomposition (S6−S7, S7−S4, S4−S8)
├── tests/
│   └── test_replay_harness.py  # Harness, leakage, boundary, K=1/2, E1–E5, D1 suites (182 tests)
├── requirements.txt            # Pinned numpy 2.2.6, h5py 3.16.0, huggingface_hub 1.33.0, pytest 9.2.0
├── pytest.ini
├── .gitattributes              # LF-only byte-exact locks for pre-registration files
├── .gitignore                  # Ignores data/tsrd_raw/ and raw .h5/.npz/.joblib artifacts
└── README.md
```

### Pre-Registration Hash Locks

| Artifact | SHA-256 |
| :--- | :--- |
| `docs/preregistration.md` | `44e8c81e51070b3a237046c039f7731f6aff8556846df3af771195b3115410b2` |
| `docs/preregistration_amendment_s8.md` | `5c682510ae7eddddf12ff0cd0e30c8a2985f3f3c1993b32acaa8388d7fb3b716` |
| `results/e1_test_manifest.json` | `8e89524d64dbc6b9bdf0eeea423e187f7c2d75314eeccbe3ad680e0eb9e753e4` |
| `SPLITS_INDEX.json` | `b52de0db…4b5a` |
| Rung 1 Isotonic Artifact | `cfd846eb…11b1` |

---

## Features and Capabilities

| Feature | Implementation | Status |
| :--- | :--- | :--- |
| **Closed-loop `ReplayEnv` ($K=1, 2$)** | `actions.py`, `world.py`, `env.py` | Verified (mutation-tested) |
| **Intercept-only counterfactual leakage audit** | `tests/test_replay_harness.py` | Verified (all causal arms pass) |
| **Baselines `S0`–`S7`** | S0 native, S1/S2 RR/random, S3 EWMA, S4/S4b UCB, S5a–c (u/c), S6 beam oracle, S7 assoc. oracle | Verified |
| **Balanced $\varepsilon$-probe logger & nested labels** | Censored silence, lower-bound partial, binary audit set | Verified |
| **Forecaster ladder (Rung 0 / 1 / 2)** | Renewal comb + isotonic (Rung 1 shipped) + GBDT challenger | Verified |
| **Scheduler `S8 v2`** | Unbounded staleness ($\eta=5.0$) + novelty ($\nu=1.0$) | Verified (locked) |
| **Predictability estimator $\hat{\Pi}$** | Pooled probe-only primary; raw IPW diagnostic | Verified |
| **Phase 5 figures, `paper_numbers.md`, `reproduce_all.py`** | Publication figures & automated lock checker | Planned / Next |

---

## Results and Verification

### Test Suite Status
* **`pytest`: 182 passed** (structural leakage, counterfactual world-perturbation, dwell-boundary `1e-12` tolerance, $K=1$/$K=2$ de-duplication, frozen-`S8` regression, `E1`–`E5`, and `D1` exact-identity tests).
* **Exact reproducibility:** Re-running `S8` at $\varepsilon=0\%$ in `E3` and `E4` matches `E1` across all 29 scenes with **max $|\Delta J| = 0.0$**.

### P0 Pre-Flight Gates (31 `train_stare` scenes, $\le$ 30 MiB)

| Gate | Criterion | Result | Status |
| :--- | :--- | :--- | :--- |
| **Gate 1** | Scan-to-stare replay fidelity $\ge 99\%$ | `0.00%` (independent realizations) | **FAIL** — Fallback locked: stare-only world, `S0` replayed |
| **Gate 2** | Oracle headroom `S6 − S0` | `ΔJ = +0.061` to `+0.093` (31/31 scenes improved) | **PASS** (primary rule: lower 95% CI of `ΔJ > 0`) |
| **Gate 3** | `S3` camping signature | 4–10× pulses, 94% dwell on 3 bands, TTFI 12–15 s slower | **PASS** (`S3` cautionary arm) |

### E1 — Held-Out Test Headline (29 non-empty `test_stare` scenes, 500 MHz, `D1`, $\rho=0.02\text{ s}$, $K=1$)

| Policy | POI | Yield | Mean TTFI (s) | Utility `J` | Dwell Eff. | Regret vs. S6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **S0** (native) | `0.910 [0.875, 0.942]` | 7,979 | `3.02 [2.43, 3.65]` | `0.899 [0.878, 0.919]` | 0.65 | `0.094 [0.074, 0.116]` |
| **S1** (round-robin) | `0.900 [0.869, 0.931]` | 5,450 | `3.23 [2.60, 3.87]` | `0.892 [0.871, 0.913]` | 0.66 | `0.102 [0.080, 0.124]` |
| **S2** (random) | `0.872 [0.831, 0.909]` | 4,806 | `4.42 [3.52, 5.43]` | `0.853 [0.819, 0.883]` | 0.65 | `0.141 [0.112, 0.175]` |
| **S3** (EWMA greedy) | `0.228 [0.159, 0.300]` | 59,605 | `16.53 [14.96, 18.01]` | `0.449 [0.400, 0.501]` | 0.15 | `0.545 [0.492, 0.595]` |
| **S4** (UCB) | `0.868 [0.821, 0.910]` | 23,638 | `3.35 [2.58, 4.24]` | `0.888 [0.859, 0.914]` | 0.60 | `0.106 [0.078, 0.136]` |
| **S4b** (ctx. bandit) | `0.436 [0.359, 0.521]` | 32,173 | `12.25 [10.39, 13.96]` | `0.592 [0.535, 0.654]` | 0.20 | `0.402 [0.342, 0.457]` |
| **S5c_u** (comb, unc.) | `0.912 [0.871, 0.948]` | 6,182 | `3.02 [2.38, 3.77]` | `0.899 [0.874, 0.921]` | 0.68 | `0.094 [0.072, 0.120]` |
| **S5c_c** (comb, coup.) | `0.902 [0.862, 0.937]` | 6,235 | `3.09 [2.44, 3.84]` | `0.897 [0.872, 0.919]` | 0.68 | `0.097 [0.074, 0.123]` |
| **S6** (beam oracle) | `0.997 [0.991, 1.000]` | 1,269 | `0.19 [0.06, 0.35]` | `0.994 [0.988, 0.998]` | 19.33 | `0.000` |
| **S7** (assoc. oracle) | `0.913 [0.873, 0.949]` | 7,787 | `2.99 [2.18, 3.91]` | `0.900 [0.870, 0.927]` | 0.68 | `0.094 [0.066, 0.125]` |
| **S8 v2 (Rung 1)** | `0.894 [0.839, 0.941]` | 11,739 | `4.08 [3.10, 5.23]` | `0.864 [0.826, 0.897]` | **0.88** | `0.130 [0.097, 0.169]` |
| **S8 v2 (Rung 2)** | `0.864 [0.810, 0.913]` | 19,878 | `5.07 [4.12, 6.16]` | `0.831 [0.795, 0.863]` | 0.70 | `0.163 [0.131, 0.200]` |

* **K1:** Not met (`S6 − S0 = +0.094 [+0.074, +0.116]`) — substantial oracle headroom exists.
* **K2:** Met (`S8 − S0 = −0.036 [−0.071, −0.005]`; Holm-adjusted `p = 0.128`) — S8 beats `S3` and `S4b` (`p = 0.0012`) and reaches higher dwell efficiency (`0.88` vs. `0.65`), but trails `S0` on `J` and `TTFI`.

### E2, E3, E4, E5 & D1 Summary

* **E2 (Mechanism Isolate, 21 dev scenes):** Rung 1 carries minimal timing lift ($\hat{\Pi} = 1.03$ train, $1.02$ val, $\Pi_{\text{label}} = 1.07$). `ΔJ` vs. `S0` is `−0.012 [−0.036, +0.015]` (true), `−0.027 [−0.040, −0.016]` (shuffled), and `−0.011 [−0.021, −0.0004]` (Poisson).
* **E3 (Coupling & Retune Sweep):** No `ρ*` crossing against `S0` in `[0, 0.1] s`. Break-even **`ρ* ≈ 0.072 s` vs. `S5c`** (at `ρ = 0.1 s`, `S8 − S5c = +0.075 [+0.039, +0.113]` where `S5c` collapses). **K4** met (ECE `0.069` vs. floor `0.011`). **K5** met across all 6 LOO folds (variance ratio `1.216` vs. `1.20` margin).
* **E4 (Calibration & $\varepsilon$-Probes, Theorems 1–2):** Probe-audit labeling (`C`, ~480 labels/fold) matches the frozen artifact's Brier (`0.099`) with no detectable scheduling cost (`ΔJ = +0.019 [−0.006, +0.046]` at $\varepsilon=5\%$). Native-schedule calibration (`A`) is worst (`ECE = 0.120`). Raw IPW has low ESS (2–5% of windows) and high variance; pooled probe-only $\hat{\Pi}$ stays stable near `1.0`.
* **E5 (Synthetic Periodic Combs, Theorem 3):** Locked Rung 1 still only reaches $\hat{\Pi} = 1.27\text{–}1.36$. Feeding the *unchanged* `S8` scheduler a clairvoyant forecaster ($\Pi = 7.5\text{–}13.8$) yields **`J = 0.97–0.99`** (`+0.24` to `+0.38` above `S0`), verifying the harness and scheduler logic.
* **D1 (Association Gap, 29 test scenes):** Exact decomposition of `J(S6) − J(S8) = 0.130 [0.097, 0.169]`:

| Component | Mean [95% CI] | Share of Total Regret |
| :--- | :---: | :---: |
| **Future knowledge (`S6 − S7`)** | `0.094 [0.066, 0.125]` | **72% `[58, 87]`** |
| **Association (`S7 − S4`)** | `0.012 [−0.012, 0.037]` | **9% `[−9, 30]`** |
| **Algorithm (`S4 − S8`)** | `0.024 [0.002, 0.045]` | **19% `[2, 31]`** |

---

## Quick Start

### Prerequisites
* Python 3.x
* Hugging Face account with accepted terms for the gated TSRD v1.4.1 repository (only needed if re-downloading raw `.h5` captures)

### Installation

```bash
git clone https://github.com/Saumiyav01/smart-radar-adaptive-scanning.git
cd smart-radar-adaptive-scanning
python -m pip install -r requirements.txt
```

### Verify Locks & Run Tests

```bash
# Run full unit, leakage, boundary, and regression test suite (182 tests)
pytest

# Verify SHA-256 lock of the pre-registration and S8 amendment
python -c "
import hashlib, pathlib
for md, sha in [
    ('docs/preregistration.md', 'docs/preregistration.sha256'),
    ('docs/preregistration_amendment_s8.md', 'docs/preregistration_amendment_s8.sha256'),
]:
    actual = hashlib.sha256(pathlib.Path(md).read_bytes()).hexdigest()
    expected = pathlib.Path(sha).read_text().strip().split()[0]
    assert actual == expected, f'Mismatch on {md}: {actual} != {expected}'
    print('OK:', md, actual)
"
```

---

## Engineering Decisions

| Challenge | Decision & Rationale |
| :--- | :--- |
| **Scan vs. stare mismatch (Gate 1)** | TSRD `scan` and `stare` files are independent realizations (0.00% exact pulse match; 0 boundary/band-edge issues). Switched to a stare-only replay world with `S0` replayed on it. |
| **Rung 2 persistence confounding** | GBDT residual trees beat Rung 1 on Brier (`0.04717` vs `0.10105`), but persistence-only (`0.05237`) and timing-only (`0.05259`) trees scored nearly identically. Shipped **Rung 1** as primary to keep timing claims cleanly attributable. |
| **`S8 v1` band camping** | Capping $v_b(t)$ at $2\times$ yielded `top-3 share = 0.846` and `J = 0.594` on validation. Amended to unbounded staleness ($\eta=5.0$) + novelty bonus ($\nu=1.0$), cutting top-3 share to `0.276` before any test-split access. |
| **IPW estimator variance** | Per-scene raw IPW concentrated weights in a few windows (ESS 2–5%, means of 45–117 vs. reference ~1.1). Locked pooled probe-only $\hat{\Pi}$ as primary and retained IPW as a variance diagnostic. |
| **Byte-exact SHA-256 locking** | Pinned LF-only handling in `.gitattributes` (`-text`) so `core.autocrlf=true` on Windows never alters committed vs. working-copy hashes. |
| **Empty test capture (`config_162`)** | One sampled test scene contained 0 pulses and 0 emitters. Added an explicit empty-scene exclusion rule in `docs/e1_protocol.md` and re-ran cleanly on the 29 non-empty scenes. |

---

## Limitations and Disclosures

* **Small-scene cap:** All development and held-out test scenes are $\le 30\text{ MiB}$. Larger dense captures (30–100+ MiB) were not evaluated.
* **Paper-defined design axes:** TSRD v1.4.1 natively exposes only 500 MHz bands (`bandwith_mhz`), 36 fixed centres, and `{0.05 s, 0.1 s}` dwells with no retune field. Channelizations (250/1000 MHz), dwell sets (`D2`, `D3`), and retune cost $\rho(b, b')$ are explicit modelling choices.
* **Forecaster limitation (`E5`):** Rung 1 relies only on gaps between its own intercepted pulses and yields $\hat{\Pi} \approx 1.27\text{–}1.36$ even on synthetic periodic combs. Thus, $\hat{\Pi} \approx 1$ on TSRD reflects what this forecaster extracts under sparse sampling, not proof that TSRD lacks timing structure.
* **Calibrator dependence (`E3`):** Cross-width LOO folds (`loco_w500`: `−0.003`) performed closer to `S0` than the primary calibrator (`−0.036`), showing sensitivity to the calibration log pool.
* **No raw data in git:** Raw TSRD `.h5` files are excluded via `.gitignore` due to dataset gating and size.

---

## Roadmap

| Phase / Item | Status | Next Step |
| :--- | :---: | :--- |
| **Phase 1: P0 Audit, `ReplayEnv` & Gates 1–3** | Completed | Locked (`91c0985`) |
| **Phase 2: Splits, Baselines `S0`–`S7` & Pre-registration** | Completed | Locked (`72f2fd5`) |
| **Phase 3: Logger, Forecaster Ladder, `S8 v2` Amendment** | Completed | Locked (`4232da7`) |
| **Phase 4: `E2`, `E1`, `E3`, `E4`, `E5` & `D1`** | Completed | Pushed (`a7ecace`) |
| **Phase 5: 4 Publication Figures, `paper_numbers.md`, `reproduce_all.py`** | Planned | Generate PDF/PNG figures and finalize paper artifacts |

---

## References

* **TSRD v1.4.1:** Alan Turing Institute, *Turing Synthetic Radar Dataset* (`alan-turing-institute/turing-synthetic-radar-dataset`), pinned revision `112dd8866f5dff5b015438c26227f7fe152e54d1`.
* **Core dependencies:** NumPy (`2.2.6`), h5py (`3.16.0`), huggingface_hub (`1.33.0`), scikit-learn, pytest (`9.2.0`).
* **Protocol documents:** [`docs/preregistration.md`](docs/preregistration.md) and [`docs/preregistration_amendment_s8.md`](docs/preregistration_amendment_s8.md).