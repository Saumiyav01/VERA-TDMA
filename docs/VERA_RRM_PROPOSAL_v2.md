# VERA\_RRM\_PROPOSAL\_v2

Dec 16, 2026 · @sam

This proposal replaces the v1 roadmap. It keeps the fail-closed core, swaps the v1 RRM model for one that is 16x smaller at 6 GHz and 8.8x smaller at 5 GHz, and cuts the plan to three milestones. The review was checked against the code at commit `411e12a` and against new measurements rather than accepted as written. It was right about CP-SAT scaling, the RRM objective's units and Phase 1 ordering. It was wrong on three points: that determinism depends on the hash seed, that the churn term needs an elaborate linearization, and that tri-band radios have 150 to 200 options. Its claim that Co-TDMA needs backhaul time sync is not supported by the source, though Co-RTWT does depend on TSF timing. A second review round is answered in Part 1b; the document was revised in place.

## Part 1: Review findings and their resolution

New measurements for this table are from the same 4 vCPU container as v1, Python 3.13 and OR-Tools CP-SAT, all seeded.

| Review finding | Verdict | What was checked | Resolution in v2 |
| --- | --- | --- | --- |
| CP-SAT pairwise model explodes for RRM | Accepted | Spike, 100 radios, US 6 GHz, 115 options each, 1,589 pruned edges: the v1 model needs 1,533,385 auxiliary Booleans, takes 14.8 s to build, and found no solution in 30 s | Subchannel-occupancy model (section 2): 93,751 auxiliaries, built in 1.0 s. CP-SAT becomes an improver with a stated gap, never the RRM exact engine |
| CP-SAT did not prove N = 500 very dense optimal; v1 buried it | Accepted | Same v1 data: 89 slots against a bound of 83 after 60 s | Stated in section 2; every TDMA and RRM gate reports a gap, not optimality |
| 104/108 at the lower bound reflects an easy generator | Partly accepted | Re-ran on a fourth family (long corridors, 18 instances): still 18/18 at the bound. Our four unit-disk families all hit the bound. That fits the closed-neighbourhood bound being tight on unit-disk Distance-2 graphs, but it is not proven | Accepted for TDMA. The hard families in v2 are non-disk RF graphs (shadowing, floors, unequal EIRP), which need the verifier decoupling in Milestone 1 |
| "Kempe never helps" is not supported | Accepted | On the 4 gap instances, Kempe found one improvement v1 missed: `office_clustered` N = 100 seed 3, 52 to 51 slots, which equals the CP-SAT optimum | v1 was wrong to say Kempe accepted nothing in general. v2 keeps Kempe, adds stop-at-bound, a deadline and O(Δ) delta checks, and re-benchmarks it before any rewrite |
| 35,000 swaps is inflated by trivial single-node swaps | Accepted | Non-trivial components on the 4 gap instances were 67%, 97%, 89% and 88% of attempts. The "order of magnitude smaller" claim does not hold there | Report both counts. Note that a single-node swap can still enable an elimination, so it is not useless by definition |
| Exact geometry fix incomplete; band must be specified | Partly accepted | The current band is relative (1e-9 of the squared range), not 1e-9 m, and decisions inside it are already exact. The real defect is float parsing of the input | Decimal in, `Fraction` decisions with no band in both scheduler and verifier (separate code); KD-tree radius R·(1 + 1e-6) is a candidate filter only. Manifest hashes the normalized decimal string |
| Three-way cross-check does not fix common-mode error | Partly accepted | Correct | v2 states the split: Decimal input fixes common-mode float error; the three-way check catches divergence between code paths |
| `natural_sort_key` locale and `PYTHONHASHSEED` cause cross-OS drift | Rejected | `natural_sort_key` is a regex plus `int`, with no locale. The CLI produced identical schedule hashes under `PYTHONHASHSEED` 0 to 4 on three inputs | No change to natural\_sort\_key. Today's code sorts before every tie-break; integer indexing keeps it that way, a CI test feeds IDs in two insertion orders and expects identical hashes, and CI pins the seed as a guard |
| Pin OR-Tools; compare CP-SAT by objective, not hash | Partly accepted | Reasonable | Lockfile pins OR-Tools; the cross-OS hash job runs the heuristic path only |
| RRM objective has no common units | Accepted | Correct: v1 mixed linear power, MHz and a unitless churn count | All terms in 20 MHz-equivalent airtime, integer-scaled by 1,000; width reward on log₂(width / 20) |
| Non-negative coefficients needed for the z linearization | Accepted | Correct, and true by construction (w ≥ 0) | Asserted in `rrm/objective.py` |
| Churn indicator needs an extra linearization | Partly accepted | Not needed: with exactly one option per radio, churn is 1 − x(v, o\_live), already linear | Stated in section 2; no extra variables. If the live option has left A(v) through DFS or AFC, the term is the constant λ(v) |
| Co-TDMA needs sub-microsecond backhaul sync (TSN) | Rejected | The 802.11bn tutorial describes timing carried over the air by the sharing AP's MU-RTS TXS trigger; no backhaul sync is described. It does describe two-AP agreements and a shared primary 20 MHz | Planner proposes two-AP agreements on the same primary 20 MHz; firmware decides use per TXOP. Co-RTWT schedules are TSF-based, so its proposals check the pair's clock domain (Part 1b) |
| Width-dependent CCA, puncturing, AFC expiry, duty cycle, client asymmetry, fairness | Accepted | Correct gaps | All modelled in section 2; secondary channels use the −72 dBm signal-detect threshold |
| "Tri-band radio has 150 to 200 options" | Accepted | Each band is a separate radio with its own option set: 3 (2.4 GHz, 20 MHz), 45 (US 5 GHz), 115 (US 6 GHz, block options) | Model per band; only co-located radios couple across bands |
| Defer CSR, KD-tree, Rust, OTel, Playwright, `mutmut`, benchmark gate | Partly accepted | The 2 s gate at N = 500 does not need CSR or the KD-tree. But the RRM solvers need weighted adjacency arrays anyway, and the repo already has hand-written verifier mutation tests (`tests/test_mutation.py`) | CSR moves to Milestone 2 with RRM; KD-tree only for path-loss pruning; the rest become contingencies |

One finding neither v1 nor the review raised: `eliminate_classes` and `kempe_refine` call the coordinate-based `verify_schedule` on every candidate. That ties the optimizers to Euclidean disk geometry, so today they cannot run on an RSSI graph at all. Decoupling them behind a conflict-model interface is the first architectural step for RRM.

### Part 1b: Second review round

The second review was checked the same way; this document was revised in place to match. Its most important point was right: the primary-hit term used a stale width. Its proposed replacement is still nonlinear, so v2 uses a different exact form.

| Review finding | Verdict | What was checked | Resolution |
| --- | --- | --- | --- |
| Stale width Ŵ(v) makes reported gains artefacts | Accepted | Correct. The proposed fix (width indicators w(v,b) times π(v,s) times y(u,s)) is still a product of variables, not linear | Exact form in section 2.4: one Boolean h(u→v) per directed edge for a primary hit and one integer m(u→v) for its cost. Measured at 100 radios, 6 GHz: 100,107 auxiliaries, 2.7 s to build, a feasible plan within 30 s on one worker |
| 1-worker 6 GHz run 4.8% worse than its warm start | Accepted | Cause found: the spike hinted only the chosen option per radio, so CP-SAT had to complete a partial hint. `repair_hint` did not change it. With a complete hint (every x, y and z) one worker returns exactly the heuristic's value | Product path always passes complete hints. Note: the −4.8% row was the full model, not neighbourhood search, which was already the one-worker product path |
| Neighbourhood rows lack absolute numbers | Accepted | 30 s wall time each: 28 CP-SAT calls (6 GHz, 100 radios), 70 calls (5 GHz, 100), 30 calls (6 GHz, 250) | Added to the spike table in 2.5 |
| "16x smaller" is only true at 6 GHz | Partly accepted | v1-style model at 5 GHz: 1,718 edges × 221 overlapping option pairs = 379,678 auxiliaries, against 42,950: 8.8x, not 5.5x | Headline now says 16x at 6 GHz, 8.8x at 5 GHz |
| Secondary hits block the whole width without puncturing | Accepted | Partly right. A non-puncturing AP falls back to the widest clear block containing its primary, so the loss is between one subchannel and the whole width, not always the whole width | Verifier computes this fallback exactly per radio capability; CP-SAT uses a conservative surrogate; every reported cost and gain is the verifier's (2.3, 2.4) |
| π(v,s) looks like an independent variable | Partly accepted | Fair on wording; the spike already derived it from x | Defined as a linear expression of x in 2.4 |
| Co-TDMA agreements need a shared clock for availability windows | Partly accepted | The 11bn tutorial describes no availability window for Co-TDMA. Co-RTWT, also in 11bn, schedules service periods in TSF time | Planner records each pair's clock domain and checks TSF-offset exchange before proposing Co-RTWT; Co-TDMA proposals do not depend on it (2.6) |
| Coordinates with more than 12 significant digits break the KD-tree filter | Rejected | Float rounding error for any coordinate within 10⁷ m (the existing plausibility limit) is about 10⁻⁹ m, against a 0.5 mm candidate margin at 500 m. Every in-range pair is found; decisions use the full Decimal value | No rounding of inputs. A property test checks the filter against brute force on high-precision coordinates |
| Set iteration order could still leak in | Accepted | No current path builds a list or dict from a set of strings without sorting first | Rule and CI test added (2.1, Milestone 1) |
| Live option removed by DFS or AFC breaks the churn term | Accepted | Correct edge case | Churn becomes the constant λ(v) (2.4) |
| Ramp uncalibrated; isolation table and fairness underspecified; determinism wording; unit-disk claim too strong | Accepted | Correct | Ramp calibration in Milestone 2; isolation schema and fairness defined in 2.4; wording fixed in section 1 and Part 1 |

## 1. System vision and core value proposition

VERA is a planner that never pushes a plan it cannot independently check. It covers two modes on one core: TDMA slot schedules for static radio meshes (shipping today) and fixed-channel Wi-Fi RRM plans for enterprise APs (proposed). In both, the output is either a verified plan with a stated quality bound, or the plan already running.

The core value is the contract, not any one algorithm:

1. **Same inputs, same plan, same hash** on the heuristic path, on Linux and Windows. CP-SAT results are deterministic on a fixed OR-Tools build and platform; across platforms they are compared by objective value, and the manifest records the OR-Tools version and platform.
2. **Verify before publish.** A separate verifier recomputes every conflict, or every interference cost, from raw inputs with different code from the scheduler. A plan that fails, or that beats a proven lower bound (which can only mean a bug), is withheld.
3. **The live plan is the fallback.** In RRM mode a new plan is published only if it verifies, respects every DFS, AFC and hardware rule, and beats the live plan by a configured minimum gain.
4. **Every number carries its quality.** TDMA reports K against a proven lower bound. RRM reports the cost against the heuristic baseline and any bound CP-SAT proves, and never says "optimal" for weighted costs. It says "optimal for the configured weights" only when CP-SAT proves it.

What VERA is not: an OFDMA RU scheduler (that is a per-AP packing problem inside the MAC), a replacement for the chipset's per-TXOP decisions, or a Wi-Fi 7 Multi-AP feature. Coordinated TDMA and spatial reuse are 802.11bn (Wi-Fi 8) features.

## 2. Audit resolutions and mathematical formulation

The TDMA core needs targeted fixes, not a rewrite; the RRM mode needs a different model from v1, a heuristic-first solver, and CP-SAT used where spectrum is scarce.

### 2.1 Exact geometry and determinism (TDMA)

- **Input:** coordinates parsed with `json.load(parse_float=Decimal)`; each node keeps x and y as `Fraction(Decimal)` beside the float.
- **Decision:** inclusive or strict range is decided on (Δx)² + (Δy)² against R² in `Fraction`, with no band. Floats are only used to find candidates: a KD-tree query at radius R·(1 + 1e-6), far wider than any float error at these scales, and the v1 prototype reproduced the existing edge sets exactly at N = 250 to 2000.
- **Independence:** scheduler (`core/geometry.py`) and verifier (`verify/geometry_exact.py`) implement the same rule in separate code; the verifier uses integer arithmetic on scaled decimals. Decimal input fixes common-mode float error; the three-way set check (verifier, `nx.power`, scheduler edges, compared as sorted integer index pairs) catches path divergence. Both are needed.
- **Indexing:** node IDs map to 0..n−1 in `natural_sort_key` order, which is already locale-free. No set of strings is iterated to build a list or dict; every such conversion goes through the integer index and sorted().
- **Hashes:** a run manifest hashes the normalized decimal strings of every coordinate, the resolved config, the package version and git SHA, and the OR-Tools version when CP-SAT ran. Python's `hash()` is never used.
- **Budgets:** iteration and search-node budgets decide results; wall-clock limits only stop a runaway job and mark the result `BUDGET_STOP`, which is excluded from hash comparison.

### 2.2 TDMA solver pipeline

1. Bucket-queue DSATUR with today's tie-breaks (same colouring and hash on the 300-topology equivalence set).
2. Class elimination with the deadline checked inside `_reassign_class` (one call ran 8.3 s unchecked in v1).
3. Kempe refinement, kept: it found the one improvement on `office_clustered` that class elimination missed. It now stops when K equals the lower bound, checks validity with an O(Δ) delta over the swapped component (`core/delta.py`, shared with RRM moves), and verifies once at the gate.
4. Optional CP-SAT backend for proofs. Measured in v1: optimal on every gap instance up to N = 250 within 7 s, but 89 against a bound of 83 after 60 s on N = 500 very dense. Reported as a gap when not proven.
5. Sanity tripwire: K below the proven lower bound withholds the plan. A Hypothesis test checks both bounds against brute-force χ on random graphs up to 10 nodes.

### 2.3 RRM interference model

Each AP contributes one radio per band. Directed weight a(u→v) is the fraction of v's airtime lost when u transmits on spectrum v uses:

- **Received power:** R(u→v) from AP neighbour reports when available, otherwise log-distance path loss with per-floor and per-wall losses; stored as integer quarter-dB, so thresholds are exact integer tests.
- **Threshold by role:** if u lands on v's primary 20 MHz, v defers at the signal-detect threshold for u's PPDU width (−82 dBm at 20 MHz, commonly cited as rising 3 dB per doubling). On v's secondary channels the 802.11ac/ax signal-detect threshold is −72 dBm and energy detect −62 dBm ([Extreme Networks](https://www.extremenetworks.com/resources/blogs/can-40-mhz-and-80-mhz-channels-co-exist-in-a-wi-fi-6e-world)). Below each threshold the loss follows a piecewise-linear ramp that `benchmarks/calibrate_ramp.py` fits to an analytic 802.11ax deferral and MCS model; it reaches zero 17 dB below the primary and 21 dB below the secondary threshold. Comparison with chipset data or an ns-3 run is still open. What a secondary hit costs depends on the radio: one that can puncture loses only the hit subchannel; one that cannot falls back to the widest clear block containing its primary, so on an 80 MHz channel a hit on the secondary 20 costs three subchannels and a hit on the secondary 40 costs two.
- **Clients:** a(u→v) uses the larger of u's power at AP v and at v's cell-edge client cluster, from client reports or the model. This replaces the Distance-2 witness with a weighted victim.
- **Load:** a(u→v) is multiplied by u's duty cycle d(u), default 1.0 (worst case).
- **Pruning:** pairs with a(u→v) + a(v→u) below 0.02 are dropped (spike: 1,589 edges kept at N = 100).

### 2.4 Normalized fixed-K objective

All terms are in **20 MHz-equivalent airtime**: one 20 MHz subchannel busy for the whole planning epoch is 1 unit. Let y(v,s) mean radio v occupies 20 MHz subchannel s, and π(v,s) mean s is v's primary. Then:

```latex
\begin{aligned}
J ={}& \sum_{u \to v} \Big( a^{\mathrm{pri}}_{u\to v}\, m_{u\to v} + a^{\mathrm{sec}}_{u\to v}\, \ell_{u\to v} \Big) \;-\; \sum_{v} \sum_{o \in A(v)} \beta_b \log_2\!\frac{\mathrm{bw}(o)}{20}\, x_{v,o} \;+\; \sum_{v} \lambda_v \big(1 - x_{v,o_v^{\mathrm{live}}}\big) \\
& y_{v,s} = \sum_{o \ni s} x_{v,o}, \qquad \pi_{v,s} = \sum_{o:\,\mathrm{pri}(o) = s} x_{v,o}, \qquad W_v = \sum_{o} |S(o)|\, x_{v,o} \\
& h_{u\to v} \ge y_{u,s} + \pi_{v,s} - 1 \;\; \forall s, \qquad m_{u\to v} \ge W_v - W_{\max}\,(1 - h_{u\to v}), \qquad m_{u\to v} \ge 0 \\
& z_{uv,s} \ge y_{u,s} + y_{v,s} - 1 \;\; \forall s
\end{aligned}
```

- **Derived, not free.** y, π and W are linear expressions of x, so they can never disagree with the option chosen. The only variables are x, h, m, z and the secondary-hit helpers.
- **Primary hits are exact.** Because aᵖʳⁱ ≥ 0 and J is minimized, h(u→v) is 1 exactly when u occupies v's primary, and m(u→v) then equals v's full width W(v). This replaces the stale Ŵ(v) of the first v2 draft. Measured at 100 radios in 6 GHz: 100,107 auxiliaries, 2.7 s to build.
- **Secondary hits depend on the radio.** For a radio that can puncture, ℓ(u→v) = Σ z(uv,s) − h(u→v), one subchannel per hit, exact. For a radio that cannot, ℓ(u→v) ≥ (W(v) − 1)·\[any secondary hit\], linearized like m. That is the secondary-20 worst case, so it overestimates hits further out.
- **Solver surrogate, verifier truth.** `rrm_verifier` recomputes each radio's exact loss from raw inputs, including the fallback-block rule. The gate compares the verifier's costs for the new and live plans, and every reported cost and gain is the verifier's. A surrogate can make a solver cautious, but it cannot inflate a reported gain.
- **Width reward** uses log₂ of the number of active (unpunctured) 20 MHz subchannels: 0 for 20 MHz, 4 for 320 MHz, 1.585 for 80 MHz with one punctured. Puncturing therefore only pays where it avoids interference. β is per band, in airtime units per doubling: in 6 GHz low-power indoor the limit is a power spectral density, so a wider channel keeps its per-subchannel power; in 5 GHz a fixed EIRP spreads thinner. Defaults ship with a sensitivity sweep.
- **Churn** is λ(v)·(1 − x(v, live option)) while the live option is in A(v). If DFS or AFC removed it, the term is the constant λ(v). λ(v) = live width × disruption time / epoch length, where disruption is client re-association plus a 60 s channel availability check when moving onto a DFS channel not recently cleared.
- **Fairness (optional):** J(v) = Σᵤ (aᵖʳⁱ·m(u→v) + aˢᵉᶜ·ℓ(u→v)), the airtime radio v loses. Setting L\_max adds the linear constraint J(v) ≤ L\_max in the same units; the default is off.
- **Hysteresis** at the gate: publish only if J(new) ≤ J(live) − max(Δ\_abs, ρ·J(live)), both computed by the verifier.
- **Integers:** every coefficient is scaled by 1,000 and rounded; coefficients on h, m, z and ℓ are non-negative by construction and asserted.

**Constraints.** One option per radio from A(v): region table ∩ band ∩ not in DFS non-occupancy (30 minutes after a radar hit) ∩ 6 GHz rules (standard power only in U-NII-5 and U-NII-7, only with an unexpired AFC grant and EIRP within it; otherwise low-power indoor). An expiring grant removes options at its expiry time and triggers the repair path. Options are aligned bonding blocks with an explicit primary 20 MHz; puncturing patterns come from an 802.11be data table and never include the primary. For radios v and w on one chassis, x(v,o) + x(w,p) ≤ 1 for every option pair that `rrm/data/isolation_<sku>.yaml` forbids (minimum gap per band pair); a power-backoff entry instead caps EIRP for that pair. The table is a partner input, with a synthetic default for tests.

### 2.5 Hybrid solver and the CP-SAT spike

The v1 model had one auxiliary per overlapping option pair per edge; the v2 model puts them on edges and 20 MHz subchannels. Spike on a synthetic four-floor office (log-distance, 4 dB shadowing, 16 dB per floor, EIRP 17 to 23 dBm, duty 0.2 to 0.8), fixed seed, 30 s wall time per row. Gains used a placeholder v1-style weighting, so read sizes and relative results, not absolute costs. Product-path rows are single-worker and deterministic; four-worker rows are exploratory only.

| Case (100 radios unless noted) | Path | Auxiliary Booleans | CP-SAT calls | Result vs heuristic |
| --- | --- | --- | --- | --- |
| 6 GHz, v1 pairwise model | Exploratory, 4 workers | 1,533,385 (14.8 s to build) | 1 | No solution found |
| 6 GHz, subchannel model | Exploratory, 4 workers | 93,751 (1.0 s to build) | 1 | +8.1%, no useful bound |
| 6 GHz, subchannel model, complete hint | Product, 1 worker | 93,751 | 1 | 0% (returns the warm start) |
| 6 GHz, subchannel model, partial hint (first spike) | 1 worker | 93,751 | 1 | −4.8%: hint completion, fixed by complete hints |
| 6 GHz, neighbourhood search, 12 radios per call | Product, 1 worker | per call | 28 | +0.4% |
| 6 GHz, 250 radios, neighbourhood search | Product, 1 worker | per call | 30 | +1.4% |
| 6 GHz, exact primary-hit model (2.4) | Product, 1 worker | 100,107 (2.7 s to build) | 1 | Feasible; different objective, not comparable |
| 5 GHz (45 options), v1 pairwise model | Counted, not built | 379,678 | – | – |
| 5 GHz, subchannel model | Exploratory, 4 workers | 42,950 | 1 | +51% |
| 5 GHz, neighbourhood search | Product, 1 worker | per call | 70 | +67% |

On the product path the evidence splits by band. At 5 GHz (and, by the same scarcity, 2.4 GHz), single-worker neighbourhood search adds 67% to the greedy start, so it stays. At 6 GHz it adds 0.4 to 1.4% and the full model adds nothing, so 6 GHz runs the heuristic with neighbourhood search as an optional extra. No configuration gives a useful bound at 100 radios. The solver is therefore: weighted DSATUR start, then best-response and tabu moves on a γ(v, option) table with `core/delta.py` updates, then deterministic single-worker CP-SAT neighbourhood rounds within an iteration budget, then one verification at the gate. Full-model CP-SAT is only for instances under about 30 radios per band. Milestone 2 repeats this spike with the exact model and real weights before the numbers are quoted anywhere.

### 2.6 802.11bn Co-TDMA and Co-SR mapping

Wi-Fi 7 (802.11be) has no standardized Multi-AP coordination. In the 802.11bn drafts as described in the [MAPC tutorial](https://arxiv.org/pdf/2606.13759), coordination runs under negotiated agreements between two APs that share a primary 20 MHz channel. A sharing AP that wins a TXOP decides per TXOP whether to share it, and passes time to the coordinated AP with MU-RTS TXS triggers sent over the air. The planner's job is therefore the static part, per planning epoch:

- **Co-TDMA candidates:** pairs on the same primary whose a(u→v) or a(v→u) is above the primary threshold. They cannot transmit together, but can share TXOPs instead of contending.
- **Co-SR candidates:** pairs above the threshold whose clients would still meet their target SINR if both cut transmit power by a step the planner chooses.
- **Selection:** choose agreements by recoverable airtime, subject to any per-AP agreement limit (an open question for the drafts and for chipsets). Per-TXOP decisions stay in firmware. Clock domain: the tutorial carries Co-TDMA time allocation over the air and describes no shared-clock requirement for it. Co-RTWT, also in 11bn, schedules service periods in each AP's TSF, so the planner records each pair's clock domain and proposes Co-RTWT only where the pair can exchange TSF offsets. Confirming this against the draft text is an open item.

## 3. Target architecture and module specifications

One core (indexed graphs, delta checks, gate, manifest) serves two domain packages, and the verifier never imports a solver. The current modules move rather than disappear, so the existing 163 tests keep running throughout.

```
src/vera_tdma/
  core/
    ids.py              # IDs to 0..n-1 in natural order; reverse map
    indexed_graph.py    # CSR indptr/indices (+ int weights) built from edge lists
    delta.py            # O(deg) validity and cost deltas for a recolour or swap
    manifest.py         # canonical run manifest + SHA-256
    gate.py             # PUBLISHED / PUBLISHED_BASELINE / WITHHELD, tripwires
    budget.py           # iteration budgets; wall clock only as BUDGET_STOP
  io/loaders.py         # one loader: Decimal coordinates, RSSI matrices, site files
  tdma/
    geometry.py         # KD-tree candidates + Fraction decisions
    conflict.py         # Distance-2 graph (was conflict_graph.py)
    dsatur.py  class_elimination.py  kempe.py  exact_backtrack.py  cpsat.py
    bounds.py
  rrm/
    model.py            # Radio, Band, ChannelOption, AfcGrant, SitePlan
    channels.py         # region tables, bonding blocks, puncturing patterns
    data/channels_us.yaml
    data/isolation_<sku>.yaml   # per-SKU band-pair limits (partner input)
    interference.py     # quarter-dB RSSI, role thresholds, client victims, pruning
    objective.py        # integer-scaled J, manifest of scales and weights
    solvers/heuristic.py  solvers/tabu.py  solvers/cpsat_lns.py
    mapc.py             # Co-TDMA / Co-SR agreement proposals
  verify/
    geometry_exact.py   # integer geometry on scaled decimals (no floats)
    tdma_verifier.py    # was verification.py
    rrm_verifier.py     # recomputes J and every regulatory rule from raw inputs
  report.py  cli.py     # thin: parse args, call pipeline, print
```

### Typed schemas

```python
@dataclass(frozen=True)
class ChannelOption:
    band: Literal["2g4", "5g", "6g"]
    width_mhz: Literal[20, 40, 80, 160, 320]
    subchannels: frozenset[int]          # 20 MHz indices occupied
    primary: int                         # must be in subchannels
    punctured: frozenset[int] = frozenset()
    dfs: bool = False
    power_mode: Literal["LPI", "SP", "NA"] = "NA"

@dataclass(frozen=True)
class AfcGrant:
    subchannels: frozenset[int]
    max_eirp_qdbm: int                   # quarter-dBm, integer
    expires_at: datetime

@dataclass(frozen=True)
class Radio:
    radio_id: str
    ap_id: str                           # chassis, for co-location rules
    band: Literal["2g4", "5g", "6g"]
    eirp_qdbm: int
    duty_cycle_milli: int = 1000
    live_option: ChannelOption | None = None
    afc: tuple[AfcGrant, ...] = ()

@dataclass(frozen=True)
class PlanResult:
    status: Literal["PUBLISHED", "PUBLISHED_BASELINE", "WITHHELD"]
    assignment: Mapping[str, ChannelOption]
    cost_milli: int
    live_cost_milli: int | None
    heuristic_cost_milli: int
    proven_bound_milli: int | None       # only when CP-SAT proves one
    manifest_sha256: str
    violations: tuple[Violation, ...]
```

### Verifier and publication gate

- `verify/` imports only `io`, `core.ids` and the standard library; a test enforces that import rule.
- Solvers check moves with `core/delta.py` and never call a verifier inside a loop.
- `core/gate.py` runs once per candidate: verifier pass, no tripwire (K below bound, cost below proven bound), every regulatory and chassis rule, and the hysteresis margin against the live plan. A failure publishes the baseline (verified DSATUR in TDMA, the live plan in RRM) or withholds when the baseline itself fails, which is today's contract.
- `kempe.py` and `class_elimination.py` take a `ConflictModel` protocol (`neighbors(v)`, `is_valid_move(...)`) instead of coordinates. That is what lets TDMA optimizers run on RSSI-threshold graphs for the hard benchmark families.

## 4. Three-milestone implementation plan and acceptance gates

Each milestone ends with something you can run and show; a milestone is done only when every gate passes in CI on Linux and Windows.

### Milestone 1: correct, fast, decoupled TDMA core

**Demo:** `vera-tdma --input` on 500 nodes in under 2 s with a manifest hash that is identical on both operating systems.

| Deliverable | Files | Pass/fail gate |
| --- | --- | --- |
| Exact geometry | `io/loaders.py`, `tdma/geometry.py`, `verify/geometry_exact.py` | (0.1, 0)–(300.1, 400) linked when inclusive, not when strict, by scheduler and verifier; three-way set check passes on 300 random topologies |
| Kempe and class-elimination hardening | `tdma/kempe.py`, `tdma/class_elimination.py`, `core/delta.py`, `core/budget.py` | Kempe at N = 1000 returns within its budget + 5%; stops immediately when K equals the bound; still finds 52 → 51 on `office_clustered` N = 100 seed 3 |
| Conflict-model decoupling | `ConflictModel` protocol in `core/indexed_graph.py` | Optimizers run with no coordinates; an import-rule test proves `verify/` imports no solver |
| Manifest and tripwires | `core/manifest.py`, `core/gate.py` | Changing range or inclusive policy changes the hash; a stub verifier that accepts K < bound yields `WITHHELD` |
| CP-SAT TDMA backend (optional extra) | `tdma/cpsat.py`, `pyproject.toml` extra `[cpsat]` | Proves the optimum on the 4 seeded v1 gap instances in under 10 s; agrees with the backtracking solver for N ≤ 16 |
| CI | `.github/workflows/ci.yml`, `tests/test_properties.py` | `ruff`, `mypy --strict`, pytest, Hypothesis (verifier vs brute force, bounds ≤ brute-force χ, Kempe swaps keep validity); cross-OS hash diff on the heuristic path; IDs fed in two insertion orders give identical integer maps and hashes; KD-tree filter matches brute force on high-precision coordinates |

**Latency targets:** N = 500 `dense_random` end-to-end under 2 s (v1 measured 31.8 s); N = 1000 under 5 s. If the delta check misses 2 s at N = 500, the measured number is reported and the target is revisited, not hidden.

### Milestone 2: single-band RRM planner with the fail-closed gate

**Demo:** `vera-tdma rrm --site office.json --region US --band 5` produces a verified plan, shows its gain over the live plan, and refuses a plan that uses a channel in DFS non-occupancy.

| Deliverable | Files | Pass/fail gate |
| --- | --- | --- |
| Data model and US channel tables | `rrm/model.py`, `rrm/channels.py`, `rrm/data/channels_us.yaml` | Channel and block counts per width match the table's cited regulator source; every block has a valid primary; rrm/data/isolation\_\<sku>.yaml (per band pair: minimum gap in MHz, optional power backoff) loads, with a synthetic default for tests |
| Interference model | `rrm/interference.py`, `io/loaders.py` (RSSI matrix) | A pair at exactly −82.00 dBm is classified identically by planner and verifier; measured RSSI overrides the model; unequal EIRP gives unequal a(u→v), a(v→u); ramp calibration compares the 10 dB sub-threshold ramp with a PER-versus-SINR curve (chipset data or an ns-3 run) and reports the error, and until then the manifest marks the ramp as a placeholder |
| Objective | `rrm/objective.py` | All coefficients integer and non-negative where required; with a large λ no radio changes; scale factors appear in the manifest |
| Hybrid solver | `rrm/solvers/heuristic.py`, `tabu.py`, `cpsat_lns.py`; `tdma/geometry.py` KD-tree for path-loss pruning | On the 100-radio office: 5 GHz plan in under 10 s from the heuristic plus at most 30 s of neighbourhood search, with gain over the heuristic reported; deterministic hash with one worker |
| RRM verifier and gate | `verify/rrm_verifier.py`, `core/gate.py` | Channel in DFS non-occupancy, expired AFC grant, EIRP above grant, chassis isolation breach: each withheld (property tests); gain below the hysteresis margin keeps the live plan |
| Hard benchmark families | `benchmarks/generators.py` | Families below generate reproducibly; each reports heuristic cost, best cost and any proven bound |

Benchmark families for Milestones 2 and 3:

| Family | What it stresses |
| --- | --- |
| Multi-floor office, log-distance, 4 to 8 dB shadowing, per-floor loss | Non-disk, cross-floor coupling (the spike generator) |
| Auditorium, 40 to 80 APs in about 1,500 m² | Near-complete graphs; channel scarcity at 5 GHz |
| Warehouse aisles with heavy shadowing | Long thin structures, strongly non-uniform degree |
| Mixed EIRP (17 to 30 dBm) and mixed duty cycle | Asymmetric weights, client-side victims |
| Replay of measured neighbour-report matrices, if a partner can share any | Ground truth; the only family that validates the model itself |

### Milestone 3: tri-band coupling, coordination proposals and visual evidence

**Demo:** a static HTML report for a three-band site: floor plan with radios coloured by channel, RSSI heatmap ordered by channel, scaling and gain plots, and the proposed Co-TDMA and Co-SR agreements.

| Deliverable | Files | Pass/fail gate |
| --- | --- | --- |
| Tri-band plan with chassis coupling | `rrm/solvers/*`, `rrm/channels.py` isolation tables | Per-band solves, then a joint repair for co-located radios; no isolation breach on any benchmark |
| Co-TDMA and Co-SR proposals | `rrm/mapc.py` | Every proposed pair shares a primary 20 MHz; Co-SR pairs meet the SINR target after the chosen power step |
| Static visual report | `benchmarks/plots.py`, `report_html.py` | Built in CI as an artefact on every main-branch run |

### Contingencies, not steps

- Rust/PyO3 for the tabu move loop, only if Milestone 2 misses 10 s at 250 radios.
- OpenTelemetry, only when VERA runs as a service; structured JSON stage events ship in Milestone 1.
- `mutmut`, after Milestone 2; the hand-written verifier mutation tests already in `tests/test_mutation.py` cover the gate until then.
- Interactive visualizer with Playwright tests, only if a partner asks for it after the static report.
- Benchmark-regression gating, once the families above have been stable for one milestone.

## Sources

- [VERA-TDMA repository](https://github.com/Saumiyav01/VERA-TDMA), commit `411e12a`: all code references; all measurements were run on it for v1 and this proposal.
- [A Tutorial on IEEE 802.11bn Multi-AP Coordination for Wi-Fi 8](https://arxiv.org/pdf/2606.13759): two-AP agreements, shared primary 20 MHz, MU-RTS TXS time allocation, per-TXOP sharing decisions, Co-OFDMA not in 11bn.
- [Extreme Networks: Can 40 MHz and 80 MHz channels co-exist in a Wi-Fi 6E world?](https://www.extremenetworks.com/resources/blogs/can-40-mhz-and-80-mhz-channels-co-exist-in-a-wi-fi-6e-world): secondary-channel signal detect −72 dBm, energy detect −62 dBm.
- [Cisco: 6 GHz unlicensed spectrum regulations and deployment options](https://www.cisco.com/c/en/us/products/collateral/wireless/catalyst-9100ax-access-points/ghz-unlicensed-spectrum-reg-wp.html): low-power indoor vs standard power, AFC check-in at least every 24 hours, standard power in U-NII-5 and U-NII-7.
- [VERA-TDMA engineering audit and Wi-Fi RRM roadmap (v1)](https://claude.ai/artifact/2jkJ1Kwsfz3wuTmPYCsSkm): earlier measurements referenced here.
