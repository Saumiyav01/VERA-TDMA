# Verification and measurements

| | |
| --- | --- |
| Date | 2026-12-17 |
| Code | commit `e3177712eb6d3fb1ca49af36286861149ab34a22` plus the then uncommitted changes of the invariant audit, released as 0.4.1; the benchmark logs call this `e317771-dirty` |
| Tests | `pytest -q`: 669 passed, 395 subtests passed, 5 min 11 s |
| Static checks | `ruff check .` and `mypy --strict src` (46 files): no findings |
| CPU | Intel Core i5-12450H, 8 cores, 12 threads |
| RAM | 16 GB (15.7 GB usable), DDR5-6400; 1.0 to 2.7 GB free before the runs |
| OS | Windows 11 Home Single Language, build 26300 |
| Power | on battery, "Balanced" power plan |
| Software | Python 3.12.5, NetworkX 3.7, NumPy 2.5.5, SciPy 1.18.1, OR-Tools 9.15.6755, pytest 9.2.0 |

Paths in this document are relative to `src/vera_tdma/` unless they start with
`tests/`, `benchmarks/` or `docs/`. Line numbers refer to the code described above.

## Pipeline

```
 coordinates          JSON or CSV file
      |               out: Nodes with float and exact decimal position, natural ID order
      v
 communication_graph  in: Nodes, range, inclusive or strict
      |               out: undirected graph; edge = within range, decided exactly
      v
 conflict_graph       in: communication graph
      |               out: its square; edge = one or two hops apart
      v
 dsatur               in: conflict graph as integer adjacency, no coordinates
      |               out: baseline {node: slot}, slots 0..K-1 without gaps
      v
 optimization         in: conflict graph, baseline, lower bound, optional deadline
      |               out: {node: slot} with at most as many slots
      v
 verification         in: Nodes, range policy, {node: slot}, the scheduler's edges
      |               out: list of violations; empty means valid
      v
 cli                  in: baseline, optimized schedule and their verification results
                      out: published schedule, hashes and manifest; or nothing, exit 1 or 4
```

| Stage | Code | Contract |
| --- | --- | --- |
| coordinates | `io/loaders.py:48` | Rejects duplicate IDs and non-finite numbers. Decimals are kept exactly, not rounded to floats. |
| communication_graph | `communication_graph.py:15` | A KD-tree may only narrow the search; `tdma/geometry.py:13` decides every link. |
| conflict_graph | `conflict_graph.py:10` | Two nodes conflict if they are linked or share a neighbor. |
| dsatur | `scheduling/dsatur.py:12` | Deterministic: ties go to the natural ID order. Not guaranteed to be minimal. |
| optimization | `optimization/class_elimination.py:39`, `optimization/kempe.py:37` | Never returns more slots than it was given, also when the deadline ends it. |
| verification | `verify/tdma_verifier.py:51` | Rebuilds links and conflicts from the coordinates in its own integer arithmetic. Runs on the baseline and on the optimized schedule. |
| cli | `cli.py:96`, gate in `core/gate.py:60-113` | Publishes the optimized schedule if it verifies, else the verified baseline, else nothing. A verified schedule below a proven lower bound means a bug: nothing is published, exit status 4. |

The RRM planner follows the same pattern: site, solver
(`rrm/solvers/heuristic.py`, `rrm/solvers/cpsat_rrm.py`), `verify/rrm_verifier.py:85`,
gate (`core/gate.py:172`).

### What independence covers

`tests/test_verifier_isolation.py` forbids the verifiers to import scheduler or
solver code. Some code is shared, and an error there would not be noticed by
comparing the two sides:

- **TDMA:** the loader, the `Node` type and the ID order.
- **RRM:** the channel and isolation tables and the interference model
  (`rrm/channels.py`, `rrm/interference.py`).

## Verification invariants

The tests are in `tests/test_invariants.py`.

| # | Invariant | Implementation | Tests | What breaks if this is wrong |
| --- | --- | --- | --- | --- |
| 1 | Scheduler and verifier decide the range boundary alike. `(0.1, 0)` and `(300.1, 400)` are exactly 500 m apart: linked if inclusive, not if strict. | `tdma/geometry.py:32` (`<=` or `<`)<br>`verify/geometry_exact.py:67-69` (`<`, plus `==` if inclusive) | `test_boundary_policy_is_identical_in_scheduler_and_verifier` (:73) | If the two differ, correct schedules for nodes on the boundary are withheld. If both are wrong, two nodes in range share a slot and collide. |
| 2 | Three conflict sets are equal: the verifier's, `networkx.power(G, 2)`, and the scheduler's. They are compared as sorted `(min, max)` index pairs, not by isomorphism. | `verify/tdma_verifier.py:195, 201` (comparisons)<br>`:296-297, 311` (canonical pairs) | `test_conflict_graphs_agree_whatever_the_insertion_order` (:98)<br>`test_an_isomorphic_but_different_conflict_graph_is_rejected` (:127) | Without canonical pairs, node order causes false mismatches. With an isomorphism test, a graph of the right shape but the wrong nodes passes. |
| 3 | The manifest hash depends on values, not on YAML or JSON notation, nor on `PYTHONHASHSEED`. | `core/manifest.py:34` (canonical JSON)<br>`core/manifest.py:46, 140`, `core/node.py:10` (exact decimals) | `test_yaml_and_json_inputs_give_the_same_tdma_manifest_hash` (:152)<br>`test_a_number_that_yaml_reads_as_text_is_refused` (:177)<br>`test_yaml_and_json_inputs_give_the_same_rrm_manifest_hash` (:198)<br>`test_manifest_hashes_do_not_depend_on_the_hash_seed` (:228) | Equal runs get different hashes, so a published result cannot be matched to its input. |
| 4 | Times are timezone-aware UTC, anything else is a `ValueError`. An AFC grant is valid strictly before `expires_at`. | `rrm/model.py:530` (check)<br>`rrm/channels.py:119, 125`<br>`verify/rrm_verifier.py:100, 231`<br>`core/gate.py:198`, `core/manifest.py:113` | `test_every_entry_point_refuses_a_time_that_is_not_utc` (:291)<br>`test_a_grant_is_valid_strictly_before_its_expiry` (:311) | A radio transmits at standard power at 6 GHz without a valid grant, or local time is taken for UTC and shifts the expiry by hours. |
| 5 | Time budgets are checked inside an iteration, between candidates, and the best complete plan so far is returned. | `rrm/solvers/heuristic.py:113` (check), called at `:146, 247, 287, 309, 343, 373, 449, 457, 478`<br>`optimization/kempe.py:72, 77`<br>`optimization/class_elimination.py:84`<br>`optimization/exact_solver.py:113` | `test_tabu_stops_within_one_candidate_of_the_deadline` (:341)<br>`test_the_deadline_can_interrupt_every_part_of_one_iteration` (:359)<br>`test_tabu_keeps_a_tight_budget_in_real_time` (:402)<br>`test_greedy_looks_again_only_at_radios_that_a_placement_affects` (:418)<br>`test_kempe_checks_the_time_before_preparing_a_round` (:434)<br>`test_exact_search_checks_the_time_at_every_step` (:443) | The budget is overrun by as long as one full iteration takes (0.16 s measured before the fix, more on larger sites), and a caller that relies on it misses its own deadline. |

The audit found 1 to 3 correct and added tests. It fixed a missing UTC check in
`build_rrm_manifest` (4) and the checks inside iterations (5).

### What the budgets do not bound

- **RRM, greedy stage.** It always completes, whatever the budget, because without
  it there may be no plan to publish. It took 1.2 to 4.1 s on the tri-band sites
  below. With the default budget of 2 s that often leaves no time for the tabu
  search, and the greedy plan is the result.
- **RRM, around the solver.** Loading OR-Tools, checking the input and verifying come
  on top of the budget.
- **RRM, CP-SAT.** With a budget of 10 s the solver took up to 10.80 s.
- **TDMA, Kempe refinement.** Preparing a round is not interrupted. On a dense
  network of 1,500 nodes (360 conflicts per node) it ended 0.17 to 0.20 s after a
  budget of 0.3 s.
- **TDMA by default.** `optimization_time_budget_seconds` is unset, so there is no
  time limit.

## Measurements

Ranges are the minimum and maximum of three runs. Every run is a row in
`benchmarks/log.csv` or `benchmarks/log_rrm.csv`, and no logged run of this code is left out.

### TDMA

Family `dense_random`, default configuration, seconds. "Verifier" is both
verifications; "Total" also has loading, the remaining stages, hashing and the slot
matrix. `K` is the number of slots, `LB` a proven lower bound.

| N | Seed | Conflict graph | Kempe | Verifier | Total | K | LB |
| ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| 100 | 0 | 0.014–0.015 | 0.014–0.016 | 0.019–0.022 | 0.235–0.309 | 19 | 18 |
| 100 | 1 | 0.015–0.025 | 0.000–0.000 | 0.021–0.025 | 0.073–0.102 | 21 | 21 |
| 100 | 2 | 0.015–0.028 | 0.000–0.001 | 0.022–0.027 | 0.072–0.123 | 23 | 23 |
| 250 | 0 | 0.053–0.081 | 0.001–0.001 | 0.058–0.098 | 0.220–0.302 | 23 | 23 |
| 250 | 1 | 0.062–0.072 | 0.001–0.001 | 0.065–0.095 | 0.260–0.332 | 29 | 29 |
| 250 | 2 | 0.056–0.075 | 0.001–0.001 | 0.063–0.109 | 0.225–0.333 | 27 | 27 |
| 500 | 0 | 0.159–0.250 | 0.127–0.153 | 0.148–0.245 | 0.636–0.861 | 25 | 24 |
| 500 | 1 | 0.160–0.265 | 0.001–0.002 | 0.147–0.243 | 0.483–0.743 | 25 | 25 |
| 500 | 2 | 0.156–0.254 | 0.001–0.002 | 0.173–0.289 | 0.515–0.826 | 29 | 29 |
| 1000 | 0 | 0.500–0.777 | 0.003–0.003 | 0.346–0.570 | 1.186–1.759 | 28 | 28 |
| 1000 | 1 | 0.589–0.601 | 0.381–0.471 | 0.376–0.446 | 1.678–1.730 | 28 | 27 |
| 1000 | 2 | 0.501–0.563 | 0.003–0.003 | 0.377–0.422 | 1.173–1.239 | 26 | 26 |

- Kempe refinement stops at once when the schedule already meets the lower bound
  (`K = LB`). Only the three rows with `K > LB` show the cost of a real search, and
  none of them reached the bound.
- N = 100, seed 0 runs first in its process, so its total includes the `git` calls
  for the manifest, which are cached afterwards.

### RRM on tri-band sites

Seed 0, three radios per AP, seconds and MiB. Every case ran in its own process.
Costs are in thousandths of a busy 20 MHz channel; lower is better.

| Site | Solver, budget | Load OR-Tools | Solver | Verifier | Total | Peak RSS | Cost of the three plans |
| --- | --- | --- | --- | --- | --- | --- | --- |
| office, 80 APs | greedy | – | 2.54–2.94 | 0.67–0.78 | 3.54–4.10 | 132 | 633,411 (all) |
| | tabu, 2 s | – | 2.55–3.00 | 0.69–0.79 | 3.55–4.16 | 132 | 633,411 (all) |
| | cpsat, 2 s | 1.05–1.33 | 2.62–2.98 | 0.58–0.64 | 4.57–5.28 | 171 | 633,411 (all) |
| | cpsat, 10 s | 0.50–1.19 | 10.02–10.05 | 0.28–0.66 | 10.96–12.21 | 181–190 | 387,100; 387,100; 376,132 |
| office, 100 APs | greedy | – | 3.48–3.63 | 0.83–1.02 | 4.80–5.19 | 152–153 | 1,058,323 (all) |
| | tabu, 2 s | – | 2.01–3.78 | 0.46–1.15 | 2.69–5.43 | 153 | 1,058,323; 1,058,323; 782,772 |
| | cpsat, 2 s | 0.63–1.37 | 2.08–3.56 | 0.53–1.14 | 3.46–6.58 | 189–198 | 1,058,323; 1,058,323; 860,913 |
| | cpsat, 10 s | 0.53–1.33 | 10.00–10.19 | 0.81–1.10 | 11.75–13.00 | 193–194 | 732,154; 740,796; 731,003 |
| auditorium, 80 APs | greedy | – | 1.45–3.46 | 0.41–0.91 | 2.04–4.72 | 139–140 | 2,386,950 (all) |
| | tabu, 2 s | – | 2.00–3.58 | 0.40–0.92 | 2.56–4.90 | 139–141 | 2,386,950; 2,386,950; 1,629,715 |
| | cpsat, 2 s | 0.52–1.22 | 2.37–3.31 | 0.37–0.90 | 3.41–5.81 | 173–198 | 2,386,950; 2,386,950; 1,630,585 |
| | cpsat, 10 s | 0.49–1.29 | 10.09–10.80 | 0.51–0.75 | 11.27–13.13 | 201–203 | 1,626,496; 1,627,288; 1,627,288 |

- **A budget of 2 s is too short for sites of this size on this machine.** Where the
  cost equals the greedy cost, the greedy stage had used the whole budget. Of the 18
  tabu and cpsat runs with 2 s, 14 ended that way.
- The same code took more than twice as long in some runs as in others. The
  processor's clock was not recorded; battery power is a likely cause.
- A preliminary set of single runs is not in the log, because it counted the loading
  of OR-Tools as solver time. Its greedy times were 1.23, 4.08 and 3.24 s, the first
  and last of which widen the range to the 1.2 to 4.1 s given above. Its first CP-SAT
  run took 10.59 s for loading and solving together with a budget of 2 s, and its tabu
  run on the office with 80 APs reached a cost of 392,256 within the budget.
- Peak RSS is that of the whole process; 85 to 88 MiB of it are in use before
  planning starts. No run proved an optimum: all ended on the budget.

Produced with:

```
python benchmarks/scale_rrm.py
python benchmarks/scale_rrm.py --solvers cpsat --budget-seconds 10
```

## How to reproduce

From the repository root, after `python -m pip install -e ".[dev,fast,cpsat]"`.

**Invariants:**

```
pytest tests/test_invariants.py
```

Expected: `38 passed`, in 13 to 31 s on this hardware.

**Benchmark:**

```
python benchmarks/scale.py --sizes 100 250 500 1000 --seed 0 1 2
```

It prints one line per case and appends it to `benchmarks/log.csv`. `K` and
`lower_bound` must match the TDMA table exactly. Expected `total_s` on this
hardware:

| N | total_s |
| ---: | --- |
| 100 | 0.07–0.31 |
| 250 | 0.22–0.33 |
| 500 | 0.48–0.86 |
| 1000 | 1.17–1.76 |

These are the observed ranges, not limits; other load or a low battery can exceed them.
