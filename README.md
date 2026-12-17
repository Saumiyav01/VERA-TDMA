# VERA-TDMA

[![CI](https://github.com/Saumiyav01/VERA-TDMA/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Saumiyav01/VERA-TDMA/actions/workflows/ci.yml)

Two offline planners for wireless networks, written in Python:

- **TDMA** gives every node of a static network a slot number, so that nodes up to
  two hops apart never share one, and tries to use few slots.
- **RRM** (radio resource management) chooses channel, width and power mode for the
  radios of Wi-Fi 7 access points at 2.4, 5 and 6 GHz.

Both check their result with a separate verifier before they write it. A plan that
fails the check is replaced by a simpler plan that passes, or not written at all.

## Status

| Module | Version | State |
| --- | --- | --- |
| TDMA planner, `vera-tdma` | since 0.2.0 | Released |
| RRM planner, `vera-tdma rrm` | since 0.3.0, tri-band since 0.4.0 | Released; read the [limitations](#known-limitations) first |
| HTML report, `--html-report` | since 0.4.0 | Released |
| Wi-Fi 8 (802.11bn) coordination proposals | since 0.4.0 | Prototype |
| EMANE integration | – | Not implemented |

Current version: 0.4.1. Tests: 669 passed, 395 subtests passed on 2026-12-17, with
the code of this version (`e317771` plus the changes of the invariant audit). CI runs on Linux and Windows with
Python 3.10 to 3.13. [docs/VERIFICATION.md](docs/VERIFICATION.md) lists what is
verified, by which test, and what the time budgets do not cover.

## Install and run

Python 3.10 or newer. For the TDMA planner, and for RRM without CP-SAT:

```
python -m pip install -e .
python -m vera_tdma --input data/sample_16_nodes_grid.json
```

This installs two dependencies, NetworkX and PyYAML. For the optional solvers, the
tests and the benchmarks:

```
python -m pip install -e ".[dev,fast,cpsat]"
```

| Extra | Adds |
| --- | --- |
| `fast` | NumPy and SciPy, for a faster neighbor search with the same result |
| `cpsat` | OR-Tools, for the CP-SAT solvers |
| `dev` | pytest, Hypothesis, Ruff, mypy, pre-commit |

## Scope

**In scope:** computing a plan from a file, on a controller or workstation (x86, Linux
or Windows), not on an access point. RRM runs on tri-band sites with 80 to 100 access
points used 132 to 203 MiB of memory at their peak.

**Out of scope:**

- **Slot timing.** TDMA assigns slot numbers, which is graph coloring. Slot length,
  frame timing, guard intervals, clock synchronization and drift belong to the MAC
  layer.
- **Configuring radios.** RRM writes a plan to a file. Nothing is sent to access
  points through `iw`, `nl80211`, `hostapd` or a vendor interface.
- **Moving nodes.** Positions are fixed for a run.

## Pipeline

```
coordinates -> communication_graph -> conflict_graph -> dsatur -> optimization -> verification -> cli
 JSON / CSV     nodes in range         one or two        first     fewer slots     rebuilt from    publish
                (500 m by default)     hops apart        schedule  if possible     coordinates     or withhold
```

<img src="docs/assets/vera_pipeline.svg" width="480" alt="Animation in four steps: nodes with their range, links and two-hop conflicts, slot numbers, and the checks of the separate verifier">

*Nine example nodes: (1) positions and range, (2) links and two-hop conflicts, (3) slot numbers from DSATUR, (4) the separate verifier's checks before publishing.*

<details>
<summary>Show each step as a still picture</summary>

<img src="docs/assets/vera_pipeline_1.svg" width="480" alt="1. Nodes: nine positions with their 500 m range">

<img src="docs/assets/vera_pipeline_2.svg" width="480" alt="2. Links: 11 pairs of nodes in range of each other">

<img src="docs/assets/vera_pipeline_3.svg" width="480" alt="2. Conflicts: 11 one-hop and 12 two-hop pairs never share a slot">

<img src="docs/assets/vera_pipeline_4.svg" width="480" alt="3. Slots: DSATUR uses 5 slots, the proven minimum here">

<img src="docs/assets/vera_pipeline_5.svg" width="480" alt="4. Verifier: range limit, conflict sets and slots pass; a failure publishes the verified baseline or nothing">

</details>

RRM has the same last two steps, with a site file as input and a channel solver in
the middle. The inputs and outputs of each stage are in
[docs/VERIFICATION.md](docs/VERIFICATION.md#pipeline).

## Reproducibility

- **Same result on Linux and Windows:** graph construction, DSATUR, class elimination,
  Kempe refinement without a time budget (the default), the RRM greedy stage, and a
  tabu search that ends by itself.
- **May differ between runs:** any search that the clock ends. RRM reports it as
  `BUDGET_STOP`, the TDMA report as `Time Budget Exhausted`. How far the search got
  depends on the speed and load of the machine.
- **CP-SAT:** with one worker and a fixed seed, results repeat on the same OR-Tools
  version and platform unless the clock ends the search. `pyproject.toml` does not pin
  an OR-Tools version, so pin one yourself if you need this.

Coordinates are read as decimals and powers are whole quarter-dBm, so range and
threshold decisions do not depend on floating-point rounding.

## Measured performance

Measured on 2026-12-17 on an i5-12450H laptop with 16 GB RAM, Windows 11 and Python
3.12.5, **on battery power**, with the code the logs call `e317771-dirty`. Ranges are
minimum to maximum. The raw rows are in [benchmarks/log.csv](benchmarks/log.csv) and
[benchmarks/log_rrm.csv](benchmarks/log_rrm.csv), and the conditions and per-seed
results in [docs/VERIFICATION.md](docs/VERIFICATION.md#measurements). Time and memory
were measured on Windows only.

### TDMA

Random dense networks, seeds 0 to 2, three runs each. Times in seconds.

| N | Conflict graph | Kempe | Verifier | Total | Slots above the lower bound |
| ---: | --- | --- | --- | --- | --- |
| 100 | 0.014–0.028 | 0.000–0.016 | 0.019–0.027 | 0.07–0.31 | 1, 0, 0 |
| 250 | 0.053–0.081 | 0.001 | 0.058–0.109 | 0.22–0.33 | 0, 0, 0 |
| 500 | 0.156–0.265 | 0.001–0.153 | 0.147–0.289 | 0.48–0.86 | 1, 0, 0 |
| 1000 | 0.500–0.777 | 0.003–0.471 | 0.346–0.570 | 1.17–1.76 | 0, 1, 0 |

Kempe refinement stops at once when the schedule already meets the lower bound. At
N = 1000 it took 0.003 s in that case, and 0.38 to 0.47 s for the one seed that was a
slot above it.

### RRM

Three tri-band sites: offices with 80 and 100 access points and an auditorium with 80
(240 to 300 radios), three runs each. "Solver" excludes loading OR-Tools, which took
0.5 to 1.4 s; "Total" includes it. Peak memory is the peak resident memory (RSS) of
the whole process as reported by the operating system (`PeakWorkingSetSize` from
`GetProcessMemoryInfo`), so it includes native memory such as that of OR-Tools, which
Python's `tracemalloc` would miss.

| Solver | Budget | Solver, s | Verifier, s | Total, s | Peak memory, MiB |
| --- | --- | --- | --- | --- | --- |
| greedy | none | 1.45–3.63 | 0.41–1.02 | 2.04–5.19 | 132–153 |
| tabu | 2 s (default) | 2.00–3.78 | 0.40–1.15 | 2.56–5.43 | 132–153 |
| cpsat | 2 s (default) | 2.08–3.56 | 0.37–1.14 | 3.41–6.58 | 171–198 |
| cpsat | 10 s | 10.00–10.80 | 0.28–1.10 | 10.96–13.13 | 181–203 |

**The default budget of 2 s is too short for sites of this size.** The greedy stage
always runs to the end, whatever the budget. In 14 of the 18 tabu and CP-SAT runs with
2 s it used up the budget, and the result was the greedy plan. CP-SAT with 10 s lowered
the cost by 30 to 41 % compared with greedy. Set `--budget-seconds 10` or more.

100 access points (300 radios) is the largest RRM site measured; time and memory beyond
that are unknown. At all the sizes above, and beyond, CP-SAT improves neighborhoods of
the plan and does not solve the whole site.

## Checking it yourself

Five invariants, each tested in [tests/test_invariants.py](tests/test_invariants.py).
All 15 tests and the code lines are in
[docs/VERIFICATION.md](docs/VERIFICATION.md#verification-invariants).

| Invariant | Main test |
| --- | --- |
| Scheduler and verifier agree at exactly the range limit | `test_boundary_policy_is_identical_in_scheduler_and_verifier` |
| Three conflict graphs are equal, compared as sets of `(min, max)` index pairs, not with `nx.is_isomorphic` | `test_an_isomorphic_but_different_conflict_graph_is_rejected` |
| YAML and JSON input give the same manifest hash | `test_yaml_and_json_inputs_give_the_same_tdma_manifest_hash` |
| Times must be UTC; an AFC grant ends exactly at its expiry | `test_a_grant_is_valid_strictly_before_its_expiry` |
| The tabu search stops within one candidate of its deadline | `test_tabu_stops_within_one_candidate_of_the_deadline` |

```
pytest tests/test_invariants.py
python benchmarks/scale.py --sizes 100 250 500 1000 --seed 0 1 2
python benchmarks/scale_rrm.py
python benchmarks/scale_rrm.py --solvers cpsat --budget-seconds 10
```

The benchmarks append to the two log files. CI requires all of these to pass:

```
ruff check .
mypy --strict src
pytest -q
```

`python experiments/run_benchmarks.py --seeds 5 --sizes 16 30 60` compares TDMA
results on several network families and writes to `experiments/results/`.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/vera_tdma/` | TDMA pipeline and command line (`cli.py`) |
| `src/vera_tdma/core/` | Node IDs, graphs, manifest and publication gate |
| `src/vera_tdma/tdma/`, `scheduling/`, `optimization/` | Range decisions, DSATUR, class elimination, Kempe chains and exact solvers |
| `src/vera_tdma/verify/` | The independent TDMA and RRM verifiers; a test forbids them to import solver code |
| `src/vera_tdma/rrm/` | RRM data model, channel tables (`data/`), interference engine, cost function and solvers |
| `src/vera_tdma/io/` | Loaders for coordinates, RSSI matrices and site files |
| `benchmarks/` | TDMA and RRM benchmarks with their logs, RRM site generators, the RRM demo, and the derivation of the interference ramp |
| `experiments/` | TDMA topology families and the frozen-baseline generator |
| `docs/` | [Verification and measurements](docs/VERIFICATION.md), [design proposal](docs/VERA_RRM_PROPOSAL_v2.md) and decision records |

# TDMA planner

The planner builds the communication graph (nodes within range, 500 m by
default), then the Distance-2 conflict graph, in which nodes up to two hops apart
must not share a slot. DSATUR gives a first schedule, and class elimination and
Kempe chains try to shorten it. The independent verifier then checks the result.

## Configuration

`config.yaml` documents the default typed configuration. Configuration files
may omit fields to use defaults. Unknown fields and invalid values are rejected
when loading the configuration. Independent verification and conflict checking
are mandatory and cannot be disabled. Pass a file with `--config`; without it
the built-in defaults (identical to `config.yaml`) apply.

The CLI honours: `network.communication_range_m` and `network.inclusive_range`
(used by the graph, the optimizers and the verifier alike), the
`scheduling.enable_*` switches and `scheduling.optimization_time_budget_seconds`,
`exact_solver.enabled` / `timeout_seconds` / `max_nodes` / `backend` /
`cpsat_max_nodes`,
`validation.check_matrix_consistency`, `validation.run_golden_tests`,
`validation.fail_on_verification_error` (exit status only; a schedule that fails
verification is never published), the `output.include_*` switches, and
`paths.input_nodes` (used when `--input` is omitted). `paths.output_dir` and
`paths.report_file` are reserved and currently unused.

## Coordinate inputs

JSON files contain an object mapping each node identifier to an `[x, y]` pair
or an object with exactly `x` and `y`, for example:

```json
{
  "Node2": [10.0, 20.0],
  "Node10": {"x": 30.0, "y": 40.0}
}
```

CSV files have the exact header `node_id,x_coordinate,y_coordinate`. In both
formats, coordinates are finite numbers measured in meters. Node identifiers
must be non-empty and unique. Distinct nodes may share a coordinate; loading
them emits a `CoLocatedNodesWarning`. Loaded nodes are returned in
case-sensitive natural order, so `Node2` precedes `Node10`.

## Command line

```powershell
python -m vera_tdma --input data/sample_16_nodes_grid.json
python -m vera_tdma --input data/sample_16_nodes_grid.json --output result.json --exact
```

`--input` defaults to `data/nodes.json`, which is yours to create. The CLI reads the JSON and CSV formats described above with the same loader
(files without a `.csv` extension are read as JSON).

Node identifiers must be non-empty, unique and free of leading or trailing
whitespace. Coordinates beyond 10 000 km produce a warning.

Coordinates are read as decimals and range decisions use exact arithmetic with
no tolerance band, so `0.1` means exactly one tenth: nodes at `(0.1, 0)` and
`(300.1, 400)` are exactly 500 m apart, linked when `inclusive_range` is true and
not linked when it is false. The scheduler and the verifier apply the rule in
separate code.

### Publication gate

The optimized schedule is published only if the independent verifier passes it.
If it fails (or the optimizer raises), the verified DSATUR baseline is published
instead and the rejection is reported. If the baseline itself fails or cannot be
verified, nothing is published: the report says `SCHEDULE WITHHELD`, `--output`
is not written, and the exit status is non-zero.

If a schedule passes verification with fewer slots than a proven lower bound,
the verifier or the bound must be wrong. Nothing is published and the CLI exits
with status 4, whatever `validation.fail_on_verification_error` says. The other
exit codes are 0 (published), 1 (withheld), 2 (invalid input or usage) and 3
(failed self-test).

### Run manifest

Every result contains a `manifest` and its `manifest_sha256`. The manifest holds
the exact decimal coordinates, the configuration actually used (without
`paths`), the package version, the git commit of the code (`-dirty` if the
package was edited, `null` outside a git checkout) and the OR-Tools version when
CP-SAT ran. The same input, settings and commit give the same hash on every
platform.

### Exact reference solver and bounds

The exact solver runs by default for up to `exact_solver.max_nodes` nodes (use
`--no-exact` to skip it, `--exact-max-nodes N` to change the limit). Status
`EXACT` means the optimum is proven. If `exact_solver.timeout_seconds` expires the
status is `BOUNDED` and the report gives the proven interval
`lower bound <= K* <= best feasible`; an optimum is never claimed. Above the node
limit the status is `BOUNDED/SKIPPED`. Every report also shows a proven lower
bound (closed-neighborhood and clique bounds) and the resulting lower-bound gap,
which is explicitly not an exact optimality gap.

`--exact-backend cpsat` (or `exact_solver.backend: cpsat`) proves optima on much
larger networks with OR-Tools CP-SAT, up to `exact_solver.cpsat_max_nodes` nodes.
Install it with `pip install "vera-tdma[cpsat]"`; without it the run warns and
uses `backtrack`. With `scheduling.deterministic` it runs one worker with a fixed
seed, so results repeat on the same OR-Tools build unless the time limit is hit.
Either backend only measures the published schedule and never changes it.

### Self-tests

Unless `validation.run_golden_tests` is false, the CLI first runs ten built-in
golden topologies (`vera_tdma.golden`) and halts with exit code 3 if any fails.
The verifier (`vera_tdma.verify`) shares no code with the scheduler. The conflicts
it rebuilds must match both `networkx.power(G, 2)` and the conflict graph the
scheduler used; any difference withholds the schedule.

### Examples

`data/example_optimizer_helps.json` is a 14-node topology where DSATUR needs 8
slots and class elimination reaches the proven optimum of 7.
`data/sample_16_nodes_grid.json` is a 4x4 grid at 300 m spacing. Kempe refinement rarely changes the result
on dense Distance-2 conflict graphs; the report states how many Kempe moves were
attempted and accepted.

Output includes canonical SHA-256 input and schedule hashes, network and schedule
metrics, verification details, and the slot-by-node matrix. The conflict-free
success lines are printed only after the independent verifier returns valid.

# RRM planner

## Known limitations

> Do not use the default settings for a real deployment.
>
> - **Interference ramp:** the cost of signals below the detection threshold comes from
>   an analytic 802.11ax model. It has not been compared with RF measurements.
> - **Chassis isolation:** the default table holds synthetic values, not those of a
>   product. Supply your own with `--isolation`.
> - **Cost weights:** the defaults are placeholders.
> - **CP-SAT:** whole sites are solved, with a possible proof of optimality, only up to
>   25 radios counted over all bands. On larger sites CP-SAT improves parts of the plan
>   and proves nothing about the whole.
> - **Time budget:** it does not limit the greedy stage. The worst tabu run, 3.78 s on a
>   budget of 2 s (89 % over), comes from preparing the site and running greedy to the
>   end before the tabu loop first checks the clock, not from a slow tabu move.
> - **Verifier:** it shares the channel tables and the interference model with the
>   solvers, so it cannot find an error in those.
> - **Rules:** only the US channel tables exist. A passed check is not a certification.
> - **EMANE:** not implemented; no plan has been tested in a network emulator.
> - **Radios:** plans are not pushed to access points (`iw`, `nl80211`, `hostapd`).

## Usage

The `rrm` command plans the channel, width and power mode of every radio of a site:

```
python -m vera_tdma rrm --site site.json --solver tabu --output plan.json
```

| Option | Meaning |
| --- | --- |
| `--site` | Site file in the JSON form of `SitePlan.to_json` (required) |
| `--rssi` | Neighbor reports, JSON or CSV; they replace all reports in the site file |
| `--isolation` | Chassis isolation: a packaged SKU, or the path of a YAML file like `isolation_default.yaml` |
| `--solver` | `greedy`, `tabu` (default), or `cpsat`: the tabu search, then CP-SAT |
| `--budget-seconds` | Time for the solver (default 2.0, [too short for large sites](#measured-performance)). The greedy stage always completes; loading OR-Tools and verifying come on top |
| `--now` | Time at which radar and AFC rules apply, ISO 8601 with a time zone (default: the current time). A time without a time zone is rejected with an error, on the command line (`test_usage_errors_exit_with_2`) and as a naive `datetime` in Python (`test_every_entry_point_refuses_a_time_that_is_not_utc`) |
| `--output` | Write the plan as JSON, only if one is published |
| `--html-report` | Write the plan as one self-contained HTML page, only if one is published |

Radios that share an `ap_id` are planned together, so 2.4, 5 and 6 GHz radios of one
access point always keep the gap and power backoff of the isolation table.

### What gets published

1. The solver's plan, if the independent verifier passes it and its exact cost is
   below that of the live plan.
2. Otherwise the live plan, if it passes the same audit. If some radio has no live
   option, the greedy plan takes its place.
3. Otherwise nothing: the report says `PLAN WITHHELD`, `--output` is not written
   and the exit status is 1.

A plan that costs less than the bound its solver proved means the solver is wrong:
nothing is published and the exit status is 4. Status 2 is invalid input.

The manifest holds hashes of the site, the RSSI reports and every rule table, the
weights, the solver settings, `now` and the code version. Pass `--now` to get the
same `manifest_sha256` again. If the solver status is `BUDGET_STOP`, the clock ended
the search, and another run with the same manifest may find another plan;
`plan_sha256` identifies the plan itself.

### Wi-Fi 8 coordination (prototype)

`plan_coordination` in `vera_tdma.rrm.wifi8_coordination` looks at radios that a
plan leaves on one primary channel within earshot of each other, and proposes:

* **Co-SR**: both cut power by 3, 6 or 9 dB, so that neither defers to the other and
  their clients still get enough signal. Radios more than 9 dB above the detection
  threshold, such as those in one hall, cannot be helped this way.
* **Co-TDMA**: fixed shares of the airtime, where radios that do not hear each other
  share a turn.

`verify_coordination` checks the proposals independently. They appear in the HTML
report and never change the plan. Two limits to keep in mind: turns divide airtime
rather than create it, so radios that all hear each other carry no more load than
with ideal contention (avoided collisions and backoff are not modelled); and the
client signal that Co-SR relies on is an assumption unless the site file gives it.

### Demo

```
python benchmarks/demo_rrm.py --output-dir demo_output
```

plans four synthetic sites, prints their metrics and writes an HTML report for each.

### Use from Python

| Module | Provides |
| --- | --- |
| `vera_tdma.rrm.model` | Validated, immutable `SitePlan`, `Radio`, `ChannelOption`, `AfcGrant` and `PlanResult`, with exact JSON round trips |
| `vera_tdma.rrm.channels` | US channels, bonding blocks, 802.11be puncturing patterns, and the options a radio may use now (`allowed_options`) |
| `vera_tdma.rrm.interference` | The airtime each radio can cost another, from measured RSSI or path loss |
| `vera_tdma.rrm.objective` | The integer cost the solvers minimize; never below the verifier's exact cost |
| `vera_tdma.rrm.solvers.heuristic` | `solve_heuristic`: greedy construction, then tabu search |
| `vera_tdma.rrm.solvers.cpsat_rrm` | `solve_rrm`: the heuristic, then CP-SAT on the whole site (up to 25 radios over all bands) or on neighborhoods |
| `vera_tdma.rrm.wifi8_coordination` | `plan_coordination`: Co-SR pairs and Co-TDMA groups for a finished plan |
| `vera_tdma.io.html_report` | `render_rrm_html_report`: one self-contained page; refuses a plan that does not verify |
| `vera_tdma.core.gate` | `evaluate_rrm_publication`: solve, verify, and decide what may be published |
| `vera_tdma.verify.rrm_verifier` | `verify_rrm_plan`: every rule violation in a plan, and its exact cost |
| `vera_tdma.io.loaders` | `load_site_plan` and `load_rssi_matrix` |
| `benchmarks/generators.py` | Seeded sites: `multi_floor_office`, `auditorium`, `warehouse`, `mixed_eirp_duty` |

For example, from the repository root:

```python
import sys
from datetime import datetime, timezone

sys.path.insert(0, "benchmarks")
from generators import generate_site

from vera_tdma.rrm.channels import allowed_options
from vera_tdma.rrm.interference import build_interference

site = generate_site("multi_floor_office", n_aps=20, seed=0)
options = allowed_options(site.radios[0], site, datetime.now(timezone.utc))
graph = build_interference(site)
print(len(options), "legal options;", len(graph.weights), "directed interference weights")
```

`allowed_options` applies the DFS non-occupancy and AFC rules recorded in
[decision 001](docs/decisions/001-regulatory-channel-rules.md). It does not
check EIRP limits; `verify_rrm_plan` does.

`solve_rrm` reports `OPTIMAL` only with a proof. A `proven_bound_milli` limits the
solver's own cost; the verifier's exact cost can be slightly lower, because the
solver assumes the worst case for radios that cannot puncture.

### Calibration

Signals below a detection threshold still cost airtime. How much comes from
`data/interference_ramp_us.yaml`, which `benchmarks/calibrate_ramp.py` derives from
a model of 802.11ax deferral and rate selection. The manifest records it as
`ramp_calibrated: true` with the basis "analytic 802.11ax deferral and MCS model,
not measured": it has not been compared with chipset data or a packet simulation.
`--sensitivity` shows how far each assumption moves the curve.

### RSSI files

Neighbor reports name their unit, because `-82` could be dBm or quarter-dBm. In
CSV the header is `source,receiver,rssi_dbm` or `source,receiver,rssi_qdbm`. In
JSON:

```json
{"unit": "dbm", "rssi": {"ap1-5g": {"ap2-5g": -71.25}}}
```
