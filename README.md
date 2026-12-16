# VERA-TDMA

[![CI](https://github.com/Saumiyav01/VERA-TDMA/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Saumiyav01/VERA-TDMA/actions/workflows/ci.yml)

A centralized radio planner that publishes a plan only after an independent
verifier has approved it. It has two parts:

| Part | What it does | Status |
| --- | --- | --- |
| **TDMA** | Gives every node of a static network a time slot, with no conflicts within two hops and as few slots as possible | Released in v0.2.0, with a command line |
| **RRM** (radio resource management) | Plans channel, width and power mode for Wi-Fi 7 access points at 2.4, 5 and 6 GHz | Released in v0.4.0, with a command line (`rrm`) |

What RRM has today: the data model, US channel rules, the interference engine,
the independent plan verifier, the cost function, the solvers, the publication
gate, the `rrm` command, joint planning of tri-band access points, an HTML report,
synthetic test sites, and a prototype of Wi-Fi 8 (802.11bn) coordination proposals.
EMANE integration is not implemented. The full
design is in
[docs/VERA_RRM_PROPOSAL_v2.md](docs/VERA_RRM_PROPOSAL_v2.md).

Shared principles:

- **Exact decisions.** Coordinates are decimals and powers are whole quarter-dBm,
  so no threshold depends on floating-point rounding.
- **Fail closed.** A plan that cannot be verified is not published.
- **Reproducible.** The same input gives the same result and the same SHA-256
  hashes on Linux and Windows.
- **Honest numbers.** A result is called optimal only when that is proven;
  otherwise the gap to a proven bound is reported.

## Quick start

Python 3.10 or newer:

```powershell
python -m pip install -e ".[dev,fast,cpsat]"
python -m vera_tdma --input data/sample_16_nodes_grid.json
```

Only NetworkX and PyYAML are required. The extras are optional: `fast` (NumPy and
SciPy) speeds up neighbor search, `cpsat` (OR-Tools) adds the CP-SAT solver, and
`dev` has the test tools.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/vera_tdma/` | TDMA pipeline and command line (`cli.py`) |
| `src/vera_tdma/core/` | Node IDs, graphs, manifest and publication gate |
| `src/vera_tdma/tdma/`, `scheduling/`, `optimization/` | Range decisions, DSATUR, class elimination, Kempe chains and exact solvers |
| `src/vera_tdma/verify/` | The independent TDMA and RRM verifiers; a test forbids them to import solver code |
| `src/vera_tdma/rrm/` | RRM data model, channel tables (`data/`), interference engine, cost function and solvers |
| `src/vera_tdma/io/` | Loaders for coordinates, RSSI matrices and site files |
| `benchmarks/` | Scaling benchmark with its log, RRM site generators, the RRM demo, and the derivation of the interference ramp |
| `experiments/` | TDMA topology families and the frozen-baseline generator |
| `docs/` | Design proposal and decision records |

## Development

CI runs these on Linux and Windows with Python 3.10 to 3.13, and all must pass:

```powershell
ruff check .
mypy --strict src
pytest -q
```

Benchmarks:

```powershell
python benchmarks/scale.py --sizes 100 250 500 1000   # stage timings, appended to benchmarks/log.csv
python experiments/run_benchmarks.py --seeds 5 --sizes 16 30 60   # writes experiments/results/
```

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
| `--budget-seconds` | Time for the solver (default 2.0). Loading OR-Tools and verifying come on top |
| `--now` | Time at which radar and AFC rules apply, ISO 8601 with a time zone (default: the current time) |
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
| `vera_tdma.rrm.solvers.cpsat_rrm` | `solve_rrm`: the heuristic, then CP-SAT on the whole site (up to 25 radios) or on neighborhoods |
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

The default cost weights are still placeholders, and the default chassis isolation
table holds synthetic values. Do not use either for a real deployment.

### RSSI files

Neighbor reports name their unit, because `-82` could be dBm or quarter-dBm. In
CSV the header is `source,receiver,rssi_dbm` or `source,receiver,rssi_qdbm`. In
JSON:

```json
{"unit": "dbm", "rssi": {"ap1-5g": {"ap2-5g": -71.25}}}
```
