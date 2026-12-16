"""The RRM publication gate, its manifest and the ``rrm`` command, end to end."""

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from unittest.mock import patch

import pytest

from vera_tdma.cli import main
from vera_tdma.core import gate
from vera_tdma.core.gate import (
    BOUND_CONTRADICTION,
    RrmCandidate,
    evaluate_rrm_publication,
)
from vera_tdma.core.manifest import build_rrm_manifest, canonical_sha256
from vera_tdma.io.loaders import SiteLoadError, load_isolation_file
from vera_tdma.rrm.channels import load_channel_table, load_isolation_table
from vera_tdma.rrm.interference import DEFAULT_PATH_LOSS, PathLossModel
from vera_tdma.rrm.model import (
    AfcGrant,
    ChannelOption,
    PlanResult,
    Radio,
    RrmWeights,
    SitePlan,
)
from vera_tdma.rrm.solvers.heuristic import solve_heuristic
from vera_tdma.rrm.solvers.problem import RrmSolverError
from vera_tdma.verify.rrm_verifier import verify_rrm_plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import generators

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
NOW_TEXT = "2026-12-16T12:00:00Z"
LATER = NOW + timedelta(hours=1)
US = load_channel_table("US")
WEIGHTS = RrmWeights()
needs_cpsat = pytest.mark.skipif(
    importlib.util.find_spec("ortools") is None, reason="needs the cpsat extra"
)


@cache
def site_of(family="multi_floor_office", n_aps=8, bands=("5g",)):
    return generators.generate_site(family, n_aps, 0, bands)


def cold(site):
    return replace(site, radios=tuple(replace(r, live_option=None) for r in site.radios))


def live_of(site):
    return {r.radio_id: r.live_option for r in site.radios}


def after_radar(site):
    """The site once radar has closed a channel that the live plan uses."""
    used = {s for r in site.radios for s in r.live_option.subchannels}
    channel = min(s for s in used if US.subchannels["5g"][s].dfs)
    return replace(site, dfs_non_occupancy_until={channel: LATER})


def illegal(site):
    """A plan no verifier may pass: channel 36 at every radio, as an invented option."""
    fake = ChannelOption("5g", 40, frozenset({36, 44}), 36)
    return dict.fromkeys((r.radio_id for r in site.radios), fake)


def returns(assignment, cost=0, bound=None):
    """A solver stub; the greedy fallback still runs for real."""
    real = gate.run_rrm_solver

    def run(site, now, weights, solver, **options):
        if solver == "greedy":
            return real(site, now, weights, solver, **options)
        return RrmCandidate(assignment, cost, "FEASIBLE", bound)

    return patch.object(gate, "run_rrm_solver", run)


def raises(error):
    real = gate.run_rrm_solver

    def run(site, now, weights, solver, **options):
        if solver == "greedy":
            return real(site, now, weights, solver, **options)
        raise error

    return patch.object(gate, "run_rrm_solver", run)


@pytest.fixture
def run(tmp_path, capsys):
    """Run the command on a site; returns exit status, stdout, stderr and the JSON."""

    def command(site, *options):
        source, output = tmp_path / "site.json", tmp_path / "plan.json"
        source.write_text(site.to_json(), encoding="utf-8")
        code = main(
            ["rrm", "--site", str(source), "--now", NOW_TEXT, "--output", str(output), *options]
        )
        out, err = capsys.readouterr()
        return code, out, err, json.loads(output.read_text("utf-8")) if output.exists() else None

    return command


# --- The command on generated sites ---------------------------------------


@pytest.mark.parametrize(
    "solver", ["greedy", "tabu", pytest.param("cpsat", marks=needs_cpsat)]
)
@pytest.mark.parametrize(("family", "n_aps"), [("multi_floor_office", 20), ("auditorium", 40)])
def test_command_publishes_a_verified_plan(run, solver, family, n_aps):
    site = site_of(family, n_aps)
    code, out, _, data = run(site, "--solver", solver)
    assert code == 0
    assert set(data) == {
        "schema", "plan", "plan_sha256", "publication", "cost_breakdown", "solver", "manifest",
    }  # fmt: skip
    plan = PlanResult.from_dict(data["plan"])
    assert (plan.status, data["publication"]["source"]) == ("PUBLISHED", "solver")
    audit = verify_rrm_plan(site, plan.assignment, NOW, WEIGHTS)
    assert audit.valid
    assert plan.cost_milli == audit.cost_milli < plan.live_cost_milli
    cost = data["cost_breakdown"]
    assert plan.cost_milli == (
        cost["interference_milli"] - cost["width_reward_milli"] + cost["churn_milli"]
    )
    assert sum(cost["radio_loss_milli"].values()) == cost["interference_milli"]
    assert data["solver"]["cost_milli"] >= plan.cost_milli
    assert data["solver"]["used_cpsat"] is (solver == "cpsat")

    assert plan.manifest_sha256 == canonical_sha256(data["manifest"])
    assert data["plan_sha256"] == canonical_sha256(data["plan"]["assignment"])
    for text in (plan.manifest_sha256, data["plan_sha256"], f"Total:         {plan.cost_milli}"):
        assert text in out
    for radio in site.radios:
        row = next(line for line in out.splitlines() if line.split()[:1] == [radio.radio_id])
        assert str(plan.assignment[radio.radio_id].primary) in row
        assert f"{radio.eirp_qdbm / 4:.2f}" in row


@needs_cpsat
def test_a_proven_optimum_is_reported_with_its_gap(run):
    code, out, _, data = run(site_of(), "--solver", "cpsat", "--budget-seconds", "60")
    assert code == 0
    assert data["solver"]["status"] == "OPTIMAL"
    assert data["solver"]["gap_milli"] == 0
    assert data["solver"]["proven_bound_milli"] == data["plan"]["proven_bound_milli"]
    assert "(gap 0)" in out


def test_command_runs_as_a_module(tmp_path):
    source = tmp_path / "site.json"
    source.write_text(site_of().to_json(), encoding="utf-8")
    hashes = set()
    for seed in ("0", "1"):
        done = subprocess.run(
            [sys.executable, "-m", "vera_tdma", "rrm", "--site", str(source)]
            + ["--now", NOW_TEXT, "--solver", "greedy"],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        )
        hashes.add(tuple(line for line in done.stdout.splitlines() if "SHA-256" in line))
    assert len(hashes) == 1
    assert len(hashes.pop()) == 2


# --- The cascade ----------------------------------------------------------


def test_rejected_plan_falls_back_to_the_live_plan(run):
    site = site_of()
    with returns(illegal(site)):
        code, out, _, data = run(site)
    assert code == 0
    assert data["plan"]["status"] == "PUBLISHED_BASELINE"
    assert data["publication"]["source"] == "live"
    assert PlanResult.from_dict(data["plan"]).assignment == live_of(site)
    assert data["cost_breakdown"]["churn_milli"] == 0
    assert "INVALID_OPTION" in {v["code"] for v in data["publication"]["rejected_violations"]}
    assert "INVALID_OPTION" in out


@pytest.mark.parametrize("error", [RrmSolverError("no plan"), RuntimeError("bug"), KeyError("x")])
def test_solver_failure_falls_back_too(run, error):
    site = site_of()
    with raises(error):
        code, _, _, data = run(site)
    assert (code, data["publication"]["source"], data["solver"]) == (0, "live", None)
    assert type(error).__name__ in data["publication"]["rejection"]


def test_cold_start_falls_back_to_the_greedy_plan(run):
    # One radio without a live option is enough: there is no complete live plan.
    site = site_of()
    partial = replace(
        site, radios=(replace(site.radios[0], live_option=None), *site.radios[1:])
    )
    for case in (cold(site), partial):
        with returns(illegal(case)):
            code, _, _, data = run(case)
        assert (code, data["publication"]["source"]) == (0, "greedy")
        assert data["plan"]["live_cost_milli"] is None
        assert verify_rrm_plan(
            case, PlanResult.from_dict(data["plan"]).assignment, NOW, WEIGHTS
        ).valid


def test_nothing_is_published_when_both_plans_fail(run):
    site = after_radar(site_of())
    for broken in (returns(illegal(site)), raises(RuntimeError("bug"))):
        with broken:
            code, out, err, data = run(site)
        assert (code, data) == (1, None)
        assert out.startswith("PLAN WITHHELD")
        assert "DFS_NON_OCCUPANCY" in out
        assert "SHA-256" not in out
        assert "--output not written" in err


def test_nothing_is_published_when_no_legal_plan_exists(run):
    site = SitePlan("s", "US", (Radio("loud", "ap", "5g", 200),))
    code, out, _, data = run(site)
    assert (code, data) == (1, None)
    assert "'loud' has no legal channel option" in out


def test_radar_moves_the_site_off_the_closed_channel(run):
    site = after_radar(site_of())
    code, out, _, data = run(site)
    assert (code, data["publication"]["source"]) == (0, "solver")
    assert data["plan"]["live_cost_milli"] is None
    assert "not legal now" in out
    closed = set(site.dfs_non_occupancy_until)
    assert not any(closed & set(o["subchannels"]) for o in data["plan"]["assignment"].values())


def test_a_verifier_that_cannot_run_publishes_nothing(run):
    with patch.object(gate, "verify_rrm_plan", side_effect=ZeroDivisionError):
        code, out, _, data = run(site_of())
    assert (code, data) == (1, None)
    assert "could not run" in out


def test_bound_contradiction_halts_even_with_a_good_fallback(run):
    site = site_of()
    good = solve_heuristic(site, NOW, WEIGHTS, deadline=float("-inf"))
    with returns(good.assignment, cost=good.cost_milli, bound=good.cost_milli + 1):
        code, out, err, data = run(site)
        decision = evaluate_rrm_publication(site, NOW, WEIGHTS)
    assert (code, data) == (4, None)
    assert BOUND_CONTRADICTION in out
    assert "SHA-256" not in out
    assert "--output not written" in err
    assert (decision.status, decision.tripwire) == ("WITHHELD", BOUND_CONTRADICTION)
    assert decision.assignment is None
    # At the bound itself the plan is optimal, not contradictory.
    with returns(good.assignment, cost=good.cost_milli, bound=good.cost_milli):
        assert run(site)[0] == 0


def test_exact_cost_below_the_solver_bound_is_no_contradiction(run):
    """The bound limits the solver's cautious cost, which may exceed the exact one."""
    site = site_of("auditorium", 40)
    plan = solve_heuristic(site, NOW, WEIGHTS, deadline=float("-inf"))
    assert verify_rrm_plan(site, plan.assignment, NOW, WEIGHTS).cost_milli < plan.cost_milli
    with returns(plan.assignment, cost=plan.cost_milli, bound=plan.cost_milli):
        code, _, _, data = run(site)
    assert (code, data["publication"]["source"]) == (0, "solver")
    assert data["plan"]["cost_milli"] < data["plan"]["proven_bound_milli"]


def test_a_plan_that_does_not_beat_the_live_plan_is_not_published(run):
    site = site_of()
    best = solve_heuristic(site, NOW, WEIGHTS)
    settled = replace(
        site, radios=tuple(replace(r, live_option=best.assignment[r.radio_id]) for r in site.radios)
    )
    for worse in (best.assignment, live_of(site)):
        with returns(worse):
            code, _, _, data = run(settled)
        assert (code, data["publication"]["source"]) == (0, "live")
        assert PlanResult.from_dict(data["plan"]).assignment == best.assignment
        assert data["publication"]["rejected_violations"] == []


# --- Manifest -------------------------------------------------------------


def manifest(site=None, now=NOW, weights=WEIGHTS, **options):
    values = {
        "solver": "tabu",
        "budget_seconds": 2.0,
        "model": DEFAULT_PATH_LOSS,
        "isolation": load_isolation_table(),
    }
    return build_rrm_manifest(site or site_of(), now, weights, **{**values, **options})


def test_manifest_is_the_same_for_equal_runs(run):
    site = site_of()
    shuffled = replace(site, radios=site.radios[::-1])
    first, second = (run(s)[3]["plan"]["manifest_sha256"] for s in (site, shuffled))
    assert first == second == canonical_sha256(manifest())
    assert manifest(budget_seconds=2) == manifest()


def test_manifest_binds_every_input():
    site = site_of()
    louder = dict(site.measured_rssi_qdbm)
    louder[next(iter(louder))] += 1
    tighter = replace(load_isolation_table(), rules={})
    others = [
        manifest(replace(site, measured_rssi_qdbm=louder)),
        manifest(replace(site, dfs_non_occupancy_until={52: LATER})),
        manifest(now=LATER),
        manifest(weights=replace(WEIGHTS, lambda_v_milli=1)),
        manifest(solver="greedy"),
        manifest(solver="cpsat"),
        manifest(budget_seconds=2.5),
        manifest(model=PathLossModel(exponent_milli=2000)),
        manifest(isolation=tighter),
    ]
    with patch("vera_tdma.core.manifest.git_sha", return_value="0" * 40):
        others.append(manifest())
    assert len({canonical_sha256(m) for m in (manifest(), *others)}) == len(others) + 1
    assert others[0]["rssi_sha256"] != manifest()["rssi_sha256"] == others[1]["rssi_sha256"]


def test_manifest_records_versions_and_calibration():
    data = manifest()
    assert data["ramp_calibrated"] is True
    assert "not measured" in data["interference"]["ramp_basis"]
    assert data["weights_calibrated"] is False
    assert data["weights"] == WEIGHTS.to_dict()
    assert data["now"] == "2026-12-16T12:00:00+00:00"
    assert set(data["tables_sha256"]) == {
        "channels", "puncturing", "interference_ramp", "isolation",
    }  # fmt: skip
    assert data["ortools_version"] is None
    with patch("vera_tdma.core.manifest._version", side_effect=lambda name: f"{name} 1"):
        assert manifest(solver="cpsat")["ortools_version"] == "ortools 1"

    def leaves(value):
        if isinstance(value, dict):
            return [x for v in value.values() for x in leaves(v)]
        return [value]

    assert not any(isinstance(x, float) for x in leaves(data))


# --- Options and input errors ---------------------------------------------


def test_rssi_file_replaces_the_reports_of_the_site(run, tmp_path):
    site = site_of()
    first, second = site.radios[0].radio_id, site.radios[1].radio_id
    reports = tmp_path / "rssi.csv"
    reports.write_text(
        f"source,receiver,rssi_dbm\n{first},{second},-60\nrogue,{second},-50\n", encoding="utf-8"
    )
    code, _, err, data = run(site, "--rssi", str(reports))
    assert code == 0
    assert "1 radios that are not in the site, such as 'rogue'" in err
    expected = replace(
        site, measured_rssi_qdbm={(first, second): -240, ("rogue", second): -200}
    )
    assert data["manifest"] == manifest(expected)


def test_isolation_file_binds_solver_and_verifier(run, tmp_path):
    grant = AfcGrant(frozenset(range(1, 94, 4)), 144, LATER)
    radios = (Radio("a5", "a", "5g", 72), Radio("a6", "a", "6g", 72, afc=(grant,)))
    site = SitePlan("s", "US", radios)
    table = tmp_path / "strict.yaml"
    table.write_text("rules:\n  - {bands: [5g, 6g], min_gap_mhz: 900}\n", encoding="utf-8")
    strict = load_isolation_file(table)

    def gap(data):
        plan = PlanResult.from_dict(data["plan"]).assignment
        assert verify_rrm_plan(site, plan, NOW, WEIGHTS, isolation=strict).valid is (
            US.gap_mhz(plan["a5"], plan["a6"]) >= 900
        )
        return US.gap_mhz(plan["a5"], plan["a6"])

    code, _, _, data = run(site, "--isolation", str(table))
    assert (code, data["manifest"]["isolation_sku"]) == (0, "strict")
    assert gap(data) >= 900

    # A plan that only the packaged table allows must fail the gate's own audit.
    close = {
        "a5": next(o for o in US.options["5g"] if o.subchannels == {165}),
        "a6": next(o for o in US.options["6g"] if o.subchannels == {93} and o.power_mode == "LPI"),
    }
    assert verify_rrm_plan(site, close, NOW, WEIGHTS).valid
    with returns(close):
        code, _, _, data = run(site, "--isolation", str(table))
    assert (code, data["publication"]["source"]) == (0, "greedy")
    assert [v["code"] for v in data["publication"]["rejected_violations"]] == ["CHASSIS_ISOLATION"]

    table.write_text("rules:\n  - {bands: [5g, 6g], min_gap_mhz: 9000}\n", encoding="utf-8")
    (tmp_path / "plan.json").unlink()
    assert run(site, "--isolation", str(table))[0] == 1
    assert run(site, "--isolation", "default")[0] == 0


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[]",
        "rules: 5",
        "rules: [{bands: [5g, 6g]}]",
        "rules: [{bands: [5g, 6g], min_gap_mhz: '300'}]",
        "rules: [{bands: [5g, 6g], min_gap_mhz: .nan}]",
        "rules: [{bands: [5g, 7g], min_gap_mhz: 300}]",
        "rules: [",
    ],
)
def test_bad_isolation_files_are_input_errors(run, tmp_path, text):
    table = tmp_path / "bad.yaml"
    table.write_text(text, encoding="utf-8")
    with pytest.raises(SiteLoadError):
        load_isolation_file(table)
    code, out, err, data = run(site_of(), "--isolation", str(table))
    assert (code, out, data) == (2, "", None)
    assert err.startswith("error:")


def test_bad_input_exits_with_2(run, tmp_path):
    site = site_of()
    missing = str(tmp_path / "missing.json")
    cases = [
        (site, ["--rssi", missing]),
        (site, ["--isolation", "no-such-sku"]),
        (site, ["--budget-seconds", "0"]),
        (site, ["--budget-seconds", "nan"]),
        (replace(site, region="XX"), []),
        (SitePlan("empty", "US", ()), []),
        # Two radios and nothing to derive their interference from.
        (replace(site, measured_rssi_qdbm={}, ap_coordinates_m={}), []),
    ]
    for case, options in cases:
        code, out, err, data = run(case, *options)
        assert (code, out, data) == (2, "", None), options
        assert err.startswith("error:")
    assert main(["rrm", "--site", missing]) == 2


@pytest.mark.parametrize(
    "options", [["--solver", "magic"], ["--now", "noon"], ["--now", "2026-12-16T12:00:00"], []]
)
def test_usage_errors_exit_with_2(options):
    required = ["--site", "x.json"] if options else []
    with pytest.raises(SystemExit) as stopped:
        main(["rrm", *required, *options])
    assert stopped.value.code == 2


def test_other_time_zones_are_converted(run):
    data = run(site_of(), "--now", "2026-12-16T17:30:00+05:30")[3]
    assert data["manifest"]["now"] == "2026-12-16T12:00:00+00:00"


def test_missing_ortools_is_announced(run):
    with (
        patch("vera_tdma.cli_rrm.find_spec", return_value=None),
        patch("vera_tdma.rrm.solvers.cpsat_rrm.find_spec", return_value=None),
    ):
        code, _, err, data = run(site_of(), "--solver", "cpsat")
    assert code == 0
    assert "OR-Tools is not installed" in err
    assert data["solver"]["used_cpsat"] is False
