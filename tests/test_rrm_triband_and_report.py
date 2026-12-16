"""Joint planning of co-located radios, the HTML report and the demo."""

import importlib.util
import json
import re
import sys
from dataclasses import replace
from datetime import timedelta
from functools import cache
from html.parser import HTMLParser
from itertools import combinations, product
from pathlib import Path
from unittest.mock import patch

import pytest

from vera_tdma.cli import main
from vera_tdma.core import gate
from vera_tdma.io.html_report import render_rrm_html_report
from vera_tdma.rrm.channels import (
    allowed_options,
    load_channel_table,
    load_isolation_table,
    parse_isolation_table,
)
from vera_tdma.rrm.model import CosrPair, PlanResult, Radio, RrmWeights, SitePlan
from vera_tdma.rrm.solvers import cpsat_rrm, heuristic
from vera_tdma.rrm.solvers.cpsat_rrm import solve_rrm
from vera_tdma.rrm.solvers.heuristic import solve_heuristic
from vera_tdma.rrm.solvers.problem import RrmProblem
from vera_tdma.rrm.wifi8_coordination import plan_coordination
from vera_tdma.verify.rrm_verifier import verify_rrm_plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import demo_rrm
import generators

NOW = generators.NOW
US = load_channel_table("US")
WEIGHTS = RrmWeights()
# Stricter than the packaged table, so that it decides the choice of many radios.
STRICT = parse_isolation_table(
    "strict",
    {
        "rules": [
            {"bands": ["2g4", "5g"], "min_gap_mhz": 2800},
            {"bands": ["2g4", "6g"], "min_gap_mhz": 0},
            {
                "bands": ["5g", "6g"],
                "min_gap_mhz": 700,
                "reduced": {"min_gap_mhz": 400, "max_eirp_backoff_qdb": 12},
            },
        ]
    },
)
needs_cpsat = pytest.mark.skipif(
    importlib.util.find_spec("ortools") is None, reason="needs the cpsat extra"
)


@cache
def tri(family="multi_floor_office", n_aps=10, seed=0):
    return generators.generate_site(family, n_aps, seed, tri_band=True)


def quieter(site, eirp=72):
    """The same site with room for a power backoff."""
    return replace(site, radios=tuple(replace(r, eirp_qdbm=eirp) for r in site.radios))


def assert_chassis_rules(site, plan, isolation):
    """Gap and backoff straight from the table, without solver or verifier."""
    reduced = 0
    for a, b in combinations(site.radios, 2):
        if a.ap_id != b.ap_id:
            continue
        one, two = plan[a.radio_id], plan[b.radio_id]
        rule = isolation.rule(a.band, b.band)
        gap = US.gap_mhz(one, two)
        if gap >= rule.min_gap_mhz:
            continue
        assert rule.reduced_min_gap_mhz is not None
        assert gap >= rule.reduced_min_gap_mhz
        for radio, option in ((a, one), (b, two)):
            assert radio.eirp_qdbm <= US.max_eirp_qdbm(option) - rule.max_eirp_backoff_qdb
        reduced += 1
    return reduced


# --- Generator ------------------------------------------------------------


@pytest.mark.parametrize("family", generators.FAMILIES)
def test_tri_band_sites_have_three_radios_per_ap(family):
    site = tri(family, 40)
    by_ap = {}
    for radio in site.radios:
        by_ap.setdefault(radio.ap_id, []).append(radio.band)
    assert len(by_ap) == 40
    assert all(sorted(bands) == ["2g4", "5g", "6g"] for bands in by_ap.values())
    live = {radio.radio_id: radio.live_option for radio in site.radios}
    assert verify_rrm_plan(site, live, NOW, WEIGHTS).valid
    assert site == generators.generate_site(family, 40, 0, ("2g4", "5g", "6g"))


# --- Joint solving --------------------------------------------------------


@pytest.mark.parametrize("family", generators.FAMILIES)
@pytest.mark.parametrize("isolation", [load_isolation_table(), STRICT], ids=lambda t: t.sku)
def test_tri_band_plans_respect_chassis_rules(family, isolation):
    n_aps = 40 if family == "auditorium" else 20
    reduced = 0
    for site in (tri(family, n_aps), quieter(tri(family, n_aps))):
        found = solve_heuristic(
            site, NOW, WEIGHTS, isolation=isolation, deadline=gate.time.monotonic() + 2
        )
        audit = verify_rrm_plan(site, found.assignment, NOW, WEIGHTS, isolation=isolation)
        assert audit.violations == ()
        assert audit.cost_milli <= found.cost_milli <= found.greedy_cost_milli
        reduced += assert_chassis_rules(site, found.assignment, isolation)
    if isolation is STRICT:
        assert reduced > 0  # the backoff tier was in use, not just avoided


@needs_cpsat
@pytest.mark.parametrize("isolation", [load_isolation_table(), STRICT], ids=lambda t: t.sku)
def test_cpsat_respects_chassis_rules(isolation):
    for site in (tri(n_aps=6), quieter(tri(n_aps=6)), tri(n_aps=12)):
        found = solve_rrm(
            site, NOW, WEIGHTS, isolation=isolation, deadline=gate.time.monotonic() + 6
        )
        assert verify_rrm_plan(site, found.assignment, NOW, WEIGHTS, isolation=isolation).valid
        assert_chassis_rules(site, found.assignment, isolation)


def test_forbidden_options_match_a_direct_evaluation():
    """The grouped lookup agrees with the rule applied to every pair of options."""
    for site, isolation in product((tri(), quieter(tri())), (load_isolation_table(), STRICT)):
        problem = RrmProblem(site, NOW, WEIGHTS, isolation=isolation)
        for v, u in [(a, b) for a in range(9) for b in problem.partners[a]]:
            first, second = site.radios[v], site.radios[u]
            for choice in range(0, len(problem.domains[u].options), 7):
                theirs = problem.domains[u].options[choice]
                expected = set()
                for index, mine in enumerate(problem.domains[v].options):
                    backoff = isolation.required_backoff_qdb(
                        first.band, second.band, US.gap_mhz(mine, theirs)
                    )
                    if backoff is None or (
                        backoff
                        and (
                            first.eirp_qdbm > US.max_eirp_qdbm(mine) - backoff
                            or second.eirp_qdbm > US.max_eirp_qdbm(theirs) - backoff
                        )
                    ):
                        expected.add(index)
                assert problem.forbidden(v, u, choice) == expected


def test_joint_moves_state_their_exact_gain():
    """Trades and chassis moves change the cost by what they promise, and stay legal."""
    moves = 0
    for seed in range(4):
        site = tri("mixed_eirp_duty", 20, seed)
        problem = RrmProblem(site, NOW, WEIGHTS, isolation=STRICT)
        state = heuristic._greedy(problem)
        rng = heuristic.random.Random(seed)
        tabu = [[0] * len(costs) for costs in problem.alone]
        for _ in range(40):
            heuristic._kick(state, list(state.plan), rng)
            for find in (heuristic._best_chassis_move, heuristic._best_swap):
                before = state.cost
                step = find(state, tabu, 1, 0)
                for v, option in step:
                    state.assign(v, option)
                assert problem.is_valid(state.plan)
                assert state.cost == problem.cost(state.plan)
                assert state.cost < before or not step
                moves += find is heuristic._best_chassis_move and bool(step)
    assert moves > 10


def test_a_chassis_move_escapes_where_single_moves_are_stuck():
    """Each radio blocks the other's better channel, so they can only move together."""
    radios = (Radio("a5", "a", "5g", 72), Radio("a6", "a", "6g", 72))
    site = SitePlan("s", "US", radios)
    isolation = parse_isolation_table(
        "apart", {"rules": [{"bands": ["5g", "6g"], "min_gap_mhz": 1000}]}
    )
    problem = RrmProblem(site, NOW, WEIGHTS, isolation=isolation)
    state = heuristic._State(problem)
    five, six = (problem.domains[v].options for v in range(2))
    # A 20 MHz channel at the top of 5 GHz leaves 6 GHz only its upper end, and so on.
    start = next(
        (a, b)
        for a, o in enumerate(five)
        for b, p in enumerate(six)
        if o.primary == 165 and p.width_mhz == 20 and 1000 <= US.gap_mhz(o, p) < 1040
    )
    for v, option in enumerate(start):
        state.assign(v, option)
    tabu = [[0] * len(costs) for costs in problem.alone]
    step = heuristic._best_chassis_move(state, tabu, 1, 0)
    assert len(step) == 2
    before = state.cost
    for v, option in step:
        state.assign(v, option)
    assert state.cost < before
    assert problem.is_valid(state.plan)


@needs_cpsat
def test_one_tri_band_chassis_is_solved_to_the_optimum():
    """All radios of one AP, against every combination of their options."""
    site = quieter(replace(tri(), radios=tri().radios[:3]))
    weights = RrmWeights({"2g4": 100, "5g": 700, "6g": 1000})
    options = [
        [o for o in allowed_options(r, site, NOW) if r.eirp_qdbm <= US.max_eirp_qdbm(o)]
        for r in site.radios
    ]
    # Options differ only in edges, power limit, width and whether they are live.
    distinct = [
        list(
            {
                (US.edges_mhz(o), US.max_eirp_qdbm(o), o == r.live_option): o for o in found
            }.values()
        )
        for r, found in zip(site.radios, options, strict=True)
    ]
    ids = [radio.radio_id for radio in site.radios]
    best = min(
        audit.cost_milli
        for combination in product(*distinct)
        if (
            audit := verify_rrm_plan(
                site, dict(zip(ids, combination, strict=True)), NOW, weights, isolation=STRICT
            )
        ).valid
    )
    result = solve_rrm(site, NOW, weights, isolation=STRICT)
    assert (result.status, result.cost_milli) == ("OPTIMAL", best)
    with patch.object(cpsat_rrm, "find_spec", return_value=None):
        assert solve_rrm(site, NOW, weights, isolation=STRICT).cost_milli == best


def test_each_band_earns_its_own_width_reward():
    site = quieter(replace(tri(), radios=tri().radios[:3]))
    widths = {}
    for band in ("5g", "6g"):
        beta = {"2g4": 0, "5g": 0, "6g": 0, band: 1000}
        plan = solve_heuristic(site, NOW, RrmWeights(beta, lambda_v_milli=1)).assignment
        widths[band] = {o.band: o.width_mhz for o in plan.values()}[band]
    assert widths == {"5g": 160, "6g": 320}


def test_tri_band_command_reports_each_band(tmp_path, capsys):
    source, output = tmp_path / "site.json", tmp_path / "plan.json"
    source.write_text(tri().to_json(), encoding="utf-8")
    assert main(["rrm", "--site", str(source), "--output", str(output)]) == 0
    cost = json.loads(output.read_text("utf-8"))["cost_breakdown"]
    assert set(cost["band_loss_milli"]) == {"2g4", "5g", "6g"}
    assert sum(cost["band_loss_milli"].values()) == cost["interference_milli"]
    assert f"2g4: {cost['band_loss_milli']['2g4']}" in capsys.readouterr().out


# --- HTML report ----------------------------------------------------------


class Page(HTMLParser):
    """Collects tags and checks that they nest."""

    VOID = frozenset({"meta", "br"})

    def __init__(self, text):
        super().__init__()
        self.open, self.tags, self.attributes, self.text = [], [], [], []
        self.feed(text)
        self.close()
        assert self.open == []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes += attrs
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes += attrs

    def handle_endtag(self, tag):
        assert self.open.pop() == tag

    def handle_data(self, data):
        self.text.append(data)


def published(site, status="PUBLISHED"):
    plan = solve_heuristic(site, NOW, WEIGHTS, deadline=float("-inf")).assignment
    cost = verify_rrm_plan(site, plan, NOW, WEIGHTS).cost_milli
    return PlanResult(status, plan, cost, None, None, None, "ab" * 32, ())


def render(site, plan=None, **options):
    plan = plan or published(site)
    return render_rrm_html_report(site, plan, now=NOW, weights=WEIGHTS, **options)


def test_report_is_one_self_contained_page():
    site = tri()
    plan = published(site)
    text = render(site, plan, coordination=plan_coordination(site, plan.assignment))
    page = Page(text)
    assert not {"script", "link", "img", "iframe", "object"} & set(page.tags)
    assert not re.search(r"https?:|url\(|@import|//", text)
    assert not any(name in ("src", "href") or name.startswith("on") for name, _ in page.attributes)
    assert page.tags.count("circle") == len(site.radios)
    shown = " ".join(page.text)
    for radio in site.radios:
        assert radio.radio_id in shown
    for part in ("Passed: US channel rules", "ab" * 32, "Wi-Fi 8", "Co-TDMA", "By band"):
        assert part in shown
    assert text == render(site, plan, coordination=plan_coordination(site, plan.assignment))


def test_report_escapes_names():
    evil = '<script>alert("x")</script>'
    site = tri(n_aps=2)
    site = replace(
        site,
        site_id=evil,
        radios=tuple(replace(r, radio_id=f"{r.radio_id}{evil}") for r in site.radios),
        measured_rssi_qdbm={},
    )
    page = Page(render(site))
    assert "script" not in page.tags
    assert any(evil in text for text in page.text)


def test_report_copes_with_missing_coordinates_and_live_plan():
    site = tri()
    bare = replace(
        site,
        ap_coordinates_m={},
        radios=tuple(replace(r, live_option=None) for r in site.radios),
    )
    page = Page(render(bare))
    assert "circle" not in page.tags
    shown = " ".join(page.text)
    assert "no coordinates" in shown
    assert "no live channel" in shown
    Page(render(SitePlan("one", "US", (Radio("r", "ap", "5g", 72),))))


def test_report_refuses_what_does_not_verify():
    site = tri()
    plan = published(site)
    with pytest.raises(ValueError, match="passes verification"):
        render(site, replace(plan, status="WITHHELD"))
    with pytest.raises(ValueError, match="stated cost"):
        render(site, replace(plan, cost_milli=plan.cost_milli - 1))
    channel = next(
        s for o in plan.assignment.values() if o.band == "5g" for s in o.subchannels
    )
    closed = replace(site, dfs_non_occupancy_until={channel: NOW + timedelta(minutes=30)})
    with pytest.raises(ValueError, match="passes verification"):
        render(closed, plan)
    proposals = plan_coordination(site, plan.assignment)
    a, b = site.radios[0].radio_id, site.radios[1].radio_id  # different bands
    broken = replace(proposals, cosr_pairs=(CosrPair(a, b, 12),))
    with pytest.raises(ValueError, match="coordination"):
        render(site, plan, coordination=broken)


def test_command_writes_the_report_only_for_a_published_plan(tmp_path, capsys):
    source, report = tmp_path / "site.json", tmp_path / "report.html"
    command = ["rrm", "--site", str(source), "--solver", "greedy", "--html-report", str(report)]
    source.write_text(SitePlan("s", "US", (Radio("loud", "ap", "5g", 200),)).to_json(), "utf-8")
    assert main(command) == 1
    assert not report.exists()
    assert "--html-report not written" in capsys.readouterr().err

    source.write_text(tri().to_json(), encoding="utf-8")
    assert main(command) == 0
    digest = re.search(r"Manifest SHA-256: (\w+)", capsys.readouterr().out).group(1)
    assert digest in report.read_text("utf-8")
    assert main([*command[:-1], str(tmp_path / "missing" / "report.html")]) == 2


# --- Demo -----------------------------------------------------------------


def test_demo_writes_reports_and_metrics(tmp_path, capsys):
    arguments = ["demo_rrm.py", "--output-dir", str(tmp_path), "--solver", "greedy"]
    with patch.object(sys, "argv", arguments):
        assert demo_rrm.main() == 0
    summary = json.loads((tmp_path / "summary.json").read_text("utf-8"))
    assert [entry["site"] for entry in summary] == [s.name for s in demo_rrm.scenarios()]
    printed = capsys.readouterr().out
    for entry in summary:
        Page((tmp_path / f"{entry['site']}.html").read_text("utf-8"))
        assert entry["site"] in printed
        assert entry["status"] == "PUBLISHED"
    auditorium = next(entry for entry in summary if entry["site"] == "auditorium")
    assert auditorium["cotdma_groups"] > 0
    assert auditorium["primary_loss_after_milli"] < auditorium["primary_loss_before_milli"]
