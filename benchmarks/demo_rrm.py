"""End-to-end demonstration of the RRM planner on synthetic sites.

    python benchmarks/demo_rrm.py --output-dir demo_output --budget-seconds 4

Plans each site through the publication gate, adds Wi-Fi 8 coordination proposals,
checks everything with the independent verifier, and writes one HTML report per
site and ``summary.json``. The sites are generated, not measured.
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Any

from generators import NOW, generate_site

from vera_tdma.cli_rrm import build_output
from vera_tdma.core.gate import RRM_SOLVERS, evaluate_rrm_publication
from vera_tdma.core.manifest import build_rrm_manifest
from vera_tdma.io.html_report import render_rrm_html_report
from vera_tdma.rrm.channels import load_channel_table, load_isolation_table
from vera_tdma.rrm.interference import DEFAULT_PATH_LOSS
from vera_tdma.rrm.model import CosrLimits, PlanResult, RrmWeights, SitePlan
from vera_tdma.rrm.wifi8_coordination import plan_coordination


@dataclass(frozen=True)
class Scenario:
    name: str
    site: SitePlan
    limits: CosrLimits = CosrLimits()  # noqa: RUF009 (immutable)


def scenarios() -> list[Scenario]:
    office = generate_site("multi_floor_office", 60, 0)
    channels = load_channel_table("US").subchannels["5g"]
    radar = {s: NOW + timedelta(minutes=30) for s, entry in channels.items() if entry.dfs}
    return [
        Scenario("office", generate_site("multi_floor_office", 50, 0)),
        Scenario("auditorium", generate_site("auditorium", 40, 0)),
        Scenario("tri-band-office", generate_site("multi_floor_office", 20, 0, tri_band=True)),
        # Few channels and small cells (-58 dBm at the edge): where Co-SR can work.
        Scenario(
            "small-cells-no-dfs",
            replace(office, site_id=f"{office.site_id}-no-dfs", dfs_non_occupancy_until=radar),
            CosrLimits(cell_edge_qdbm=-232),
        ),
    ]


def run(scenario: Scenario, solver: str, budget_seconds: float) -> tuple[dict[str, Any], str]:
    """Plan one site; returns its metrics and its report."""
    site, weights, isolation = scenario.site, RrmWeights(), load_isolation_table()
    started = time.monotonic()
    decision = evaluate_rrm_publication(
        site, NOW, weights, solver=solver, budget_seconds=budget_seconds, isolation=isolation
    )
    seconds = time.monotonic() - started
    if decision.assignment is None:
        raise RuntimeError(f"{scenario.name}: {decision.detail}")
    manifest = build_rrm_manifest(
        site,
        NOW,
        weights,
        solver=solver,
        budget_seconds=budget_seconds,
        model=DEFAULT_PATH_LOSS,
        isolation=isolation,
    )
    output = build_output(site, decision, manifest)
    plan = PlanResult.from_dict(output["plan"])
    proposals = plan_coordination(site, plan.assignment, limits=scenario.limits)
    # Verifies the plan and the proposals once more, and raises if anything is wrong.
    report = render_rrm_html_report(
        site,
        plan,
        now=NOW,
        weights=weights,
        isolation=isolation,
        coordination=proposals,
        limits=scenario.limits,
    )
    metrics = {
        "site": scenario.name,
        "radios": len(site.radios),
        "status": plan.status,
        "seconds": round(seconds, 2),
        "live_cost_milli": plan.live_cost_milli,
        "cost_milli": plan.cost_milli,
        "interference_milli": output["cost_breakdown"]["interference_milli"],
        "solver_status": output["solver"]["status"] if output["solver"] else None,
        "cotdma_groups": len(proposals.txop_groups),
        "cosr_pairs": len(proposals.cosr_pairs),
        "primary_loss_before_milli": proposals.primary_loss_before_milli,
        "primary_loss_after_cosr_milli": proposals.primary_loss_after_cosr_milli,
        "primary_loss_after_milli": proposals.primary_loss_after_milli,
        "offered_milli": proposals.offered_milli,
        "carried_contending_milli": proposals.carried_contending_milli,
        "carried_coordinated_milli": proposals.carried_coordinated_milli,
        "manifest_sha256": plan.manifest_sha256,
    }
    return metrics, report


def units(milli: int | None) -> str:
    return "-" if milli is None else f"{milli / 1000:.1f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Demonstrate the RRM planner.")
    parser.add_argument("--output-dir", type=Path, default=Path("demo_output"))
    parser.add_argument("--solver", choices=RRM_SOLVERS, default="tabu")
    parser.add_argument("--budget-seconds", type=float, default=4.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("In units of one fully busy 20 MHz channel. Cost: lower is better.\n")
    print(
        f"{'Site':<20}{'Radios':>7}{'Time':>7}{'Live cost':>11}{'Plan cost':>11}"
        f"{'Co-TDMA':>9}{'Co-SR':>7}{'Primary loss':>17}{'Load carried':>17}"
    )
    summary = []
    for scenario in scenarios():
        m, report = run(scenario, args.solver, args.budget_seconds)
        summary.append(m)
        (args.output_dir / f"{scenario.name}.html").write_text(report, encoding="utf-8")
        loss, carried = (
            f"{units(m[before])} -> {units(m[after])}"
            for before, after in (
                ("primary_loss_before_milli", "primary_loss_after_milli"),
                ("carried_contending_milli", "carried_coordinated_milli"),
            )
        )
        print(
            f"{m['site']:<20}{m['radios']:>7}{m['seconds']:>6.1f}s"
            f"{units(m['live_cost_milli']):>11}{units(m['cost_milli']):>11}"
            f"{m['cotdma_groups']:>9}{m['cosr_pairs']:>7}{loss:>17}{carried:>17}",
            flush=True,
        )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nReports: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
