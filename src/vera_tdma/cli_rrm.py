"""The ``rrm`` command: plan the radios of a site and publish only a verified plan."""

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from .core.gate import (
    BOUND_CONTRADICTION,
    RRM_SOLVERS,
    TRIPWIRE_EXIT_CODE,
    RrmDecision,
    evaluate_rrm_publication,
)
from .core.manifest import build_rrm_manifest, canonical_sha256
from .io.html_report import render_rrm_html_report
from .io.loaders import load_isolation_file, load_rssi_matrix, load_site_plan
from .rrm.channels import IsolationTable, load_isolation_table
from .rrm.interference import DEFAULT_PATH_LOSS
from .rrm.model import BANDS, ChannelOption, PlanResult, RrmWeights, SitePlan
from .rrm.solvers.cpsat_rrm import STATUS_BUDGET_STOP
from .rrm.wifi8_coordination import plan_coordination

OUTPUT_SCHEMA = "vera-rrm-plan/1"


def main(argv: Sequence[str]) -> int:
    """Run ``vera-tdma rrm``; returns a process exit code."""
    args = _build_parser().parse_args(argv)
    try:
        site = load_site_plan(args.site)
        if not site.radios:
            raise ValueError("the site has no radios")
        if args.rssi is not None:
            site = replace(site, measured_rssi_qdbm=load_rssi_matrix(args.rssi))
            _warn_about_strangers(site)
        isolation = _isolation(args.isolation or site.sku)
        now = args.now or datetime.now(timezone.utc)
        weights = RrmWeights()
        if args.solver == "cpsat" and find_spec("ortools") is None:
            print(
                "warning: OR-Tools is not installed, so cpsat runs the tabu search only "
                "(pip install 'vera-tdma[cpsat]')",
                file=sys.stderr,
            )
        decision = evaluate_rrm_publication(
            site,
            now,
            weights,
            solver=args.solver,
            budget_seconds=args.budget_seconds,
            isolation=isolation,
        )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if decision.assignment is None:
        print(_withheld_report(decision))
        for option, path in (("--output", args.output), ("--html-report", args.html_report)):
            if path:
                print(
                    f"error: {option} not written because no plan is published", file=sys.stderr
                )
        return TRIPWIRE_EXIT_CODE if decision.tripwire == BOUND_CONTRADICTION else 1

    manifest = build_rrm_manifest(
        site,
        now,
        weights,
        solver=args.solver,
        budget_seconds=args.budget_seconds,
        model=DEFAULT_PATH_LOSS,
        isolation=isolation,
    )
    result = build_output(site, decision, manifest)
    print(_report(site, decision, result))
    if args.output:
        try:
            Path(args.output).write_text(
                json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            print(f"error: could not write output file '{args.output}': {exc}", file=sys.stderr)
            return 2
    if args.html_report:
        try:
            report = render_rrm_html_report(
                site,
                PlanResult.from_dict(result["plan"]),
                now=now,
                weights=weights,
                isolation=isolation,
                coordination=plan_coordination(site, decision.assignment),
            )
            Path(args.html_report).write_text(report, encoding="utf-8")
        except (OSError, ValueError) as exc:
            print(f"error: no report in '{args.html_report}': {exc}", file=sys.stderr)
            return 2
    return 0


def build_output(
    site: SitePlan, decision: RrmDecision, manifest: dict[str, Any]
) -> dict[str, Any]:
    """The JSON form of a published plan; ``plan`` reads back as a ``PlanResult``."""
    checked, candidate = decision.verification, decision.candidate
    if decision.assignment is None or checked is None or checked.cost_milli is None:
        raise ValueError("only a verified plan has an output")
    losses = dict(checked.radio_loss_milli or {})
    plan = PlanResult(
        status=decision.status,  # type: ignore[arg-type]
        assignment=decision.assignment,
        cost_milli=checked.cost_milli,
        live_cost_milli=decision.live_cost_milli,
        heuristic_cost_milli=None if candidate is None else candidate.greedy_cost_milli,
        proven_bound_milli=None if candidate is None else candidate.proven_bound_milli,
        manifest_sha256=canonical_sha256(manifest),
        violations=(),
    ).to_dict()
    return {
        "schema": OUTPUT_SCHEMA,
        "plan": plan,
        "plan_sha256": canonical_sha256(plan["assignment"]),
        "publication": {
            "source": decision.source,
            "detail": decision.detail,
            "rejection": decision.rejection,
            "rejected_violations": [v.to_dict() for v in decision.rejected_violations],
        },
        "cost_breakdown": {
            "interference_milli": sum(losses.values()),
            "width_reward_milli": checked.width_reward_milli,
            "churn_milli": checked.churn_milli,
            "radio_loss_milli": losses,
            "band_loss_milli": {
                band: sum(losses[radio.radio_id] for radio in site.radios if radio.band == band)
                for band in BANDS
                if any(radio.band == band for radio in site.radios)
            },
        },
        "solver": None
        if candidate is None
        else {
            "status": candidate.status,
            "cost_milli": candidate.cost_milli,
            "proven_bound_milli": candidate.proven_bound_milli,
            "gap_milli": (
                None
                if candidate.proven_bound_milli is None
                else candidate.cost_milli - candidate.proven_bound_milli
            ),
            "used_cpsat": candidate.used_cpsat,
        },
        "manifest": manifest,
    }


def _report(site: SitePlan, decision: RrmDecision, result: dict[str, Any]) -> str:
    plan, cost, solver = result["plan"], result["cost_breakdown"], result["solver"]
    assignment = decision.assignment or {}
    width = max(len("Radio"), *(len(radio.radio_id) for radio in site.radios))
    rows = []
    for radio in site.radios:
        option = assignment[radio.radio_id]
        moved = radio.live_option is not None and radio.live_option.sort_key != option.sort_key
        rows.append(
            f"  {radio.radio_id:<{width}}  {radio.band:<4}  {option.primary:>7}  "
            f"{option.width_mhz:>5}  {_channels(option):<22}  {option.power_mode:<5}  "
            f"{radio.eirp_qdbm / 4:>8.2f}  {cost['radio_loss_milli'][radio.radio_id]:>6}"
            + ("  moved" if moved else "")
        )
    live = plan["live_cost_milli"]
    lines = [
        "VERA RRM Plan",
        "=============",
        "",
        f"Site: {site.site_id} (region {site.region}, {len(site.radios)} radios)",
        f"Publication: {plan['status']} ({decision.detail})",
        "",
        f"  {'Radio':<{width}}  Band  Primary    MHz  {'Channels':<22}  Power  EIRP dBm    Loss",
        *rows,
        "",
        "Cost (milli 20 MHz-equivalent airtime, lower is better)",
        f"  Interference:  {cost['interference_milli']}"
        + (
            " (" + ", ".join(f"{b}: {loss}" for b, loss in cost["band_loss_milli"].items()) + ")"
            if len(cost["band_loss_milli"]) > 1
            else ""
        ),
        f"  Width reward: -{cost['width_reward_milli']}",
        f"  Churn:         {cost['churn_milli']}",
        f"  Total:         {plan['cost_milli']}",
        "  Live plan:     "
        + ("none, or not legal now" if live is None else f"{live} (gain {live - plan['cost_milli']})"),
        "",
        "Solver",
    ]
    if solver is None:
        lines.append("  No plan")
    else:
        bound = solver["proven_bound_milli"]
        lines.append(f"  Status: {solver['status']}")
        lines.append(f"  Own cost of its plan: {solver['cost_milli']}")
        lines.append(
            "  Proven bound: none, so the distance to the optimum is unknown"
            if bound is None
            else f"  Proven bound on that cost: {bound} (gap {solver['gap_milli']})"
        )
        if solver["status"] == STATUS_BUDGET_STOP:
            lines.append("  The time budget ended the search; another run may find another plan")
    for violation in decision.rejected_violations:
        lines.append(f"  Rejected: {violation.radio_id}: {violation.code}: {violation.message}")
    lines += [
        "",
        f"Interference ramp: {result['manifest']['interference']['ramp_basis']}",
        "Cost weights: placeholders, not calibrated",
        f"Plan SHA-256: {result['plan_sha256']}",
        f"Manifest SHA-256: {plan['manifest_sha256']}",
    ]
    return "\n".join(lines)


def _withheld_report(decision: RrmDecision) -> str:
    lines = ["PLAN WITHHELD", f"  {decision.detail}"]
    if decision.tripwire is not None:
        lines.append(f"  Tripwire: {decision.tripwire}")
    failed = decision.verification.violations if decision.verification is not None else ()
    for title, violations in (
        ("Solver's plan", decision.rejected_violations),
        ("Last plan checked", failed),
    ):
        if violations:
            lines.append(f"  {title}:")
            lines += [f"    {v.radio_id}: {v.code}: {v.message}" for v in violations]
    return "\n".join(lines)


def _channels(option: ChannelOption) -> str:
    """The block as a range, for example ``36-48 without 44``."""
    block = sorted(option.subchannels)
    text = str(block[0]) if len(block) == 1 else f"{block[0]}-{block[-1]}"
    if option.punctured:
        text += " without " + ",".join(map(str, sorted(option.punctured)))
    return text


def _isolation(name: str) -> IsolationTable:
    """A packaged SKU, or a file if the name could not be a SKU."""
    if re.fullmatch(r"[A-Za-z0-9_-]+", name):
        return load_isolation_table(name)
    return load_isolation_file(name)


def _warn_about_strangers(site: SitePlan) -> None:
    known = {radio.radio_id for radio in site.radios}
    strangers = sorted({r for pair in site.measured_rssi_qdbm for r in pair} - known)
    if strangers:
        print(
            f"warning: the RSSI file names {len(strangers)} radios that are not in the site, "
            f"such as {strangers[0]!r}; their reports are ignored",
            file=sys.stderr,
        )


def _time(text: str) -> datetime:
    try:
        # Python 3.10 does not read the "Z" suffix.
        value = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an ISO 8601 time") from None
    if value.tzinfo is None:
        raise argparse.ArgumentTypeError(f"{text!r} has no time zone; add Z for UTC")
    return value.astimezone(timezone.utc)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vera-tdma rrm",
        description="Plan channels, widths and power modes, and publish only a verified plan.",
        epilog=(
            "Exit status: 0 published, 1 withheld, 2 invalid input, "
            f"{TRIPWIRE_EXIT_CODE} the solver contradicted its own bound."
        ),
    )
    parser.add_argument("--site", required=True, help="site file (JSON)")
    parser.add_argument(
        "--rssi", help="neighbor reports (JSON or CSV); replaces all those in the site file"
    )
    parser.add_argument(
        "--isolation",
        metavar="SKU_OR_PATH",
        help="chassis isolation: a packaged SKU, or a YAML file (default: the site's SKU)",
    )
    parser.add_argument("--solver", choices=RRM_SOLVERS, default="tabu", help="default: tabu")
    parser.add_argument(
        "--budget-seconds",
        type=float,
        default=2.0,
        help="time for the solver, without loading and verification (default: 2.0)",
    )
    parser.add_argument(
        "--now",
        type=_time,
        help="time at which radar and AFC rules apply, ISO 8601 (default: the current time)",
    )
    parser.add_argument("--output", help="write the plan as JSON, only if one is published")
    parser.add_argument(
        "--html-report",
        metavar="PATH",
        help="write the plan as one HTML page, with Wi-Fi 8 coordination proposals",
    )
    return parser
