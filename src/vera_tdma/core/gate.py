"""The publication gate: the only place that decides what may be published.

* ``PUBLISHED``: the optimized schedule passed independent verification.
* ``PUBLISHED_BASELINE``: it did not, so the verified baseline is published.
* ``WITHHELD``: nothing is published.

Tripwire: a schedule that passes verification with fewer slots than a proven
lower bound is impossible. It means the verifier or the bound is broken, so
neither the schedule nor the fallback can be trusted and nothing is published.

``evaluate_rrm_publication`` applies the same rules to radio plans. Its baseline
is the live plan, and its tripwire a cost below the solver's own proven bound.
"""

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime

from ..rrm.channels import IsolationTable, load_channel_table, load_isolation_table
from ..rrm.interference import DEFAULT_PATH_LOSS, PathLossModel, build_interference
from ..rrm.model import ChannelOption, RrmWeights, SitePlan, Violation, utc
from ..rrm.solvers.cpsat_rrm import (
    STATUS_BUDGET_STOP,
    STATUS_FEASIBLE,
    preload,
    solve_rrm,
)
from ..rrm.solvers.heuristic import solve_heuristic
from ..verification import ScheduleViolation, VerificationResult
from ..verify.rrm_verifier import RrmVerificationResult, verify_rrm_plan

PUBLISHED = "PUBLISHED"
PUBLISHED_BASELINE = "PUBLISHED_BASELINE"
WITHHELD = "WITHHELD"

LOWER_BOUND_TRIPWIRE = "LOWER_BOUND"
BOUND_CONTRADICTION = "BOUND_CONTRADICTION"

# CLI exit status when a tripwire fires (1: withheld, 2: bad input, 3: self-test).
TRIPWIRE_EXIT_CODE = 4


@dataclass(frozen=True)
class GateDecision:
    """What to publish; ``coloring`` is ``None`` exactly when it is withheld."""

    status: str
    detail: str
    coloring: dict[str, int] | None
    verification: VerificationResult | None
    tripwire: str | None = None

    @property
    def slots(self) -> int | None:
        return None if self.coloring is None else len(set(self.coloring.values()))


def gate_baseline(
    coloring: Mapping[str, int],
    verification: VerificationResult | None,
    lower_bound: int,
) -> GateDecision:
    """Decide whether the baseline may serve as the published fallback."""
    if verification is None:
        detail = "baseline schedule could not be verified; nothing published"
        return GateDecision(WITHHELD, detail, None, None)
    if not verification.valid:
        detail = "baseline schedule failed independent verification; nothing published"
        return GateDecision(WITHHELD, detail, None, verification)
    decision = GateDecision(
        PUBLISHED_BASELINE,
        "optimized schedule was rejected; verified DSATUR baseline published",
        dict(coloring),
        verification,
    )
    return check_lower_bound(decision, lower_bound)


def gate_candidate(
    baseline: GateDecision,
    coloring: Mapping[str, int],
    verification: VerificationResult | None,
    lower_bound: int,
) -> GateDecision:
    """Publish the optimized schedule if it verifies, else keep ``baseline``."""
    if baseline.status == WITHHELD or verification is None or not verification.valid:
        return baseline
    decision = GateDecision(
        PUBLISHED,
        "optimized schedule passed independent verification",
        dict(coloring),
        verification,
    )
    return check_lower_bound(decision, lower_bound)


def check_lower_bound(decision: GateDecision, lower_bound: int) -> GateDecision:
    """Withhold a verified schedule that beats a proven lower bound."""
    slots = decision.slots
    if slots is None or slots >= lower_bound:
        return decision
    return replace(
        decision,
        status=WITHHELD,
        detail=(
            f"verified schedule uses {slots} slots, below the proven lower bound of "
            f"{lower_bound}; the verifier or the bound is wrong, nothing published"
        ),
        coloring=None,
        tripwire=LOWER_BOUND_TRIPWIRE,
    )


def withhold_for_matrix(
    decision: GateDecision, problems: tuple[ScheduleViolation, ...]
) -> GateDecision:
    """Withhold a schedule whose slot matrix contradicts its node-to-slot mapping."""
    verification = decision.verification
    if verification is not None:
        verification = replace(
            verification, violations=verification.violations + problems
        )
    return replace(
        decision,
        status=WITHHELD,
        detail="slot matrix is inconsistent with the node-to-slot mapping",
        coloring=None,
        verification=verification,
    )


# --- RRM ------------------------------------------------------------------

RRM_SOLVERS = ("greedy", "tabu", "cpsat")


@dataclass(frozen=True)
class RrmCandidate:
    """What a solver hands to the gate. Costs and bound are the solver's own."""

    assignment: Mapping[str, ChannelOption]
    cost_milli: int
    status: str
    proven_bound_milli: int | None = None
    greedy_cost_milli: int | None = None
    used_cpsat: bool = False


@dataclass(frozen=True)
class RrmDecision:
    """What to publish; ``assignment`` is ``None`` exactly when it is withheld.

    ``source`` names the published plan: ``solver``, ``live`` or ``greedy``.
    ``rejection`` says why the solver's plan was not published, if it was not.
    ``verification`` is that of the published plan, or of the last one to fail.
    """

    status: str
    detail: str
    source: str | None
    assignment: Mapping[str, ChannelOption] | None
    verification: RrmVerificationResult | None
    candidate: RrmCandidate | None
    live_cost_milli: int | None
    rejection: str | None = None
    rejected_violations: tuple[Violation, ...] = ()
    tripwire: str | None = None


def evaluate_rrm_publication(
    site: SitePlan,
    now: datetime,
    weights: RrmWeights,
    *,
    solver: str = "tabu",
    budget_seconds: float = 2.0,
    model: PathLossModel = DEFAULT_PATH_LOSS,
    isolation: IsolationTable | None = None,
) -> RrmDecision:
    """Plan ``site`` and decide what may be published, failing closed.

    1. Run ``solver`` for at most ``budget_seconds`` and audit its plan.
    2. If the plan costs less than the bound the solver proved, publish nothing.
    3. Publish the plan if it passed and improves on the live plan.
    4. Otherwise publish the live plan, or the greedy plan if some radio has no
       live option, provided that it passes the same audit.
    5. Otherwise publish nothing.

    Raises ``ValueError`` only if the request cannot be evaluated at all: an
    unknown solver, region or SKU, a bad budget, or missing interference data.
    """
    if solver not in RRM_SOLVERS:
        raise ValueError(f"solver must be one of: {', '.join(RRM_SOLVERS)}")
    if not (math.isfinite(budget_seconds) and budget_seconds > 0):
        raise ValueError("the budget must be a positive number of seconds")
    now = utc(now, "now")
    # Bad input must surface here, not be mistaken for a solver failure below.
    load_channel_table(site.region)
    table = isolation or load_isolation_table(site.sku)
    build_interference(site, model)

    def audit(plan: Mapping[str, ChannelOption]) -> RrmVerificationResult | None:
        """``None`` means the verifier could not run, which counts as a failure."""
        try:
            return verify_rrm_plan(site, plan, now, weights, model, table)
        except Exception:  # noqa: BLE001 (whatever went wrong, the plan is unproven)
            return None

    live = {r.radio_id: r.live_option for r in site.radios if r.live_option is not None}
    cold_start = len(live) < len(site.radios)
    live_audit = None if cold_start else audit(live)
    live_cost = live_audit.cost_milli if live_audit is not None and live_audit.valid else None

    candidate: RrmCandidate | None = None
    checked: RrmVerificationResult | None = None
    try:
        candidate = run_rrm_solver(
            site, now, weights, solver, budget_seconds=budget_seconds, model=model, isolation=table
        )
    except Exception as exc:  # noqa: BLE001 (any solver failure leads to the baseline)
        rejection = f"the solver raised {type(exc).__name__}: {exc}"
    else:
        checked = audit(candidate.assignment)
        bound = candidate.proven_bound_milli
        if bound is not None and candidate.cost_milli < bound:
            return RrmDecision(
                status=WITHHELD,
                detail=(
                    f"the solver's plan costs {candidate.cost_milli}, below its proven lower "
                    f"bound of {bound}; the solver is wrong, nothing published"
                ),
                source=None,
                assignment=None,
                verification=checked,
                candidate=candidate,
                live_cost_milli=live_cost,
                tripwire=BOUND_CONTRADICTION,
            )
        if checked is None:
            rejection = "the independent verifier could not run on the solver's plan"
        elif not checked.valid:
            rejection = "the independent verifier rejected the solver's plan"
        elif (
            live_cost is not None
            and checked.cost_milli is not None
            and checked.cost_milli >= live_cost
        ):
            rejection = "the solver's plan is no cheaper than the live plan"
        else:
            return RrmDecision(
                status=PUBLISHED,
                detail="the solver's plan passed independent verification",
                source="solver",
                assignment=dict(candidate.assignment),
                verification=checked,
                candidate=candidate,
                live_cost_milli=live_cost,
            )

    source, fallback, fallback_audit = "live", dict(live), live_audit
    if cold_start:
        source, fallback = "greedy", {}
        try:
            greedy = run_rrm_solver(
                site, now, weights, "greedy", budget_seconds=1, model=model, isolation=table
            )
            fallback = dict(greedy.assignment)
            fallback_audit = audit(fallback)
        except Exception:  # noqa: BLE001 (no fallback, so nothing is published)
            fallback_audit = None
    passed = fallback_audit is not None and fallback_audit.valid
    return RrmDecision(
        status=PUBLISHED_BASELINE if passed else WITHHELD,
        detail=(
            f"{rejection}; "
            + (
                f"the verified {source} plan is published"
                if passed
                else f"the {source} plan failed verification too, nothing published"
            )
        ),
        source=source if passed else None,
        assignment=fallback if passed else None,
        verification=fallback_audit,
        candidate=candidate,
        live_cost_milli=live_cost,
        rejection=rejection,
        rejected_violations=checked.violations if checked is not None else (),
    )


def run_rrm_solver(
    site: SitePlan,
    now: datetime,
    weights: RrmWeights,
    solver: str,
    *,
    budget_seconds: float,
    model: PathLossModel,
    isolation: IsolationTable,
) -> RrmCandidate:
    """Run one of ``RRM_SOLVERS``. Loading OR-Tools does not count as solving."""
    if solver == "cpsat":
        preload()
    deadline = time.monotonic() + budget_seconds
    if solver == "cpsat":
        best = solve_rrm(site, now, weights, model=model, isolation=isolation, deadline=deadline)
        return RrmCandidate(
            assignment=best.assignment,
            cost_milli=best.cost_milli,
            status=best.status,
            proven_bound_milli=best.proven_bound_milli,
            greedy_cost_milli=best.greedy_cost_milli,
            used_cpsat=best.used_cpsat,
        )
    # A deadline that has passed leaves exactly the greedy stage.
    found = solve_heuristic(
        site,
        now,
        weights,
        model=model,
        isolation=isolation,
        deadline=deadline if solver == "tabu" else -math.inf,
    )
    stopped = solver == "tabu" and found.budget_stop
    return RrmCandidate(
        assignment=found.assignment,
        cost_milli=found.cost_milli,
        status=STATUS_BUDGET_STOP if stopped else STATUS_FEASIBLE,
        greedy_cost_milli=found.greedy_cost_milli,
    )
