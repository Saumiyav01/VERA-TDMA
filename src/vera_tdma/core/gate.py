"""The publication gate: the only place that decides what may be published.

* ``PUBLISHED``: the optimized schedule passed independent verification.
* ``PUBLISHED_BASELINE``: it did not, so the verified baseline is published.
* ``WITHHELD``: nothing is published.

Tripwire: a schedule that passes verification with fewer slots than a proven
lower bound is impossible. It means the verifier or the bound is broken, so
neither the schedule nor the fallback can be trusted and nothing is published.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from ..verification import ScheduleViolation, VerificationResult

PUBLISHED = "PUBLISHED"
PUBLISHED_BASELINE = "PUBLISHED_BASELINE"
WITHHELD = "WITHHELD"

LOWER_BOUND_TRIPWIRE = "LOWER_BOUND"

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
