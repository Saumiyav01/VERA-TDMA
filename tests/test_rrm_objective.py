"""The solver's objective against the independent verifier's exact cost."""

import random
import sys
from dataclasses import replace
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from types import MappingProxyType

import pytest

from vera_tdma.core.manifest import canonical_sha256
from vera_tdma.rrm.channels import allowed_options, load_channel_table
from vera_tdma.rrm.model import Radio, RrmWeights, SitePlan
from vera_tdma.rrm.objective import RrmObjectiveModel, width_reward_milli
from vera_tdma.verify.rrm_verifier import verify_rrm_plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import generators

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
US = load_channel_table("US")
WEIGHTS = RrmWeights({"2g4": 3, "5g": 50, "6g": 70}, lambda_v_milli=11)
FREE = RrmWeights({"2g4": 0, "5g": 0, "6g": 0}, lambda_v_milli=0)


def option(width, primary):
    return next(
        o for o in US.options["5g"] if (o.width_mhz, o.primary, len(o.punctured)) == (width, primary, 0)
    )


def pair_site(can_puncture):
    """``u`` interferes with ``v`` at full weight; ``v`` is never heard by ``u``."""
    radios = (
        Radio("u", "ap1", "5g", 72),
        Radio("v", "ap2", "5g", 72, can_puncture=can_puncture),
    )
    return SitePlan("s", "US", radios, {("u", "v"): -100, ("v", "u"): -600})


def both_costs(site, plan, weights=WEIGHTS):
    result = verify_rrm_plan(site, plan, NOW, weights)
    assert result.cost_milli is not None
    return RrmObjectiveModel.build(site, weights).cost_milli(plan), result.cost_milli


def random_plans(can_puncture, widths, seed, count=12):
    """Random plans for crowded sites. Costs are compared, so legality is no concern."""
    rng = random.Random(seed)
    for case in range(count):
        family = rng.choice(sorted(generators.FAMILIES))
        site = generators.generate_site(family, 40, case)
        site = replace(
            site, radios=tuple(replace(r, can_puncture=can_puncture) for r in site.radios)
        )
        plan = {}
        for r in site.radios:
            legal = [o for o in allowed_options(r, site, NOW) if o.width_mhz in widths]
            plan[r.radio_id] = r.live_option if rng.random() < 0.2 else rng.choice(legal)
            if plan[r.radio_id].width_mhz not in widths:
                plan[r.radio_id] = rng.choice(legal)
        yield site, plan


# --- Agreement with the verifier ------------------------------------------


def test_matches_the_verifier_exactly_for_puncturing_radios():
    for site, plan in random_plans(True, {20, 40, 80, 160}, seed=1):
        ours, exact = both_costs(site, plan)
        assert ours == exact


def test_matches_the_verifier_exactly_where_no_fallback_choice_exists():
    # At 20 and 40 MHz a secondary hit always leaves just the primary.
    for site, plan in random_plans(False, {20, 40}, seed=2):
        ours, exact = both_costs(site, plan)
        assert ours == exact


def test_never_underestimates_interference():
    strictly_above = 0
    for site, plan in random_plans(False, {20, 40, 80, 160}, seed=3):
        ours, exact = both_costs(site, plan)
        assert ours >= exact
        strictly_above += ours > exact
    assert strictly_above > 0


@pytest.mark.parametrize(
    ("hit", "surrogate", "exact"),
    [
        (option(20, 40), 3000, 3000),  # secondary 20: the worst case is the truth
        (option(20, 44), 3000, 2000),  # outer secondary 40: a 40 MHz fallback remains
        (option(40, 44), 3000, 2000),
        (option(20, 36), 4000, 4000),  # primary only
        (option(40, 36), 7000, 7000),
        (option(80, 52), 0, 0),
    ],
)
def test_surrogate_is_conservative_on_the_outer_secondary_40(hit, surrogate, exact):
    plan = {"u": hit, "v": option(80, 36)}
    assert both_costs(pair_site(can_puncture=False), plan, FREE) == (surrogate, exact)


def test_puncturing_radio_loses_only_what_is_hit():
    plan = {"u": option(20, 44), "v": option(80, 36)}
    assert both_costs(pair_site(can_puncture=True), plan, FREE) == (1000, 1000)


# --- Coefficients ---------------------------------------------------------


def test_every_interference_coefficient_is_a_non_negative_integer():
    for family in generators.FAMILIES:
        site = generators.generate_site(family, 40, 0)
        model = RrmObjectiveModel.build(site, WEIGHTS)
        assert model.interference.weights
        for u, v in model.interference.weights:
            values = [model.a_pri_milli(u, v, w) for w in (20, 40, 80, 160, 320)]
            values.append(model.a_sec_milli(u, v))
            assert all(type(value) is int and 0 <= value <= 1000 for value in values)


@pytest.mark.parametrize("change", [{"secondary_milli": -1}, {"primary_milli": {20: 5, 40: -1}}])
def test_a_negative_coefficient_is_refused(change):
    model = RrmObjectiveModel.build(pair_site(False), FREE)
    weights = dict(model.interference.weights)
    weights["u", "v"] = replace(weights["u", "v"], **change)
    graph = replace(model.interference, weights=MappingProxyType(weights))
    with pytest.raises(ValueError, match="negative"):
        replace(model, interference=graph)


def test_width_reward_steps():
    assert [width_reward_milli(1000, n) for n in (1, 2, 4, 8, 16)] == [0, 1000, 2000, 3000, 4000]
    assert width_reward_milli(1000, 3) == 1585
    model = RrmObjectiveModel.build(pair_site(False), WEIGHTS)
    assert [model.option_milli("v", option(w, 36)) for w in (20, 40, 80, 160)] == [
        0,
        -50,
        -100,
        -150,
    ]


def test_puncturing_costs_reward_and_both_implementations_agree():
    punctured = {
        len(o.subchannels - o.punctured): o for band in ("5g", "6g") for o in US.options[band]
    }
    assert sorted(punctured) == [1, 2, 3, 4, 6, 7, 8, 10, 12, 14, 16]
    for beta in (1, 7, 499, 500, 1000, 1001, 123_457):
        weights = RrmWeights({"2g4": 0, "5g": beta, "6g": beta}, lambda_v_milli=0)
        for active, chosen in punctured.items():
            radio = Radio("r", "ap", chosen.band, 40, can_puncture=True)
            site = SitePlan("s", "US", (radio,))
            ours, exact = both_costs(site, {"r": chosen}, weights)
            assert ours == exact == -width_reward_milli(beta, active)


# --- Churn ----------------------------------------------------------------


def test_churn_is_charged_only_for_leaving_a_live_option():
    live = option(80, 36)
    site = pair_site(False)
    site = replace(site, radios=(site.radios[0], replace(site.radios[1], live_option=live)))
    model = RrmObjectiveModel.build(site, WEIGHTS)
    assert model.option_milli("v", live) == -100
    assert model.option_milli("v", option(80, 40)) == -100 + 11
    assert model.option_milli("u", option(80, 40)) == -100  # cold start


def best_plans(site, weights, choices):
    """Every cheapest plan, by trying them all."""
    model = RrmObjectiveModel.build(site, weights)
    names = [r.radio_id for r in site.radios]
    plans = [dict(zip(names, combo, strict=True)) for combo in product(choices, repeat=len(names))]
    costs = [model.cost_milli(plan) for plan in plans]
    return [plan for plan, cost in zip(plans, costs, strict=True) if cost == min(costs)]


def test_large_churn_weight_keeps_every_live_option():
    # Three radios share one channel, the worst possible live plan.
    live = option(80, 36)
    radios = tuple(Radio(f"r{i}", f"ap{i}", "5g", 72, live_option=live) for i in range(3))
    rssi = {(u.radio_id, v.radio_id): -100 for u in radios for v in radios if u is not v}
    site = SitePlan("s", "US", radios, rssi)
    choices = [live, option(80, 40), option(80, 149), option(160, 100), option(20, 36)]
    stay = dict.fromkeys(("r0", "r1", "r2"), live)

    # No plan can save more than the live plan's interference plus all width rewards.
    worst = RrmObjectiveModel.build(site, replace(WEIGHTS, lambda_v_milli=0)).cost_milli(stay)
    sticky = replace(WEIGHTS, lambda_v_milli=worst + 3 * 4 * 50 + 1)
    assert best_plans(site, sticky, choices) == [stay]
    # With free moves the same search does leave the shared channel.
    assert stay not in best_plans(site, replace(WEIGHTS, lambda_v_milli=0), choices)


# --- Manifest -------------------------------------------------------------


def test_metadata_records_scale_and_weights():
    model = RrmObjectiveModel.build(pair_site(False), WEIGHTS)
    metadata = model.metadata()
    assert metadata["scale"] == 1000
    assert metadata["weights"]["beta_milli"] == {"2g4": 3, "5g": 50, "6g": 70}
    assert metadata["weights"]["lambda_v_milli"] == 11
    assert metadata["weights_calibrated"] is False
    assert metadata["interference"]["ramp_calibrated"] is False
    other = RrmObjectiveModel.build(pair_site(False), replace(WEIGHTS, lambda_v_milli=12))
    assert canonical_sha256(metadata) != canonical_sha256(other.metadata())

    def leaves(value):
        return [x for v in value.values() for x in leaves(v)] if isinstance(value, dict) else [value]

    # The manifest must not contain floats.
    assert all(x is None or isinstance(x, (bool, int, str)) for x in leaves(metadata))
