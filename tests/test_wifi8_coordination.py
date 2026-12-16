"""Wi-Fi 8 proposals: turns that never collide and power cuts that really help."""

import random
import sys
from dataclasses import replace
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

import pytest

from vera_tdma.rrm.channels import load_channel_table
from vera_tdma.rrm.model import (
    COSR_STEPS_QDB,
    CosrLimits,
    CosrPair,
    Radio,
    RrmWeights,
    SitePlan,
    TxopGroup,
    TxopSlot,
)
from vera_tdma.rrm.solvers.heuristic import solve_heuristic
from vera_tdma.rrm.wifi8_coordination import (
    _clear_enough,
    _divide_time,
    plan_coordination,
    plan_cosr_pairs,
    plan_cotdma_txops,
)
from vera_tdma.verify.rrm_verifier import verify_coordination

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import generators

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
US = load_channel_table("US")
QUIET = -400


def option(width=20, primary=36):
    return next(
        o
        for o in US.options["5g"]
        if (o.width_mhz, o.primary, o.punctured) == (width, primary, frozenset())
    )


def network(links, *, duty=None, client=None, n=None):
    """Radios r0, r1, ... where ``links`` gives the power between pairs in both directions."""
    n = n or 1 + max(max(pair) for pair in links)
    duty = duty or {}
    radios = tuple(
        Radio(f"r{i}", f"ap{i}", "5g", 80, duty.get(i, 1000), client_victim_qdbm=client)
        for i in range(n)
    )
    rssi = {(f"r{i}", f"r{j}"): QUIET for i in range(n) for j in range(n) if i != j}
    for (i, j), power in links.items():
        rssi[f"r{i}", f"r{j}"] = rssi[f"r{j}", f"r{i}"] = power
    return SitePlan("s", "US", radios, rssi)


def same_channel(site, chosen=None):
    return {radio.radio_id: chosen or option() for radio in site.radios}


def codes(site, plan, groups=(), pairs=(), **options):
    return sorted({v.code for v in verify_coordination(site, plan, groups, pairs, **options)})


# --- Co-TDMA --------------------------------------------------------------


def test_two_radios_split_the_time_by_load():
    site = network({(0, 1): -200}, duty={0: 900, 1: 600})
    (group,) = plan_cotdma_txops(site, same_channel(site))
    assert group == TxopGroup("5g", 36, (TxopSlot(600, ("r0",)), TxopSlot(400, ("r1",))))


def test_radios_that_do_not_hear_each_other_share_a_turn():
    site = network({(0, 1): -200, (1, 2): -200})  # r0 - r1 - r2
    plan = same_channel(site)
    result = plan_coordination(site, plan)
    (group,) = result.txop_groups
    assert sorted(slot.radio_ids for slot in group.slots) == [("r0", "r2"), ("r1",)]
    assert [slot.share_milli for slot in group.slots] == [500, 500]
    # r1 heard two busy radios: 2000 counted, but it can lose only half of the time.
    assert result.primary_loss_before_milli == 1000 + 2000 + 1000
    assert result.primary_loss_after_milli == 3 * 500
    # Contending, r1 would get a third and its neighbors half.
    assert result.carried_contending_milli == 500 + 333 + 500
    assert result.carried_coordinated_milli == 1500


def test_turns_do_not_create_airtime_where_everyone_hears_everyone():
    site = network({(0, 1): -200, (1, 2): -200, (0, 2): -200})
    result = plan_coordination(site, same_channel(site))
    assert len(result.txop_groups[0].slots) == 3
    assert result.carried_contending_milli == 999  # 3 * 333, rounded down
    assert result.carried_coordinated_milli == 1000
    assert result.primary_loss_after_milli < result.primary_loss_before_milli


def test_a_radio_joins_other_turns_it_does_not_disturb():
    # r3 hears only r0, so it may also transmit while r1 or r2 does.
    site = network({(0, 1): -200, (1, 2): -200, (0, 2): -200, (0, 3): -200})
    (group,) = plan_cotdma_txops(site, same_channel(site))
    assert sum("r3" in slot.radio_ids for slot in group.slots) == 2


@pytest.mark.parametrize(
    ("power", "width", "grouped"), [(-328, 20, True), (-329, 20, False), (-304, 80, True), (-305, 80, False)]
)
def test_only_radios_above_the_threshold_are_grouped(power, width, grouped):
    site = network({(0, 1): power})
    assert bool(plan_cotdma_txops(site, same_channel(site, option(width)))) is grouped


def test_another_primary_is_never_grouped():
    site = network({(0, 1): -200})
    plan = {"r0": option(80, 36), "r1": option(80, 40)}  # one block, two primaries
    result = plan_coordination(site, plan)
    assert (result.txop_groups, result.cosr_pairs) == ((), ())


def test_shares_are_exact():
    assert _divide_time([1, 1, 1]) == [334, 333, 333]
    assert _divide_time([0, 1000, 1000]) == [1, 499, 500]
    rng = random.Random(0)
    for _ in range(300):
        loads = [rng.randint(0, 1000) for _ in range(rng.randint(1, 60))]
        shares = _divide_time(loads)
        assert sum(shares) == 1000
        assert min(shares) >= 1


def test_the_verifier_rejects_every_kind_of_broken_group():
    site = network({(0, 1): -200, (1, 2): -200})
    plan = same_channel(site)
    (good,) = plan_cotdma_txops(site, plan)
    assert codes(site, plan, [good]) == []

    def group(*slots, primary=36):
        return TxopGroup("5g", primary, tuple(TxopSlot(s, names) for s, names in slots))

    assert codes(site, plan, [group((500, ("r0", "r1")), (500, ("r2",)))]) == ["TXOP_OVERLAP"]
    assert codes(site, plan, [group((500, ("r0", "r0", "r2")), (500, ("r1",)))]) == ["TXOP_OVERLAP"]
    assert codes(site, plan, [group((500, ("r0", "r2")), (499, ("r1",)))]) == ["TXOP_SHARES"]
    assert codes(site, plan, [group((1000, ("r0", "r2")), (0, ("r1",)))]) == ["TXOP_SHARES"]
    assert codes(site, plan, [group((500, ("r0",)), (500, ("r1",)))]) == ["TXOP_OUTSIDER"]
    assert codes(site, plan, [good, good]) == ["TXOP_MEMBERSHIP"]
    assert codes(site, plan, [replace(good, primary=40)]) == ["TXOP_MEMBERSHIP"]
    assert codes(site, plan, [group()]) == ["TXOP_MEMBERSHIP"]
    assert "TXOP_MEMBERSHIP" in codes(site, plan, [group((1000, ("ghost",)))])
    # A plan that moved a member away invalidates the group.
    assert codes(site, {**plan, "r2": option(20, 40)}, [good]) == ["TXOP_MEMBERSHIP"]
    with pytest.raises(ValueError, match="complete plan"):
        verify_coordination(site, {"r0": option()}, [], [])


# --- Co-SR ----------------------------------------------------------------

NEAR = CosrLimits(cell_edge_qdbm=-200)  # -50 dBm: clients right next to their AP


def test_a_moderate_pair_cuts_power_and_transmits_at_once():
    site = network({(0, 1): -320})  # 2 dB above the -82 dBm threshold
    plan = same_channel(site)
    result = plan_coordination(site, plan, limits=NEAR)
    assert result.cosr_pairs == (CosrPair("r0", "r1", 36),)  # 9 dB frees the most
    assert result.txop_groups == ()  # nothing left to divide
    assert result.primary_loss_before_milli == 2000
    # 7 dB below the threshold the ramp leaves 312 milli, in each direction.
    assert result.primary_loss_after_milli == 2 * 312
    assert codes(site, plan, (), result.cosr_pairs, limits=NEAR) == []


@pytest.mark.parametrize(
    ("power", "steps"),
    [
        (-329, ()),  # nobody defers: nothing to gain
        (-328, (12, 24, 36)),  # at the threshold
        (-317, (12, 24, 36)),
        (-316, (24, 36)),  # 3 dB above, a 3 dB cut still leaves it detected
        (-305, (24, 36)),
        (-304, (36,)),
        (-293, (36,)),
        (-292, ()),  # 9 dB above is too close for any step
    ],
)
def test_the_steps_that_silence_both_links(power, steps):
    site = network({(0, 1): power})
    plan = same_channel(site)
    if power >= -328:
        valid = tuple(
            step
            for step in COSR_STEPS_QDB
            if codes(site, plan, (), [CosrPair("r0", "r1", step)], limits=NEAR) == []
        )
        assert valid == steps
    assert bool(plan_cosr_pairs(site, plan, limits=NEAR)) is bool(steps)


def test_both_directions_must_fall_below_the_threshold():
    site = network({(0, 1): -320})
    rssi = {**site.measured_rssi_qdbm, ("r1", "r0"): -290}
    plan = same_channel(site)
    assert plan_cosr_pairs(site, plan, limits=NEAR)
    assert not plan_cosr_pairs(replace(site, measured_rssi_qdbm=rssi), plan, limits=NEAR)


def test_clients_must_keep_their_signal_quality():
    site = network({(0, 1): -320})
    plan = same_channel(site)
    # A wide cell puts a client close to the other radio.
    assert plan_cosr_pairs(site, plan, limits=CosrLimits(cell_edge_qdbm=-300)) == ()
    assert codes(
        site, plan, (), [CosrPair("r0", "r1", 36)], limits=CosrLimits(cell_edge_qdbm=-300)
    ) == ["COSR_SINR"]
    # What a site says about its clients overrides the assumption.
    told = network({(0, 1): -320}, client=-300)
    assert plan_cosr_pairs(told, plan, limits=NEAR) == ()


@pytest.mark.parametrize(("width", "power"), [(20, -295), (160, -259)])
def test_planner_and_verifier_agree_on_signal_quality(width, power):
    """At these powers only the 9 dB cut silences the pair, so the clients decide."""
    site = network({(0, 1): power})
    plan = same_channel(site, option(width))
    accepted = []
    for edge in range(-320, -100):
        limits = CosrLimits(cell_edge_qdbm=edge, noise_qdbm=-330)  # noise matters here
        holds = codes(site, plan, (), [CosrPair("r0", "r1", 36)], limits=limits) == []
        assert holds is bool(plan_cosr_pairs(site, plan, limits=limits)), edge
        accepted.append(holds)
    assert accepted == sorted(accepted)  # a stronger signal never hurts
    assert {True, False} == set(accepted)


def test_the_clients_of_both_radios_count():
    site = network({(0, 1): -320})
    plan = same_channel(site)
    for weak in (0, 1):
        radios = tuple(
            replace(r, client_victim_qdbm=-260 if i == weak else -200)
            for i, r in enumerate(site.radios)
        )
        case = replace(site, radios=radios)
        found = verify_coordination(case, plan, [], [CosrPair("r0", "r1", 36)])
        assert [(v.code, v.radio_id) for v in found] == [("COSR_SINR", f"r{weak}")]
        assert plan_cosr_pairs(case, plan) == ()


def test_signal_quality_is_compared_in_the_power_domain():
    def clear(signal, interference=-376, noise=-376, subchannels=1, required=40):
        return _clear_enough(
            signal=signal,
            interference=interference,
            noise=noise,
            subchannels=subchannels,
            required=required,
        )

    # Two equal powers add up to 3.01 dB more: 10 + 3.01 dB is needed, 13 is not enough.
    assert not clear(-376 + 52)
    assert clear(-376 + 53)
    # Noise alone, in twice the bandwidth, gives the same figures.
    assert not clear(-376 + 52, interference=-4000, subchannels=2)
    assert clear(-376 + 53, interference=-4000, subchannels=2)
    assert clear(-376 + 40, interference=-4000)


def test_each_radio_joins_one_pair_and_the_best_pairs_win():
    site = network({(0, 1): -326, (1, 2): -318, (2, 3): -326})
    plan = same_channel(site)
    pairs = plan_cosr_pairs(site, plan, limits=NEAR)
    assert [(p.first, p.second) for p in pairs] == [("r0", "r1"), ("r2", "r3")]
    # r1 and r2 still hear each other, and their partners may share their turns.
    result = plan_coordination(site, plan, limits=NEAR)
    (group,) = result.txop_groups
    assert {name for slot in group.slots for name in slot.radio_ids} == {"r1", "r2"}
    assert codes(site, plan, result.txop_groups, pairs, limits=NEAR) == []
    # Without the pairs, the group leaves out radios that would defer.
    assert codes(site, plan, result.txop_groups, (), limits=NEAR) == ["TXOP_OUTSIDER"]


def test_the_verifier_rejects_every_kind_of_broken_pair():
    site = network({(0, 1): -320, (1, 2): -320})
    plan = same_channel(site)

    def check(*pairs, plan=plan):
        return codes(site, plan, (), [CosrPair(*pair) for pair in pairs], limits=NEAR)

    assert check(("r0", "r1", 36)) == []
    assert check(("r0", "r1", 40)) == ["COSR_STEP"]
    assert check(("r0", "r1", -12)) == ["COSR_STEP", "COSR_STILL_DETECTED"]
    assert check(("r0", "r0", 36)) == ["COSR_MEMBERSHIP"]
    assert check(("r0", "ghost", 36)) == ["COSR_MEMBERSHIP"]
    assert check(("r0", "r1", 36), ("r1", "r2", 36)) == ["COSR_MEMBERSHIP"]
    assert check(("r0", "r1", 36), plan={**plan, "r1": option(20, 40)}) == ["COSR_MEMBERSHIP"]


# --- Both, on generated sites ---------------------------------------------


@cache
def planned(family, n_aps, tri_band=False):
    site = generators.generate_site(family, n_aps, 0, tri_band=tri_band)
    # The greedy plan leaves more conflicts behind than a good one.
    return site, solve_heuristic(site, NOW, RrmWeights(), deadline=float("-inf")).assignment


@pytest.mark.parametrize(
    ("family", "n_aps", "tri_band"),
    [
        ("auditorium", 40, False),
        ("auditorium", 80, False),
        ("mixed_eirp_duty", 60, False),
        ("multi_floor_office", 20, True),
        ("auditorium", 40, True),
    ],
)
@pytest.mark.parametrize("edge", [-268, -220])
def test_proposals_hold_on_generated_sites(family, n_aps, tri_band, edge):
    site, plan = planned(family, n_aps, tri_band)
    limits = CosrLimits(cell_edge_qdbm=edge)
    result = plan_coordination(site, plan, limits=limits)
    assert result.txop_groups
    assert codes(site, plan, result.txop_groups, result.cosr_pairs, limits=limits) == []
    assert (
        result.primary_loss_after_milli
        <= result.primary_loss_after_cosr_milli
        <= result.primary_loss_before_milli
    )
    assert result.primary_loss_after_milli < result.primary_loss_before_milli
    assert result.carried_contending_milli <= result.carried_coordinated_milli
    assert result.carried_coordinated_milli <= result.offered_milli


def test_co_sr_finds_pairs_in_small_cells():
    site, plan = planned("multi_floor_office", 20, True)
    limits = CosrLimits(cell_edge_qdbm=-220)
    assert plan_cosr_pairs(site, plan, limits=limits)
    # In the auditorium the radios are far too close to each other for a 9 dB cut.
    site, plan = planned("auditorium", 80)
    assert plan_cosr_pairs(site, plan, limits=limits) == ()


def test_proposals_do_not_depend_on_input_order():
    site, plan = planned("auditorium", 80)
    shuffled = replace(site, radios=site.radios[::-1])
    backwards = dict(reversed(plan.items()))
    assert plan_coordination(shuffled, backwards) == plan_coordination(site, plan)


def test_proposals_round_trip_through_json():
    group = TxopGroup("5g", 36, (TxopSlot(600, ("a", "b")), TxopSlot(400, ("c",))))
    assert TxopGroup.from_json(group.to_json()) == group
    pair = CosrPair("a", "b", 24)
    assert CosrPair.from_json(pair.to_json()) == pair
