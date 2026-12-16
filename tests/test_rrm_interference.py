"""Interference weights, RSSI and site loaders, and the synthetic site families."""

import ast
import random
import sys
from dataclasses import replace
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import pytest

from vera_tdma.core.manifest import canonical_sha256
from vera_tdma.io.loaders import SiteLoadError, load_rssi_matrix, load_site_plan
from vera_tdma.rrm import interference
from vera_tdma.rrm.channels import (
    allowed_options,
    load_channel_table,
    load_isolation_table,
)
from vera_tdma.rrm.interference import (
    DEFAULT_PATH_LOSS,
    PathLossModel,
    airtime_loss_milli,
    build_interference,
    path_loss_qdb,
)
from vera_tdma.rrm.model import Radio, SitePlan

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import calibrate_ramp
import generators

WIDTHS = (20, 40, 80, 160, 320)
SECONDARY = interference.SECONDARY_THRESHOLD_QDBM


def radio(name, eirp=80, band="5g", **values):
    return Radio(f"{name}-{band}", name, band, eirp, **values)


def site(*radios, rssi=None, places=None):
    return SitePlan(
        "s", "US", radios, measured_rssi_qdbm=rssi or {}, ap_coordinates_m=places or {}
    )


def weight(rssi, duty=1000):
    """Weight a -> b at a measured power, with b loud enough to keep the pair."""
    plan = site(
        radio("a", duty_cycle_milli=duty),
        radio("b"),
        rssi={("a-5g", "b-5g"): rssi, ("b-5g", "a-5g"): -200},
    )
    return build_interference(plan).weights["a-5g", "b-5g"]


# --- Thresholds -----------------------------------------------------------


@pytest.mark.parametrize(
    ("width", "threshold"), [(20, -328), (40, -316), (80, -304), (160, -292), (320, -280)]
)
def test_primary_threshold_is_exact_at_every_width(width, threshold):
    assert weight(threshold).primary_milli[width] == 1000
    assert weight(threshold + 1).primary_milli[width] == 1000
    assert weight(threshold - 1).primary_milli[width] == 978
    assert weight(threshold - 20).primary_milli[width] == 504  # 5 dB below
    assert weight(threshold - 67).primary_milli[width] == 3
    assert weight(threshold - 68).primary_milli[width] == 0


def test_secondary_threshold_is_exact():
    assert SECONDARY == -72 * 4
    assert weight(-288).secondary_milli == 1000
    assert weight(-289).secondary_milli == 990
    assert weight(-328).secondary_milli == 458
    assert weight(-372).secondary_milli == 0


def test_weights_scale_with_the_duty_cycle_of_the_transmitter():
    assert weight(-328, duty=300).primary_milli[20] == 300
    assert weight(-329, duty=300).primary_milli[20] == 293  # 293.4
    assert airtime_loss_milli(-329, -328, 500, (1000, 975)) == 488  # 487.5, halves up
    assert weight(-200, duty=0).primary_milli[20] == 0


def test_loss_never_rises_with_path_loss():
    for rssi in range(-199, -420, -1):
        near, far = weight(rssi), weight(rssi - 1)
        assert near.secondary_milli >= far.secondary_milli
        assert all(near.primary_milli[w] >= far.primary_milli[w] for w in WIDTHS)
    # The same through the path-loss model, at growing distance.
    heard = []
    for meters in range(1, 400, 3):
        places = {"a": (0.0, 0.0, 0), "b": (float(meters), 0.0, 0)}
        graph = build_interference(site(radio("a"), radio("b"), places=places))
        heard.append((graph.primary_milli("a-5g", "b-5g", 20), graph.secondary_milli("a-5g", "b-5g")))
    assert heard[0] == (1000, 1000)
    assert heard[-1] == (0, 0)
    assert all(a[0] >= b[0] and a[1] >= b[1] for a, b in pairwise(heard))


def test_ramp_table_is_what_the_calibration_script_derives():
    table = Path(interference.__file__).parent / "data" / "interference_ramp_us.yaml"
    assert table.read_text(encoding="utf-8") == calibrate_ramp.table_text()
    for threshold in (calibrate_ramp.PRIMARY_DBM, calibrate_ramp.SECONDARY_DBM):
        curve = calibrate_ramp.loss_curve(threshold)
        assert curve == sorted(curve, reverse=True)
        assert calibrate_ramp.largest_error(calibrate_ramp.fit(curve), curve) < 20
    ramps = interference.load_ramps()
    assert [ramps.primary[i] for i in (0, 6, 12, 60, 68)] == [1000, 869, 737, 23, 0]
    assert [ramps.secondary[i] for i in (0, 8, 60, 84)] == [1000, 923, 236, 0]


@pytest.mark.parametrize(
    "points",
    [
        {0: 1000},
        {0: 900, 40: 0},
        {4: 1000, 40: 0},
        {0: 1000, 40: 10},
        {0: 1000, 8: 500, 16: 600, 40: 0},
        {0: 1000, 16: 500, 8: 400, 40: 0},
        {0: 1000, 40.0: 0},
        {0: 1000, 20: 500.0, 40: 0},
    ],
)
def test_bad_ramps_are_rejected(points):
    with pytest.raises(ValueError, match="ramp must"):
        interference.parse_ramp(points)


def test_lookup_by_pair_and_width():
    plan = site(
        radio("a"), radio("b"), rssi={("a-5g", "b-5g"): -316, ("b-5g", "a-5g"): -400}
    )
    graph = build_interference(plan)
    assert [graph.primary_milli("a-5g", "b-5g", w) for w in WIDTHS] == [1000, 1000, 737, 388, 159]
    assert graph.secondary_milli("a-5g", "b-5g") == 620
    assert graph.primary_milli("b-5g", "a-5g", 20) == 0
    assert graph.primary_milli("a-5g", "unknown", 20) == graph.secondary_milli("x", "y") == 0


def test_module_makes_no_float_decisions():
    tree = ast.parse(Path(interference.__file__).read_text(encoding="utf-8"))
    assert not any(
        isinstance(node, ast.Constant) and isinstance(node.value, float) for node in ast.walk(tree)
    )
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert "math" not in imported


# --- Power at the victim --------------------------------------------------


def test_path_loss_values():
    def loss(x, y=0.0, floor=0, band="5g"):
        return path_loss_qdb(DEFAULT_PATH_LOSS, band, (0.0, 0.0, 0), (x, y, floor))

    assert loss(0.0) == loss(1.0) == 189  # clamped at 1 m
    assert loss(10.0) == loss(6.0, 8.0) == 189 + 120  # 30 dB per decade
    assert loss(100.0) == 189 + 240
    assert loss(10.0, band="6g") == 195 + 120
    assert loss(0.0, floor=1) == 189 + 72 + 64  # 4 m up is 18.06 dB, plus 16 dB
    assert loss(0.0, floor=-2) == 189 + 108 + 128


def test_measured_rssi_overrides_path_loss_per_direction():
    places = {"a": (0.0, 0.0, 0), "b": (10.0, 0.0, 0)}
    modelled = build_interference(site(radio("a"), radio("b"), places=places))
    assert modelled.weights["a-5g", "b-5g"].rssi_qdbm == 80 - 309
    assert modelled.weights["a-5g", "b-5g"].source == "path_loss"

    mixed = build_interference(
        site(radio("a"), radio("b"), places=places, rssi={("a-5g", "b-5g"): -340})
    )
    assert mixed.weights["a-5g", "b-5g"].rssi_qdbm == -340
    assert mixed.weights["a-5g", "b-5g"].source == "measured"
    assert mixed.weights["b-5g", "a-5g"] == modelled.weights["b-5g", "a-5g"]

    # Also when the model alone would never have looked at the pair.
    places["b"] = (5000.0, 0.0, 0)
    assert not build_interference(site(radio("a"), radio("b"), places=places)).weights
    far = site(radio("a"), radio("b"), places=places, rssi={("a-5g", "b-5g"): -300})
    assert build_interference(far).primary_milli("a-5g", "b-5g", 20) == 1000


def test_unequal_eirp_gives_unequal_weights():
    places = {"a": (0.0, 0.0, 0), "b": (60.0, 0.0, 0)}
    graph = build_interference(site(radio("a", 120), radio("b", 68), places=places))
    there, back = graph.weights["a-5g", "b-5g"], graph.weights["b-5g", "a-5g"]
    assert there.rssi_qdbm - back.rssi_qdbm == 120 - 68
    assert there.primary_milli[20] == 1000 > back.primary_milli[20] > 0
    equal = build_interference(site(radio("a", 80), radio("b", 80), places=places))
    assert equal.weights["a-5g", "b-5g"] == equal.weights["b-5g", "a-5g"]


def test_cell_edge_clients_hear_a_hidden_transmitter_the_ap_does_not():
    places = {"a": (0.0, 0.0, 0), "b": (260.0, 0.0, 0)}
    # b's clients hear it at -85 dBm, so with 20 dBm EIRP they are about 84 m away.
    hidden = build_interference(
        site(radio("a"), radio("b", client_victim_qdbm=-340), places=places)
    )
    plain = build_interference(site(radio("a"), radio("b"), places=places))
    assert not plain.weights
    there, back = hidden.weights["a-5g", "b-5g"], hidden.weights["b-5g", "a-5g"]
    assert there.primary_milli[20] > 0 == back.primary_milli[20]
    at_client = path_loss_qdb(DEFAULT_PATH_LOSS, "5g", (0.0, 0.0, 0), (260.0 - 84.1, 0.0, 0))
    assert abs(there.rssi_qdbm - (80 - at_client)) <= 1


def test_client_power_is_never_below_the_power_at_the_ap():
    for rssi in range(-400, -100, 7):
        for client in (-340, -268, -200, 0):
            plan = site(
                radio("a"),
                radio("b", client_victim_qdbm=client),
                rssi={("a-5g", "b-5g"): rssi, ("b-5g", "a-5g"): -200},
            )
            assert build_interference(plan).weights["a-5g", "b-5g"].rssi_qdbm >= rssi


# --- Which pairs are kept -------------------------------------------------


def test_pruning_compares_the_total_with_40():
    def kept(there, back):
        rssi = {("a-5g", "b-5g"): there, ("b-5g", "a-5g"): back}
        return bool(build_interference(site(radio("a"), radio("b"), rssi=rssi)).weights)

    assert not kept(-389, -390)  # 20 + 17
    assert kept(-389, -389)  # 20 + 20
    assert not kept(-385, -400)  # 35 + 0
    assert kept(-384, -400)  # 40 + 0
    rssi = {("a-5g", "b-5g"): -384, ("b-5g", "a-5g"): -384}
    ramp = interference.load_ramps().primary
    for duty, total in ((500, 40), (487, 38)):
        radios = (radio("a", duty_cycle_milli=duty), radio("b", duty_cycle_milli=duty))
        assert 2 * airtime_loss_milli(-384, -328, duty, ramp) == total
        assert bool(build_interference(site(*radios, rssi=rssi)).weights) == (total >= 40)


def test_secondary_weight_counts_towards_the_total():
    # The primary weights alone (19 and 20) would be below 40 in both cases.
    loud = radio("a", duty_cycle_milli=19), radio("b", duty_cycle_milli=0)
    rssi = {("a-5g", "b-5g"): -200, ("b-5g", "a-5g"): -200}
    assert not build_interference(site(*loud, rssi=rssi)).weights  # 19 + 19
    loud = radio("a", duty_cycle_milli=20), radio("b", duty_cycle_milli=0)
    assert build_interference(site(*loud, rssi=rssi)).weights  # 20 + 20


def test_only_radios_of_one_band_interact():
    radios = [radio(name, band=band) for name in "ab" for band in ("2g4", "5g", "6g")]
    places = {"a": (0.0, 0.0, 0), "b": (5.0, 0.0, 0)}
    rssi = {("a-5g", "b-6g"): -100, ("a-5g", "stranger"): -100}
    graph = build_interference(site(*radios, places=places, rssi=rssi))
    assert len(graph.weights) == 6
    assert all(u.split("-")[1] == v.split("-")[1] for u, v in graph.weights)


def test_missing_information_is_never_taken_for_silence():
    with pytest.raises(ValueError, match="'b-5g' has neither"):
        build_interference(site(radio("a"), radio("b"), places={"a": (0.0, 0.0, 0)}))
    # A single radio per band has nothing to interfere with.
    assert not build_interference(site(radio("a"), radio("b", band="6g"))).weights
    # With reports but no coordinates, an absent entry means "not heard".
    one_way = build_interference(site(radio("a"), radio("b"), rssi={("a-5g", "b-5g"): -300}))
    assert one_way.weights["b-5g", "a-5g"].source == "not_heard"
    assert one_way.primary_milli("b-5g", "a-5g", 20) == 0


def test_distance_filter_never_drops_a_pair_that_counts():
    rng = random.Random(5)
    kept = 0
    for case in range(60):
        n = rng.randint(2, 25)
        spread = rng.choice([50, 300, 1500])
        radios = [
            radio(
                f"ap{i}",
                rng.randint(40, 144),
                client_victim_qdbm=rng.choice([None, rng.randint(-340, -200)]),
            )
            for i in range(n)
        ]
        places = {
            f"ap{i}": (rng.uniform(0, spread), rng.uniform(0, spread), rng.randint(0, 2))
            for i in range(n)
        }
        model = PathLossModel(exponent_milli=rng.choice([2000, 3000, 4500]))
        plan = site(*radios, places=places)
        fast = build_interference(plan, model)
        with patch.object(interference, "_reach_m", return_value=1e9):
            assert build_interference(plan, model).weights == fast.weights, case
        kept += len(fast.weights)
    assert kept > 1000


def test_metadata_says_what_the_ramp_rests_on_and_is_hashable():
    metadata = build_interference(site()).metadata()
    assert metadata["ramp_calibrated"] is True
    assert "not measured" in metadata["ramp_basis"]
    assert metadata["primary_ramp"]["12"] == 737
    assert metadata["primary_threshold_qdbm"]["320"] == -280
    assert len(canonical_sha256(metadata)) == 64


# --- AP coordinates in the site model ------------------------------------


def test_coordinates_are_optional_and_round_trip():
    plain = site(radio("a"))
    assert "ap_coordinates_m" not in plain.to_dict()
    placed = replace(plain, ap_coordinates_m={"b": (1, -0.0, -1), "a": (0.1, 2.5, 3)})
    assert SitePlan.from_json(placed.to_json()) == placed
    assert placed.to_dict()["ap_coordinates_m"] == {"a": [0.1, 2.5, 3], "b": [1.0, 0.0, -1]}
    assert '"b":[1.0,0.0,-1]' in placed.to_json()  # one spelling per position


@pytest.mark.parametrize(
    "place", [(1.0, 2.0), [1.0, 2.0, 0], (1.0, 2.0, 0.0), (float("nan"), 0.0, 0), (True, 0.0, 0)]
)
def test_invalid_coordinates_are_rejected(place):
    with pytest.raises(ValueError):
        site(places={"a": place})


# --- Loaders --------------------------------------------------------------


def write(folder, name, text):
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def test_rssi_matrix_units_and_rounding(tmp_path):
    expected = {("a", "b"): -328, ("b", "a"): -329, ("a", "c"): -330, ("c", "a"): -328}
    dbm = '{"unit":"dbm","rssi":{"a":{"b":-82,"c":-82.5},"b":{"a":-82.25},"c":{"a":-82.125}}}'
    qdbm = '{"unit":"qdbm","rssi":{"a":{"b":-328,"c":-330},"b":{"a":-329},"c":{"a":-328}}}'
    assert load_rssi_matrix(write(tmp_path, "dbm.json", dbm)) == expected
    assert load_rssi_matrix(write(tmp_path, "qdbm.json", qdbm)) == expected
    rows = "a,b,-82.00\nb,a,-82.25\na,c,-82.5\nc,a,-82.125\n"
    csv_dbm = write(tmp_path, "dbm.csv", "﻿source,receiver,rssi_dbm\n" + rows)
    assert load_rssi_matrix(csv_dbm) == expected
    rows = "a,b,-328\nb,a,-329\na,c,-330\nc,a,-328\n"
    assert load_rssi_matrix(write(tmp_path, "q.csv", "source,receiver,rssi_qdbm\n" + rows)) == expected


def test_decimal_rssi_is_rounded_without_binary_error(tmp_path):
    # Just past the halfway point; as a float this is exactly -82.125.
    text = '{"unit":"dbm","rssi":{"a":{"b":-82.12500000000000000001}}}'
    assert load_rssi_matrix(write(tmp_path, "m.json", text)) == {("a", "b"): -329}


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("m.json", '{"a":{"b":-82}}', "unit and rssi"),
        ("m.json", '{"unit":"dB","rssi":{}}', "unit must be"),
        ("m.json", '{"unit":"dbm","rssi":{"a":{"b":-328}}}', "outside"),
        ("m.json", '{"unit":"qdbm","rssi":{"a":{"b":-328.5}}}', "integer"),
        ("m.json", '{"unit":"dbm","rssi":{"a":{"b":"-82"}}}', "not a number"),
        ("m.json", '{"unit":"dbm","rssi":{"a":{"b":NaN}}}', "not a number"),
        ("m.json", '{"unit":"dbm","rssi":{"a":{"a":-82}}}', "itself"),
        ("m.json", '{"unit":"dbm","rssi":{"a":{"b":-82,"b":-80}}}', "repeats a key"),
        ("m.json", "{", "could not load"),
        ("m.csv", "source,receiver,rssi\na,b,-82\n", "header"),
        ("m.csv", "source,receiver,rssi_dbm\na,b\n", "line 2"),
        ("m.csv", "source,receiver,rssi_dbm\na,b,loud\n", "could not load"),
        ("m.csv", "source,receiver,rssi_dbm\na,b,NaN\n", "outside"),
        ("m.csv", "source,receiver,rssi_dbm\na,b,-82\na,b,-80\n", "duplicate"),
        ("m.csv", "source,receiver,rssi_dbm\na, b,-82\n", "identifier"),
        ("m.csv", "", "header"),
    ],
)
def test_bad_rssi_files_are_rejected(tmp_path, name, text, message):
    with pytest.raises(SiteLoadError, match=message):
        load_rssi_matrix(write(tmp_path, name, text))


def test_site_files(tmp_path):
    plan = generators.generate_site("mixed_eirp_duty", 5, 1)
    assert load_site_plan(write(tmp_path, "s.json", plan.to_json())) == plan
    for text, message in (
        ('{"site_id":"s","site_id":"t"}', "repeats a key"),
        ('{"site_id":"s"}', "missing field"),
        ("[]", "mapping"),
    ):
        with pytest.raises(SiteLoadError, match=message):
            load_site_plan(write(tmp_path, "bad.json", text))
    with pytest.raises(SiteLoadError, match="could not load"):
        load_site_plan(tmp_path / "absent.json")


# --- Synthetic families ---------------------------------------------------

# Pinned so that CI proves the sites identical on Linux and Windows.
PINNED = {
    "multi_floor_office": "09fe66f385aef32f00d3810329ce0f35755961a4769b190f7047440d92baecf5",
    "auditorium": "67bd9e7043ae9f48b75f0d34ea856d21efb8473643dfa682a57238982a7aa74c",
    "warehouse": "8b130ac3f2a04d973c423f4ec5b9ea64c041e190abeb05b558c756bbbb21414e",
    "mixed_eirp_duty": "ce528da8ca884a7846ba7576b43a099262d95f6c6d778a5df86e5fcf7041669c",
}
EIRP = {
    "multi_floor_office": (68, 92),
    "auditorium": (68, 80),
    "warehouse": (68, 92),
    "mixed_eirp_duty": (68, 120),
}


def test_every_family_is_pinned():
    assert set(PINNED) == set(generators.FAMILIES)


@pytest.mark.parametrize("family", PINNED)
def test_same_seed_gives_the_same_site_everywhere(family):
    first, second = (generators.generate_site(family, 40, 7) for _ in range(2))
    assert first.to_json() == second.to_json()
    assert canonical_sha256(first.to_dict()) == PINNED[family]
    assert generators.generate_site(family, 40, 8).to_json() != first.to_json()


@pytest.mark.parametrize("family", PINNED)
def test_family_properties(family):
    plan = generators.generate_site(family, 60, 0)
    now = datetime(2030, 1, 1, tzinfo=timezone.utc)
    assert len(plan.radios) == len(plan.ap_coordinates_m) == 60
    assert len(plan.measured_rssi_qdbm) == 60 * 59
    low, high = EIRP[family]
    for r in plan.radios:
        assert r.live_option in allowed_options(r, plan, now)
        assert low <= r.eirp_qdbm <= high
        assert 100 <= r.duty_cycle_milli <= 900
        assert (r.client_victim_qdbm is not None) == (family == "mixed_eirp_duty")
    graph = build_interference(plan)
    assert {w.source for w in graph.weights.values()} == {"measured"}
    assert any(
        graph.weights[u, v].primary_milli != graph.weights[v, u].primary_milli
        for u, v in graph.weights
    )


def degrees(family, n_aps, seed):
    plan = generators.generate_site(family, n_aps, seed)
    weights = build_interference(plan).weights
    return [sum(u == r.radio_id for u, _ in weights) for r in plan.radios]


def test_families_stress_what_they_claim():
    floors = {
        place[2]
        for seed in range(6)
        for place in generators.generate_site(
            "multi_floor_office", 12, seed
        ).ap_coordinates_m.values()
    }
    assert floors == {0, 1, 2, 3}
    for n_aps in (40, 80):
        assert sum(degrees("auditorium", n_aps, 0)) >= 0.95 * n_aps * (n_aps - 1)
    uneven = degrees("warehouse", 100, 0)
    assert max(uneven) > 1.5 * min(uneven)
    for n_aps in (39, 81):
        with pytest.raises(ValueError, match="40 to 80"):
            generators.generate_site("auditorium", n_aps, 0)


def test_tri_band_sites_start_from_a_legal_chassis_plan():
    plan = generators.generate_site("multi_floor_office", 20, 0, ("2g4", "5g", "6g"))
    table, isolation = load_channel_table("US"), load_isolation_table()
    by_ap = {}
    for r in plan.radios:
        by_ap.setdefault(r.ap_id, []).append(r.live_option)
    for live in by_ap.values():
        assert len(live) == 3
        for a in live:
            for b in live:
                if a.band < b.band:
                    gap = table.gap_mhz(a, b)
                    assert isolation.required_backoff_qdb(a.band, b.band, gap) == 0


def test_src_never_imports_the_benchmarks():
    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module or ""]
            assert not any(n.split(".")[0] in ("benchmarks", "generators") for n in names), path
