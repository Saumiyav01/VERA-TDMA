"""Property tests: each component against a simple brute-force definition."""

from decimal import Decimal
from fractions import Fraction
from itertools import combinations
from unittest.mock import patch

import networkx as nx
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from vera_tdma.bounds import closed_neighborhood_lower_bound, frame_length_lower_bound
from vera_tdma.communication_graph import build_communication_graph
from vera_tdma.conflict_graph import build_conflict_graph
from vera_tdma.coordinates import Node
from vera_tdma.optimization.class_elimination import eliminate_classes
from vera_tdma.optimization.kempe import kempe_refine
from vera_tdma.scheduling.dsatur import dsatur_color
from vera_tdma.tdma import geometry
from vera_tdma.verification import verify_schedule

RANGE = 500
thorough = settings(max_examples=300, deadline=None)

# A 100 m grid shifted by 0.1 m: pairs exactly 500 m apart are common.
GRID = st.integers(0, 12).map(lambda i: Decimal(100 * i) + Decimal("0.1"))
# 16 to 20 significant digits, more than a float can hold.
PRECISE = st.integers(0, 2 * 10**15).map(lambda i: Decimal(i).scaleb(-12) + 123456)


def make_node(index, x, y):
    return Node(f"N{index}", float(x), float(y), Fraction(x), Fraction(y))


def node_lists(axis, max_size):
    return st.lists(st.tuples(axis, axis), min_size=1, max_size=max_size).map(
        lambda points: [make_node(i, x, y) for i, (x, y) in enumerate(points)]
    )


@st.composite
def graphs(draw, max_nodes):
    n = draw(st.integers(1, max_nodes))
    names = [f"N{i}" for i in range(n)]
    pairs = list(combinations(names, 2))
    chosen = draw(st.lists(st.booleans(), min_size=len(pairs), max_size=len(pairs)))
    graph = nx.Graph()
    graph.add_nodes_from(names)
    graph.add_edges_from(pair for pair, keep in zip(pairs, chosen, strict=True) if keep)
    return graph


def in_range(first, second, inclusive=True, range_m=RANGE):
    squared = (first.x_exact - second.x_exact) ** 2 + (first.y_exact - second.y_exact) ** 2
    limit = Fraction(range_m) ** 2
    return squared <= limit if inclusive else squared < limit


def colliding_pairs(nodes, colors, inclusive):
    """The definition of a conflict, checked directly over all triples."""
    return {
        (a.node_id, b.node_id)
        for a, b in combinations(nodes, 2)
        if colors[a.node_id] == colors[b.node_id]
        and (
            in_range(a, b, inclusive)
            or any(
                in_range(a, c, inclusive) and in_range(c, b, inclusive)
                for c in nodes
                if c is not a and c is not b
            )
        )
    }


def chromatic_number(graph):
    """Smallest number of colors, by trying every assignment."""
    nodes = list(graph)

    def extend(i, colors, used, limit):
        if i == len(nodes):
            return True
        taken = {colors[u] for u in graph[nodes[i]] if u in colors}
        return any(
            extend(i + 1, {**colors, nodes[i]: c}, max(used, c + 1), limit)
            for c in range(min(used + 1, limit))
            if c not in taken
        )

    return next(k for k in range(len(nodes) + 1) if extend(0, {}, 0, k))


def is_proper(graph, coloring):
    return set(coloring) == set(graph) and all(
        coloring[a] != coloring[b] for a, b in graph.edges
    )


@thorough
@given(
    nodes=st.one_of(node_lists(GRID, 12), node_lists(PRECISE, 8)),
    inclusive=st.booleans(),
    slots=st.integers(1, 12),
    data=st.data(),
)
def test_verifier_matches_brute_force(nodes, inclusive, slots, data):
    arbitrary = {n.node_id: data.draw(st.integers(0, slots - 1)) for n in nodes}
    conflict = build_conflict_graph(build_communication_graph(nodes, RANGE, inclusive))
    valid, _ = dsatur_color(conflict)
    assert not colliding_pairs(nodes, valid, inclusive)
    for colors in (arbitrary, valid):
        result = verify_schedule(
            nodes, colors, RANGE, inclusive, scheduler_edges=conflict.edges
        )
        expected = colliding_pairs(nodes, colors, inclusive)
        assert result.valid == (not expected)
        assert {(v.node_1, v.node_2) for v in result.violations} == expected


@thorough
@given(graphs(max_nodes=9))
def test_lower_bounds_never_exceed_the_chromatic_number(communication):
    conflict = build_conflict_graph(communication)
    chromatic = chromatic_number(conflict)
    assert closed_neighborhood_lower_bound(communication) <= chromatic
    assert frame_length_lower_bound(conflict) <= chromatic
    assert frame_length_lower_bound(conflict, communication) <= chromatic


@thorough
@given(graph=graphs(max_nodes=14), data=st.data())
def test_optimizers_preserve_validity(graph, data):
    # Any valid start, not just DSATUR's: greedy coloring in a random order.
    start = {}
    for node in data.draw(st.permutations(list(graph))):
        free = [c for c in range(len(graph)) if c not in {start.get(u) for u in graph[node]}]
        start[node] = data.draw(st.sampled_from(free))
    before = dict(start)
    for optimize in (eliminate_classes, kempe_refine):
        result = optimize(graph, start)
        assert start == before
        assert is_proper(graph, result.coloring)
        assert result.slots_before == len(set(start.values()))
        assert result.slots_after == len(set(result.coloring.values())) <= result.slots_before


@pytest.mark.parametrize("use_tree", [True, False])
def test_candidate_filter_never_misses_a_pair_in_range(use_tree):
    if use_tree and geometry.cKDTree is None:
        pytest.skip("needs the fast extra")

    # The second point sits at an exact or almost exact range from the first.
    nudge = st.sampled_from([Decimal(0), Decimal("1e-12"), Decimal("-1e-12"), Decimal("1e-7")])
    offsets = st.tuples(
        st.sampled_from([(500, 0), (300, 400), (-400, 300), (0, -500), (140, 480)]), nudge, nudge
    )

    @thorough
    @given(
        points=st.lists(st.tuples(PRECISE, PRECISE, offsets), min_size=1, max_size=8),
        far=st.sampled_from([0, 10**6, 10**7, 10**12]),
        range_m=st.sampled_from([0, 0.1, 499.9999, 500, 500.0000001]),
    )
    @example(
        points=[(Decimal("0.1"), Decimal(0), ((300, 400), Decimal(0), Decimal(0)))],
        far=0,
        range_m=500,
    )
    def check(points, far, range_m):
        nodes = []
        for x, y, ((dx, dy), nudge_x, nudge_y) in points:
            nodes.append(make_node(len(nodes), x + far, y - far))
            nodes.append(make_node(len(nodes), x + far + dx + nudge_x, y - far + dy + nudge_y))
        candidates = list(geometry.candidate_pairs(nodes, range_m))
        assert candidates == sorted(set(candidates))
        assert all(i < j for i, j in candidates)
        needed = {
            (i, j)
            for i, j in combinations(range(len(nodes)), 2)
            if in_range(nodes[i], nodes[j], True, Decimal(repr(range_m)))
        }
        assert needed <= set(candidates)

    if use_tree:
        check()
    else:
        with patch.object(geometry, "cKDTree", None):
            check()


@thorough
@given(nodes=st.one_of(node_lists(GRID, 25), node_lists(PRECISE, 12)), inclusive=st.booleans())
def test_links_are_the_same_with_and_without_the_tree(nodes, inclusive):
    expected = {
        (a.node_id, b.node_id) for a, b in combinations(nodes, 2) if in_range(a, b, inclusive)
    }
    for tree in (geometry.cKDTree, None):
        with patch.object(geometry, "cKDTree", tree):
            graph = build_communication_graph(nodes, RANGE, inclusive)
        assert {tuple(sorted(edge, key=lambda i: int(i[1:]))) for edge in graph.edges} == expected
