"""Draw the TDMA overview of the README: an animated SVG file and a still per scene.

    python docs/make_diagram.py [--output docs/assets/vera_pipeline.svg]

The stills are written next to it as vera_pipeline_1.svg to vera_pipeline_5.svg.

Links, conflicts, slots and the verdict are computed by the planner itself, so the
picture shows what the code does. Only the standard library is needed besides
VERA-TDMA. The animation is plain CSS; viewers that ask for reduced motion get the
slot assignment as a still picture.
"""

import argparse
import math
from collections import defaultdict
from html import escape
from pathlib import Path

from vera_tdma.bounds import frame_length_lower_bound
from vera_tdma.communication_graph import build_communication_graph
from vera_tdma.conflict_graph import build_conflict_graph
from vera_tdma.core.node import Node
from vera_tdma.scheduling.dsatur import dsatur_color
from vera_tdma.verify.tdma_verifier import verify_schedule

OUTPUT = Path(__file__).parent / "assets" / "vera_pipeline.svg"

RANGE_M = 500.0
NODES = [
    Node(f"N{i}", float(x), float(y))
    for i, (x, y) in enumerate(
        [(150, 300), (550, 150), (500, 600), (900, 450), (1200, 850), (1330, 330),
         (1650, 900), (1760, 450), (800, 1080)],
        start=1,
    )
]  # fmt: skip
ON_THE_LIMIT = ("N4", "N5")  # 300 m and 400 m apart: exactly 500 m

WIDTH, HEIGHT = 480, 480
LEFT, TOP, SCALE = 49, 118, 0.2  # graph position, and pixels per meter

BACKGROUND, PANEL, LINE = "#0d1117", "#161b22", "#30363d"
TEXT, MUTED = "#f0f6fc", "#9da7b3"
LINK, TWO_HOP, GOOD, BAD = "#9da7b3", "#e76624", "#2fbf4a", "#eb6263"
SLOT_COLORS = ["#338ced", "#00a888", "#d28e05", "#e24d8b", "#9887ef", "#0aac23"]

# End of each scene in seconds. Step 2 has two scenes: links, then conflicts.
NODES_END, LINKS_END, CONFLICTS_END, SLOTS_END, LOOP = 3.0, 6.0, 10.5, 15.0, 22.0
SCENES = (NODES_END, LINKS_END, CONFLICTS_END, SLOTS_END, LOOP)
FADE = 0.3
BENDS = (0, 0.2, -0.2, 0.35, -0.35)  # choices for a two-hop line, to avoid other nodes


class Drawing:
    """Collects groups that are visible for part of the loop.

    With ``scene_end``, only those of the scene that ends then, without animation.
    """

    def __init__(self, scene_end=None):
        self.scene_end = scene_end
        self.styles = []
        self.body = []

    def group(self, start, end, parts, still=False):
        """Show ``parts`` from ``start`` to ``end``; ``still``: also without motion."""
        if self.scene_end is not None:
            if start < self.scene_end <= end:
                self.body.append(f"<g>{''.join(parts)}</g>")
            return
        name = f"g{len(self.styles)}"
        at = lambda seconds: f"{100 * seconds / LOOP:.2f}%"
        frames = [f"0%{{opacity:{int(start == 0)}}}"]
        if start > 0:
            frames.append(f"{at(start)}{{opacity:0}}{at(start + FADE)}{{opacity:1}}")
        if end < LOOP:
            frames.append(f"{at(end)}{{opacity:1}}{at(end + FADE)}{{opacity:0}}100%{{opacity:0}}")
        else:
            frames.append(f"{at(LOOP - FADE)}{{opacity:1}}100%{{opacity:{int(start == 0)}}}")
        self.styles.append(
            f"@keyframes {name}{{{''.join(frames)}}}"
            f".{name}{{animation:{name} {LOOP}s linear infinite}}"
        )
        self.body.append(f'<g class="{name}" opacity="{int(still)}">{"".join(parts)}</g>')


def text(x, y, content, size=16, fill=TEXT, extra=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}"{extra}>{escape(content)}</text>'


BOLD = ' font-weight="600"'
CENTER = ' text-anchor="middle"'


def place(node):
    return round(LEFT + node.x_m * SCALE, 1), round(TOP + node.y_m * SCALE, 1)


def curve(a, b, bend):
    """Start, control and end point of a line bowed sideways by ``bend`` of its length."""
    (x1, y1), (x2, y2) = a, b
    return a, ((x1 + x2) / 2 + (y2 - y1) * bend, (y1 + y2) / 2 - (x2 - x1) * bend), b


def clearance(points, others):
    """The smallest distance, checked at 19 places, between a curve and other nodes."""
    a, c, b = points
    on_curve = [
        [(1 - t) ** 2 * a[k] + 2 * t * (1 - t) * c[k] + t * t * b[k] for k in (0, 1)]
        for t in (i / 20 for i in range(1, 20))
    ]
    return min(math.dist(p, q) for p in on_curve for q in others)


def lines(pairs, color, extra="", bends=(0,)):
    """Draw a line per pair, with the bend that keeps it farthest from other nodes."""
    at = {node.node_id: place(node) for node in NODES}
    parts = []
    for a, b in pairs:
        others = [at[name] for name in at if name not in (a, b)]
        options = [curve(at[a], at[b], bend) for bend in bends]
        (x1, y1), (x, y), (x2, y2) = max(options, key=lambda points: clearance(points, others))
        parts.append(f'<path d="M{x1} {y1}Q{x:.1f} {y:.1f} {x2} {y2}" stroke="{color}"{extra}/>')
    return parts


def discs(fill_of, label_of, label_color):
    parts = []
    for node in NODES:
        x, y = place(node)
        parts.append(
            f'<circle cx="{x}" cy="{y}" r="15" fill="{fill_of(node)}" stroke="{BACKGROUND}" '
            f'stroke-width="3"/>'
        )
        parts.append(text(x, y + 5, label_of(node), 14, label_color, BOLD + CENTER))
    return parts


def heading(step, title, detail):
    """Title, one line of detail and the progress bar with the current step lit."""
    width = (WIDTH - 40 - 3 * 6) / 4
    bar = [
        f'<rect x="{20 + i * (width + 6):.1f}" y="16" width="{width:.1f}" height="4" rx="2" '
        f'fill="{TEXT if i < step else LINE}"/>'
        for i in range(4)
    ]
    return [*bar, text(20, 50, f"{step}. {title}", 22, TEXT, BOLD), text(20, 74, detail, 16, MUTED)]


def check(y, title, detail):
    """One passed check of the verifier."""
    return [
        f'<path d="M34 {y - 5}l5 6l10 -12" stroke="{GOOD}" stroke-width="3"/>',
        text(62, y, title, 17, TEXT, BOLD),
        *(text(62, y + 23 * i, line, 15, MUTED) for i, line in enumerate(detail, start=1)),
    ]


def draw(scene_end=None):
    graph = build_communication_graph(NODES, RANGE_M)
    conflicts = build_conflict_graph(graph)
    slots, count = dsatur_color(conflicts)
    bound = frame_length_lower_bound(conflicts, communication_graph=graph)
    verdict = verify_schedule(NODES, slots, RANGE_M, True, scheduler_edges=conflicts.edges)
    assert verdict.valid
    assert graph.has_edge(*ON_THE_LIMIT)
    assert not build_communication_graph(NODES, RANGE_M, inclusive=False).has_edge(*ON_THE_LIMIT)
    links = list(graph.edges)
    two_hop = [pair for pair in conflicts.edges if not graph.has_edge(*pair)]
    total = conflicts.number_of_edges()

    d = Drawing(scene_end)
    reach = RANGE_M * SCALE
    centers = [place(node) for node in NODES]
    d.group(0, NODES_END, [
        *heading(1, "Nodes", f"{len(NODES)} fixed positions, range {RANGE_M:g} m"),
        '<g clip-path="url(#area)">',
        *(f'<circle cx="{x}" cy="{y}" r="{reach:g}" fill="{SLOT_COLORS[0]}" fill-opacity=".06" '
          f'stroke="{SLOT_COLORS[0]}" stroke-opacity=".55"/>' for x, y in centers),
        "</g>",
        text(20, 436, f"Circle: the {RANGE_M:g} m range of a node", 16, MUTED),
    ])  # fmt: skip
    d.group(NODES_END, LINKS_END, heading(2, "Links", "Nodes in range of each other"))
    d.group(LINKS_END, CONFLICTS_END, heading(
        2, "Conflicts", "One or two hops apart: never the same slot"))  # fmt: skip
    d.group(NODES_END, CONFLICTS_END, lines(links, LINK, ' stroke-width="3"'))
    dashed = ' stroke-width="2.5" stroke-dasharray="3 6"'
    d.group(LINKS_END, CONFLICTS_END, lines(two_hop, TWO_HOP, dashed, BENDS))
    d.group(NODES_END, CONFLICTS_END, [
        f'<path d="M20 430h34" stroke="{LINK}" stroke-width="3"/>',
        text(64, 436, f"1 hop: {len(links)} pairs", 16),
    ])  # fmt: skip
    d.group(LINKS_END, CONFLICTS_END, [
        f'<path d="M240 430h34" stroke="{TWO_HOP}"{dashed}/>',
        text(284, 436, f"2 hops: {len(two_hop)} pairs", 16),
    ])  # fmt: skip

    d.group(CONFLICTS_END, SLOTS_END, [
        *heading(3, "Slots (DSATUR)",
                 f"{count} slots; no schedule can use fewer than {bound}" if count > bound
                 else f"{count} slots, the proven minimum here"),
        *lines(links, LINK, ' stroke-width="2" stroke-opacity=".45"'),
        *lines(two_hop, TWO_HOP, dashed + ' stroke-opacity=".45"', BENDS),
    ], still=True)  # fmt: skip
    d.group(0, CONFLICTS_END, discs(lambda n: LINE, lambda n: n.node_id, TEXT))
    d.group(CONFLICTS_END, SLOTS_END, discs(
        lambda n: SLOT_COLORS[slots[n.node_id]], lambda n: str(slots[n.node_id]), BACKGROUND,
    ), still=True)  # fmt: skip
    members = defaultdict(list)
    for node in NODES:
        members[slots[node.node_id]].append(node.node_id)
    cell = (WIDTH - 40 - 6 * (count - 1)) / count
    table = []
    for slot in range(count):
        x, middle = 20 + slot * (cell + 6), 20 + slot * (cell + 6) + cell / 2
        table += [
            (f'<rect x="{x:.1f}" y="382" width="{cell:.1f}" height="26" rx="4" '
            f'fill="{SLOT_COLORS[slot]}"/>'),
            text(f"{middle:.1f}", 401, f"Slot {slot}", 16, BACKGROUND, BOLD + CENTER),
            text(f"{middle:.1f}", 429, " ".join(members[slot]), 15, TEXT, CENTER),
        ]
    table.append(text(20, 462, f"0 of {total} conflicting pairs share a slot", 16, MUTED))
    d.group(CONFLICTS_END, SLOTS_END, table, still=True)

    a, b = ON_THE_LIMIT
    d.group(SLOTS_END, LOOP, [
        *heading(4, "Verifier", "Separate code, starts again from the coordinates"),
        f'<rect x="20" y="92" width="440" height="256" rx="8" fill="{PANEL}" stroke="{LINE}"/>',
        *check(126, "Range limit, exact arithmetic",
               ["inclusive: d² ≤ r², strict: d² < r²",
                f"{a}–{b}: 300² + 400² = 500², linked if inclusive"]),
        *check(213, "Conflicts, as sets of (min, max) pairs",
               ["rebuilt = square of the graph = scheduler's", f"{total} pairs in each, all identical"]),
        *check(300, "Slots", [f"0 of {total} conflicting pairs share a slot"]),
        (f'<rect x="20" y="366" width="440" height="50" rx="8" fill="{GOOD}" fill-opacity=".16" '
        f'stroke="{GOOD}" stroke-width="2"/>'),
        f'<path d="M36 391l7 8l13 -16" stroke="{GOOD}" stroke-width="4"/>',
        text(68, 398, "PASS", 20, GOOD, BOLD),
        text(136, 397, "Published with manifest SHA-256", 16),
        text(20, 448, "Fail:", 16, BAD, BOLD),
        text(62, 448, "verified baseline instead, or WITHHELD", 16, MUTED),
    ])  # fmt: skip

    summary = (
        f"{len(NODES)} nodes with their range; {len(links)} one-hop links and {len(two_hop)} "
        f"two-hop conflicts; a DSATUR schedule with {count} slots; and the separate verifier, "
        "which passes it."
    )
    style = f"""<style>@media (prefers-reduced-motion:no-preference){{
{chr(10).join(d.styles)}
}}</style>
"""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" \
width="{WIDTH}" height="{HEIGHT}" role="img" aria-labelledby="t s" \
font-family="-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif">
<title id="t">How VERA-TDMA plans and checks a slot assignment</title>
<desc id="s">{escape(summary)}</desc>
{style if d.styles else ""}<clipPath id="area"><rect x="1" y="86" width="{WIDTH - 2}" height="324"/></clipPath>
<rect x=".5" y=".5" width="{WIDTH - 1}" height="{HEIGHT - 1}" rx="10" fill="{BACKGROUND}" \
stroke="{LINE}"/>
<g fill="none" stroke-linecap="round" stroke-linejoin="round">
{chr(10).join(d.body)}
</g>
</svg>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    stills = [output.with_stem(f"{output.stem}_{i}") for i in range(1, len(SCENES) + 1)]
    for path, scene_end in [(output, None), *zip(stills, SCENES, strict=True)]:
        path.write_text(draw(scene_end), encoding="utf-8", newline="\n")
        print(f"{path}: {path.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
