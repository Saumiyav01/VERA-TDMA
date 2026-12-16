"""A published RRM plan as one HTML file: no scripts, no external resources.

The report audits the plan again before it shows anything, so a file can never
present a plan as compliant that the verifier would reject.
"""

from collections.abc import Iterable, Mapping
from datetime import datetime
from html import escape

from ..ordering import natural_sort_key
from ..rrm.channels import IsolationTable, load_channel_table
from ..rrm.interference import DEFAULT_PATH_LOSS, PathLossModel
from ..rrm.model import (
    BANDS,
    ChannelOption,
    CosrLimits,
    PlanResult,
    Radio,
    RrmWeights,
    SitePlan,
)
from ..rrm.wifi8_coordination import CoordinationPlan
from ..verify.rrm_verifier import verify_coordination, verify_rrm_plan

_BAND_NAMES = {"2g4": "2.4 GHz", "5g": "5 GHz", "6g": "6 GHz"}
_WIDTHS = (20, 40, 80, 160, 320)
_WORST_RADIOS = 10
_CHECKS = (
    "Every radio has a channel block that exists in the region's table",
    "No block touches a channel under radar (DFS) non-occupancy",
    "Power is within the limit of each sub-band and power mode",
    "6 GHz standard power only under a current AFC grant",
    "Radios in one chassis keep the required gap and power backoff",
)

_STYLE = """
:root { color-scheme: light dark;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --muted: #666666;
  --grid: #e7e7e7; --border: rgba(11,11,11,0.10); --plan: #257de0; --live: #f47230;
  --w20: #84b9f3; --w40: #519ced; --w80: #257de0; --w160: #1b64be; --w320: #0e3d7e;
  --good: #006c10; }
@media (prefers-color-scheme: dark) { :root {
  --page: #0b0b0b; --surface: #191919; --ink: #efefef; --muted: #9c9c9c;
  --grid: #303030; --border: rgba(255,255,255,0.10); --plan: #338ced; --live: #e76624;
  --w20: #1757ac; --w40: #257de0; --w80: #519ced; --w160: #84b9f3; --w320: #cce3fd;
  --good: #53c556; } }
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 16px 48px; background: var(--page); color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1080px; margin: 0 auto; }
h1 { font-size: 24px; margin: 0; overflow-wrap: anywhere; }
h2 { font-size: 17px; margin: 32px 0 8px; }
h3 { font-size: 14px; margin: 16px 0 4px; }
p { margin: 4px 0 8px; max-width: 75ch; }
.muted, figcaption { color: var(--muted); }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 16px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px; margin: 16px 0; }
.tiles b { display: block; font-size: 24px; font-weight: 600; }
.maps { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(440px, 100%), 1fr));
  gap: 12px; }
figure { margin: 0; }
svg { display: block; width: 100%; height: auto; }
svg text { font-size: 11px; fill: var(--ink); text-anchor: middle; }
.room { fill: none; stroke: var(--grid); }
.dot { stroke: var(--surface); stroke-width: 2; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; margin: 8px 0; color: var(--muted); }
.key { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
.bars { display: grid; grid-template-columns: max-content 1fr; gap: 2px 12px;
  align-items: center; }
.bars .name { grid-row: span 2; }
.bar { display: flex; align-items: center; gap: 8px; height: 14px; margin-right: 72px; }
.bar i { display: block; height: 12px; border-radius: 0 4px 4px 0; flex: none; }
.bar span { font-size: 12px; font-variant-numeric: tabular-nums; }
.bars .gap { grid-column: 1 / -1; height: 6px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; white-space: nowrap; }
th, td { padding: 4px 10px; border-bottom: 1px solid var(--grid); text-align: left; }
th { color: var(--muted); font-weight: 500; }
.wrap { white-space: normal; min-width: 320px; }
.number { text-align: right; font-variant-numeric: tabular-nums; }
.badge { color: var(--good); font-weight: 600; font-size: 16px; }
code { overflow-wrap: anywhere; }
"""


def render_rrm_html_report(
    site: SitePlan,
    plan_result: PlanResult,
    *,
    now: datetime,
    weights: RrmWeights,
    isolation: IsolationTable | None = None,
    model: PathLossModel = DEFAULT_PATH_LOSS,
    coordination: CoordinationPlan | None = None,
    limits: CosrLimits | None = None,
) -> str:
    """Return the report as an HTML document; equal input gives equal text.

    Raises ``ValueError`` if the plan or a coordination proposal fails its audit, or
    if the plan states another cost than the audit finds.
    """
    plan = plan_result.assignment
    audit = verify_rrm_plan(site, plan, now, weights, model, isolation)
    losses = audit.radio_loss_milli
    if not audit.valid or losses is None or plan_result.status == "WITHHELD":
        raise ValueError("only a plan that passes verification can be reported")
    if audit.cost_milli != plan_result.cost_milli:
        raise ValueError("the plan's stated cost is not the verified one")
    if coordination is not None and verify_coordination(
        site,
        plan,
        coordination.txop_groups,
        coordination.cosr_pairs,
        limits=limits,
        model=model,
    ):
        raise ValueError("a coordination proposal fails verification")
    live = {r.radio_id: r.live_option for r in site.radios if r.live_option is not None}
    # The live plan may break a rule by now; what it would cost is still known.
    before = (
        verify_rrm_plan(site, live, now, weights, model, isolation).radio_loss_milli
        if len(live) == len(site.radios)
        else None
    )
    sections = [
        _header(site, plan_result, now),
        _tiles(plan_result, losses, before),
        _compliance(site),
        _maps(site, plan),
        _interference(site, losses, before),
        _coordination(coordination, limits or CosrLimits()) if coordination is not None else "",
        _table(site, plan, losses, before),
        (f"<h2>Provenance</h2><p>Manifest SHA-256<br>"
        f"<code>{escape(plan_result.manifest_sha256)}</code></p>"),
    ]
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>RRM plan: {escape(site.site_id)}</title>\n<style>{_STYLE}</style>\n</head>\n"
        "<body>\n<main>\n" + "\n".join(filter(None, sections)) + "\n</main>\n</body>\n</html>\n"
    )


def _header(site: SitePlan, result: PlanResult, now: datetime) -> str:
    source = "Verified plan" if result.status == "PUBLISHED" else "Verified baseline plan"
    aps = len({radio.ap_id for radio in site.radios})
    return (
        f"<h1>{escape(site.site_id)}</h1>"
        f'<p class="muted">{source} for {aps} access points with {len(site.radios)} radios, '
        f"region {escape(site.region)}. Rules as of {escape(now.isoformat())}.</p>"
    )


def _tiles(
    result: PlanResult, losses: Mapping[str, int], before: Mapping[str, int] | None
) -> str:
    tiles = []
    if before is not None:
        tiles.append(("Interference, live plan", sum(before.values())))
    tiles.append(("Interference, this plan", sum(losses.values())))
    if result.live_cost_milli is not None:
        tiles.append(("Total cost, live plan", result.live_cost_milli))
    tiles.append(("Total cost, this plan", result.cost_milli))
    cells = "".join(
        f'<div class="card"><span class="muted">{name}</span><b>{_units(value)}</b></div>'
        for name, value in tiles
    )
    return (
        f'<div class="tiles">{cells}</div>'
        '<p class="muted">One unit is a 20 MHz channel busy all the time, summed over every '
        "radio and each of its interferers. Total cost also counts a reward for wide "
        "channels and a charge for each change, so it can be negative. Lower is better.</p>"
    )


def _compliance(site: SitePlan) -> str:
    checks = "".join(f"<li>{check}</li>" for check in _CHECKS)
    return (
        '<h2>Regulatory compliance</h2><div class="card">'
        f'<div class="badge">&#10003; Passed: {escape(site.region)} channel rules</div>'
        f"<ul>{checks}</ul>"
        '<p class="muted">Checked by the independent verifier against this planner\'s rule '
        "tables. This is not a certification.</p></div>"
    )


def _maps(site: SitePlan, plan: Mapping[str, ChannelOption]) -> str:
    places = site.ap_coordinates_m
    if not all(radio.ap_id in places for radio in site.radios):
        return "<h2>Floor plan</h2><p>Not shown: some access points have no coordinates.</p>"
    used = {option.width_mhz for option in plan.values()}
    legend = "".join(
        f'<span><i class="key" style="background:var(--w{width})"></i>{width} MHz</span>'
        for width in _WIDTHS
        if width in used
    )
    parts = [
        ("<h2>Floor plan</h2><p>Each dot is a radio, labelled with its primary channel and "
        f'coloured by channel width.</p><div class="legend">{legend}</div>')
    ]
    for band in BANDS:
        radios = [radio for radio in site.radios if radio.band == band]
        if radios:
            floors = sorted({places[radio.ap_id][2] for radio in radios})
            figures = "".join(_map(site, plan, radios, floor) for floor in floors)
            parts.append(f'<h3>{_BAND_NAMES[band]}</h3><div class="maps">{figures}</div>')
    return "".join(parts)


def _map(
    site: SitePlan, plan: Mapping[str, ChannelOption], radios: list[Radio], floor: int
) -> str:
    """One floor. All floors share a scale, so positions compare across them."""
    used = [site.ap_coordinates_m[radio.ap_id] for radio in site.radios]
    left, bottom = min(p[0] for p in used), min(p[1] for p in used)
    across, deep = max(p[0] for p in used) - left, max(p[1] for p in used) - bottom
    scale = 400 / max(across, deep, 1.0)
    width, height = max(across * scale, 200) + 60, max(deep * scale, 60) + 60
    marks = []
    for radio in radios:
        x, y, level = site.ap_coordinates_m[radio.ap_id]
        if level != floor:
            continue
        option = plan[radio.radio_id]
        # y grows upwards on a floor plan and downwards in SVG.
        cx, cy = 30 + (x - left) * scale, height - 34 - (y - bottom) * scale
        about = (
            f"{radio.radio_id}: channels {_channels(option)}, {option.width_mhz} MHz, "
            f"{radio.eirp_qdbm / 4:.2f} dBm"
        )
        marks.append(
            f"<g><title>{escape(about)}</title>"
            f'<circle class="dot" cx="{cx:.1f}" cy="{cy:.1f}" r="8" '
            f'style="fill:var(--w{option.width_mhz})"/>'
            f'<text x="{cx:.1f}" y="{cy + 20:.1f}">{option.primary}</text></g>'
        )
    return (
        f'<figure class="card"><figcaption>Floor {floor}</figcaption>'
        f'<svg viewBox="0 0 {width:.0f} {height:.0f}" role="img" '
        f'aria-label="Radios on floor {floor}">'
        f'<rect class="room" x="1" y="1" width="{width - 2:.0f}" height="{height - 2:.0f}" '
        f'rx="6"/>{"".join(marks)}</svg></figure>'
    )


def _interference(
    site: SitePlan, losses: Mapping[str, int], before: Mapping[str, int] | None
) -> str:
    head = "<h2>Interference before and after</h2>"
    if before is None:
        return head + "<p>Not shown: some radios have no live channel to compare with.</p>"
    bands = []
    for band in BANDS:
        names = [radio.radio_id for radio in site.radios if radio.band == band]
        if names:
            old, new = (sum(table[name] for name in names) for table in (before, losses))
            bands.append((_BAND_NAMES[band], old, new))
    worst = sorted(losses, key=lambda name: (-before[name], natural_sort_key(name)))
    rows = [(name, before[name], losses[name]) for name in worst[:_WORST_RADIOS]]
    return (
        f"{head}<p>Airtime lost to other radios, in units of a fully busy 20 MHz channel.</p>"
        '<div class="legend">'
        '<span><i class="key" style="background:var(--live)"></i>Live plan</span>'
        '<span><i class="key" style="background:var(--plan)"></i>This plan</span></div>'
        f'<div class="card"><h3>By band</h3>{_bars(bands)}'
        f"<h3>Radios that lose most in the live plan</h3>{_bars(rows)}</div>"
    )


def _bars(rows: Iterable[tuple[str, int, int]]) -> str:
    rows = list(rows)
    longest = max((max(old, new) for _, old, new in rows), default=0) or 1
    parts = []
    for name, old, new in rows:
        parts.append(f'<div class="name">{escape(name)}</div>')
        for label, color, value in (("Live plan", "live", old), ("This plan", "plan", new)):
            parts.append(
                f'<div class="bar" title="{escape(name)}, {label}: {_units(value)}">'
                f'<i style="width:{100 * value / longest:.2f}%;background:var(--{color})"></i>'
                f"<span>{_units(value)}</span></div>"
            )
        parts.append('<div class="gap"></div>')
    return f'<div class="bars">{"".join(parts)}</div>'


def _coordination(plan: CoordinationPlan, limits: CosrLimits) -> str:
    head = "<h2>Wi-Fi 8 coordination proposals</h2>"
    if plan.primary_loss_before_milli == 0:
        return (
            f"{head}<p>None needed: no two radios on one primary channel hear each other "
            "above the detection threshold.</p>"
        )
    stages = (
        ("Contention", plan.primary_loss_before_milli),
        ("With Co-SR", plan.primary_loss_after_cosr_milli),
        ("With Co-SR and Co-TDMA", plan.primary_loss_after_milli),
    )
    names = "".join(f'<th class="number">{name}</th>' for name, _ in stages)
    values = "".join(f'<td class="number">{_units(value)}</td>' for _, value in stages)
    groups = "".join(
        f"<tr><td>{_BAND_NAMES[group.band]}</td><td>{group.primary}</td><td class='wrap'>"
        + "; ".join(
            f"{slot.share_milli / 10:.1f}%: {escape(', '.join(slot.radio_ids))}"
            for slot in group.slots
        )
        + "</td></tr>"
        for group in plan.txop_groups
    )
    pairs = "".join(
        f"<tr><td>{escape(pair.first)}</td><td>{escape(pair.second)}</td>"
        f'<td class="number">{pair.step_qdb / 4:g} dB</td></tr>'
        for pair in plan.cosr_pairs
    )
    return (
        f"{head}<p>Proposals only; the plan above does not depend on them.</p>"
        '<div class="card"><div class="scroll"><table>'
        f"<tr><th>Airtime lost on shared primary channels</th>{names}</tr>"
        f"<tr><td>As the planner counts it</td>{values}</tr></table></div>"
        "<p>Load carried, per 20 MHz: "
        f"{_units(plan.carried_contending_milli)} with ideal contention, "
        f"{_units(plan.carried_coordinated_milli)} with coordination, of "
        f"{_units(plan.offered_milli)} offered.</p>"
        '<p class="muted">The planner adds up the load of every radio heard, which can '
        "exceed the time there is; fixed turns cap it. The load carried shows how much "
        "airtime is really gained. Collisions and backoff, which turns also avoid, are "
        "not modelled.</p>"
        "<h3>Co-TDMA: shares of the airtime</h3>"
        + (
            '<div class="scroll"><table><tr><th>Band</th><th>Primary</th>'
            f"<th>Turns</th></tr>{groups}</table></div>"
            if groups
            else "<p>No group.</p>"
        )
        + "<h3>Co-SR: power cut for simultaneous transmission</h3>"
        + (
            '<div class="scroll"><table><tr><th>Radio</th><th>Radio</th>'
            f'<th class="number">Both cut</th></tr>{pairs}</table></div>'
            if pairs
            else "<p>No pair qualifies: cutting both by up to 9 dB either leaves them above "
            "the detection threshold or gives their clients too weak a signal.</p>"
        )
        + f'<p class="muted">Assumes {limits.cell_edge_qdbm / 4:g} dBm at the worst client '
        "unless the site says otherwise, and requires "
        f"{limits.min_sinr_qdb / 4:g} dB over interference and noise.</p></div>"
    )


def _table(
    site: SitePlan,
    plan: Mapping[str, ChannelOption],
    losses: Mapping[str, int],
    before: Mapping[str, int] | None,
) -> str:
    table = load_channel_table(site.region)
    rows = []
    for radio in site.radios:
        option, live = plan[radio.radio_id], radio.live_option
        cells = [
            (escape(radio.radio_id), False),
            (escape(radio.ap_id), False),
            (_BAND_NAMES[radio.band], False),
            (str(option.primary), True),
            (_channels(option), False),
            (str(option.width_mhz), True),
            ("-" if option.power_mode == "NA" else option.power_mode, False),
            (f"{radio.eirp_qdbm / 4:.2f}", True),
            (f"{table.max_eirp_qdbm(option) / 4:.2f}", True),
            ("-" if live is None else f"{live.primary} / {live.width_mhz} MHz", False),
            ("-" if before is None else _units(before[radio.radio_id]), True),
            (_units(losses[radio.radio_id]), True),
        ]
        rows.append(
            "<tr>"
            + "".join(
                f'<td class="number">{text}</td>' if number else f"<td>{text}</td>"
                for text, number in cells
            )
            + "</tr>"
        )
    return (
        '<h2>Assignment</h2><div class="card scroll"><table><tr><th>Radio</th><th>AP</th>'
        '<th>Band</th><th class="number">Primary</th><th>Channels</th>'
        '<th class="number">MHz</th><th>Mode</th><th class="number">EIRP dBm</th>'
        '<th class="number">Limit dBm</th><th>Live channel</th>'
        '<th class="number">Loss, live</th><th class="number">Loss, plan</th></tr>'
        f"{''.join(rows)}</table></div>"
        '<p class="muted">Mode: LPI is low-power indoor, SP standard power under AFC. The '
        "limit is the regulatory one; an AFC grant can set a lower one.</p>"
    )


def _units(milli: int) -> str:
    """Thousandths as a plain number: 12345 becomes 12.3."""
    return f"{milli / 1000:,.1f}"


def _channels(option: ChannelOption) -> str:
    block = sorted(option.subchannels)
    text = str(block[0]) if len(block) == 1 else f"{block[0]}-{block[-1]}"
    if option.punctured:
        text += " without " + ", ".join(map(str, sorted(option.punctured)))
    return text
