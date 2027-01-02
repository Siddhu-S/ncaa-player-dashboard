"""Shiny layout and board markup for the 5-in-5 Watchlist.

One leaderboard, ranked by 2026-27 Triton WAR and shown a page at a time. The page reuses the Triton Zone page's ``triton-*`` classes so
the boards look the same; ``fif-*`` classes in styles.css cover only what this
page adds. Thresholds, weights and sliders live on the Triton Zone page.
"""

import html
import json

import numpy as np
from shiny import ui

from pages.triton_zone.scoring import TRITON_SPECIAL_ARCHETYPES, TRITON_ZONE_METRICS
from .data import (
    DEFAULT_PAGE_SIZE, MIN_GP_2627, MIN_MPG_2627, PAGE_SIZES, page_links, tier_choices,
)


FIF_TREND_BAND = 5.0
DASH = "—"
FIF_TREND_NOTE = (
    "26-27 and 25-26 Triton Zone use slightly different spreads, so Trend shows direction, "
    "not an exact difference."
)


def _select(input_id, label, choices, placeholder):
    return ui.div(
        {"class": "triton-filter-field"},
        ui.div(label, class_="triton-filter-title"),
        ui.input_selectize(
            input_id, None,
            choices={value: value for value in choices},
            selected=[], multiple=True,
            options={"placeholder": f"  {placeholder}", "plugins": ["remove_button"]},
        ),
    )


def _board():
    """The leaderboard: count above the table, and below it the page numbers
    with the Per page control beside them."""
    return ui.div(
        {"id": "fif-board", "class": "fif-board"},
        ui.div({"class": "fif-board-head"}, ui.output_text("fif_count", inline=True)),
        ui.output_ui("fif_table"),
        ui.div(
            {"class": "fif-board-foot"},
            ui.output_ui("fif_pager", inline=True),
            ui.div(
                {"class": "fif-per-page"},
                ui.span("Per page", class_="triton-filter-title"),
                ui.input_select(
                    "fif_page_size", None,
                    choices={str(n): str(n) for n in PAGE_SIZES},
                    selected=str(DEFAULT_PAGE_SIZE),
                ),
            ),
        ),
    )


def make_five_in_five_tab(df):
    conferences = sorted(c for c in df["conf_2627"].dropna().unique() if str(c).strip())
    return ui.div(
        {"id": "fif-tab", "class": "tab-panel"},
        ui.div(
            {"class": "triton-shell"},
            ui.div(
                {"class": "triton-header-card"},
                ui.div("5 in 5 Watchlist", class_="triton-title"),
                ui.div(
                    "Players whose 5-in-5 eligibility allows a 2027-28 season, ranked by 2026-27 "
                    "Triton Zone. 25-26 Triton Zone and Trend show how each player did last season.",
                    class_="triton-lede fif-lede",
                ),
                ui.div(
                    "Verify = first D-I game came in 2024-25 or later. JUCO, D-II or overseas time "
                    "may have already started the 5-in-5 clock. Confirm with compliance.",
                    class_="fif-lede-note",
                ),
                ui.div(
                    {"class": "triton-filter-row fif-filter-row"},
                    ui.div(
                        {"class": "triton-filter-field"},
                        ui.div("Search player", class_="triton-filter-title"),
                        ui.input_text("fif_q", None, placeholder="Search a player or team..."),
                    ),
                    _select("fif_conf", "Conference", conferences, "Any conference"),
                    _select("fif_tier", "Conference tier", tier_choices(), "Any tier"),
                    ui.div(
                        {"class": "triton-filter-field fif-verify-field"},
                        ui.div("Eligibility", class_="triton-filter-title"),
                        ui.input_switch("fif_include_verify", "Include Verify players", value=False),
                    ),
                ),
            ),
            ui.div(
                f"2026-27 pool: {MIN_GP_2627}+ games and {MIN_MPG_2627:g}+ MPG in the dashboard's "
                "current D-I data. Click a player to open the player's profile. Hover an eligibility badge "
                "for the note and college history.",
                class_="triton-results-note fif-pool-note",
            ),
            _board(),
        ),
    )


# ── Board markup ─────────────────────────────────────────────────────────
# Emitted as one HTML string, like the Triton Zone board: the public site runs
# in Pyodide, where a Shiny tag object per cell is far slower.

def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _fmt(value, spec):
    num = _num(value)
    return f"{num:{spec}}" if np.isfinite(num) else DASH


def _trend_cell(value):
    num = _num(value)
    if not np.isfinite(num):
        return f"<td>{DASH}</td>"
    note = html.escape(FIF_TREND_NOTE)
    cls = "fif-trend"
    if num >= FIF_TREND_BAND:
        cls += " is-up"
    elif num <= -FIF_TREND_BAND:
        cls += " is-down"
    return f'<td><span class="{cls}" title="{note}">{num:+.1f}</span></td>'


def eligibility_badge(status, note="", history="", *, inline=False):
    """Green Eligible / gold Verify pill whose hover shows the eligibility
    note and college history. Shared with Triton Zone's 5-in-5 filter."""
    status = str(status or "").strip()
    if not status:
        return ""
    lines = [str(note or "").strip()]
    history = str(history or "").strip()
    if history:
        lines.append("College history:")
        lines.extend(part.strip() for part in history.split(";") if part.strip())
    tooltip = "&#10;".join(html.escape(line) for line in lines if line)
    cls = "fif-elig is-verify" if status.lower() == "verify" else "fif-elig"
    if inline:
        cls += " fif-elig--inline"
    return f'<span class="{cls}" title="{tooltip}">{html.escape(status)}</span>'


def _eligibility_cell(record):
    badge = eligibility_badge(
        record.get("eligibility_status"), record.get("eligibility_note"), record.get("di_history"),
    )
    return f"<td>{badge or DASH}</td>"


def _sort_header(label, col, sort_col, sort_dir, extra_cls="", title=""):
    marker = ""
    if sort_col == col:
        marker = " ↓" if sort_dir == "desc" else " ↑"
    attrs = (f' class="{extra_cls}"' if extra_cls else "") + (f' title="{html.escape(title)}"' if title else "")
    click = f"Shiny.setInputValue('fif_sort_click','{col}',{{priority:'event'}})"
    return f'<th{attrs}><button onclick="{click}">{html.escape(label)}{marker}</button></th>'


def render_watchlist_table(rows, *, sort_col, sort_dir, selected=""):
    checks_total = len(TRITON_ZONE_METRICS)

    def th(label, col, extra_cls="", title=""):
        return _sort_header(label, col, sort_col, sort_dir, extra_cls, title)

    head = "".join([
        '<th class="triton-col-rank" title="Rank by 2026-27 Triton Zone">#</th>',
        th("Player", "player"), th("Conference", "conf_2627"), th("Tier", "tier"),
        th("Ht", "ht_in"), th("GP", "gp_live"), th("MPG", "mpg_live"),
        th("26-27 Triton Zone", "war_2627", "triton-col-war"), th("Zone", "zone_2627"),
        th("25-26 Triton Zone", "war_2526"),
        th("Trend (approx.)", "trend", title=FIF_TREND_NOTE),
        "<th>Archetype</th>", th("Eligibility", "eligibility_status"),
    ])
    archetype_labels = {
        key: html.escape(archetype["label"]) for key, archetype in TRITON_SPECIAL_ARCHETYPES.items()
    }
    parts = [
        '<div class="triton-table-card"><table class="triton-table fif-table"><thead><tr>',
        head,
        "</tr></thead><tbody>",
    ]
    for record in rows.to_dict("records"):
        pid = str(record.get("d1_id") or "")
        row_cls = "triton-row is-selected" if pid and pid == selected else "triton-row"
        click = "Shiny.setInputValue('fif_select_row'," + html.escape(json.dumps(pid)) + ",{priority:'event'})"
        war = _num(record.get("war_2627"))
        war_width = min(100.0, max(0.0, war)) if np.isfinite(war) else 0.0
        passed = int(_num(record.get("zone_2627")) if np.isfinite(_num(record.get("zone_2627"))) else 0)
        zone_cls = "triton-zone-badge is-full" if passed >= checks_total else "triton-zone-badge"
        tags = "".join(
            f'<span class="triton-arch-tag">{label}</span>'
            for key, label in archetype_labels.items()
            if bool(record.get(f"triton_is_{key}", False))
        )
        team = str(record.get("team_2627") or "").strip()
        parts.append(f'<tr class="{row_cls}" onclick="{click}">')
        parts.append(f'<td class="triton-col-rank">{int(record["rank"])}</td>')
        parts.append(
            f'<td><div class="triton-table-player">{html.escape(str(record["player"]))}</div>'
            + (f'<div class="triton-table-meta">{html.escape(team)}</div>' if team else "")
            + "</td>"
        )
        parts.append(f"<td>{html.escape(str(record.get('conf_2627') or '').strip() or DASH)}</td>")
        parts.append(f"<td>{html.escape(str(record.get('tier') or '').strip() or DASH)}</td>")
        parts.append(f"<td>{html.escape(str(record.get('height') or '').strip() or DASH)}</td>")
        parts.append(f"<td>{_fmt(record.get('gp_live'), '.0f')}</td>")
        parts.append(f"<td>{_fmt(record.get('mpg_live'), '.1f')}</td>")
        parts.append(
            '<td class="triton-col-war">'
            f'<div class="triton-war-value">{_fmt(war, ".1f")}</div>'
            '<div class="triton-war-track"><div class="triton-war-fill" '
            f'style="width:{war_width:.1f}%"></div></div></td>'
        )
        parts.append(f'<td><span class="{zone_cls}">{passed}/{checks_total}</span></td>')
        parts.append(f"<td>{_fmt(record.get('war_2526'), '.1f')}</td>")
        parts.append(_trend_cell(record.get("trend")))
        parts.append(
            f'<td><div class="triton-arch-tags">{tags}</div></td>' if tags else f"<td>{DASH}</td>"
        )
        parts.append(_eligibility_cell(record))
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def render_pager(page, pages):
    """Prev / page numbers / Next under the board. A click sends the page
    number and scrolls the board's top back into view."""
    if pages <= 1:
        return ""

    def link(target, label, *, cls="fif-page", disabled=False, current=False, aria=""):
        if current:
            return f'<span class="{cls} is-current" aria-current="page">{label}</span>'
        if disabled:
            return f'<span class="{cls} is-disabled">{label}</span>'
        click = (
            f"Shiny.setInputValue('fif_page',{target},{{priority:'event'}});"
            "document.getElementById('fif-board').scrollIntoView({block:'start'});"
        )
        label_attr = f' aria-label="{aria}"' if aria else ""
        return f'<button type="button" class="{cls}"{label_attr} onclick="{click}">{label}</button>'

    parts = ['<nav class="fif-pager" aria-label="Leaderboard pages">']
    parts.append(link(page - 1, "‹ Prev", cls="fif-page fif-page--step",
                      disabled=page <= 1, aria="Previous page"))
    for n in page_links(page, pages):
        if n is None:
            parts.append('<span class="fif-page-gap">…</span>')
        else:
            parts.append(link(n, str(n), current=n == page, aria=f"Page {n}"))
    parts.append(link(page + 1, "Next ›", cls="fif-page fif-page--step",
                      disabled=page >= pages, aria="Next page"))
    parts.append("</nav>")
    return "".join(parts)
