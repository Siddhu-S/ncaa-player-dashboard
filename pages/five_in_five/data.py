"""Load and score the 5-in-5 watchlist: players whose five-year clock still
allows a 2027-28 season.

Triton WAR and the zone count come from the shared Triton Zone scoring in
pages/triton_zone/scoring.py -- this module only reshapes the inputs (the
watchlist's 2025-26 columns, the current D-I snapshot for 2026-27) into the
form that scoring expects.
"""

import numpy as np
import pandas as pd

from pages.triton_zone.scoring import (
    TRITON_SPECIAL_ARCHETYPES,
    compute_triton_frame,
    compute_triton_special,
)
from .matching import match_division_i_ids


# ── Board settings ───────────────────────────────────────────────────────
# One leaderboard, paged: rows per page offered by the page's Per page
# control, and the one it starts on.
PAGE_SIZES = (25, 50, 100)
DEFAULT_PAGE_SIZE = 25
# 2026-27 minimums to be on the board at all.
MIN_GP_2627 = 5
MIN_MPG_2627 = 10.0

FIVE_IN_FIVE_CSV = ("data", "current", "five_in_five_watchlist_2027_28.csv")

# Below this many 2025-26 three-point attempts a player's 3P% is noise, so it
# counts as 0 rather than letting a 3-for-5 season clear the 36% target.
FIF_MIN_THREE_PA = 20

# ── Triton WAR spreads (2025-26) ─────────────────────────────────────────
# Standard deviation of each metric across every 2025-26 D-I player averaging
# 10+ MPG, in the staff's whole-percentage-point units. These are the values
# the Excel workbook uses, so the board's 25-26 WAR matches it; they are fixed
# rather than measured from the watchlist, which is only a slice of D-I.
TRITON_SPREADS_2526 = {
    "efg": 7.16,         # eFG%
    "three_pct": 6.49,   # 3PT%
    "three_rate": 23.45, # 3PA/FGA
    "tov_pct": 5.10,     # TOV%
    "two_pct": 9.00,     # 2PT%
    "drb_pct": 4.79,     # DRB%
    "orb_pct": 3.91,     # ORB%
}

# ── Conference tiers ─────────────────────────────────────────────────────
# Keyed on the player's 2026-27 conference (conf_2627). Edit freely: any
# conference not listed here, and players with no 2026-27 conference, show as
# UNTIERED_LABEL. Tier 4 is intentionally empty for now.
CONFERENCE_TIERS = {
    "Atlantic Coast": "Tier 1",
    "Big Ten": "Tier 1",
    "Big 12": "Tier 1",
    "Southeastern": "Tier 1",
    "West Coast": "Tier 2",
    "Mountain West": "Tier 2",
    "Atlantic 10": "Tier 2",
    "Pac-12": "Tier 2",
    "Big West": "Tier 3",
    "Ivy League": "Tier 3",
    "Southwestern Athletic": "Tier 5",
    "Mid-Eastern Athletic": "Tier 5",
    "America East": "Tier 5",
    "Northeast": "Tier 5",
}
UNTIERED_LABEL = "Untiered"



def tier_choices():
    """Tiers in order, with Untiered last, for the filter."""
    return sorted(set(CONFERENCE_TIERS.values())) + [UNTIERED_LABEL]

# The watchlist states every 2025-26 rate in whole percentage points. The
# Triton scoring reads the D-I snapshot's columns, some stored as fractions
# (3P% as 0.36) and some as points (TOV% as 15.0), so each one is put back
# onto that snapshot's scale before scoring.
_SCORING_COLUMNS = {
    # scoring column: (watchlist column, divisor)
    "efg": ("efg_pct", 100.0),
    "tp": ("three_pct", 100.0),
    "three_share": ("three_pa_rate", 100.0),
    "tov_pct": ("tov_pct", 1.0),
    "two_pct": ("two_pct", 100.0),
    "drb_pct": ("drb_pct", 1.0),
    "orb_pct": ("orb_pct", 1.0),
}


def _numeric(df, col):
    return pd.to_numeric(df.get(col), errors="coerce").astype("float64")


def _text(df, col):
    return df[col].fillna("").astype(str).str.strip() if col in df else ""


def scoring_input(df):
    """The watchlist's 2025-26 stats renamed and rescaled for the Triton
    scoring functions, with low-volume 3P% zeroed."""
    out = pd.DataFrame(index=df.index)
    for scoring_col, (source_col, divisor) in _SCORING_COLUMNS.items():
        out[scoring_col] = _numeric(df, source_col) / divisor
    three_pa = _numeric(df, "three_pa")
    out.loc[three_pa < FIF_MIN_THREE_PA, "tp"] = 0.0
    out["heightIn"] = _numeric(df, "ht_in")
    return out


def load_five_in_five(root):
    """Read the watchlist CSV and add the display columns the page filters on."""
    df = pd.read_csv(root.joinpath(*FIVE_IN_FIVE_CSV))
    df["id"] = "fif-" + df["athlete_id"].astype(str)
    for col in ("eligibility_status", "eligibility_note", "di_history",
                "team_2627", "team_2526", "conf_2627", "pos", "class_2627", "height"):
        df[col] = _text(df, col)
    # The CSV's own tier column is ignored in favour of CONFERENCE_TIERS.
    df["tier"] = df["conf_2627"].map(CONFERENCE_TIERS).fillna(UNTIERED_LABEL)
    df["has_2526_stats"] = _numeric(df, "gp_2526").notna()
    for col in ("mpg_2526", "gp_2526", "triton_war_2627_to_date", "trend_vs_2526", "ht_in"):
        df[col] = _numeric(df, col)
    return df.reset_index(drop=True)


def score_five_in_five(df, *, targets=None, weights=None, special_targets=None,
                       spreads=TRITON_SPREADS_2526):
    """Triton WAR, per-metric pass flags and archetype gates for every
    watchlist row, scored on 2025-26 stats."""
    scoring = scoring_input(df)
    frame = compute_triton_frame(scoring, targets=targets, weights=weights, spreads=spreads)
    special = compute_triton_special(scoring, special_targets=special_targets)
    # A player with no 2025-26 line has nothing to score; leave the WAR blank
    # instead of ranking them on a row of zeros.
    has_season = scoring[list(_SCORING_COLUMNS)].notna().any(axis=1)
    frame.loc[~has_season, "triton_war"] = np.nan
    return pd.concat([df, frame, special], axis=1)


def build_watchlist(df, d1_df, *, spreads_2627):
    """The watchlist with both seasons' Triton WAR side by side.

    25-26: scored from the CSV's 2025-26 columns with TRITON_SPREADS_2526.
    26-27: scored live from the dashboard's current D-I snapshot, for players
    matched by name + 2026-27 team. Pass Triton Zone's own spreads as
    spreads_2627 and this equals the Triton Zone board's default-settings
    score. The CSV's triton_war_2627_to_date and trend_vs_2526 are not used;
    trend is approximate because the two seasons use different spreads."""
    prior = score_five_in_five(df)
    out = df.copy()
    out["war_2526"] = prior["triton_war"]

    current = compute_triton_frame(d1_df, spreads=spreads_2627)
    special = compute_triton_special(d1_df)
    by_id = pd.concat([
        d1_df[["id", "gp", "mpg"]].astype({"id": str}),
        current[["triton_war", "triton_checks_passed"]],
        special[[f"triton_is_{key}" for key in TRITON_SPECIAL_ARCHETYPES]],
    ], axis=1).set_index("id")

    out["d1_id"] = match_division_i_ids(df, d1_df)
    live = by_id.reindex(out["d1_id"].where(out["d1_id"].notna(), ""))
    live.index = out.index
    out["gp_live"] = pd.to_numeric(live["gp"], errors="coerce")
    out["mpg_live"] = pd.to_numeric(live["mpg"], errors="coerce")
    out["war_2627"] = live["triton_war"].astype("float64")
    out["zone_2627"] = live["triton_checks_passed"]
    for key in TRITON_SPECIAL_ARCHETYPES:
        out[f"triton_is_{key}"] = live[f"triton_is_{key}"].eq(True)
    out["trend"] = out["war_2627"] - out["war_2526"]
    return out


def watchlist_pool(df, *, include_verify=False, query="", confs=(), tiers=()):
    """Players who qualify for the board: Eligible (plus Verify when
    asked), matched to this season's D-I data, and over the 2026-27 GP / MPG
    minimums. Then the page's search / conference / tier filters."""
    statuses = ["Eligible", "Verify"] if include_verify else ["Eligible"]
    df = df[
        df["eligibility_status"].isin(statuses)
        & df["war_2627"].notna()
        & (df["gp_live"].fillna(0) >= MIN_GP_2627)
        & (df["mpg_live"].fillna(0) >= MIN_MPG_2627)
    ]
    query = str(query or "").strip().lower()
    if query:
        df = df[
            df["player"].str.lower().str.contains(query, na=False, regex=False)
            | df["team_2627"].str.lower().str.contains(query, na=False, regex=False)
        ]
    if confs:
        df = df[df["conf_2627"].isin(list(confs))]
    if tiers:
        df = df[df["tier"].isin(list(tiers))]
    return df


# Columns the board can be sorted by; text columns sort A-Z on first click.
WATCHLIST_SORT_COLUMNS = {
    "player", "conf_2627", "tier", "ht_in", "gp_live", "mpg_live", "war_2627",
    "zone_2627", "war_2526", "trend", "eligibility_status",
}
WATCHLIST_TEXT_SORT_COLUMNS = {"player", "conf_2627", "tier", "eligibility_status"}


def watchlist_board(pool):
    """Every qualifying pool player, ranked by 2026-27 Triton WAR. The rank
    column is that order, so re-sorting the board by another column keeps
    each player's rank."""
    ranked = pool.sort_values("war_2627", ascending=False, kind="mergesort").copy()
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    return ranked


def sort_board(rows, col, direction):
    """The board re-sorted by one column (blanks last); unknown columns fall
    back to the 2026-27 Triton WAR ranking."""
    if col not in WATCHLIST_SORT_COLUMNS or col not in rows.columns:
        return rows
    return rows.sort_values(col, ascending=direction == "asc", kind="mergesort", na_position="last")


def page_size_value(value):
    """The Per page control's value as one of PAGE_SIZES."""
    try:
        size = int(value)
    except (TypeError, ValueError):
        return DEFAULT_PAGE_SIZE
    return size if size in PAGE_SIZES else DEFAULT_PAGE_SIZE


def page_count(total, size):
    """Pages needed for total rows, at least 1 so an empty board has a page."""
    return max(1, -(-int(total) // int(size)))


def page_links(page, pages, *, edge=1, around=2):
    """Page numbers for the pager: the first and last pages, the pages around
    the current one, and None where a run of pages is skipped, e.g.
    page 7 of 14 -> [1, None, 5, 6, 7, 8, 9, None, 14]. A gap of a single page shows
    that page instead of an ellipsis."""
    keep = set(range(1, min(edge, pages) + 1))
    keep |= set(range(max(1, pages - edge + 1), pages + 1))
    keep |= set(range(max(1, page - around), min(pages, page + around) + 1))
    links, last = [], 0
    for n in sorted(keep):
        if n - last == 2:
            links.append(last + 1)
        elif n - last > 2:
            links.append(None)
        links.append(n)
        last = n
    return links


def eligibility_by_d1_id(watchlist):
    """eligibility_status / eligibility_note / di_history keyed by current D-I
    snapshot id, for pages that badge snapshot players (Triton Zone)."""
    matched = watchlist[watchlist["d1_id"].notna()]
    matched = matched.drop_duplicates("d1_id", keep="first")
    return matched.set_index("d1_id")[["eligibility_status", "eligibility_note", "di_history"]]
