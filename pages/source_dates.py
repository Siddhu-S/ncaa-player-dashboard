"""Render source dates without using checkout or dashboard build timestamps."""
import json
from pathlib import Path

import pandas as pd
from shiny import ui

ROOT = Path(__file__).resolve().parents[1]


def read_json(relative):
    try:
        return json.loads((ROOT / relative).read_text(encoding="utf-8"))
    except OSError:
        return {}


# Sources the nightly refresh updates. Older than this means a refresh failed.
# The site is exported with Shinylive, so "now" is the visitor's clock when the
# page loads, not the build time.
DAILY_STALE_AFTER = pd.Timedelta(hours=36)

# When the 5-in-5 eligibility list was last reviewed. Set by hand: the list's
# Git commit date changes with any edit to the CSV, not only eligibility reviews.
FIVE_IN_FIVE_LIST_UPDATED = "2026-12-28"


def source_date(label, value, stale_after=None, *, date_only=False):
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return ui.span(f"{label} · Update date unavailable")
    if date_only:
        # A calendar date with no time of day: show it as written, without
        # converting from UTC midnight to the previous evening in Pacific time.
        return ui.span(
            f"{label} ",
            ui.tags.time(timestamp.strftime("%b %d, %Y"), datetime=timestamp.strftime("%Y-%m-%d")),
        )
    local = timestamp.tz_convert("America/Los_Angeles")
    stamp = ui.tags.time(local.strftime("%b %d, %Y, %I:%M %p PT"), datetime=timestamp.isoformat())
    if stale_after is not None:
        age = pd.Timestamp.now(tz="UTC") - timestamp
        if age > stale_after:
            days = age.total_seconds() / 86400
            return ui.span(
                {"class": "source-date-stale", "role": "status"},
                f"⚠ {label} ", stamp,
                f" · {days:.0f} days old. The nightly data refresh has not published since then, "
                "so this tab may not match Ratings.",
            )
    return ui.span(f"{label} ", stamp)


def box_stats_note(box_stats):
    if not box_stats:
        return ui.span("Games and per-game stats: Torvik (per-game averages include non-Division I games)")
    return ui.span(
        "Games and per-game stats count Division I opponents only (ESPN counts every game) · "
        f"Ratings box scores through {box_stats['through_date']} "
        f"for {box_stats['matched']:,} of {box_stats['players']:,} players"
    )


def dashboard_source_dates(division_i, division_ii_file, historical_season, box_stats=None):
    dates = read_json("dashboard_source_dates.json")
    historical_files = (
        f"data/historical/d1_historical_current_category_scores_{historical_season}.csv",
        f"data/historical/d1_historical_neighbors_{historical_season}_prior_all.csv.gz",
        f"data/historical/d1_historical_neighbors_{historical_season}_prior_big_west_next_year.csv.gz",
        "data/historical/d1_historical_player_index.csv.gz",
    )
    historical = max((dates[path] for path in historical_files if path in dates), default=None)
    lineup = read_json("www/lineup/ucsd_model_data.json").get("meta", {})
    matchup = read_json("www/matchup/matchup_data.json").get("meta", {})
    d1 = source_date("Division I stats last pulled", division_i, DAILY_STALE_AFTER)
    box = box_stats_note(box_stats)
    eligibility = source_date(
        "5 in 5 eligibility list last updated", FIVE_IN_FIVE_LIST_UPDATED, date_only=True,
    )
    d2 = source_date("Division II dataset last updated", dates.get(division_ii_file))
    d3 = source_date("Division III dataset last updated", dates.get("d3_data_cleaned.csv"))
    archive = source_date("Historical datasets last updated", historical)
    return {
        "ratings": [ui.output_ui("ratings_last_updated", inline=True)],
        "d1": [d1, box],
        "d2": [d2],
        "d3": [d3],
        "sim-beta": [d1, box, archive],
        "hist": [archive, d1],
        "triton": [d1, box, eligibility],
        "fif": [eligibility, d1, box],
        "info": [source_date("Guide last updated", dates.get("archetype_process_explainer.md"))],
        "wl": [d1, d2, d3],
        "ucsd": [source_date("Lineup data last changed", lineup.get("generatedAt"))],
        "gameplan": [
            source_date("Game plan dataset last built", matchup.get("generatedAt")),
            source_date("Underlying stats last pulled", matchup.get("snapshotRetrievedAt"), DAILY_STALE_AFTER),
        ],
    }
