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


def source_date(label, value):
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return ui.span(f"{label} · Update date unavailable")
    local = timestamp.tz_convert("America/Los_Angeles")
    return ui.span(
        f"{label} ",
        ui.tags.time(local.strftime("%b %d, %Y, %I:%M %p PT"), datetime=timestamp.isoformat()),
    )


def dashboard_source_dates(division_i, division_ii_file, historical_season):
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
    d1 = source_date("Division I stats last pulled", division_i)
    eligibility = source_date(
        "5 in 5 eligibility list last updated",
        dates.get("data/current/five_in_five_watchlist_2027_28.csv"),
    )
    d2 = source_date("Division II dataset last updated", dates.get(division_ii_file))
    d3 = source_date("Division III dataset last updated", dates.get("d3_data_cleaned.csv"))
    archive = source_date("Historical datasets last updated", historical)
    return {
        "ratings": [ui.output_ui("ratings_last_updated", inline=True)],
        "d1": [d1],
        "d2": [d2],
        "d3": [d3],
        "sim-beta": [d1, archive],
        "hist": [archive, d1],
        "triton": [d1, eligibility],
        "fif": [eligibility, d1],
        "info": [source_date("Guide last updated", dates.get("archetype_process_explainer.md"))],
        "wl": [d1, d2, d3],
        "ucsd": [source_date("Lineup model last built", lineup.get("generatedAt"))],
        "gameplan": [
            source_date("Game plan dataset last built", matchup.get("generatedAt")),
            source_date("Underlying stats last pulled", matchup.get("snapshotRetrievedAt")),
        ],
    }
