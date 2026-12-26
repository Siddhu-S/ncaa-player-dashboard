"""Use the Ratings pipeline's box-score averages for Division I players.

The dashboard counts games against Division I opponents only. Torvik's games
played and shooting totals already do, but its per-game averages (minutes,
points, rebounds, assists) count every game, including games against non-D-I
schools, like ESPN. Mixing the two would divide all-game averages by a D-I-only
game count. The Ratings pipeline counts D-I games only and checks each one
against NCAA, ESPN and school box scores. So for every Torvik player with
exactly one Ratings match, games and per-game box stats come from Ratings.
Everything else (ORtg, usage, shooting splits, shot zones) stays Torvik.

Players are matched by normalized name and team, through the reviewed alias
files the Ratings tab also uses.
"""
import csv
import json
import re
from pathlib import Path

import pandas as pd

from ratings.projections.projection_keys import name_key

ALIAS_DIR = Path(__file__).resolve().parents[2] / "ratings" / "page"
TEAM_ALIASES = ALIAS_DIR / "profile_team_aliases.json"
PLAYER_ALIASES = ALIAS_DIR / "profile_player_aliases.csv"

# Torvik snapshot column <- Ratings CSV column (both per game played).
PER_GAME_COLUMNS = {
    "pts_per_game": "ppg",
    "treb_per_game": "rpg",
    "ast_per_game": "apg",
    "stl_per_game": "spg",
    "blk_per_game": "bpg",
}


def team_key(value):
    """Same normalization the Ratings tab uses to link players (app.normalize_team_lookup_key)."""
    key = str(value or "").strip().lower().replace("&", " and ").replace("'", "")
    key = re.sub(r"[^a-z0-9]+", " ", key)
    for pattern, replacement in (
        (r"\bsaint\b", "st"), (r"\bstate\b", "st"), (r"\bcalifornia\b", "cal"),
        (r"\buniversity\b", "u"), (r"\bnorth carolina\b", "nc"), (r"\bsouth carolina\b", "sc"),
        (r"\btexas a and m\b", "texas am"), (r"\btexas a m\b", "texas am"),
    ):
        key = re.sub(pattern, replacement, key)
    return re.sub(r"\s+", " ", key).strip()


def alias_maps():
    """Ratings team key -> Torvik team key, and (Ratings name key, Ratings team) -> Torvik name key."""
    aliases = json.loads(TEAM_ALIASES.read_text(encoding="utf-8"))
    teams = {team_key(short): team_key(full) for short, full in aliases.items()}
    players = {}
    with PLAYER_ALIASES.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            players[(name_key(row["ratings_name"]), row["ratings_team"])] = name_key(row["profile_name"])
    return teams, players


def ratings_identity(player, team, teams, players):
    """The (name, team) key a Ratings row matches a Torvik row on."""
    name = players.get((name_key(player), team), name_key(player))
    key = team_key(team)
    return name, teams.get(key, key)


def torvik_identity(player, team):
    return name_key(player), team_key(team)


def apply_ratings_box_stats(raw, ratings_path, season):
    """Replace Torvik's games and per-game box stats with Ratings values in place.

    Returns a summary dict (matched count and the Ratings data date), or None
    when no Ratings file is available, in which case raw is unchanged.
    """
    path = Path(ratings_path) if ratings_path else None
    if path is None or not path.is_file():
        return None
    ratings = pd.read_csv(path, keep_default_na=False, na_values=[""])
    ratings = ratings.loc[pd.to_numeric(ratings["season"], errors="coerce").eq(season)]
    games = pd.to_numeric(ratings["bpm_games"], errors="coerce")
    ratings = ratings.loc[games.gt(0)]
    if ratings.empty:
        return None

    teams, players = alias_maps()
    keys = [ratings_identity(p, t, teams, players) for p, t in zip(ratings["player_name"], ratings["team"])]
    ratings = ratings.assign(_key=keys)
    ratings = ratings.loc[~ratings["_key"].duplicated(keep=False)].set_index("_key")

    raw_keys = pd.Series(
        [torvik_identity(p, t) for p, t in zip(raw["player_name"], raw["team"])], index=raw.index,
    )
    unique = ~raw_keys.duplicated(keep=False)
    matched = raw_keys[unique & raw_keys.isin(ratings.index)]
    if matched.empty:
        return None
    source = ratings.loc[matched.to_list()].set_index(matched.index)

    games = pd.to_numeric(source["bpm_games"], errors="coerce")
    minutes = pd.to_numeric(source["bpm_minutes"], errors="coerce")
    raw.loc[matched.index, "GP"] = games
    raw.loc[matched.index, "mins_per_game"] = (minutes / games).where(minutes.notna(), raw.loc[matched.index, "mins_per_game"])
    for torvik_col, ratings_col in PER_GAME_COLUMNS.items():
        raw.loc[matched.index, torvik_col] = pd.to_numeric(source[ratings_col], errors="coerce")
    # The dashboard derives turnovers per game as apg / AST_TOV; keep that ratio
    # consistent with the Ratings averages it is now divided into.
    turnovers = pd.to_numeric(source.get("topg"), errors="coerce") if "topg" in source else None
    if turnovers is not None:
        ratio = pd.to_numeric(source["apg"], errors="coerce") / turnovers.where(turnovers.gt(0))
        raw.loc[matched.index, "AST_TOV"] = ratio.where(ratio.notna(), raw.loc[matched.index, "AST_TOV"])
    raw["box_stats_source"] = "Torvik"
    raw.loc[matched.index, "box_stats_source"] = "Ratings"
    return {
        "matched": int(len(matched)),
        "players": int(len(raw)),
        "through_date": str(ratings["through_date"].iloc[0]),
    }
