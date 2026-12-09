"""Definitions for the season-to-date efficiency columns in the ratings feed."""

PERCENT_STATS = {"three", "two", "ft", "ast", "orb", "drb", "personal_tov", "share", "usage"}
STAT_KEYS = (
    "three", "two", "ft", "ast", "orb", "drb", "tov", "stl", "blk", "foul",
    "personal_tov", "fga", "fta", "share", "usage", "three_freq", "two_freq", "ftr",
)
STAT_SPECS = tuple(
    {"key": key, "unit": "percent" if key in PERCENT_STATS else "ratio" if key == "ftr" else "per100"}
    for key in STAT_KEYS
)


def add_opportunities(totals, player, fraction, team, opponent, free_throw_weight):
    """Accumulate game-level opportunities for block and usage rates."""
    shots = player["fga"] + free_throw_weight * player["fta"] + player["turnovers"]
    team_shots = team["fga"] + free_throw_weight * team["fta"] + team["turnovers"]
    opportunities = {
        "blk": (player["blocks"], fraction * opponent["two_attempts"]),
        "usage": (shots, fraction * team_shots),
    }
    for key, (count, exposure) in opportunities.items():
        # A minutes-based estimate can fall below a player's observed count.
        # That game has no usable denominator for this rate.
        if exposure > 0 and count <= exposure + 1e-9:
            totals[f"{key}_count"] += count
            totals[f"{key}_exposure"] += max(count, exposure)
    totals["personal_plays"] += shots


def rates(totals, team):
    """Return ratios of season totals, leaving zero-opportunity rates undefined."""
    pairs = {
        "three": ("threes", "three_attempts"),
        "two": ("two_made", "two_attempts"),
        "ft": ("free_throws", "fta"),
        "tov": ("turnovers", "possessions"),
        "stl": ("steals", "possessions"),
        "foul": ("fouls", "possessions"),
        "personal_tov": ("turnovers", "personal_plays"),
        "fga": ("fga", "possessions"),
        "fta": ("fta", "possessions"),
        "share": ("three_attempts", "fga"),
        "three_freq": ("three_attempts", "possessions"),
        "two_freq": ("two_attempts", "possessions"),
        "ftr": ("fta", "fga"),
    }
    pairs.update({key: (f"{key}_count", f"{key}_exposure") for key in ("blk", "usage")})
    result = {key: float(totals[num] / totals[den]) for key, (num, den) in pairs.items()
              if totals[den] > 0}
    minute_share = totals["minutes"] / team["game_minutes"]
    pooled = {
        "orb": (totals["orb"], minute_share * team["orb_opportunities"]),
        "drb": (totals["drb"], minute_share * team["drb_opportunities"]),
        "ast": (totals["assists"], minute_share * team["field_goals"]
                - totals["two_made"] - totals["threes"]),
    }
    result.update({key: float(count / exposure) for key, (count, exposure) in pooled.items()
                   if exposure > 0})
    return result
