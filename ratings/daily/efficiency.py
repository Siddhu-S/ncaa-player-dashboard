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
    """Sum the valid numerator and denominator together for estimated rates."""
    shots = player["fga"] + free_throw_weight * player["fta"] + player["turnovers"]
    team_shots = team["fga"] + free_throw_weight * team["fta"] + team["turnovers"]
    player_makes = player["two_made"] + player["threes"]
    team_makes = team["two_made"] + team["threes"]
    opportunities = {
        "ast": (player["assists"], fraction * team_makes - player_makes),
        "orb": (player["orb"], fraction * (team["orb"] + opponent["drb"])),
        "drb": (player["drb"], fraction * (team["drb"] + opponent["orb"])),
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


def rates(totals):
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
    pairs.update({key: (f"{key}_count", f"{key}_exposure")
                  for key in ("ast", "orb", "drb", "blk", "usage")})
    return {key: float(totals[num] / totals[den]) for key, (num, den) in pairs.items()
            if totals[den] > 0}
