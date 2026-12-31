"""Use one published possession fit for both sites. Keep the team copy for outages."""
import csv
import io
import math
import sys
from itertools import chain
from datetime import date, datetime
from pathlib import Path

from ratings.daily.efficiency import STAT_KEYS, GAME_AVERAGE_KEYS

CSV_URL = "https://raw.githubusercontent.com/realmabg/ncaa-player-dashboard/ratings-data/player-ratings.csv"
SHARED_METHOD = "+efficiency-box-v7"
META = ("season", "through_date", "calculated_at", "model_version", "expected_games",
        "bpm_games_included", "rapm_games_included", "rapm_excluded_possessions",
        "bpm_through_date", "rapm_through_date", "efficiency_through_date")
NUMERIC = ("bpm", "rapm", "epm", "bpm_minutes", "rapm_possessions", "team_games", "bpm_games",
           "rapm_games", *GAME_AVERAGE_KEYS, *("actual_" + key for key in STAT_KEYS))


def validate_shared(raw, previous=None):
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    first = next(rows, None)
    if not first or not first.get("model_version", "").endswith(SHARED_METHOD):
        raise ValueError("Unexpected ratings version")
    cutoff = date.fromisoformat(first["through_date"])
    expected = int(first["expected_games"])
    if (int(first["season"]) != cutoff.year + (cutoff.month >= 7) or expected <= 0
            or any(int(first[k]) != expected for k in ("bpm_games_included", "rapm_games_included"))
            or first["efficiency_through_date"] != first["bpm_through_date"]
            or any(date.fromisoformat(first[k]) > cutoff for k in ("bpm_through_date", "rapm_through_date"))):
        raise ValueError("Incomplete or inconsistent game coverage")
    stamp = datetime.fromisoformat(first["calculated_at"])
    if previous:
        old = next(csv.DictReader(io.StringIO(previous.decode("utf-8-sig"))))
        if (first["through_date"] < old["through_date"] or
                first["season"] == old["season"] and (
                    expected < int(old["expected_games"]) or
                    any(first[k] < old[k] for k in ("bpm_through_date", "rapm_through_date")) or
                    old["model_version"].endswith(SHARED_METHOD) and stamp < datetime.fromisoformat(old["calculated_at"]))):
            raise ValueError("Shared feed would roll back published coverage")
    teams, players, populated = set(), set(), set()
    possessions = 0
    for row in chain([first], rows):
        key = row["team"], row["player_name"]
        if (None in row or None in row.values() or not all(key) or key in players
                or any(row[k] != first[k] for k in META)):
            raise ValueError("Mixed, duplicate, or incomplete player rows")
        players.add(key)
        teams.add(key[0])
        for field in NUMERIC:
            if row[field]:
                if not math.isfinite(float(row[field])):
                    raise ValueError("Non-finite " + field)
                populated.add(field)
        if row["rapm"]:
            count = int(row["rapm_possessions"])
            if count <= 0:
                raise ValueError("Invalid RAPM exposure")
            possessions += count
    if (len(teams) < 300 or len(players) < 1000 or set(NUMERIC) - populated or possessions % 10
            or previous and first["season"] == old["season"] and len(players) < .9 * (previous.count(b"\n") - 1)):
        raise ValueError("Incomplete player or lineup coverage")
    return first


if __name__ == "__main__":
    candidate, prior = map(Path, sys.argv[1:])
    meta = validate_shared(candidate.read_bytes(), prior.read_bytes())
    print("Validated shared ratings through", meta["through_date"], "games", meta["expected_games"],
          "excluded possessions", meta["rapm_excluded_possessions"])
