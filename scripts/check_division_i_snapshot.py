"""Check a new Division I (Torvik) snapshot before it replaces the published one.

The snapshot builder already checks the file's shape. This script checks the
numbers, using two references:

1. The snapshot that is currently published. A season-to-date feed only moves
   forward, so the new pull must be newer, must not lose teams or players, and
   players' games played must not go down.
2. The nightly Ratings CSV. That pipeline cross-checks NCAA, ESPN and school
   box scores for every game, so it is the reference for games played and
   points. Players are matched by name and team (through the reviewed alias
   files), and games played and points per game must agree within what the
   gap between the two data dates allows.

Any failed check exits with status 1, so the workflow publishes nothing and the
previous snapshot stays live. A summary is printed in Markdown so the workflow
can show it on the run page.

    python scripts/check_division_i_snapshot.py NEW.csv \
        --previous data/current/division-i-2027.csv --ratings player-ratings.csv
"""

import argparse
import csv
import math
import sys
from datetime import date, datetime
from io import StringIO
from pathlib import Path
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pages.division_i.ratings_box import alias_maps, team_key  # noqa: E402
from ratings.projections.projection_keys import name_key  # noqa: E402

RATINGS_URL = (
    "https://raw.githubusercontent.com/Siddhu-S/ncaa-player-dashboard/"
    "ratings-data/player-ratings.csv"
)

# Thresholds. Each is a share of the players the check applies to.
MIN_TEAMS = 355               # Division I has 365 teams; allow a few with no games yet.
MAX_PLAYER_DROP = 0.02        # season-to-date player count may not shrink by more than this
MAX_GP_DECREASES = 0.005      # players whose games played went down since the last pull
MIN_MATCH_RATE = 0.95         # Torvik players (5+ games) found in Ratings
MAX_GP_OUTLIERS = 0.02        # matched players whose games played differ by more than allowed
MAX_PPG_OUTLIERS = 0.03       # matched players with equal games but points per game off
PPG_TOLERANCE = 0.15          # points per game; Ratings rounds to 0.1
MAX_TOTAL_DIFFERENCE = 2      # rebounds or assists over the season, between providers
MAX_BOX_OUTLIERS = 0.02       # same-game players whose rebounds or assists differ by more
PACIFIC = ZoneInfo("America/Los_Angeles")


def read_csv(source):
    if isinstance(source, str) and source.startswith("https://"):
        request = Request(source, headers={"Cache-Control": "no-cache"})
        with urlopen(request, timeout=30) as response:
            text = response.read().decode("utf-8-sig")
    else:
        text = Path(source).read_text(encoding="utf-8-sig")
    return list(csv.DictReader(StringIO(text)))


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result


def snapshot_date(rows):
    stamps = {row.get("snapshot_retrieved_at", "") for row in rows} - {""}
    if len(stamps) != 1:
        raise ValueError(f"Snapshot must carry exactly one retrieval time, found {len(stamps)}")
    return datetime.fromisoformat(stamps.pop())


class Checks:
    def __init__(self):
        self.results = []

    def add(self, name, passed, detail, *, warn_only=False):
        status = "pass" if passed else ("warn" if warn_only else "fail")
        self.results.append((name, status, detail))

    def skip(self, name, detail):
        self.results.append((name, "skip", detail))

    @property
    def passed(self):
        return all(status != "fail" for _, status, _ in self.results)

    def markdown(self, title):
        labels = {"pass": "✅ pass", "fail": "❌ FAIL", "warn": "⚠️ warning", "skip": "➖ skipped"}
        lines = [f"### {title}", "", "| Check | Result | Detail |", "| --- | --- | --- |"]
        for name, status, detail in self.results:
            lines.append(f"| {name} | {labels[status]} | {detail} |")
        return "\n".join(lines)


def check_against_previous(checks, new, previous):
    new_at, old_at = snapshot_date(new), snapshot_date(previous)
    checks.add("Newer than published", new_at > old_at, f"{new_at:%Y-%m-%d %H:%M} UTC vs {old_at:%Y-%m-%d %H:%M} UTC")

    drop = 1 - len(new) / len(previous) if previous else 0
    checks.add("Player count", drop <= MAX_PLAYER_DROP, f"{len(new):,} now vs {len(previous):,} published")

    missing_teams = sorted({row["team"] for row in previous} - {row["team"] for row in new})
    checks.add(
        "No team disappears",
        not missing_teams,
        f"{len(missing_teams)} missing" + (f": {', '.join(missing_teams[:5])}" if missing_teams else ""),
    )

    old_gp = {row["pid"]: number(row["GP"]) for row in previous if row.get("pid")}
    compared = decreased = 0
    examples = []
    for row in new:
        before = old_gp.get(row.get("pid"))
        if before is None or math.isnan(before):
            continue
        compared += 1
        if number(row["GP"]) < before:
            decreased += 1
            if len(examples) < 3:
                examples.append(f"{row['player_name']} ({row['team']}) {before:.0f}→{row['GP']}")
    share = decreased / compared if compared else 0
    detail = f"{decreased} of {compared:,} players" + (f": {', '.join(examples)}" if examples else "")
    checks.add("Games played never go down", share <= MAX_GP_DECREASES, detail)


def ratings_keys():
    return alias_maps()


def check_against_ratings(checks, new, ratings, season):
    ratings = [row for row in ratings if str(row.get("season")) == str(season)]
    if not ratings:
        checks.add("Ratings reference", False, f"No {season} rows in the Ratings CSV")
        return
    through = date.fromisoformat(ratings[0]["through_date"])
    pulled = snapshot_date(new).astimezone(PACIFIC).date()
    # Torvik is pulled in the morning, so it holds games through the day before.
    torvik_through = date.fromordinal(pulled.toordinal() - 1)
    gap_days = abs((torvik_through - through).days)
    # Teams play at most about one game every two days; allow one for timing.
    allowance = 1 + math.ceil(gap_days / 2)
    checks.add(
        "Data dates",
        True,
        f"Ratings through {through}, Torvik through about {torvik_through} "
        f"({gap_days} day gap, games may differ by up to {allowance})",
    )

    team_aliases, player_aliases = ratings_keys()

    def team(value):
        key = team_key(value)
        return team_aliases.get(key, key)

    reference = {}
    for row in ratings:
        player = player_aliases.get((name_key(row["player_name"]), row["team"]), name_key(row["player_name"]))
        reference.setdefault((player, team(row["team"])), []).append(row)

    torvik_teams = {team(row["team"]) for row in new}
    ratings_teams = {team(row["team"]) for row in ratings}
    checks.add("Team coverage", len(torvik_teams) >= MIN_TEAMS, f"{len(torvik_teams)} teams (Ratings has {len(ratings_teams)})")
    unknown = sorted(torvik_teams - ratings_teams)
    checks.add(
        "Team names map to Ratings",
        len(unknown) <= 3,
        f"{len(unknown)} unmapped" + (f": {', '.join(unknown[:5])}" if unknown else "")
        + " (add names to ratings/page/profile_team_aliases.json)",
    )

    aligned = gap_days <= 1
    # Torvik's games played and shooting totals count only games against
    # Division I opponents, like Ratings. Its per-game averages count every
    # game, like ESPN. A team whose averages times games equal its Division I
    # totals for every player has played only Division I opponents, so for
    # those teams Torvik's rebound and assist averages can be compared with
    # Ratings directly.
    all_d1_teams = {}
    for row in new:
        gp = number(row["GP"])
        if math.isnan(gp) or gp <= 0:
            continue
        points = number(row["FTM"]) + 2 * number(row["2PM"]) + 3 * number(row["3PM"])
        fits = abs(number(row.get("pts_per_game")) * gp - points) <= 0.05
        all_d1_teams[row["team"]] = all_d1_teams.get(row["team"], True) and fits

    eligible = matched = gp_outliers = ppg_compared = ppg_outliers = 0
    box_compared = box_outliers = 0
    gp_examples, ppg_examples, box_examples = [], [], []
    for row in new:
        gp = number(row["GP"])
        if math.isnan(gp) or gp < 5:
            continue
        eligible += 1
        points = number(row["FTM"]) + 2 * number(row["2PM"]) + 3 * number(row["3PM"])
        candidates = reference.get((name_key(row["player_name"]), team(row["team"])), [])
        if len(candidates) != 1:
            continue
        matched += 1
        other = candidates[0]
        other_gp = number(other["bpm_games"])
        if math.isnan(other_gp):
            continue
        if abs(gp - other_gp) > allowance:
            gp_outliers += 1
            if len(gp_examples) < 3:
                gp_examples.append(f"{row['player_name']} ({row['team']}) {gp:.0f} vs {other_gp:.0f}")
        if not aligned or gp != other_gp:
            continue
        # Only the same games can be compared, so these need matching data dates.
        other_ppg = number(other.get("ppg"))
        if not (math.isnan(points) or math.isnan(other_ppg)):
            ppg_compared += 1
            if abs(points / gp - other_ppg) > PPG_TOLERANCE:
                ppg_outliers += 1
                if len(ppg_examples) < 3:
                    ppg_examples.append(f"{row['player_name']} ({row['team']}) {points / gp:.1f} vs {other_ppg:.1f}")
        if all_d1_teams.get(row["team"]):
            box_compared += 1
            # Allow a provider crediting difference of up to two in the season total.
            off = [
                label for column, key, label in (
                    ("treb_per_game", "rpg", "rebounds"), ("ast_per_game", "apg", "assists"),
                )
                if abs(number(row.get(column)) - number(other.get(key))) * gp > MAX_TOTAL_DIFFERENCE + 0.5
            ]
            if off:
                box_outliers += 1
                if len(box_examples) < 3:
                    box_examples.append(f"{row['player_name']} ({row['team']}) {' and '.join(off)}")

    rate = matched / eligible if eligible else 0
    checks.add("Players found in Ratings", rate >= MIN_MATCH_RATE, f"{matched:,} of {eligible:,} players with 5+ games ({rate:.1%})")
    share = gp_outliers / matched if matched else 1
    checks.add(
        "Games played agree",
        share <= MAX_GP_OUTLIERS,
        f"{gp_outliers} of {matched:,} off by more than {allowance}" + (f": {', '.join(gp_examples)}" if gp_examples else ""),
    )
    if aligned:
        share = ppg_outliers / ppg_compared if ppg_compared else 1
        checks.add(
            "Points agree (from made shots)",
            share <= MAX_PPG_OUTLIERS,
            f"{ppg_outliers} of {ppg_compared:,} same-game players off by more than {PPG_TOLERANCE}"
            + (f": {', '.join(ppg_examples)}" if ppg_examples else ""),
        )
        share = box_outliers / box_compared if box_compared else 1
        checks.add(
            "Rebounds and assists agree",
            share <= MAX_BOX_OUTLIERS,
            f"{box_outliers} of {box_compared:,} same-game players on teams with only Division I opponents "
            f"off by more than {MAX_TOTAL_DIFFERENCE} for the season"
            + (f": {', '.join(box_examples)}" if box_examples else ""),
        )
    else:
        reason = "Data dates differ by more than a day, so the games are not the same"
        checks.skip("Points agree (from made shots)", reason)
        checks.skip("Rebounds and assists agree", reason)
    non_d1 = sum(1 for only_d1 in all_d1_teams.values() if not only_d1)
    checks.add(
        "Teams with non-Division I games",
        True,
        f"{non_d1} of {len(all_d1_teams)} teams. The dashboard counts Division I opponents only, "
        "so their players' games and averages differ from ESPN, which counts every game.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path, help="Newly built snapshot CSV")
    parser.add_argument("--previous", type=Path, help="Currently published snapshot CSV")
    parser.add_argument("--ratings", default=RATINGS_URL, help="Ratings CSV path or URL")
    parser.add_argument("--season", type=int, default=2027)
    args = parser.parse_args()

    new = read_csv(args.snapshot)
    checks = Checks()
    if args.previous and args.previous.is_file():
        check_against_previous(checks, new, read_csv(args.previous))
    check_against_ratings(checks, new, read_csv(args.ratings), args.season)

    print(checks.markdown("Division I snapshot checks"))
    if not checks.passed:
        print("\nThe snapshot failed at least one check, so it was not published.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
