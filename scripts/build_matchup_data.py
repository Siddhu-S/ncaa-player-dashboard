"""Build the player file behind the UCSD Game Plan tab.

The Game Plan tab compares a UCSD lineup with any Division I opponent's
lineup. Both sides are described with the same skills, so this script exports
the same stats for every player in the current Division I snapshot. The page
itself turns them into skill percentiles, lineup profiles and the matchup
report, so that logic lives in one place (www/matchup/skills.js).

Early-season rates are noisy. Every rate is pulled toward the Division I
average in proportion to the player's sample, so a player with 12 minutes
does not post a 150% offensive rebound rate.

Usage: python scripts/build_matchup_data.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
SNAPSHOT = HERE / "data" / "current" / "division-i-2027.csv"
OUT_PATH = HERE / "www" / "matchup" / "matchup_data.json"

# Rotation players define "average" for the shrinkage targets.
POOL_MIN_PCT = 25.0
MIN_MPG = 3.0

# Sample needed before a rate counts as much as the prior.
PRIOR_MINUTES = 60.0       # rate stats per minute played
PRIOR_THREE_ATTEMPTS = 40  # 3P%
PRIOR_SHOTS = 40           # TS%, measured in true shot attempts
PRIOR_MAKES = 12           # unassisted share of made shots

# Each exported column, the snapshot column it comes from and its rounding.
RATE_COLUMNS = {
    "usg": ("usg", 1),
    "orb": ("ORB_pct", 1),
    "drb": ("DRB_pct", 1),
    "ast": ("AST_pct", 1),
    "tov": ("TOV_pct", 1),
    "stl": ("Stl_pct", 1),
    "blk": ("Blk_pct", 1),
    "ftr": ("FTR", 1),
    "pf40": ("personal_fouls_per_40", 2),
}


def shrink(values: pd.Series, sample: pd.Series, prior: float, target: float) -> pd.Series:
    sample = sample.clip(lower=0).fillna(0)
    return (values.fillna(target) * sample + target * prior) / (sample + prior)


def pool_mean(series: pd.Series, pool: pd.Series) -> float:
    return float(series[pool].mean())


def build(snapshot: Path = SNAPSHOT) -> dict:
    raw = pd.read_csv(snapshot, dtype={"pid": str})
    df = raw[(raw["mins_per_game"] >= MIN_MPG) & raw["team"].notna()].copy()
    minutes = df["mins_per_game"] * df["GP"]
    pool = df["min_pct"] >= POOL_MIN_PCT

    out = pd.DataFrame(index=df.index)
    for key, (column, _) in RATE_COLUMNS.items():
        values = df[column].astype(float)
        if key == "ftr":
            values = values.clip(upper=120)
        out[key] = shrink(values, minutes, PRIOR_MINUTES, pool_mean(values, pool))

    # Shooting: 3P% shrunk by attempts; volume as attempts per 40 minutes.
    three_pct = (df["3PM"] / df["3PA"].replace(0, np.nan))
    out["fg3"] = shrink(three_pct, df["3PA"], PRIOR_THREE_ATTEMPTS, pool_mean(three_pct, pool & (df["3PA"] > 0)))
    per40 = 40 / minutes.replace(0, np.nan)
    for key, column in (("fg3a40", "3PA"), ("rim40", "rim_attempts"), ("fta40", "FTA")):
        rate = df[column] * per40
        out[key] = shrink(rate, minutes, PRIOR_MINUTES, pool_mean(rate, pool))

    true_shots = df["2PA"] + df["3PA"] + 0.44 * df["FTA"]
    ts = df["TS_pct"].astype(float).clip(upper=100)
    out["ts"] = shrink(ts, true_shots, PRIOR_SHOTS, pool_mean(ts, pool))

    made = df[["pbp_rim_made", "pbp_mid_made", "pbp_three_made"]].sum(axis=1)
    assisted = df[["pbp_rim_assisted", "pbp_mid_assisted", "pbp_three_assisted"]].sum(axis=1)
    unassisted = (made - assisted) / made.replace(0, np.nan)
    out["unast"] = shrink(unassisted, made, PRIOR_MAKES, pool_mean(unassisted, pool & (made > 0)))

    rounding = {key: digits for key, (_, digits) in RATE_COLUMNS.items()}
    rounding.update(fg3=3, fg3a40=2, rim40=2, fta40=2, ts=1, unast=3)
    for key, digits in rounding.items():
        out[key] = out[key].round(digits)

    out["id"] = df["pid"]
    out["name"] = df["player_name"].str.strip()
    out["team"] = df["team"].str.strip()
    out["conf"] = df["conf"].fillna("")
    out["num"] = df["Number"].astype("string").fillna("")
    out["role"] = df["role"].fillna("")
    out["yr"] = df["yr"].fillna("")
    out["ht"] = df["ht"].fillna("")
    out["htIn"] = df["height_inches"].round(0)
    out["gp"] = df["GP"].astype(int)
    out["mpg"] = df["mins_per_game"].round(1)
    out["ppg"] = df["pts_per_game"].round(1)
    # Box Plus-Minus swings hardest on small samples, so it gets a heavier prior.
    for key in ("bpm", "obpm", "dbpm"):
        values = df[key].astype(float)
        out[key] = shrink(values, minutes, 2 * PRIOR_MINUTES, pool_mean(values, pool)).round(2)
    out["inPool"] = pool.astype(int)

    columns = ["id", "name", "team", "conf", "num", "role", "yr", "ht", "htIn", "gp", "mpg", "ppg",
               "usg", "ts", "fg3", "fg3a40", "rim40", "fta40", "ftr", "unast", "ast", "tov",
               "orb", "drb", "stl", "blk", "pf40", "bpm", "obpm", "dbpm", "inPool"]
    out = out[columns].sort_values(["team", "mpg"], ascending=[True, False])
    rows = []
    for record in out.itertuples(index=False):
        row = []
        for value in record:
            if isinstance(value, (float, np.floating)):
                value = None if np.isnan(value) else float(value)
                if value is not None and value.is_integer():
                    value = int(value)
            elif isinstance(value, (np.integer,)):
                value = int(value)
            elif value is pd.NA:
                value = None
            row.append(value)
        rows.append(row)

    retrieved = raw["snapshot_retrieved_at"].dropna()
    return {
        "meta": {
            "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": f"data/current/{snapshot.name} (Bart Torvik)",
            "snapshotRetrievedAt": retrieved.iloc[0] if len(retrieved) else None,
            "players": len(rows),
            "teams": int(out["team"].nunique()),
            "shrinkage": {
                "minutes": PRIOR_MINUTES, "threeAttempts": PRIOR_THREE_ATTEMPTS,
                "trueShotAttempts": PRIOR_SHOTS, "madeShots": PRIOR_MAKES,
            },
        },
        "columns": columns,
        "rows": rows,
    }


def keep_build_time_if_unchanged(data, path):
    """Keep the published build time when nothing but the time would change,
    so "Game plan dataset last built" only moves when the data does."""
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    old_time = previous.get("meta", {}).get("generatedAt")
    previous.get("meta", {}).pop("generatedAt", None)
    current = json.loads(json.dumps(data, allow_nan=False))
    current["meta"].pop("generatedAt", None)
    if old_time and previous == current:
        data["meta"]["generatedAt"] = old_time


def main():
    data = build()
    keep_build_time_if_unchanged(data, OUT_PATH)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH.relative_to(HERE)}: {data['meta']['players']} players, "
          f"{data['meta']['teams']} teams, {OUT_PATH.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
