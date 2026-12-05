"""Match 5-in-5 watchlist players to the current D-I snapshot.

Shared by the 5-in-5 Watchlist page and Triton Zone's 5-in-5 filter, so both
pages agree on who a watchlist player is. The watchlist (ESPN) and the
snapshot (Torvik) share no player id, so a player matches on name AND
2026-27 team, after the alias tables below smooth over naming differences.
"""

import re
import unicodedata

import pandas as pd


# ── School-name aliases ──────────────────────────────────────────────────
# The watchlist uses ESPN school names, the D-I snapshot uses Torvik's. Most
# line up once "State"/"St." and mascots are normalised; these don't. Keyed
# by the watchlist's team_2627, valued by the snapshot's team.
TEAM_ALIASES = {
    "App State Mountaineers": "Appalachian St.",
    "Florida International Panthers": "FIU",
    "Grambling Tigers": "Grambling St.",
    "Kansas City Roos": "UMKC",
    "Long Island University Sharks": "LIU",
    "Loyola Maryland Greyhounds": "Loyola MD",
    "LSU New Orleans Privateers": "New Orleans",
    "McNeese Cowboys": "McNeese St.",
    "Miami Hurricanes": "Miami FL",
    "NC State Wolfpack": "N.C. State",
    "Nicholls Colonels": "Nicholls St.",
    "Ole Miss Rebels": "Mississippi",
    "Omaha Mavericks": "Nebraska Omaha",
    "Pennsylvania Quakers": "Penn",
    "Sam Houston Bearkats": "Sam Houston St.",
    "SE Louisiana Lions": "Southeastern Louisiana",
    "South Carolina Upstate Spartans": "USC Upstate",
    "Texas A&M-Corpus Christi Islanders": "Texas A&M Corpus Chris",
    "UAlbany Great Danes": "Albany",
    "UConn Huskies": "Connecticut",
    "UIC Flames": "Illinois Chicago",
    "UL Monroe Warhawks": "Louisiana Monroe",
}

# ── Player-name aliases ──────────────────────────────────────────────────
# Watchlist name -> the snapshot's name for the same player, where one source
# uses a nickname, a full name or a suffix the other doesn't. The 2026-27
# team must still match, so an alias can't pull in a same-named player from
# another school. Each was checked against games, minutes and height.
PLAYER_NAME_ALIASES = {
    "Charles Outlaw": "CJ Outlaw",
    "Chris Parker": "Christopher Parker",
    "Jean Yvens Lafleur": "Jean Lafleur",
    "Michael James": "Mike James",
    "Michael McNair": "Mike McNair, Jr.",
    "Mouhamed Dioubate": "Mo Dioubate",
    "Nas Muhammad": "Nasir Muhammad",
    "Nikola Abusara": "Niko Abusara",
    "Nikolaos Chitikoudis": "Nikos Chitikoudis",
    "Tae Blackshear": "Rontavious Blackshear",
}


def _name_key(value):
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode()
    text = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", text.lower())
    return re.sub(r"[^a-z]", "", text)


def _team_key(value):
    """School name reduced to a comparable form ("Kent State Golden Flashes"
    -> "kent st golden flashes", "Kent St." -> "kent st")."""
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode()
    text = TEAM_ALIASES.get(text.strip(), text).lower().replace("&", " and ").replace("'", "")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    for pattern, repl in (
        (r"\bsaint\b", "st"), (r"\bstate\b", "st"), (r"\bcalifornia\b", "cal"),
        (r"\buniversity\b", "u"), (r"\bnorth carolina\b", "nc"),
        (r"\bsouth carolina\b", "sc"), (r"\btexas a and m\b", "texas am"),
    ):
        text = re.sub(pattern, repl, text)
    return re.sub(r"\s+", " ", text).strip()


def match_division_i_ids(df, d1_df):
    """Map each watchlist row to its current D-I snapshot id by player name
    AND 2026-27 team; a name alone is never enough. The watchlist uses ESPN
    ids and the snapshot uses Torvik ids, so there is no shared key. Returns
    a Series of snapshot ids (None where unmatched) on df's index."""
    d1 = pd.DataFrame({
        "id": d1_df["id"].astype(str),
        "key": d1_df["name"].map(_name_key),
        "team": d1_df["team"].map(_team_key),
    })
    by_key = {key: group for key, group in d1.groupby("key")}
    matched = []
    for name, team in zip(df["player"], df["team_2627"]):
        group = by_key.get(_name_key(PLAYER_NAME_ALIASES.get(str(name).strip(), name)))
        team = _team_key(team)
        if group is None or not team:
            matched.append(None)
            continue
        # The watchlist names a team with its mascot ("Memphis Tigers"), the
        # snapshot without ("Memphis"), so the snapshot team must be a
        # whole-word prefix; the longest one wins ("Texas Tech" over "Texas").
        hits = group[[bool(t) and (team == t or team.startswith(t + " ")) for t in group["team"]]]
        if len(hits) > 1:
            hits = hits[hits["team"].str.len() == hits["team"].str.len().max()]
        matched.append(hits["id"].iloc[0] if len(hits) == 1 else None)
    return pd.Series(matched, index=df.index, dtype="object")
