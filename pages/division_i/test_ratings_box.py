import pandas as pd
import pytest

from pages.division_i.ratings_box import apply_ratings_box_stats


def torvik_rows():
    return pd.DataFrame({
        "player_name": ["Ada Guard", "Ben Wing", "Cal Center", "Cal Center"],
        "team": ["Appalachian St.", "Duke", "Duke", "Duke"],
        "GP": [10, 9, 8, 8],
        "mins_per_game": [30.0, 20.0, 10.0, 10.0],
        "pts_per_game": [15.0, 8.0, 4.0, 4.0],
        "treb_per_game": [3.0, 4.0, 6.0, 6.0],
        "ast_per_game": [5.0, 1.0, 0.5, 0.5],
        "stl_per_game": [1.0, 1.0, 0.0, 0.0],
        "blk_per_game": [0.0, 0.5, 2.0, 2.0],
        "AST_TOV": [2.0, 1.0, 0.5, 0.5],
    })


def write_ratings(tmp_path, rows):
    path = tmp_path / "player-ratings.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def rating(name, team, **values):
    row = {"player_name": name, "team": team, "season": 2027, "through_date": "2026-12-24",
           "bpm_games": 10, "bpm_minutes": 300.0, "ppg": 14.2, "rpg": 3.1, "apg": 4.9,
           "spg": 1.2, "bpg": 0.1, "topg": 2.45}
    row.update(values)
    return row


def test_matched_players_use_ratings_box_stats(tmp_path):
    raw = torvik_rows()
    path = write_ratings(tmp_path, [rating("Ada Guard", "App State")])
    summary = apply_ratings_box_stats(raw, path, 2027)
    assert summary == {"matched": 1, "players": 4, "through_date": "2026-12-24"}
    ada = raw.iloc[0]
    assert ada["GP"] == 10
    assert ada["mins_per_game"] == pytest.approx(30.0)
    assert ada["pts_per_game"] == pytest.approx(14.2)
    assert ada["AST_TOV"] == pytest.approx(2.0)
    assert list(raw["box_stats_source"]) == ["Ratings", "Torvik", "Torvik", "Torvik"]


def test_unmatched_and_ambiguous_players_keep_torvik(tmp_path):
    raw = torvik_rows()
    # Cal Center appears twice in Torvik, so neither row may be overwritten.
    path = write_ratings(tmp_path, [rating("Cal Center", "Duke"), rating("Ben Wing", "Duke", season=2026)])
    assert apply_ratings_box_stats(raw, path, 2027) is None
    assert raw["pts_per_game"].tolist() == [15.0, 8.0, 4.0, 4.0]


def test_missing_file_changes_nothing(tmp_path):
    raw = torvik_rows()
    assert apply_ratings_box_stats(raw, tmp_path / "missing.csv", 2027) is None
    assert "box_stats_source" not in raw
