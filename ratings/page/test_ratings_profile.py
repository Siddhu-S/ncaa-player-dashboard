"""Ratings profiles must display the leaderboard's numbers and units."""
import unittest
from unittest.mock import patch

import pandas as pd

from ratings.daily.efficiency import game_averages
from . import ratings_tab as tab


class RatingsProfileTest(unittest.TestCase):
    @patch.object(tab, "projections_for_season", return_value=None)
    def test_selected_board_row(self, _):
        row = dict(player_name="Example", team="UC San Diego", season=2027, through_date="2026-12-24",
                   efficiency_through_date="2026-12-23", games=10, bpm_games=4, bpm_minutes=16.6,
                   rapm_possessions=62, epm=3.81, rapm=0.47, bpm=3.281, ppg=2.25, rpg=0.0, apg=0.75,
                   ratings_id="ratings-example", profile_id="d1-example")
        row.update(spg=1.125, bpg=0.25, topg=2.25, pfpg=3.0, fg=0.5, efg=0.625, ts=0.614)
        row.update({f"actual_{stat['key']}": 0.125 for stat in tab.STAT_SPECS})
        row.update(actual_three=None, actual_ftr=0.375)
        board = tab.with_stat_percentiles(pd.DataFrame([row]))
        board["proj_skill_0"] = 0.344
        board["est_skill_1"] = 0.461
        rendered = tab.render_ratings_board(board, "epm", False, set())
        detail = tab.ratings_detail(board, board.iloc[0])
        self.assertEqual((detail["games"], detail["mpg"], detail["bpm"]), ("4", "4.2", "+3.28"))
        self.assertEqual(detail["epm"], "+3.81")
        for label in ("SPG", "BPG", "TO/G", "PF/G", "FG%", "eFG%", "TS%"):
            self.assertNotIn(f">{label}<", rendered)
        self.assertEqual(rendered.count('<td class="ratings-games-column">'), 4)

        def panel(key):
            return [(cell.children[1].children[0], cell.children[0].children[0])
                    for cell in detail[key]]

        self.assertEqual(panel("season"), [
            ("MIN", "4.2"), ("PTS", "2.2"), ("REB", "0.0"), ("AST", "0.8"),
            ("TOV", "2.2"), ("FOUL", "3.0"), ("STL", "1.1"), ("BLK", "0.2"),
            ("FG%", "50.0"), ("3P%", "—"), ("FT%", "12.5"),
        ])
        self.assertEqual(panel("efficiency"), [
            ("eFG%", "62.5"), ("ORB%", "12.5"), ("DRB%", "12.5"), ("AST%", "12.5"),
            ("STL%", "12.5"), ("BLK%", "12.5"), ("3P%", "—"), ("USG%", "12.5"),
            ("FT%", "12.5"), ("FTR", "0.4"), ("TOV%", "12.5"), ("PF/40", "28.9"),
        ])
        self.assertIn("vs avg", str(detail["season"][0]))
        self.assertIn("+0.0 vs avg", str(detail["efficiency"][9]))
        self.assertIn("+0.5 vs avg", str(tab.stat_box("FTR", 0.882, 0.384)))
        self.assertIn(">0.375<", rendered)
        self.assertIn(">12.5%<", rendered)

    def test_box_totals(self):
        totals = dict(games=2, points=11, orb=1, drb=3, assists=2, steals=1, blocks=2,
                      turnovers=3, fouls=5, two_made=2, threes=2, fga=8, fta=2)
        stats = game_averages(totals)
        self.assertEqual([stats[k] for k in ("spg", "bpg", "topg", "pfpg", "fg", "efg")],
                         [0.5, 1, 1.5, 2.5, 0.5, 0.625])
        self.assertAlmostEqual(stats["ts"], 11 / 17.9)
        totals.update(fga=0, two_made=0, threes=0, points=1)
        self.assertEqual(set(game_averages(totals)) & {"fg", "efg", "ts"}, {"ts"})
        totals.update(fta=0, points=0)
        self.assertFalse(set(game_averages(totals)) & {"fg", "efg", "ts"})
