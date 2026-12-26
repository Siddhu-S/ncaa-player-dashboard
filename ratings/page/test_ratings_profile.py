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
        self.assertEqual(len(detail["efficiency"]), 18)
        for cell in detail["season"][:14] + detail["efficiency"]:
            value = cell.children[0].children[0]
            self.assertIn(f">{value}<", rendered)
        self.assertIn("Proj. 34.4%", str(detail["efficiency"][0]))
        self.assertIn("Est. 46.1%", str(detail["efficiency"][1]))
        self.assertIn("0.375", str(detail["efficiency"][-1]))
        self.assertIn(">10<", str(detail["season"][13]))

        self.assertEqual(detail["epm"], "+3.81")
        self.assertEqual([c.children[0].children[0] for c in detail["season"][6:13]],
                         ["1.12", "0.25", "2.2", "3.0", "50.0%", "62.5%", "61.4%"])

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
