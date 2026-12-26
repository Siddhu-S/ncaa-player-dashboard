"""Ratings profiles must display the leaderboard's numbers and units."""
import unittest
from unittest.mock import patch

import pandas as pd

from . import ratings_tab as tab


class RatingsProfileTest(unittest.TestCase):
    @patch.object(tab, "projections_for_season", return_value=None)
    def test_selected_board_row(self, _):
        row = dict(player_name="Example", team="UC San Diego", season=2027, through_date="2026-12-24",
                   efficiency_through_date="2026-12-23", games=10, bpm_games=4, bpm_minutes=16.6,
                   rapm_possessions=62, epm=3.81, rapm=0.47, bpm=3.281, ppg=2.25, rpg=0.0, apg=0.75,
                   ratings_id="ratings-example", profile_id="d1-example")
        row.update({f"actual_{stat['key']}": 0.125 for stat in tab.STAT_SPECS})
        row.update(actual_three=None, actual_ftr=0.375)
        board = tab.with_stat_percentiles(pd.DataFrame([row]))
        board["proj_skill_0"] = 0.344
        board["est_skill_1"] = 0.461
        rendered = tab.render_ratings_board(board, "epm", False, set())
        detail = tab.ratings_detail(board, board.iloc[0])
        self.assertEqual((detail["games"], detail["mpg"], detail["bpm"]), ("4", "4.2", "+3.28"))
        self.assertEqual(len(detail["efficiency"]), 18)
        for cell in detail["season"][:7] + detail["efficiency"]:
            value = cell.children[0].children[0]
            self.assertIn(f">{value}<", rendered)
        self.assertIn("Proj. 34.4%", str(detail["efficiency"][0]))
        self.assertIn("Est. 46.1%", str(detail["efficiency"][1]))
        self.assertIn("0.375", str(detail["efficiency"][-1]))
        self.assertIn(">10<", str(detail["season"][6]))
