"""The forecast requires its own complete archive, even while BPM catches up."""
from datetime import date
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from .daily_projection_refresh import ratings_coverage, verify_archive


class ForecastInputs(unittest.TestCase):
    def test_partial_bpm_still_requires_every_forecast_game(self):
        with tempfile.TemporaryDirectory() as folder:
            ratings = Path(folder) / "ratings.csv"
            ratings.write_text(
                "season,through_date,efficiency_through_date,bpm_through_date,expected_games,bpm_games_included\n"
                "2027,2026-12-24,2026-12-23,2026-12-23,2,1\n")
            target = ratings_coverage(ratings)
            self.assertEqual(target, (2027, date(2026, 12, 23), 2))
            archive = Path(folder) / "games.json.gz"
            rows = []
            for team, opponent in (("A", "B"), ("B", "A"), ("C", "D"), ("D", "C")):
                row = [None] * 53
                row[0], row[5], row[47], row[52] = 20261223, opponent, team, 2027
                rows.append(row)
                with gzip.open(archive, "wt") as output:
                    json.dump(rows, output)
                if len(rows) < 4:
                    with self.assertRaises(ValueError):
                        verify_archive(archive, *target)
                else:
                    verify_archive(archive, *target)
