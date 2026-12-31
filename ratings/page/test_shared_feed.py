import csv
import io
import unittest

from ratings.daily.shared_feed import META, NUMERIC, SHARED_METHOD, validate_shared
from ratings.page.ratings_tab import read_ratings


def snapshot(**changes):
    row = dict.fromkeys(META + NUMERIC, "1")
    row.update(season="2027", through_date="2026-12-29", efficiency_through_date="2026-12-29",
               bpm_through_date="2026-12-29", rapm_through_date="2026-12-29",
               calculated_at="2026-12-30T10:00:00+00:00", model_version="test" + SHARED_METHOD,
               team="Team", player_name="Player", actual_fga=.21, actual_two_freq=.13,
               actual_three_freq=.09, rapm_possessions=100)
    row.update(changes)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=row)
    writer.writeheader()
    for i in range(1000):
        writer.writerow(dict(row, team=f"Team {i % 365}", player_name=f"Player {i}"))
    return output.getvalue().encode()


class SharedFeedTest(unittest.TestCase):
    def test_team_three_rate_keeps_original_denominator(self):
        data = snapshot()
        validate_shared(data, data)
        row = read_ratings(data).iloc[0]
        self.assertAlmostEqual(row.actual_three_freq, .08)
        self.assertEqual(row.rapm_possessions, 100)

    def test_rejects_incomplete_or_older_snapshot(self):
        data = snapshot()
        for candidate in (snapshot(expected_games=2), snapshot(rapm_possessions=0),
                          snapshot(calculated_at="2026-12-30T09:59:00+00:00"),
                          data.replace(b"Player 1\r\n", b"Player 0\r\n", 1).replace(b"Team 1,", b"Team 0,", 1),
                          data.replace(b",100,", b",101,", 1)):
            with self.assertRaises(ValueError):
                validate_shared(candidate, data)
