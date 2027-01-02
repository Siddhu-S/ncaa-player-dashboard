"""Exercise the public dashboard's live and saved Ratings paths."""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import pandas as pd

from . import ratings_tab as tab


class RatingsLoadingTest(unittest.IsolatedAsyncioTestCase):
    def csv(self, name):
        fields = (set(tab.SAMPLE_COLUMNS) | tab.COVERAGE_COLUMNS | set(dict(tab.PLAYER_COLUMNS)))
        row = dict.fromkeys(fields, 1)
        row.update(player_name=name, team="UC San Diego", season=2027, through_date="2026-12-24")
        return pd.DataFrame([row]).to_csv(index=False).encode()

    @patch.object(tab, "BUNDLED_RATINGS")
    @patch.object(tab, "fetch_csv", new_callable=AsyncMock)
    async def test_failure_then_recovery(self, fetch, saved):
        saved.is_file.return_value = True
        saved.read_bytes.return_value = self.csv("Saved")
        fetch.side_effect = [OSError("HTTP 503"), asyncio.TimeoutError(), b"<html>Error</html>",
                             self.csv("Live")]
        for _ in range(3):
            frame = await tab.load_ratings()
            self.assertTrue(frame.attrs["bundled"])
            self.assertEqual(frame.iloc[0].player_name, "Saved")
        with patch.object(tab, "validate_shared") as validate:
            current = await tab.load_ratings()
            validate.assert_called_once_with(self.csv("Live"), saved.read_bytes.return_value)
        self.assertFalse(current.attrs.get("bundled"))
        self.assertEqual(current.iloc[0].player_name, "Live")
