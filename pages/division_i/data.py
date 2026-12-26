"""Load the shared Division I dataset for the dashboard."""

from functools import partial

from data_engine import load_d1_data

from .ratings_box import apply_ratings_box_stats


def load_division_i(root, *, snapshot, season, ratings_path=None):
    """Load the Torvik snapshot. With a Ratings CSV (bundled into the site at
    build time), games and per-game box stats come from Ratings; see
    ratings_box.py."""
    prepare = partial(apply_ratings_box_stats, ratings_path=ratings_path, season=season) if snapshot else None
    return load_d1_data(
        snapshot or str(root / "mbb_with_pca_all_players_2026_with_pbp.csv"),
        transfer_path=str(root / "transfer_portal_cache.csv"),
        recruiting_path=str(root / "recruiting_rankings_cache.csv"),
        snapshot_season=season if snapshot else None,
        prepare_raw=prepare,
    )
