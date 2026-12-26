# ncaa-player-dashboard
Player Dashboard for NCAA D1, D2 &amp; D3 Players

### Player Ratings

The [Ratings folder](ratings/README.md) contains the daily BPM, RAPM, and EPM
pipeline, the player forecast exporter, and the Ratings page.

### Division I data and pages

- `data/raw/division_i/<season>/<retrieval>/` holds the original Torvik player
  CSV, shooting JSON, and retrieval time for each pull.
- `data/current/division-i-<season>.csv` is the checked snapshot consumed by
  Division I, Triton Zone, Triton Tracker, 5 in 5 and Game Plan. A failed build
  or check leaves the previous file in place.
- `data/historical/` holds the completed-season index and precomputed historical
  comparison tables.
- `pages/division_i/`, `pages/triton_zone/`, and `pages/historical_players/`
  contain their Shiny layouts, styles, and page-specific data or scoring code.
  Shared UI, navigation, and reactive wiring live in `app.py`.

#### Refreshing 2026–27 Division I data

The live dashboard loads `data/current/division-i-2027.csv`. The **Daily
Division I preview snapshot** workflow downloads it from Torvik twice a day,
checks it against the published snapshot and the Ratings pipeline, and commits
it together with the Game Plan data. A failed check publishes nothing. See
[DATA_PIPELINE.md](DATA_PIPELINE.md) for the sources, the checks, the runner
setup and the maintenance routine. To build locally from the repository root:

```sh
python scripts/build_division_i_snapshot.py --season 2027
shiny run app.py
```

For a reproducible rebuild, pass the two saved raw inputs with `--players`
and `--shooting`. To test a separate file, set `D1_PREVIEW_SNAPSHOT` to its path
before starting Shiny. Preview saves use separate browser storage.
Historical Players includes 2025–26. When a season has no precomputed
Historical Comps tables, current player cards rank archived players using
the active Division I snapshot.
