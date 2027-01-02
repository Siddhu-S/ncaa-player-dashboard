# Data pipeline: how the dashboard updates

## Sources, and which one to trust

| Source | What it provides | How it's checked | Trust it for |
| --- | --- | --- | --- |
| **Ratings pipeline** (`ratings/daily/`, `ratings-data` branch) | Games, minutes, PPG/RPG/APG, BPM, RAPM, EPM for every D-I player | Every game from NCAA and ESPN, with audited school box scores as a tiebreaker. Disagreements go to a Supabase review queue. Never drops a game it has already counted. | **The reference.** Games played and counting stats. |
| **Bart Torvik** (`data/current/division-i-2027.csv`) | ORtg, usage, rim/mid/dunk shooting, height, class, recruiting rank, archetype inputs | Format checks when it's built, then `scripts/check_division_i_snapshot.py` checks it against the published snapshot and the Ratings CSV | Advanced and shot-location stats only |
| Transfer portal (Torvik) | Portal entries and availability | Refuses to save a download that's empty or more than 10% smaller than the current cache | Portal status |
| D-II, D-III, historical, 5 in 5 list | Static files in the repo | None. Updated by hand. | Seasonal reference |

**Which games count.** The dashboard counts games against Division I
opponents only, so its games played and per-game stats won't match ESPN for a
team that has also played non-D-I schools. On Dec 26, 2026, 253 of 365 teams had
played at least one. (UC San Diego, for example, had played 12 games, 2 of them
against non-D-I opponents.)

- The Ratings pipeline uses D-I box scores only.
- Torvik's games played and shooting totals are D-I only. Its per-game
  averages count every game, like ESPN.
- So when the site is built, `pages/division_i/ratings_box.py` replaces games,
  minutes, points, rebounds, assists, steals, blocks and the
  assist-to-turnover ratio with the Ratings values for every Torvik player
  with exactly one Ratings match. The Ratings CSV is bundled by
  `rebuild-pages.yml`. Advanced stats stay Torvik. Each page's source line
  says this.
- Running the app locally without `ratings/page/player-ratings.csv` shows
  Torvik's all-game averages.

The checker compares Torvik's rebound and assist averages with Ratings for teams
that have played only D-I opponents. On Dec 26, 2026, 4 of 1,339 players
differed by more than 2 for the season. Small differences like this are
normal: stat providers sometimes credit a rebound or assist differently.

## Workflows

| Workflow | When (Pacific) | Runs on | What it does |
| --- | --- | --- | --- |
| `daily-rapm.yml` (Daily BPM and RAPM) | 5:30 a.m., 11:30 a.m., 4:30 p.m. | GitHub | Validates and mirrors the public ratings snapshot from `realmabg/ncaa-player-dashboard` for projections, D-I and the offline copy. Both sites read that upstream feed live. |
| `ratings-history.yml` | 3:00 a.m. | GitHub | Maintains game history for recovery. This job cannot write the published feed. |
| `daily-division-i-preview.yml` | 6:30 a.m. and 3:30 p.m. | **build:** `TORVIK_RUNNER`. **publish:** GitHub. | Downloads Torvik and builds the snapshot. `scripts/publish_division_i.py` skips data that isn't new, rejects lost teams or fewer total games, and rebuilds Game Plan. `scripts/check_division_i_snapshot.py` then checks it against the published snapshot and Ratings. Commits only if everything passes, then rebuilds the site. |
| `update-transfer-portal.yml` | 3:20 a.m. | `TORVIK_RUNNER` | Transfer portal cache. Refuses an empty or shrunken download. |
| `daily-player-projections.yml` | After Ratings, plus a 4:17 p.m. retry | **forecast:** `TORVIK_RUNNER` | Rest-of-season projections |
| `update-ucsd-lineup-model.yml` | 3:50 a.m. | GitHub | Lineup and Game Plan files. Only commits when the data changed, not just the build time. |
| `rebuild-pages.yml` | On push, and after Ratings or Lineup runs | GitHub | Shinylive export into `docs/`, bundling the latest Ratings CSV as an offline fallback |
| `update-recruiting-rankings.yml` | Oct 1 | GitHub | Rivals rankings |

If a check fails, nothing is committed. The site keeps the last good data, and
the Division I, Triton Tracker, Triton Zone and Game Plan pages show an orange
warning once their data is more than 36 hours old.

## One-time setup: a runner Torvik accepts

Torvik returns HTTP 403 to GitHub's servers, which has happened every day since
Dec 13, 2026. The fix is to run the Torvik downloads on a machine that Torvik
doesn't block:

1. On GitHub, go to **Settings → Actions → Runners → New self-hosted runner**.
   Pick your machine's OS and run the commands it shows.
2. Install it as a service, so it runs whenever the machine is on:
   `./svc.sh install && ./svc.sh start` (macOS or Linux).
3. Go to **Settings → Secrets and variables → Actions → Variables** and add
   `TORVIK_RUNNER` with the value `self-hosted`.
4. Go to **Actions → Daily Division I preview snapshot → Run workflow** and
   confirm the run summary shows all checks passing.

Notes:
- The machine needs `curl`. On macOS, the projections job also needs
  `sha256sum`: run `brew install coreutils`.
- The repository is public. The Torvik jobs only run on a schedule, after the
  Ratings workflow, or when started by hand, so code from pull requests never
  runs on your machine. Keep it that way: don't add `pull_request` triggers to
  jobs that use `TORVIK_RUNNER`.
- If the machine is off, the fetch job waits in the queue and the pages show
  the warning. Nothing wrong is ever published.

## Your routine, every few days

1. **Actions tab:** confirm Daily BPM and RAPM and Daily Division I preview
   snapshot are green.
   GitHub emails scheduled-workflow failures to the person who last edited
   that workflow's `cron` line.
2. **Daily Division I preview snapshot, run summary:** confirm every check passes.
3. **Maintain team game history** — review missing games and check
   `ratings.open_review_queue` in Supabase (see `ratings/daily/README.md`).
4. **The site:** no orange warnings, and the Division I "last pulled" date
   matches the Ratings "games through" date (give or take a day).

## When a check fails

| Failed check | Meaning | What to do |
| --- | --- | --- |
| Newer than published | Torvik returned old data | Wait for the next run |
| Player count / games played never go down | Torvik dropped rows | Wait a day. If it keeps happening, look at the raw files (`division-i-2027-raw` artifact). |
| Team names map to Ratings | A school's name changed | Add `"Ratings name": "Torvik name"` to `ratings/page/profile_team_aliases.json` |
| Players found / games played / points agree | The two sources disagree | Compare the named players in both sources. If Ratings is right, wait for Torvik to correct. If Ratings is wrong, file it in the review queue. |

## Changes each season

- `--season 2027` and the `division-i-2027` file names in
  `daily-division-i-preview.yml`, and `D1_CURRENT_SEASON` in `app.py`
- The `--year`, `--start` and `--end` options in `update-transfer-portal.yml`
  when the next portal opens. For the 2027–28 season: `2027`, `20261101`,
  `20270501`.

## Running it by hand

```sh
python scripts/build_division_i_snapshot.py --season 2027 --output /tmp/d1.csv
python scripts/check_division_i_snapshot.py /tmp/d1.csv --previous data/current/division-i-2027.csv
```
