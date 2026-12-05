"""Record when the bundled reference datasets were last changed in Git."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

SOURCES = (
    "current_d2_all_players_10mpg_dashboard_schema.csv",
    "d2_data_cleaned.csv",
    "d3_data_cleaned.csv",
    "data/current/five_in_five_watchlist_2027_28.csv",
    "archetype_process_explainer.md",
)


def commit_date(path):
    repo = os.environ["GITHUB_REPOSITORY"]
    query = urlencode({"sha": os.environ["DASHBOARD_SOURCE_SHA"], "path": path, "per_page": 1})
    request = Request(
        f"https://api.github.com/repos/{repo}/commits?{query}",
        headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}"},
    )
    with urlopen(request, timeout=20) as response:
        return json.load(response)[0]["commit"]["committer"]["date"]


def main():
    archives = sorted(str(path) for path in Path("data/historical").glob("*.csv*"))
    sources = [path for path in (*SOURCES, *archives) if Path(path).is_file()]
    with ThreadPoolExecutor(max_workers=4) as executor:
        dates = dict(zip(sources, executor.map(commit_date, sources), strict=True))
    Path("dashboard_source_dates.json").write_text(json.dumps(dates) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
