"""Score the frozen live-test forecasts against new AAI releases.

Steps when AAI publishes a new month (the first one is Nov 2026):
1. Download that month's Traffic News annexures II-IV into data/raw/aai_traffic_news/.
2. python scripts/parse_aai.py      (rebuilds data/processed/igi_monthly.csv)
3. python scripts/score_live_test.py

Two frozen files are scored, each checked first against the SHA-256 hash in its manifest:
- data/processed/live_test_forecasts.csv  (passengers and aircraft movements, notebook 07)
- data/processed/live_test_freight.csv    (freight, notebook 08)
The forecasts are never changed.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_lib as T  # noqa: E402


def score(live_file: Path, manifest: Path):
    if not live_file.exists():
        print(f"{live_file.name}: not frozen yet, skipped.\n")
        return
    man = json.loads(manifest.read_text())
    sha = hashlib.sha256(live_file.read_bytes()).hexdigest()
    print(f"{live_file.name}: model {man['model']}, frozen on {man['frozen_on']} (data through "
          f"{man['data_through']}); hash {'matches' if sha == man['sha256'] else 'DOES NOT MATCH - the file was changed'}")
    res = T.score_live_test(live_file=live_file)
    if res.empty:
        print("No published months after the freeze yet.\n")
        return
    show = res[["date", "series", "actual", "median", "lo95", "hi95", "error_pct", "in80", "in95"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    print(f"\nMonths scored: {res.date.nunique()} | MASE: {res.scaled_abs_error.mean():.2f} | "
          f"MAPE: {res.error_pct.abs().mean():.1f}% | 80% / 95% coverage: "
          f"{res.in80.mean() * 100:.0f}% / {res.in95.mean() * 100:.0f}%\n")


def main():
    for live_file, manifest in T.LIVE_FILES:
        score(live_file, manifest)


if __name__ == "__main__":
    main()
