"""Parse AAI monthly Traffic News annexures (II = aircraft movements,
III = passengers, IV = freight) and extract Delhi (IGI / DIAL) rows.

Each annexure has three sections: A = International, B = Domestic, C = Total.
Each Delhi row gives: current month, same month previous year, % change,
(and cumulative fiscal-year figures, which we ignore).

Output: data/processed/igi_monthly_long.csv and igi_monthly.csv (wide).
"""
import re
import sys
from pathlib import Path

import pandas as pd
import pdfplumber

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "aai_traffic_news"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7,
          "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
METRIC = {"2": "aircraft_movements", "3": "passengers", "4": "freight_tonnes"}
SECTION = {"A": "international", "B": "domestic", "C": "total"}

FNAME_RE = re.compile(r"(?:rev_)?([a-z]+?)[-_ ]?2k(\d{2}).*?an+ex(?:ure)?[-_ ]?(\d)", re.I)
# Files AAI published with malformed names. Month/year verified from PDF contents
# (Mar202k*: FY cumulative is -82% vs FY2019-20 => March 2021).
FNAME_OVERRIDE = {"mar202kannex2.pdf": (3, 2021, "2"),
                  "mar202kannex3.pdf": (3, 2021, "3"),
                  "mar202kannex4.pdf": (3, 2021, "4")}
SEC_RE = re.compile(r"ANNEXURE\s*[-–]?\s*(I{1,3}V?|IV)\s*([ABC])\b", re.I)
SEC_HEAD_RE = re.compile(r"ANNEXURE\s*[-–]?\s*(?:II|III|IV)\b", re.I)
HINDI_SEC = {"क": "A", "ख": "B", "ग": "C"}  # some releases label sections only in Hindi
NUM_RE = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w])")


def to_num(s):
    return float(s.replace(",", ""))


def parse_file(path):
    if path.name.lower() in FNAME_OVERRIDE:
        mon, year, code = FNAME_OVERRIDE[path.name.lower()]
        metric = METRIC[code]
    else:
        m = FNAME_RE.search(path.name)
        if not m:
            return [], f"unrecognised filename {path.name}"
        mon = MONTHS.get(m.group(1)[:3].lower())
        year = 2000 + int(m.group(2))
        metric = METRIC.get(m.group(3))
    if not mon or not metric:
        return [], f"bad month/metric {path.name}"

    rows, seen, section = [], set(), None
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            for line in text.splitlines():
                s = SEC_RE.search(line.replace(" ", " "))
                if s:
                    section = s.group(2).upper()
                    continue
                if SEC_HEAD_RE.search(line):
                    # standalone letter after the roman numeral, e.g. "-IV ख" (क also
                    # occurs inside the word अनुलग्नक, so don't scan the whole line)
                    h = re.search(r"-\s*(?:II|III|IV)\s*([कखग])(?=\s|$)", line)
                    if h:
                        section = HINDI_SEC[h.group(1)]
                        continue
                up = line.upper()
                if "DELHI" not in up or section is None or section in seen:
                    continue
                tail = up.split("DELHI", 1)[1]
                tail = tail.split(")", 1)[1] if tail.strip().startswith("(") else tail
                nums = NUM_RE.findall(tail)
                if len(nums) < 2:
                    continue
                seen.add(section)
                rows.append(dict(
                    year=year, month=mon, metric=metric, segment=SECTION[section],
                    current=to_num(nums[0]), prev_year=to_num(nums[1]),
                    revised_file=path.name.lower().startswith("rev_"), file=path.name))
    missing = set("ABC") - seen
    return rows, (f"{path.name}: missing sections {sorted(missing)}" if missing else None)


def main():
    all_rows, issues = [], []
    for f in sorted(RAW.glob("*.pdf")):
        try:
            rows, issue = parse_file(f)
        except Exception as e:  # noqa: BLE001
            rows, issue = [], f"{f.name}: {e}"
        all_rows += rows
        if issue:
            issues.append(issue)

    raw = pd.DataFrame(all_rows)
    raw.to_csv(OUT / "igi_extracted_raw.csv", index=False)

    # Provisional figure = value reported in that month's own release.
    # Revised figure   = "previous year" column in the release 12 months later.
    prov = raw.sort_values("revised_file").drop_duplicates(
        ["year", "month", "metric", "segment"], keep="last")
    prov = prov.rename(columns={"current": "provisional"})[
        ["year", "month", "metric", "segment", "provisional"]]
    rev = raw.assign(year=raw.year - 1).sort_values("revised_file").drop_duplicates(
        ["year", "month", "metric", "segment"], keep="last")
    rev = rev.rename(columns={"prev_year": "revised"})[
        ["year", "month", "metric", "segment", "revised"]]

    long = prov.merge(rev, on=["year", "month", "metric", "segment"], how="outer")
    long["value"] = long["revised"].fillna(long["provisional"])
    long["source"] = long["revised"].notna().map({True: "revised", False: "provisional"})
    long["date"] = pd.to_datetime(dict(year=long.year, month=long.month, day=1))
    long = long.sort_values(["metric", "segment", "date"])
    long.to_csv(OUT / "igi_monthly_long.csv", index=False)

    wide = long.pivot_table(index="date", columns=["metric", "segment"], values="value")
    wide.columns = [f"{m}_{s}" for m, s in wide.columns]
    wide = wide.asfreq("MS")
    wide.to_csv(OUT / "igi_monthly.csv")

    print(f"files parsed: {len(list(RAW.glob('*.pdf')))}, rows: {len(raw)}")
    print(f"range: {wide.index.min():%Y-%m} to {wide.index.max():%Y-%m}, months: {len(wide)}")
    print("missing values per column:\n", wide.isna().sum().to_string())
    print("\nissues:", len(issues))
    for i in issues:
        print("  ", i)


if __name__ == "__main__":
    main()
