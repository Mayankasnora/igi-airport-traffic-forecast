"""Build monthly exogenous features for IGI forecasting.

Inputs (data/raw):
  weather/delhi_igi_daily_openmeteo.csv  - Open-Meteo ERA5 archive, daily
  metar/VIDP_metar_vsby.csv              - IEM METAR archive, VIDP (Delhi airport), half-hourly
  fred/*.csv                             - FRED monthly series
  india_holidays_2016_2027.csv           - python `holidays` package, India calendar
Output: data/processed/exog_monthly.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
MS = "MS"

# --- Weather (daily -> monthly) ---
w = pd.read_csv(RAW / "weather" / "delhi_igi_daily_openmeteo.csv", skiprows=3, parse_dates=["time"])
w.columns = ["date", "tmax", "tmin", "tmean", "precip_mm", "rain_mm", "wind_max_kmh", "rh_mean"]
wm = w.set_index("date").resample(MS).agg(
    tmean=("tmean", "mean"), tmin=("tmin", "mean"), tmax=("tmax", "mean"),
    precip_mm=("precip_mm", "sum"), rh_mean=("rh_mean", "mean"))
wm["heavy_rain_days"] = w.set_index("date")["precip_mm"].gt(20).resample(MS).sum()

# --- METAR visibility -> fog hours (observations are ~every 30 min) ---
m = pd.read_csv(RAW / "metar" / "VIDP_metar_vsby.csv", na_values=["M"], parse_dates=["valid"])
m = m.dropna(subset=["vsby"]).drop_duplicates("valid").set_index("valid")
m["vis_m"] = m["vsby"] * 1609.34
step_h = 0.5
fog = pd.DataFrame({
    "fog_hours_lt1000m": (m["vis_m"] < 1000).resample(MS).sum() * step_h,
    "dense_fog_hours_lt200m": (m["vis_m"] < 200).resample(MS).sum() * step_h,
    "metar_obs": m["vis_m"].resample(MS).count(),
    "min_visibility_m": m["vis_m"].resample(MS).min(),
})
fog["dense_fog_days"] = (m["vis_m"] < 200).resample("D").max().resample(MS).sum()

# --- Holidays / festivals ---
h = pd.read_csv(RAW / "india_holidays_2016_2027.csv", parse_dates=["date"])
hm = pd.DataFrame(index=pd.date_range("2016-01-01", "2027-12-01", freq=MS))
hm["n_holidays"] = h.set_index("date").resample(MS).size().reindex(hm.index, fill_value=0)
for name, key in [("diwali", "Diwali"), ("holi", "Holi"), ("dussehra", "Dussehra"),
                  ("eid", "Id-ul-Fitr|Eid ul-Fitr|Ramzan")]:
    d = h[h.holiday.str.contains(key, case=False)].set_index("date")
    hm[f"{name}_month"] = d.resample(MS).size().reindex(hm.index, fill_value=0).clip(upper=1)
# Diwali timing matters: travel peaks in the ~2 weeks before it.
diw = h[h.holiday.str.contains("Diwali", case=False)].date
hm["diwali_day_of_month"] = 0
for dt in diw:
    hm.loc[dt.to_period("M").to_timestamp(), "diwali_day_of_month"] = dt.day
hm["school_summer_vacation"] = hm.index.month.isin([5, 6]).astype(int)

# --- COVID-19 regime dummies (Govt. of India / DGCA orders) ---
idx = pd.date_range("2016-01-01", "2027-12-01", freq=MS)
cov = pd.DataFrame(index=idx)
cov["covid_domestic_ban"] = idx.isin(pd.to_datetime(["2020-04-01", "2020-05-01"])).astype(int)  # 25 Mar-24 May 2020
cov["covid_intl_sched_suspended"] = ((idx >= "2020-04-01") & (idx <= "2022-03-01")).astype(int)  # 23 Mar 2020-26 Mar 2022
cov["covid_period"] = ((idx >= "2020-03-01") & (idx <= "2022-03-01")).astype(int)
cov["covid_second_wave"] = idx.isin(pd.to_datetime(["2021-04-01", "2021-05-01", "2021-06-01"])).astype(int)

# --- FRED macro ---
fred = []
for f in (RAW / "fred").glob("*.csv"):
    s = pd.read_csv(f, parse_dates=[0], index_col=0, na_values=["."]).iloc[:, 0]
    fred.append(s.rename({"MJFUELUSGULF": "jet_fuel_usd_gal", "MCOILBRENTEU": "brent_usd_bbl",
                          "EXINUS": "inr_per_usd", "INDCPIALLMINMEI": "india_cpi"}[f.stem]))
fr = pd.concat(fred, axis=1).asfreq(MS)
fr["jet_fuel_inr_gal"] = fr["jet_fuel_usd_gal"] * fr["inr_per_usd"]

exog = pd.concat([wm, fog, hm, cov, fr], axis=1).loc["2016-01-01":"2027-12-01"]
exog.index.name = "date"
exog.to_csv(OUT / "exog_monthly.csv")
print(exog.shape)
print(exog.loc["2016":"2026-11"].isna().sum()[lambda s: s > 0].to_string())
print(exog.loc["2024-11":"2025-02", ["fog_hours_lt1000m", "dense_fog_days", "diwali_month", "tmean"]])
