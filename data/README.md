# IGI Airport Forecasting — Data

All data below was downloaded from the original public sources in December 2026.
Re-run everything from raw files with:

```
python scripts/parse_aai.py     # AAI PDFs  -> data/processed/igi_monthly*.csv
python scripts/build_exog.py    # weather/fog/holidays/macro -> data/processed/exog_monthly.csv
python scripts/build_events.py  # verified event calendar -> data/raw/events_calendar.csv
```

## 1. Target series — AAI Traffic News (primary source)

| | |
|---|---|
| Publisher | Airports Authority of India (AAI) |
| Page | https://www.aai.aero/en/business-opportunities/aai-traffic-news (year filter 2017–2026) |
| Files | `raw/aai_traffic_news/*.pdf` — 354 PDFs, one per month × annexure; every URL is in `_source_urls.txt` |
| Annexure II | Aircraft movements (number) |
| Annexure III | Passengers (number) |
| Annexure IV | Freight (metric tonnes) |
| Sections | A = International, B = Domestic, C = Total |
| Row used | `DELHI (DIAL)` — IGI Airport, operated by Delhi International Airport Ltd |

**Coverage:** Jan 2016 – Oct 2026, monthly (2016 values come from the
"same month last year" column of the 2017 releases).

**Provisional vs revised.** Each month's release reports that month (provisional)
and the same month a year earlier (revised). `igi_monthly.csv` uses the
**revised** figure where one exists, otherwise the provisional one. The `source`
column of `igi_monthly_long.csv` says which, and both values are kept.

**Quirks handled in `parse_aai.py`:**
- `Mar202kAnnex{2,3,4}.pdf` are **March 2021** (checked from the FY totals inside).
- The Nov 2025 annexures II–IV were published as `Nov2k25Annex1_{2,3,4}.pdf`.
  They're saved as `Nov2k25Annex{N}_from_Annex1_{N}.pdf`.
- `rev_Mar2k23*` are AAI's re-issued March 2023 files and override the originals.
- From 2020 the reports are bilingual, with Indian digit grouping (`1,23,45,678`).
  Some releases label sections only in Hindi (क/ख/ग).
- April releases have no separate fiscal-year-to-date column.

## 2. Exogenous / explanatory data

| File | Source | Content |
|---|---|---|
| `raw/weather/delhi_igi_daily_openmeteo.csv` | Open-Meteo Historical API (ERA5 reanalysis), lat 28.556 lon 77.10 | Daily temperature, precipitation, humidity, wind, 2016-01-01 → 2026-11-30 |
| `raw/metar/VIDP_metar_vsby.csv` | Iowa Environmental Mesonet METAR archive, station **VIDP** (IGI Airport) | Half-hourly observed visibility (statute miles), temperature, RH, 2016 → Nov 2026. Used for **fog hours** |
| `raw/fred/MJFUELUSGULF.csv` | FRED (St. Louis Fed) | Jet fuel price, US Gulf Coast, USD/gal (monthly) |
| `raw/fred/MCOILBRENTEU.csv` | FRED | Brent crude, USD/bbl |
| `raw/fred/EXINUS.csv` | FRED | INR per USD |
| `raw/fred/INDCPIALLMINMEI.csv` | FRED / OECD | India CPI (ends Mar 2025) |
| `raw/india_holidays_2016_2027.csv` | Python `holidays` package v0.110 (`holidays.India`) | Indian public holidays incl. Diwali, Holi, Dussehra, Eid |
| `raw/events_calendar.csv` | Hand-researched (Dec 2026) in `scripts/build_events.py`; **two source URLs per event** | 12 one-off events: airline shocks (Jet Airways, Go First, AI171 cuts, IndiGo FDTL), airspace/geopolitics (Pakistan closure, Operation Sindoor), capacity changes (4th runway, T1 expansion, T2 renovation, runway 10/28 closures) and competition (Noida airport). Each has dates, segments, direction, confidence and `model_treatment` (`step`, `pulse` or `context_only`) |

COVID dummies in `exog_monthly.csv` are coded from government and DGCA orders:
- Domestic flights suspended 25 Mar – 24 May 2020.
- Scheduled international flights suspended 23 Mar 2020 – 26 Mar 2022.
- Second wave: Apr–Jun 2021.

## 3. Processed outputs (`data/processed/`)

| File | Description |
|---|---|
| `igi_monthly.csv` | **Main dataset.** One row per month; 9 columns = {passengers, aircraft_movements, freight_tonnes} × {international, domestic, total} |
| `igi_monthly_long.csv` | Long format with provisional, revised and chosen value per month |
| `igi_extracted_raw.csv` | Every Delhi row extracted from every PDF (for audit) |
| `exog_monthly.csv` | Monthly features: weather, fog hours (<1000 m) and dense-fog days (<200 m), festival flags, Diwali day, COVID dummies, fuel/FX/CPI |
| `igi_model_ready.csv` | Written by `notebooks/01_eda.ipynb`. Targets, per-day targets, all exogenous features, Diwali ±10-day windows, coverage-adjusted fog hours, event dummies (`ev_*`: share of each month affected for pulses, 1 from the start onwards for steps), `t`, `month`, `days_in_month`, `regime`, `is_provisional`. Runs to Dec 2027 so calendar regressors cover the forecast horizon |
| `cv_results.csv` | Rolling-origin forecasts from every model (written by the modelling notebooks through `scripts/ts_lib.py`). One row per origin × horizon × series × model × mode, with actual, forecast and 80/95% intervals in monthly totals. Targets never go past Oct 2025; the holdout (Nov 2025 – Oct 2026) is kept out |
| `holdout_results.csv` | Written by `notebooks/06_evaluation.ipynb`. Forecasts from the Oct 2025 origin for the holdout year (Nov 2025 – Oct 2026), same columns as `cv_results.csv`, for the frozen candidates: final model `combo_ols`, `combo`, its members, seasonal naive and `uc_B_events`. Computed once |
| `model_selection.json` | The choices frozen on the CV before the holdout was computed: final model, combination members and method, reconciliation method, CV MASE |
| `event_impacts.csv` | Written by `notebooks/04_component_model.ipynb`. Estimated effect of each event and the Diwali windows on each series (% for a fully affected month; Diwali per 10 days), with 95% CI and p-value, from the UC event model fitted to data up to Oct 2025 (`estimated_through`). Re-estimated in the final refit |
| `counterfactual.csv` | Written by `notebooks/03_covid_counterfactual.ipynb`. No-COVID counterfactual for the three passenger series, from models fitted to Jan 2016 – Feb 2020 (or Mar 2019 for the sensitivity runs) and simulated to Oct 2026: `date, series, model, actual, cf_median, cf_lo80, cf_hi80, cf_lo95, cf_hi95` (monthly totals; quantiles of 1,000 paths). Main models: `ets_damped_jet`, `airline_jet`, `uc_jet`, `ets_jet`; sensitivity: `*_nojet`, `*_to_mar19` |
| `counterfactual_summary.csv` | One row per model and series: passengers lost Mar 2020 – Mar 2022 (`lost_covid_*`) and to Oct 2026 (`lost_to_date_*`) in millions, the last 12 months as % of the counterfactual (`last12_pct_*`), the counterfactual's growth (`cf_growth_pct_*`), each as median / lo80 / hi80 / lo95 / hi95. For the main models it also has the gap trend over Nov 2023 – Oct 2026 (`raw_*`, event-adjusted `adj_*`, `gap_now*`, `verdict`) |
| `forecasts_monthly.csv` | Written by `notebooks/07_forecasts_capacity.ipynb`. Final forecasts Nov 2026 – Dec 2027 from data through Oct 2026: `date, series, model, median, mean, lo80, hi80, lo95, hi95, reconciled`. **Use `model == "combo_ols"`** (the final model, `reconciled` = True; domestic + international = total). `median` is the point forecast; `mean` is the bias-adjusted mean, for summing months into annual totals. The members (`uc_B`, `airline_B`, `lgbm`, which stops at Oct 2027) and the unreconciled `combo` are kept for comparison |
| `live_test_forecasts.csv` | The final model's 84 monthly forecasts, **frozen** with the date and time before AAI published Nov 2026 (`frozen_on`, `data_through`). Never edit or regenerate it |
| `live_test_manifest.json` | SHA-256 hash of `live_test_forecasts.csv`, so anyone can check the file was not changed after it was frozen |
| `cv_results_freight.csv`, `holdout_results_freight.csv` | Written by `notebooks/08_freight.ipynb` (stretch goal). Freight CV forecasts (19 origins, 8 models) and holdout forecasts (Oct 2025 origin, computed once), same columns as `cv_results.csv`. Design `F` = only Mar – Aug 2020 missing (freight's own COVID gap) |
| `model_selection_freight.json` | Freight choices frozen on the CV before the freight holdout was computed: final model `uc_F_mint` (UC on design F, MinT-reconciled), combination members, CV MASE. A re-run of notebook 08 stops if the CV no longer reproduces it |
| `forecasts_freight_monthly.csv` | Freight forecasts Nov 2026 – Dec 2027 from data through Oct 2026, same columns as `forecasts_monthly.csv`. **Use `model == "uc_F_mint"`** (`reconciled` = True; domestic + international = total) |
| `live_test_freight.csv` | The final freight model's 42 monthly forecasts, **frozen** on 3 Dec 2026 at 22:17, before AAI published Nov 2026. Never edit or regenerate it |
| `live_test_freight_manifest.json` | SHA-256 hash of `live_test_freight.csv` |
| `capacity_scenarios.csv` | Written by notebook 07. Annual scenarios FY2027-28 to FY2034-35: `fy, scenario, series, value, lo80, hi80, utilisation_pct`. Five scenarios plus the FY2026-27 estimate (actual Apr–Oct 2026 + forecast). `value` = median of 4,000 paths, `lo80`/`hi80` = 10th/90th percentiles (growth-rate uncertainty only). `series`: the six annual totals, plus `passengers_total_peak_month_per_day`, `aircraft_movements_total_per_day`, `aircraft_movements_total_peak_month_per_day` and `aircraft_movements_total_per_day_via_ppm`. `utilisation_pct` against 100M passengers a year (273,973 a day) or 2,000 movements a day |

## 3a. Code for the modelling notebooks
Summary of all modelling results: [`reports/modelling_findings.md`](../reports/modelling_findings.md).

- `scripts/ts_lib.py`: shared library (targets, regressors for ex-ante/ex-post, rolling-origin harness with parallel runs, leakage tests, MASE/RMSSE/Winkler, Diebold–Mariano-HLN, baseline models, UC and Prophet models, auto-SARIMA, VAR, global LightGBM, the residual hybrid, forecast combination, hierarchical reconciliation (bottom-up, OLS, WLS, MinT-shrink), counterfactual simulation and gap trend, trend growth and scenario paths, the live-test files, freight design F, chart style). Prophet needs `pip install prophet` (tested with 1.5.0); LightGBM 4.7.
- `scripts/score_live_test.py`: scores both frozen live tests (passengers and movements; freight) against newly published months (see below).
- Notebooks: `01_eda`, `02_baselines_cv` (step 1), `03_covid_counterfactual` (step 5, Objective 3; uses only pre-COVID data for fitting), `04_component_model` (step 2), `05_challengers` (step 3), `06_evaluation` (step 4; do not re-run casually: it recomputes the holdout and rewrites `model_selection.json`), `07_forecasts_capacity` (step 6; re-running it is safe: it never overwrites the live-test file), `08_freight` (stretch goal: freight CV, freeze, holdout and live test; a re-run reproduces the frozen choices or stops, and never overwrites the freight live test).

## 3b. Live test: scoring the forecasts as AAI publishes new months
The final forecasts were frozen before AAI released Nov 2026: passengers and movements in `live_test_forecasts.csv`, freight in `live_test_freight.csv`. Each month:
1. Download that month's Traffic News annexures II–IV into `raw/aai_traffic_news/` (and add their URLs to `_source_urls.txt`).
2. `python scripts/parse_aai.py` (rebuilds `igi_monthly.csv`).
3. `python scripts/score_live_test.py`: checks each file's hash against its manifest, then prints each published month's error, MASE, MAPE and interval coverage.

Notebooks 07 and 08 always forecast from Oct 2026 (`DATA_END` in `ts_lib.py`), so re-running them reproduces the same forecasts and leaves the frozen files alone. New forecasts from a later origin would be a separate, later exercise.
- `notebooks/src/*.py`: percent-format sources of the notebooks. Rebuild one with
  `python scripts/py2nb.py notebooks/src/02_baselines_cv.py notebooks/02_baselines_cv.ipynb`,
  then execute it with `python -m nbconvert --to notebook --execute --inplace notebooks/02_baselines_cv.ipynb`.

## 4. Known gaps / caveats
- AAI's online archive starts in 2017, so the series begins in Jan 2016. Older data
  (2005–2015) is not on AAI's site. DGCA or DIAL annual reports could extend it,
  but only at annual or lower resolution.
- The latest months are provisional and may be revised in later releases.
- India CPI on FRED stops at Mar 2025, and US Gulf jet fuel at Aug 2026. If you need
  India-specific ATF prices, they are published by IOCL (Delhi ATF price, monthly).
- ERA5 weather is reanalysis, not station data. METAR visibility comes from the
  airport itself and is the better fog measure.
