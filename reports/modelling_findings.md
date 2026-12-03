# IGI Airport: Modelling Findings

**Forecasting Air Traffic Demand at IGI Airport, Delhi: A Hybrid Statistical and ML Framework for Capacity Planning after COVID-19**: results of the time-series workstream.

- **Data:** AAI Traffic News, Jan 2016 – Oct 2026 (130 months), for passengers, aircraft movements and freight, each domestic, international and total. Sources: [`data/README.md`](../data/README.md).
- **Code and full results:** `notebooks/02`–`08` (the modelling notebooks). Each ends with a results section.
- **Companion documents:**
  - Exploratory analysis: [`eda_summary.md`](eda_summary.md).
  - Method and decision log: [`modelling_plan.md`](modelling_plan.md).
  - Background on events and capacity: [`context_research.md`](context_research.md).
- **Written** 3 Dec 2026, before AAI published Nov 2026.

## The answer in brief

1. **Demand is flat for the next year, because Noida airport is taking domestic traffic.**
   - Next 12 months: total passengers −0.4%, aircraft movements +0.5%.
   - Domestic passengers −2.6%, international +5.5%.
   - Expect forecast errors of about 5% a year ahead.
2. **The 2025 stall was a supply problem, not a demand problem.**
   - The causes were a runway closure, the Pakistan airspace closure, Operation Sindoor and airline disruptions.
   - With those shocks removed, underlying growth since late 2023 is about **7–8% a year**, the same as before COVID.
3. **The terminal will run out of room before the runway.**
   - In the Baseline scenario the busiest month reaches the 100M-a-year rate in **FY2031-32**, and the annual total reaches 100M in **FY2032-33**.
   - Across the four growth scenarios, 100M a year is reached between FY2030-31 and FY2032-33. If growth fades, it is not reached by FY2034-35.
   - Aircraft keep getting bigger, so the runway has more room: movements reach 80% of 2,000 a day only between FY2031-32 and FY2033-34.
4. **COVID cost about 92–109 million passengers** (Mar 2020 – Mar 2022), 1.3–1.6 years of 2019 traffic. Since growth has returned to its pre-COVID pace, it is mostly a **lost level**, not permanently slower growth.
5. **Combining statistical and ML models gives the best forecasts, but only slightly.**
   - The final model averages a component model, a SARIMA model and LightGBM.
   - It beats every single model on cross-validation. The margin over the best single model is small and not statistically significant.
6. **Freight is growing faster but is harder to forecast.**
   - Next 12 months: +8% (international +15%, domestic −5%).
   - On the holdout year, the freight model did not beat a simple same-month-last-year forecast.

## Headline numbers

| Series | Last 12 months (Nov 2025 – Oct 2026) | Next 12 months (Nov 2026 – Oct 2027) | Change |
|---|---|---|---|
| **Passengers, total** | 80.6M | 80.2M | **−0.4%** |
| Passengers, domestic | 58.7M | 57.2M | −2.6% |
| Passengers, international | 21.9M | 23.1M | +5.5% |
| **Aircraft movements, total** | 490k (1,342 a day) | 492k (1,349 a day) | **+0.5%** |
| Movements, domestic | 368k | 362k | −1.8% |
| Movements, international | 122k | 131k | +7.4% |
| **Freight, total** | 1,239k tonnes | 1,338k tonnes | **+8.0%** |
| Freight, domestic | 418k tonnes | 396k tonnes | −5.1% |
| Freight, international | 821k tonnes | 942k tonnes | +14.7% |

- **Forecasts:** next 12 months = sum of the monthly forecasts (bias-adjusted means) of the final models: `combo_ols` for passengers and movements, `uc_F_mint` for freight. Domestic + international = total in every forecast.
- **Capacity today:** passengers use **81%** of 100M a year, and the busiest month (Feb 2026) ran at **91%**. Movements use **67%** of about 2,000 a day.

## 1. How the forecasts were made

- **Target:** log of the value per day, so months of different length compare fairly.
- **COVID handling:** three training designs were compared:
  - **A:** data after COVID only (from Apr 2022).
  - **B:** all data, with the COVID months (Mar 2020 – Mar 2022) left out.
  - **C:** all data, with COVID dummy variables.

  Design B won.
- **Models:** 15 models for passengers and movements, counting design variants:
  - baselines: seasonal naive, ETS, SARIMA;
  - a structural (unobserved-components, UC) model;
  - Prophet, auto-SARIMA and VAR;
  - global LightGBM;
  - a UC + LightGBM residual hybrid.

  No deep learning: it was outside the course scope.
- **Fair testing:**
  - **Rolling-origin cross-validation:** 19 forecast origins (Mar 2024 – Sep 2025), forecasting 1–12 months ahead.
  - **Metrics:** MASE (error relative to a same-month-last-year forecast; below 1 beats it), MAPE and prediction-interval coverage.
  - **Significance:** Diebold–Mariano tests.
  - **Leakage tests** confirmed that no model ever saw data after its forecast origin.
- **Decisions before testing:**
  - The selection rules were written down before the results were seen.
  - The final choice was **frozen in a file before the holdout year (Nov 2025 – Oct 2026) was scored, once**.
  - The final forecasts were **frozen with a time stamp and a SHA-256 hash** before AAI published Nov 2026, so they can be scored honestly as the months come out (Section 9).
- **Final model for passengers and movements, `combo_ols`:**
  - the equal-weight average (in log space) of UC (`uc_B`), LightGBM (`lgbm`) and the airline SARIMA model (`airline_B`);
  - **reconciled** so that domestic + international = total.

  This is the "hybrid statistical and ML framework" of the title.

## 2. Forecast accuracy: what works and what does not

| Model | Cross-validation MASE | Holdout MASE | Holdout MAPE % | Holdout 80% / 95% interval coverage |
|---|---|---|---|---|
| `airline_B` (SARIMA) | 0.750 | **0.668** | 4.1 | 94 / 94 |
| `uc_B` (components) | 0.714 | 0.749 | 4.6 | 94 / 94 |
| **`combo_ols` (final)** | **0.692** | 0.768 | 4.7 | 94 / 94 |
| Seasonal naive | 0.904 | 0.833 | 4.9 | 89 / 94 |
| `lgbm` (LightGBM) | 0.744 | 0.969 | 5.8 | 82 / 97 |
| `uc_B_events` (with event dummies) | 0.776 | 1.324 | 8.6 | 56 / 81 |

- **The final model passes the holdout but does not win it.**
  - It beats seasonal naive (0.77 vs 0.83), with about 4.7% average error over the year ahead.
  - The SARIMA and UC models did better on that year. LightGBM pulled the combination down.
  - A single holdout year is weak evidence (12 correlated months), so the choice made on 19 cross-validation origins stands.
- **Simple, well-specified statistical models are hard to beat.**
  - Neither auto-SARIMA nor Prophet beat the UC model.
  - VAR and SARIMA with COVID dummies (design C) did worse than seasonal naive.
  - The differences among the top models are not significant.
- **Keep the pre-COVID data, skip the COVID months (design B).** It beats post-COVID-only training, significantly at 12 months ahead. COVID dummies left the COVID swings in the errors.
- **What ML adds is diversity, not accuracy on its own.**
  - LightGBM is worse 1–3 months ahead, better 12 months ahead (0.93 vs 1.05) and better during the 2025 shocks.
  - Its errors are the least like the UC model's (correlation 0.82; SARIMA's 0.97), which is why it helps in the combination.
  - The residual hybrid (LightGBM correcting UC's errors) did not help: it learned "add 1–3%" just before the 2025 shocks.
- **Knowing about events helps most right after a shock ends.**
  - The event model was the best model 1–3 months ahead on the holdout: it expected the rebound after the runway reopened.
  - It was the worst 9–12 months ahead, because it could not know about Noida.
- **Weather and calendar effects are too small to help monthly forecasts.** Diwali, Eid and fog each change MASE by 0.02 or less.
- **Seasonality has hardly changed since 2016.** The EDA's apparent post-COVID change was the recovery and the 2025 shocks.

![Holdout forecasts](figures/model_10_holdout_forecasts.png)

## 3. What happened to traffic in 2025–26

- **Supply shocks, measured** (UC event model, data to Oct 2025, 95% intervals in brackets):
  - Runway 10/28 closure: −11.7% domestic flights [−18, −5]; operators reported about −7.5%.
  - Pakistan airspace closure: −9.2% international passengers [−16, −2].
  - Go First's collapse (2023): −6.0% domestic flights [−10, −2].
- **The holdout year showed both sides:**
  - Every model **under-forecast** the rebound after the runway reopened (Nov 2025 – May 2026; final model 3–9% too low in six of seven months).
  - They then **over-forecast** after Noida airport opened on 15 Jun 2026 (Jul – Oct 2026; 4–7% too high).
- **Passengers are growing faster than flights.**
  - Passengers per flight rose from 147 to 159 (domestic) and from 166 to 180 (international) between 2019 and the last 12 months.
  - Terminal and runway demand are drifting apart.

## 4. The next 14 months (Nov 2026 – Dec 2027)

- **Passengers: flat overall, with Noida showing in domestic.**
  - Domestic is 2–10% below a year earlier until Jun 2027, because every comparison month is before Noida opened.
  - From Jul 2027 (both years with Noida), domestic growth returns at 3–6%.
  - International grows about 5.5%.
- **Daily traffic:**
  - Passengers range from 205k a day (Jul 2027) to 236k (Feb and Nov 2027).
  - Movements range from about 1,290 to 1,390 a day.
- **The members agree on the direction:** next-12-month total passengers range from −2.0% (LightGBM) to +0.3% (UC).

![Final forecasts](figures/model_11_final_forecasts.png)

## 5. Capacity to FY2034-35

**Today.**
- 81% of 100M passengers a year; the busiest month (Feb 2026) at 91%, or 248,585 a day.
- Movements at 67% of 2,000 a day (busiest month 71%).
- Noida has eased the peak for now: the FY2026-27 estimate is 79.4M passengers, with the busiest month at 86%.

**Scenarios.**
- Annual growth paths from FY2027-28 to FY2034-35, 4,000 simulated paths each.
- Growth rates come from the UC model's trend, with and without the event effects.
- The assumptions were fixed before the results were computed.

| Scenario | Passenger growth a year (domestic / international) | Passengers FY2034-35, M (80% range) | Busiest month reaches capacity | 100M a year reached | Paths reaching 100M by FY2034-35 |
|---|---|---|---|---|---|
| Baseline (model trend) | 4.4% / 4.3% | 110 (77–157) | FY2031-32 | FY2032-33 | 63% |
| Recovery (shocks removed) | 6.3% / 5.6% | 123 (92–167) | FY2030-31 | FY2031-32 | 81% |
| Damped (growth fades) | Baseline, halving every 9 months | 84 (80–88) | not by FY2034-35 | not by FY2034-35 | 0% |
| Noida diversion (⅓ of domestic growth) | 4.2% / 5.6% | 111 (89–141) | FY2030-31 | FY2032-33 | 72% |
| Airspace normalises (from FY2027-28) | 6.3% / 5.6%, international +10.6% step | 127 (94–172) | FY2029-30 | FY2030-31 | 84% |

**What this means for capacity planning.**
1. **Watch the busiest month, not the annual total.**
   - The busiest month reaches the 100M-a-year rate one to two years before the annual total does.
   - In the growth scenarios that happens between FY2029-30 and FY2031-32, within about five years.
2. **Noida's relief is temporary.** The busiest month is back above 90% by FY2028-29 in every growth scenario, or FY2027-28 if the airspace reopens.
3. **The runway has more room, as long as aircraft keep getting bigger.**
   - Movements reach 80% of 2,000 a day between FY2031-32 and FY2033-34, and 2,000 by FY2034-35 in only 15–34% of paths.
   - If passengers per flight stopped rising (held at 163 instead of growing to 179–188), movements would be 10–16% higher. The busiest month would then hit 2,000 a day by FY2033-34 in the Recovery and Airspace scenarios.
4. **The growth assumption decides the answer, more than any model choice.**
   - If growth fades as it did after the post-COVID recovery, traffic levels off near 84M and capacity is never reached.
   - Ten years of shock-hit data pin trend growth down only to about ±2–4 points a year (one standard error), hence the wide ranges.

![Capacity scenarios](figures/model_12_capacity_scenarios.png)

## 6. What COVID cost (Objective 3)

**Method.**
- Models were fitted to Jan 2016 – Feb 2020 only and projected to Oct 2026 (1,000 simulated paths each): a "no-COVID" path.
- Jet Airways' 2019 collapse is kept as a permanent step, so the counterfactual removes COVID, not Jet.

| Model | Passengers lost Mar 2020 – Mar 2022, M (80% range) | Last 12 months as % of the no-COVID path | Gap trend Nov 2023 – Oct 2026, shocks removed, % a year (95% CI) |
|---|---|---|---|
| ETS, damped trend | 92 (75–112) | 96 | +5.9 (+4.4 to +7.5): catching up |
| SARIMA + Jet step | 105 (83–132) | 58 | −1.6 (−3.3 to 0.0): level loss |
| UC + Jet step | 106 (84–132) | 57 | −2.9 (−4.4 to −1.4): growth loss |
| ETS, undamped trend | 109 (88–132) | 50 | −5.3 (−6.6 to −3.9): growth loss |

- **The loss: 92–109M passengers in two years**, 64–77M domestic and 27–30M international.
  - Changing how Jet Airways is handled moves this by about 3M either way.
  - The EDA's simple estimate (95M) falls inside this range.
- **"Back on the old path?" depends on which old path.**
  - Traffic is at 96% of a path where growth slows down.
  - It is at 50–58% of paths that continue the 2016–18 boom.
  - The gap is domestic: international traffic is at or above its old path in three of the four models.
- **Mostly a level loss.**
  - Underlying growth since late 2023, with the 2025–26 shocks removed, is about 7–8% a year in every model, the same as 2016–19 (7.2%).
  - It counts as a growth loss only against the 2016–18 boom (10–14% a year). Four pre-COVID years of data cannot say whether that boom would have lasted.

![Counterfactual paths](figures/model_13_counterfactual_paths.png)

## 7. Freight (stretch goal)

- **Freight's COVID disruption was short.** Total freight was below 80% of 2019 only in Mar – Aug 2020, because cargo flights kept flying. A freight-specific design (F) leaves out just those six months. It modestly improved the UC and SARIMA models (MASE 0.594 → 0.580 and 0.654 → 0.595).
- **Final freight model:** `uc_F_mint`, the UC model on design F, reconciled. Its cross-validation MASE was 0.580, against 0.955 for seasonal naive.
  - It beats seasonal naive clearly only 1–3 months ahead.
  - Domestic freight is the hard series.
- **It failed the holdout year:** MASE 1.29 against 1.19 for seasonal naive; 10.5% average error.
  - Freight barely grew in 2025 (+2.7%), then ran 9–23% above a year earlier from Apr 2026, with international up 10–36%.
  - Every model under-forecast, by 7.5–14% in 11 of 12 months.
  - Its 80% intervals contained only 31% of the outcomes.
- **Next 12 months: total +8.0%, international +14.7%, domestic −5.1%.** The international forecast assumes the jump of Sep – Oct 2026 (+27% and +36% year on year) lasts. It is only two months old, so it is the main risk.
- **Freight capacity was not assessed:** no public cargo-capacity figure was found.

![Freight forecasts](figures/model_17_freight_forecasts.png)

## 8. Limits of this analysis

- **One holdout year.** Twelve correlated months from one origin, dominated by two events no model could know about. The cross-validation (19 origins) is the better guide to ranking. The live test (Section 9) adds more evidence each month.
- **The scenario ranges cover growth-rate uncertainty only.** New shocks (pandemics, airspace closures, airline failures) are not included, so the real uncertainty is larger.
- **Capacity figures are approximate public figures:** about 100M passengers a year after Phase 3A and about 2,000 movements a day. No official hourly declared capacity is published.
- **Assumptions:**
  - the Noida diversion share (one third of domestic growth);
  - the airspace reopening date (Apr 2027);
  - the busiest-month peak factor (1.076). With the more typical 1.088, thresholds are crossed 2–3 months earlier.
- **Still to confirm from official sources:**
  - the latest extension of the Pakistan airspace closure (NOTAM);
  - the Noida opening date;
  - Noida's phase-1 capacity.
- **Monthly data only.** Hourly peaks, which drive terminal and runway design, are not modelled.
- **No deep learning,** by course scope. LightGBM is the only machine-learning model.

## 9. The live test: the real check

The final forecasts were frozen on **3 Dec 2026**, before AAI published Nov 2026. Each file has a SHA-256 hash in a manifest, so anyone can check it was not changed:

| File | Content | Frozen |
|---|---|---|
| `data/processed/live_test_forecasts.csv` | 84 forecasts: passengers and movements, Nov 2026 – Dec 2027 (`combo_ols`) | 21:47 |
| `data/processed/live_test_freight.csv` | 42 forecasts: freight, Nov 2026 – Dec 2027 (`uc_F_mint`) | 22:17 |

As each AAI month is published:
1. Add the PDFs.
2. Run `python scripts/parse_aai.py`.
3. Run `python scripts/score_live_test.py`. It checks both hashes, then prints each month's error, MASE, MAPE and interval coverage.

## Where to find everything

| What | Where |
|---|---|
| Final monthly forecasts | `data/processed/forecasts_monthly.csv` (`model == "combo_ols"`), `data/processed/forecasts_freight_monthly.csv` (`model == "uc_F_mint"`) |
| Capacity scenarios | `data/processed/capacity_scenarios.csv` |
| COVID counterfactual | `data/processed/counterfactual.csv`, `counterfactual_summary.csv` |
| Event impacts | `data/processed/event_impacts.csv` |
| Cross-validation and holdout forecasts | `data/processed/cv_results*.csv`, `holdout_results*.csv` |
| Frozen model choices | `data/processed/model_selection.json`, `model_selection_freight.json` |
| Notebooks | `02_baselines_cv` (step 1), `04_component_model` (step 2), `05_challengers` (step 3), `06_evaluation` (step 4), `03_covid_counterfactual` (step 5), `07_forecasts_capacity` (step 6), `08_freight` (stretch goal) |
| Charts | `reports/figures/model_01` – `model_17` |
