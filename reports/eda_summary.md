# IGI Airport: EDA Summary

Full analysis, code and charts: [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb). Figures: `reports/figures/eda_*.png`.
Data: AAI Traffic News, Jan 2016 to Oct 2026 (130 months). Sources are listed in [`data/README.md`](../data/README.md).

## Headline numbers

| | 2016 | 2019 | 2020 | 2023 | 2024 | 2025 | Last 12 mo (to Oct 2026) |
|---|---|---|---|---|---|---|---|
| Passengers (M) | 55.6 | 68.5 | 28.5 | 72.2 | 77.8 | 78.1 | 80.6 |
| Domestic (M) | 40.5 | 49.8 | 22.6 | 53.7 | 56.6 | 56.5 | 58.7 |
| International (M) | 15.1 | 18.7 | 5.9 | 18.5 | 21.2 | 21.6 | 21.9 |
| Aircraft movements (k) | 387 | 451 | 239 | 440 | 463 | 467 | — |
| Freight (k tonnes) | 833 | 999 | 729 | 951 | 1,105 | 1,135 | — |

Passenger CAGR: **7.2%/yr (2016–19)**, **2.2%/yr (2019–25)**, **4.0%/yr (2023–25)**. FY2025-26 was **−0.7%**.

## Proof that this is time-series data (notebook Section 2)

| Property | Test(s) | Result (pre- and post-COVID windows, all 9 series) |
|---|---|---|
| Regular, ordered time index | Index checks | 130 months, monthly frequency, sorted, no gaps or duplicates |
| Serial dependence | Ljung–Box, runs test, permutation test (10,000 shuffles), Breusch–Godfrey | H0 rejected in **18/18** for each test; lag-1 r = 0.67–0.89 |
| Trend | Seasonal Mann–Kendall | **17/18** (pre-COVID international freight borderline, p = 0.055) |
| Seasonality | Kruskal–Wallis on detrended values by month | **11/18**: all passenger series except pre-COVID domestic; freight is weak |
| Order helps prediction | One-step naive vs i.i.d. forecast | Error **34–73% lower** when order is used |

Overall, **100 of 108 tests reject "no time dependence"**, all run in COVID-free windows. See `reports/figures/eda_00_time_series_proof.png`.

## Ten findings

1. **The data is clean, final and externally validated.** No gaps; domestic + international = total exactly; AAI essentially never revises passenger figures. Our totals match figures published by GMR/DIAL, India Ratings and the press within 0.2% (e.g. Apr 2025 to the passenger, FY26 78.7M, H1 FY27 38.5M).
2. **Growth stalled in 2025, because of supply shocks rather than weaker demand.** CY2025 was +0.4% and FY2025-26 was −0.7%. The causes were the Pakistan airspace closure, Operation Sindoor, Air India's post-AI171 widebody cuts, runway 10/28 and T2 closures (Apr–Oct 2025) and the IndiGo crew-rules meltdown. Traffic recovered once the runway reopened: H1 FY27 was +5%. Model these as event dummies; a damped trend alone would mistake them for a permanent slowdown.
3. **Passengers are growing faster than flights.** Passengers per movement went from 147 to 159 (domestic) and 166 to 180 (international) between 2019 and the last 12 months, while movements grew only 0.6% a year from 2019 to 2025. Terminal and runway demand diverge.
4. **Seasonality looked stronger after COVID.** Domestic seasonal amplitude went from about 6 to 16 index points (F_S 0.39 → 0.63). Peaks: Nov–Feb (Feb ≈ 109). Troughs: Jul–Sep (≈ 93).
   *Qualified in modelling step 2:* a component model whose trend level can move estimates the seasonal pattern as nearly constant from 2016 to 2024. The apparent change was mostly the 2022–23 recovery and the 2025 shocks, which a ratio-to-moving-average measure counts as seasonality. See `notebooks/04_component_model.ipynb`.
5. **d = 1, D = 1.** Δ1Δ12 log is stationary for every series in both windows. ACF/PACF point to low-order SARIMA; the airline model is the baseline.
6. **COVID is a break, and the post-COVID regime is different.** Chow p < 0.001 even with the COVID months removed. Bai–Perron finds 4 breaks, all inside COVID: Apr 2020, Oct 2020, May 2021, Nov 2021. Nov 2021 to today is one regime.
7. **Recovery to 2019 levels:** domestic May 2022, total Feb 2023, international Jun 2023. International freight barely paused and is now 133% of its 2019 level.
8. **Naive counterfactual:** about 95M passengers lost (Mar 2020 to Mar 2022), with traffic still at 73% of the old trend path. This is an upper bound; the formal model comes next.
   *Qualified in modelling step 5:* it is not an upper bound. The four model-based counterfactuals give 92–109M, because they treat the 2019 Jet Airways drop as a one-off step rather than slower growth. How far traffic is below the old path depends on the trend assumed: 50–96% of it in the last 12 months. See `notebooks/03_covid_counterfactual.ipynb`.
9. **Exogenous drivers are weak at monthly resolution.** Together they explain 3–8% of remainder variance.
   - Diwali: the Diwali month is quieter and the next month busier (Nov/Oct +8.3% vs −0.5%).
   - Fog: cuts domestic flights in Dec–Jan (ρ = −0.54, p = 0.02), but only by a small amount.
   - Eid, rain, fuel: no reliable effect.
10. **Five non-COVID anomalies, four explained** (details and sources: [`context_research.md`](context_research.md)):
    - Apr 2018, passengers +5.6%: national low-fare boom (India domestic +26% YoY that month); no IGI-specific event.
    - Jun 2023, domestic movements −3.6%: Go First stopped flying (3 May 2023).
    - Apr 2025, international passengers +4.6%: no event found; most likely a trend-smoothing artefact of the later 2025 disruptions.
    - May 2025, domestic passengers −5.7%: Operation Sindoor airport closures (7–15 May 2025).
    - Aug 2025, domestic movements −5.5%: runway 10/28 closed for a CAT-III upgrade (15 Jun–25 Oct 2025, ~114 daily flights cut).

## What this means for modelling
Full plan: [`modelling_plan.md`](modelling_plan.md). Modelling results: [`modelling_findings.md`](modelling_findings.md).


- Model **log passengers per day**; multiply back by days in the month.
- Compare **post-COVID-only training** (55 months) with **full sample plus COVID dummies**.
- **SARIMA** d = 1, D = 1, low orders · **ETS** damped · **Prophet** with a Diwali holiday and changepoints at the breaks above.
- **Event dummies** (from the verified calendar, `data/raw/events_calendar.csv`): pulses `ev_go_first`, `ev_op_sindoor`, `ev_ai_widebody_cuts`, `ev_runway_1028`, `ev_indigo_fdtl`; steps `ev_pak_airspace`, `ev_noida_open`. `ev_jet_airways` only in the pre-COVID counterfactual.
- **XGBoost**: lags 1–3 and 12, month, regime, `diwali_month`, event dummies; rolling-origin CV only. No deep learning (out of scope).
- **Counterfactual**: train on Jan 2016 to Feb 2020, with `ev_jet_airways` to handle the 2019 slump.
- **Capacity**: forecast passengers *and* movements against ~100 MPPA and ~2,000 movements/day. Scenarios: recovery trend, damped trend, and Noida diverting domestic growth.

Model-ready features: `data/processed/igi_model_ready.csv` (144 rows to Dec 2027, 61 columns: targets, per-day targets, weather, fog, holidays, Diwali windows, COVID dummies, event dummies, fuel/FX, regime, provisional flag).

## Context questions, resolved
Full write-up and sources: [`context_research.md`](context_research.md). Timeline figure: `reports/figures/eda_14_event_timeline.png`.

| Question | Answer |
|---|---|
| What caused the anomalies? | 4 of 5 explained (finding 10). The fifth (Apr 2025 international) is most likely a smoothing artefact |
| What is IGI's capacity? | **~100 MPPA** after Phase 3A (T1 = 40 MPPA). 4 runways since Jul 2023; officials cite up to **~2,000 movements/day**. Utilisation over the last 12 months: **81% of passenger capacity, 67% of movements** (1,342/day). No official hourly declared capacity is published |
| Why did growth stall in 2025–26? | A cluster of supply shocks in Apr–Dec 2025 (finding 2), on top of an industry-wide slowdown (ICRA: FY26 slowest since COVID). **Not capacity**: IGI still had ~20% terminal headroom. Recovery since Nov 2025; H1 FY27 +5%. New risk: Noida airport (opened 15 Jun 2026) |

Still unverified: the latest extension of the Pakistan airspace closure (check the NOTAM) and an official source for the Noida opening date.
