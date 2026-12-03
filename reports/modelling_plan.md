# IGI Airport: Modelling Plan (time-series workstream)

This plan turns the EDA ([`eda_summary.md`](eda_summary.md)) and the context research ([`context_research.md`](context_research.md)) into a modelling programme. It covers Objectives 3–6 of the problem statement:
- the COVID counterfactual;
- the model comparison;
- hierarchical reconciliation;
- capacity scenarios.

All inputs already exist in `data/processed/igi_model_ready.csv` (144 rows to Dec 2027, 61 columns).

---

## 1. What we forecast

| Target | Series | Why | Priority |
|---|---|---|---|
| Passengers | domestic, international, total | Terminal demand vs ~100 MPPA | **Primary** |
| Aircraft movements | domestic, international, total | Runway demand vs ~2,000/day | **Primary** |
| Freight (tonnes) | domestic, international, total | Same pipeline, little extra effort | Stretch *(done: notebook 08)* |

- **Modelled quantity:** `y = log(value per day)`.
  - Per day removes the 28/30/31-day effect.
  - Log makes seasonality additive and stabilises variance.
  - Back-transform: `exp(forecast) × days_in_month`. Report the median (plain `exp`) as the point forecast. Use the bias-adjusted mean (`exp(μ + σ²/2)`) only when summing months into annual totals.
- **Two horizons:**
  - **Operational, monthly:** Nov 2026 – Dec 2027 (14 months), with prediction intervals.
  - **Strategic, annual:** FY2027-28 to FY2034-35, as scenarios rather than point forecasts. Month-level detail is meaningless that far out.

## 2. The core idea: one model built from five components

```
log(pax/day)  =  Trend  +  Seasonality  +  Calendar  +  Events  +  Short-term dynamics  +  noise
```

| Component | What it captures | Data | How it is represented |
|---|---|---|---|
| **Trend** | Long-run growth, the post-COVID level, the 2025 stall | — | Stochastic local linear trend (UC model); damped trend (ETS); piecewise linear with changepoints (Prophet) |
| **Seasonality** | Feb peak, Jul–Sep monsoon trough | `month` | Stochastic trigonometric seasonal (can evolve, which handles the post-COVID change); fixed Fourier terms (Prophet); D = 1 (SARIMA) |
| **Calendar** | Festivals that move between months | `diwali_pre10`, `diwali_post10`; `eid_month`, `holi_month` tested once | Regression terms |
| **Events** | One-off shocks, verified with two sources each | `ev_go_first`, `ev_op_sindoor`, `ev_ai_widebody_cuts`, `ev_runway_1028`, `ev_indigo_fdtl` (pulses); `ev_pak_airspace`, `ev_noida_open` (steps); `ev_jet_airways` (pre-COVID only) | Regression terms |
| **Short-term dynamics** | Momentum left after the above (a good month tends to follow a good month) | — | AR(1) irregular (UC); ARMA errors (SARIMAX); lags (ML models) |

**Weather:** fog hours (`fog_hours_adj`) are tested **once**, as an extra regressor for domestic movements. The EDA effect is small (about −0.3% per 100 fog hours). For the future, fog has to be filled with its monthly average, so it can only help forecasts if it improves the fit. Keep it only if it lowers cross-validated error **and** its coefficient is significant. Expect to drop it.

**What we get beyond forecasts:** the UC model reports each component separately. This produces:
- a component chart (trend, seasonal, calendar, event and irregular, stacked over time);
- an **event-impact table** (% effect and 95% CI for each event).

That table can be checked externally. Operators said runway 10/28 cost about 114 of ~1,500 daily flights (about −7.5%). Our `ev_runway_1028` estimate on movements should be about the same.

## 3. Handling COVID and the changed seasonality

The EDA showed that the post-COVID regime is statistically different from the pre-COVID one (Chow F = 6.6), and that domestic seasonality is stronger. Three training designs are compared, and cross-validation decides:

| Design | Training data | COVID handling | Models |
|---|---|---|---|
| **A. Post-COVID only** | Apr 2022 onwards (55 months) | Excluded | All |
| **B. Full sample, COVID as missing** | Jan 2016 onwards | Mar 2020 – Mar 2022 set to `NaN`. The Kalman filter skips them, and the stochastic trend and seasonality evolve across the gap | UC, SARIMAX (state-space models handle missing values natively), Prophet |
| **C. Full sample with intervention dummies** | Jan 2016 onwards | `covid_*` dummies | SARIMAX, ML |

Expectation: A or B wins. B uses four extra years of seasonal information without assuming the old pattern still applies.

## 4. Models

| Tier | Model | Specification | Role |
|---|---|---|---|
| 0 | **Seasonal naive** | Same month last year | Floor: a model that cannot beat it is dropped |
| 0 | **ETS** | `ETSModel(error="add", trend="add", damped_trend=True, seasonal="add", m=12)` on `y` | Baseline, no regressors |
| 0 | **SARIMA airline** | (0,1,1)(0,1,1)₁₂ on `y` | Baseline from the EDA |
| 1 | **Unobserved Components (main model)** | Local linear trend + stochastic trigonometric seasonal + AR(1) + calendar and event regressors | Main model; gives the component breakdown |
| 1 | **SARIMAX** | (p,1,q)(P,1,Q)₁₂ with p, q ≤ 2 and P, Q ≤ 1, chosen by AICc on the selection window, plus the same regressors | Statistical challenger |
| 1 | **Prophet** | Piecewise-linear trend; yearly seasonality with Fourier order 5; calendar and event dummies as extra regressors | Component cross-check |
| 2 | **VAR** | Monthly change `Δ1 y` of domestic and international, with month dummies as exogenous terms; lag order by AIC; post-COVID data | Documented test only (the EDA found no consistent Granger causality) |
| 3 | **LightGBM, global, direct** | One model per horizon h = 1–12, pooled across all 6 passenger and movement series (series id as a feature). Target: log change from the forecast origin, `y(t+h) − y(t)`. Features: last 3 monthly changes, target month, regime flag, calendar and events at t+h | ML challenger. Trees cannot extrapolate a level, so the target is a change. YoY changes are avoided because for 2022 months they compare against COVID months |
| 3 | **Hybrid** | UC (or SARIMAX) + LightGBM fitted on its residuals | Tests whether ML finds structure the statistical model misses |
| 4 | **Combination** | Equal-weight mean of the top 3 by CV error (in log space) | Usually beats each member; the likely final model |

Why the ML models are pooled: one series has only about 43–55 post-COVID rows. To get more data:
- pool the six series;
- add the pre-COVID rows (2016 – Feb 2020) with the regime flag;
- drop any row whose lags or target fall inside Mar 2020 – Mar 2022.

That gives roughly 400–500 rows per horizon (fewer for longer horizons), which is still small, so regularise strongly (shallow trees, `min_data_in_leaf` ≥ 10, few boosting rounds).

**No deep learning.** LSTM and other neural networks are out of scope: the course has not covered them yet, and with about 55 post-COVID months per series they would be unlikely to win anyway. The ML part of the framework is LightGBM (gradient-boosted trees) only.

**Libraries.** Installed: statsmodels 0.15, LightGBM, XGBoost, scikit-learn. **To install:** Prophet only. If Prophet will not install on Python 3.13, drop it; the UC model covers the same components. To avoid extra dependencies:
- auto-ARIMA is a small grid search in statsmodels (no pmdarima);
- MinT reconciliation is about 10 lines of linear algebra (no hierarchicalforecast).

## 5. Evaluation design

### 5.1 Data split
```
Apr 2022 ─────────── Oct 2025 │ Nov 2025 ─── Oct 2026 │ Nov 2026 →
   model selection (rolling CV) │  holdout, scored ONCE  │  live test
```
- **Rolling-origin CV** (expanding window) for model selection and tuning.
  - First training window: Apr 2022 – Mar 2024 (24 months).
  - Origins: Mar 2024 … Sep 2025, giving 19 origins for h = 1 and 8 for h = 12.
  - Design B models also use pre-2020 data in each fold.
- **Holdout** Nov 2025 – Oct 2026. This is touched once, after every modelling choice is frozen. It contains the IndiGo disruption and the Noida opening, which no training fold has seen.
- **Live test.** Save the final forecasts with today's date **before AAI publishes the Nov 2026 figures**, and score them when they appear. Nov 2026 has Diwali on 8 Nov, the case the EDA flagged as the natural test of the Diwali effect.

### 5.2 Ex-ante vs ex-post
Event dummies are known only after the fact, so using them in the test period flatters accuracy.
- **Ex-ante (headline):** only what was known at the origin. A pulse event still running at the origin is left out of the model (the stochastic level absorbs it until it ends). A pulse that has ended is set to 0 in the future. Step dummies already in force are carried forward. *(Revised in step 2: the first version set running pulses to 0, which made the model forecast an instant rebound in the middle of a closure.)*
- **Ex-post (secondary):** actual dummies are used. This measures how well the structure explains the data, not how well it forecasts.

Inside each fold, a dummy that is constant in the training window (e.g. `ev_pak_airspace` before Apr 2025) is dropped automatically.

### 5.3 Metrics
| Metric | Purpose |
|---|---|
| **MASE** (scaled by the training window's seasonal-naive error, m = 12, using only post-COVID month pairs) | **Primary**: comparable across series of different size |
| RMSSE | Penalises large misses (capacity planning cares about these) |
| MAPE | Easy to communicate to non-technical readers |
| 80% / 95% PI coverage + Winkler score | Are the intervals honest? |

Errors are reported by horizon (h = 1, 3, 6, 12) and by series.

### 5.4 Selection rules (fixed now, before seeing results)
1. Rank by mean ex-ante MASE over h = 1–12 and the 6 passenger and movement series.
2. Drop any model that does not beat seasonal naive.
3. Compare the top models pairwise with the **Diebold–Mariano test, Harvey–Leybourne–Newbold small-sample correction**. If the difference is not significant at 5%, prefer the simpler model.
4. Residual checks on the chosen models: Ljung–Box (no leftover autocorrelation), Jarque–Bera, and PI coverage.

## 6. Objective 3: COVID counterfactual

"How many passengers did COVID cost IGI, and has traffic returned to its old path?"
- **Train** on Jan 2016 – Feb 2020 with `ev_jet_airways`. Models: SARIMA airline, ETS (damped and undamped), UC.
- **Forecast** Mar 2020 – Oct 2026 and simulate 1,000 sample paths per model.
- **Outputs:**
  - Distribution of lost passengers over Mar 2020 – Mar 2022 (median and 80/95% range). The naive estimate of 95M is the upper bound. *(Step 5: it is not; the models give 92–109M.)*
  - The ratio actual / counterfactual over time.
  - **Level loss vs growth loss:** is post-COVID growth back to the pre-COVID rate (a one-off level loss), or slower (lasting scarring)?
- **Sensitivity:**
  - training end Mar 2019 (before Jet Airways collapsed);
  - with and without the Jet step;
  - damped vs undamped trend.
- The trend assumption dominates this answer, so report a range across models, not a single number.

## 7. Hierarchical reconciliation and combination

- Hierarchy (separately for passengers and for movements): **total = domestic + international**.
- Base forecasts for all 3 nodes come from the chosen model. Then compare bottom-up, OLS, WLS (structural) and **MinT with shrinkage** (covariance from in-sample one-step residuals).
- Reconcile in **levels**, not logs, because the identity is additive in levels.
- Pick the reconciliation method by CV MASE. *(Changed in step 4: the plan said holdout MASE, but that would use the holdout for a decision and then report the same holdout as an unbiased test.)* Reconciled forecasts are guaranteed to add up, so domestic + international = total exactly, which the dashboard and report need.
- Intervals: reconcile simulated sample paths, so the totals' intervals stay consistent.

## 8. Capacity scenarios

**Where IGI stands:** 80.6M passengers in the last 12 months, against ~100 MPPA. That is 81% for the year, but **about 91% in the busiest month** (Feb 2026: 248,585 passengers/day vs 273,973/day capacity). The peak will bind years before the annual average does.

**Why scenarios are needed:** the year IGI reaches 100M depends entirely on the growth rate.

| Annual growth | Reaches 90M in | Reaches 100M in |
|---|---|---|
| 2.2% (2019–25 average) | ~5 years | ~10 years |
| 4.0% (2023–25 average) | ~3 years | ~5.5 years |
| 5.0% (H1 FY27 rate) | ~2.3 years | ~4.4 years |

**Scenarios** (annual, FY2027-28 to FY2034-35):

| Scenario | Trend assumption |
|---|---|
| Baseline *(added in step 6)* | The trend of `uc_B` itself, without event dummies: what the forecasting model extrapolates |
| Recovery | Event-adjusted UC trend growth (the 2025 shocks removed) |
| Damped | ETS damped trend: growth fades. *(Step 6: one φ for all series, from total passengers, because two of the four bottom-level estimates sit on the bounds of the allowed range; applied to the Baseline growth)* |
| Noida diversion | Recovery, minus a share of domestic growth diverted to Noida. The size is a stated assumption (the Noida phase-1 capacity figure still needs an official source). *(Step 6: one third of domestic growth)* |
| Airspace normalises | Recovery with `ev_pak_airspace` switched off (international upside). *(Step 6: from FY2027-28)* |

For each scenario, report the **year in which annual traffic and peak-month traffic cross 80%, 90% and 100% of 100 MPPA**, with uncertainty bands.

**Runway side:** passengers per movement (rolling 12 months) rose from 152 in 2019 to a peak of about 168 in 2024–25, most of it during 2023, and has eased to 164 since. International went 166 → 188 → 180; domestic 147 → 162 → 159. The ratio has stopped rising, so do not extrapolate the 2023 jump. Forecast movements in two ways:
- directly, as their own series;
- as passengers ÷ projected passengers per movement.

Compare both against ~2,000 movements/day (currently 1,342/day, 67%).

## 9. Deliverables and file layout

**Shared code: `scripts/ts_lib.py`**
- loading and target transform / back-transform;
- rolling-origin CV harness;
- metrics (MASE, RMSSE, Winkler), Diebold–Mariano-HLN;
- MinT reconciliation;
- regressor builder for ex-ante / ex-post.

**Notebooks**
| Notebook | Content |
|---|---|
| `02_baselines_cv.ipynb` | CV harness, seasonal naive, ETS, airline; baseline leaderboard |
| `03_covid_counterfactual.ipynb` | Objective 3 (independent of the others; uses only pre-2020 data) |
| `04_component_model.ipynb` | UC model (designs A and B), Prophet; component chart, event-impact table, fog test |
| `05_challengers.ipynb` | SARIMAX, VAR, LightGBM (global direct), hybrid |
| `06_evaluation.ipynb` | Leaderboard, DM tests, combination, reconciliation, holdout (scored once) |
| `07_forecasts_capacity.ipynb` | Final refit on all data, forecasts to Dec 2027, annual scenarios, capacity crossing years, live-test file |
| `08_freight.ipynb` | Stretch goal: the same pipeline (CV, freeze, holdout once, final forecasts, live test) for the three freight series |

**Outputs for the rest of the team** (columns fixed so the dashboard and report can be built in parallel)
| File | Columns |
|---|---|
| `data/processed/forecasts_monthly.csv` | `date, series, model, median, mean, lo80, hi80, lo95, hi95, reconciled` (`median` added in step 6: it is the point forecast; `mean` is for annual sums) |
| `data/processed/cv_results.csv` | `origin, horizon, date, series, model, design, mode (ex_ante/ex_post), actual, forecast, lo80, hi80, lo95, hi95` |
| `data/processed/event_impacts.csv` | `event, series, effect_pct, ci_low, ci_high, p, estimated_through` |
| `data/processed/counterfactual.csv` | `date, series, model, actual, cf_median, cf_lo95, cf_hi95` |
| `data/processed/capacity_scenarios.csv` | `fy, scenario, series, value, lo80, hi80, utilisation_pct` |
| `data/processed/forecasts_freight_monthly.csv` | Same columns as `forecasts_monthly.csv`, for freight (final model `uc_F_mint`) |
| `reports/figures/model_*.png` | Charts in the same style as the EDA |

## 10. Order of work and checkpoints

| Step | Work | Checkpoint (done when…) |
|---|---|---|
| 1 | `ts_lib.py` + baselines | **Done.** Harness checks pass (no leakage, seasonal-naive identity, metric and DM sanity); baseline leaderboard in `notebooks/02_baselines_cv.ipynb` |
| 2 | Component model (UC) + Prophet | **Done.** Design B chosen; event-impact table in `data/processed/event_impacts.csv`; runway estimate consistent with −7.5% (`notebooks/04_component_model.ipynb`) |
| 3 | Challengers (SARIMAX, VAR, LightGBM, hybrid) | **Done.** Every model has the same CV output format; `uc_B` still best; combination members pre-registered (`notebooks/05_challengers.ipynb`) |
| 4 | Evaluation | **Done.** Combination and OLS reconciliation chosen on the CV and frozen in `data/processed/model_selection.json`; holdout scored **once** (`notebooks/06_evaluation.ipynb`) |
| 5 | Counterfactual | **Done.** Lost passengers 92–109M (Mar 2020 – Mar 2022, four models); level-vs-growth answered with the trend assumption made explicit; `data/processed/counterfactual.csv` and `counterfactual_summary.csv` (`notebooks/03_covid_counterfactual.ipynb`) |
| 6 | Final forecasts + capacity | **Done.** Forecasts to Dec 2027 in `data/processed/forecasts_monthly.csv`; live-test file frozen on 3 Dec 2026 with a SHA-256 manifest, before AAI's Nov 2026 release; five capacity scenarios in `data/processed/capacity_scenarios.csv` (`notebooks/07_forecasts_capacity.ipynb`) |
| Stretch | Freight | **Done.** Final model `uc_F_mint` frozen in `data/processed/model_selection_freight.json`; holdout scored **once**; freight live test frozen on 3 Dec 2026 (`notebooks/08_freight.ipynb`) |

### Progress log
**Step 1 (baselines), done.** Leaderboard, MASE averaged over 6 series × 12 horizons:

| Model | MASE |
|---|---|
| `airline_B` (design B) | 0.75 |
| ETS damped | 0.78 |
| Seasonal naive | 0.90 |
| `airline_A` (design A) | 0.99 |

What it showed:
- **Design B beats design A** for the airline model at every horizon (significant at 12 months, p = 0.001). Step 2 therefore uses design B as the default.
- **ETS intervals are far too narrow** (80% interval covers 34%), because it overfits. Only its point forecasts are usable.
- **The Apr–Oct 2025 shocks cause 61% of the error** and contaminate forecasts made after them.
- **The bar for step 2:** beat MASE 0.75 overall and seasonal naive at 9–12 months, with honest intervals.
- **Caveat:** the MASE scale is inflated at early origins by the 2022–23 recovery. Use MASE to rank models and MAPE for absolute size.

**Step 2 (component model), done.** The selected model is **`uc_B`**: UC with a random-walk level, fixed slope and stochastic trigonometric seasonal, design B, no regressors. Its MASE is **0.71**, the best so far, ahead of `airline_B` (0.75, difference not significant), with honest intervals (82% / 94%).

Decisions:
- **Design B over A** (significant at 12 months).
- **Fixed slope over stochastic slope** (0.71 vs 0.80).
- **AR(1) dropped:** its variance goes to about 0.
- **Prophet dropped** (0.98 for design B, 2.07 for design A; 80% intervals cover only 40%).
- **No regressor enters the forecasting model:**
  - Events + Diwali score 0.78 ex-ante and 0.77 ex-post, worse than without them, because the 2025 shocks overlapped.
  - Diwali, Eid and fog each change MASE by 0.02 or less, with no significant coefficient.
  - Holi always falls in March, so it cannot be separated from seasonality.
- **Event impacts** (data to Oct 2025): runway 10/28 −11.7% domestic flights [−18, −5] and −8.0% total flights [−17, +2] (operators: −7.5%); Go First −6.0% domestic flights; Pakistan airspace −9.2% international passengers.
- **Seasonality:** the seasonal pattern is estimated as nearly constant across 2016–2024. The EDA's apparent post-COVID change was mostly recovery growth and the 2025 shocks.
- **Pre-registered for the holdout:** `uc_B` is the selected component model. `uc_B_events` is scored alongside it as a declared secondary comparison, to test whether event dummies help once the shocks are over. That result cannot change the selection.
- **Bar for step 3:** MASE 0.71.

**Step 3 (challengers), done.** No deep learning (out of scope). No challenger beats `uc_B`:

| Model | MASE | 80% / 95% PI coverage | vs `uc_B` |
|---|---|---|---|
| `uc_B` (step 2) | **0.71** | 82 / 94 | — |
| `lgbm`: LightGBM, global, direct | 0.74 | 92 / 99 | not significant |
| `airline_B` (step 1) | 0.75 | 82 / 94 | not significant |
| `sarima_auto_B`: orders by AICc | 0.75 | 82 / 94 | not significant |
| `hybrid_uc_lgbm`: `uc_B` + LightGBM on its errors | 0.80 | 79 / 91 | not significant |
| `var` | 0.97 | 65 / 84 | worse at every horizon |
| `airline_C`: COVID dummies | 1.04 | 100 / 100 | worse than seasonal naive |

What it showed:
- **Auto-SARIMA = airline model.** AICc mostly picks (0,1,0)(0,1,1)₁₂; no accuracy gain.
- **Design C fails:** four COVID dummies leave the COVID swings in the errors (residual sd 25% vs 3.2% per month). Design B confirmed.
- **VAR:** the segments share shocks (residual correlation 0.33–0.35) but do not lead each other (only domestic → international passengers is borderline, p = 0.049). Changed from the plan: pre-COVID months were added with a regime shift, because post-COVID data alone was too short to estimate it.
- **LightGBM is the strongest challenger.** It is worse at 1–3 months but better at 12 months (0.93 vs 1.05) and during the 2025 shocks. Its errors are the least like `uc_B`'s (correlation 0.82; airline 0.97). Its intervals are too wide beyond about 8 months. No event features (step-2 result, and too few rows per event).
- **The residual hybrid does not help.** It learned "add 1–3%" from 2023–24 errors just before the 2025 shocks. Changed during the step: it learns only from post-COVID errors, because pre-COVID errors at long horizons all came from 2019, the Jet Airways collapse. The "hybrid statistical + ML" of the title is therefore delivered by the **combination** in step 4.
- **Pre-registered for step 4:** combination members = top 3 by CV MASE: `uc_B`, `lgbm`, `airline_B`. Then reconciliation; holdout scored once.

**Step 4 (evaluation), done.** Final model: **`combo_ols`**, the equal-weight combination (in log space) of `uc_B`, `lgbm` and `airline_B`, reconciled with OLS so that domestic + international = total. It was frozen before the holdout was computed.

| Model | CV MASE | Holdout MASE | Holdout MAPE % | Holdout 80% / 95% coverage |
|---|---|---|---|---|
| `airline_B` | 0.750 | **0.668** | 4.1 | 94 / 94 |
| `uc_B` | 0.714 | 0.749 | 4.6 | 94 / 94 |
| **`combo_ols` (final)** | **0.692** | 0.768 | 4.7 | 94 / 94 |
| Seasonal naive | 0.904 | 0.833 | 4.9 | 89 / 94 |
| `lgbm` | 0.744 | 0.969 | 5.8 | 82 / 97 |
| `uc_B_events` | 0.776 | 1.324 | 8.6 | 56 / 81 |

What it showed:
- **CV:** the combination is the best model (0.695 vs 0.714), mostly from 6–12 months ahead; no difference among the top models is significant. The reconciliation methods are within 0.004 of each other; OLS is chosen.
- **Residuals:** no leftover autocorrelation (Ljung–Box rejects 1 of 24). There are heavy tails after COVID (Jarque–Bera rejects 7 of 24), from the 2025 shocks.
- **Holdout:** the final model beats seasonal naive and has an error of about 4.7% over the year, but `airline_B` and `uc_B` did better. LightGBM (0.97) pulled the combination down. With a single origin this is weak evidence, so the frozen choice stands.
- **The holdout year:** all models under-forecast the rebound after the runway reopened (Nov 2025 – May 2026), then over-forecast after Noida opened (Jul – Oct 2026).
- **Event model:** best 1–3 months ahead (it expected the rebound), worst 9–12 months ahead. Event knowledge helps just after a shock ends.
- **Next:** step 6 (final forecasts and the live-test file) is time-critical: the file must be saved before AAI publishes the Nov 2026 figures. Step 5 (counterfactual) can run any time.

**Step 6 (final forecasts and capacity), done.** The frozen final model (`combo_ols`) was refitted on all data to Oct 2026 and forecasts Nov 2026 – Dec 2027. `lgbm` covers only 1–12 months, so Nov–Dec 2027 combine the other two members (a step of 0.6% or less).

- **Next 12 months:** about flat. Total passengers are −0.4% against the last 12 months (80.6M) and movements +0.5%. Domestic passengers are −2.6% (Noida: each month until Jun 2027 is compared with a pre-Noida month) and international +5.5%.
- **Live test:** 84 forecasts frozen on 3 Dec 2026 at 21:47 in `live_test_forecasts.csv` (SHA-256 in `live_test_manifest.json`). Score each new AAI month with `scripts/score_live_test.py`.
- **Capacity today:** 81% of 100M a year, 91% in the busiest month (Feb 2026); movements 67% of 2,000 a day. With Noida, the FY2026-27 estimate is 79.4M and its busiest month falls to 86%.

| Scenario | Passenger growth (dom / intl) | Passengers FY2034-35, M (80% range) | Busiest month reaches capacity | 100M a year reached | Paths reaching 100M by FY2034-35 |
|---|---|---|---|---|---|
| Baseline (`uc_B` trend) | 4.4% / 4.3% | 110 (77–157) | FY2031-32 | FY2032-33 | 63% |
| Recovery (event-adjusted) | 6.3% / 5.6% | 123 (92–167) | FY2030-31 | FY2031-32 | 81% |
| Damped (φ = 0.927 a month) | fading | 84 (80–88) | not by FY2034-35 | not by FY2034-35 | 0% |
| Noida diversion (⅓ of domestic growth) | 4.2% / 5.6% | 111 (89–141) | FY2030-31 | FY2032-33 | 72% |
| Airspace normalises (from FY2027-28) | 6.3% / 5.6% + 10.6% step | 127 (94–172) | FY2029-30 | FY2030-31 | 84% |

What it showed:
- **The terminal fills before the runway.** The busiest month reaches the 100 MPPA rate one to two years before the annual total. Movements reach 80% of 2,000 a day around FY2031-32 to FY2033-34 and 2,000 by FY2034-35 in only 15–34% of paths.
- **Aircraft size matters for the runway.** The direct movement forecasts let passengers per movement rise from 163 to 179–188. Holding it at 163 gives 10–16% more movements, and the busiest month reaching 2,000 a day by FY2033-34 in Recovery and Airspace.
- **The growth assumption decides the answer.** If growth fades (Damped), traffic levels off near 84M. Growth-rate uncertainty alone gives wide ranges, and new shocks are not included.
- **Changes from the plan:**
  - a Baseline scenario was added;
  - Damped uses one φ for all series, because two per-series estimates sat on the bounds;
  - `forecasts_monthly.csv` gained a `median` column, since the point forecast is the median.
- **Next:** step 5 (COVID counterfactual) is the last modelling step.

**Step 5 (COVID counterfactual), done.** Models were fitted to Jan 2016 – Feb 2020 only and simulated (1,000 paths each) to Oct 2026. Jet Airways is a step that stays in force: the counterfactual removes COVID, not Jet's collapse.

| Main model | Lost Mar 2020 – Mar 2022, M (80% range) | Last 12 months as % of the old path | Old path growth 2023–26 | Gap trend excl. events, %/yr (95% CI) |
|---|---|---|---|---|
| ETS damped | 92 (75–112) | 96 | 1.2% | +5.9 (+4.4 to +7.5): catching up |
| SARIMA airline + Jet step | 106 (83–132) | 58 | 9.8% | −1.6 (−3.3 to 0.0): level loss |
| UC + Jet step | 106 (84–132) | 57 | 10.8% | −2.9 (−4.4 to −1.4): growth loss |
| ETS undamped | 109 (88–132) | 50 | 13.5% | −5.3 (−6.6 to −3.9): growth loss |

What it showed:
- **COVID cost about 92–109M passengers** in Mar 2020 – Mar 2022, 1.3–1.6 years of 2019 traffic; domestic 64–77M, international 27–30M.
  - This is robust to the Jet handling (±3M).
  - Training only to Mar 2019 gives 68–96M.
  - The EDA's naive 95M is inside this range, not an upper bound.
- **"Back on the old path?" depends on the old path.** Traffic is at 96% of a damped path and at 50–58% of paths that continue the 2016–18 boom. The gap is domestic: international is at or above its old path in three models.
- **Level vs growth:**
  - Underlying growth over Nov 2023 – Oct 2026 (2025–26 shocks removed) is about 7–8% a year in every model (2.5% with the shocks).
  - That equals the 2016–19 average (7.2%): mostly a **level loss**.
  - It is slower than the 2016–18 boom (10–14%), a **growth loss** only if that boom would have lasted. Four years of pre-COVID data cannot settle this.
- **The cumulative loss to Oct 2026 is not determined** (124–358M), because after 2022 it depends on the trend assumed.
- **All modelling steps (1–6) are now done.**

**Findings report:** all results are summarised in [`modelling_findings.md`](modelling_findings.md).

**Stretch goal: freight, done.** The passenger pipeline was run on the three freight series (`notebooks/08_freight.ipynb`), with its own files so nothing from steps 1–6 changed. The selection rules were written in the notebook before it was run.

- **Design F (new, freight only).** Freight fell much less than passengers in COVID: total freight was below 80% of 2019 only in Mar – Aug 2020. Design F leaves out just those six months (design B leaves out 25). It lowers the CV MASE of UC (0.594 → 0.580) and the airline model (0.654 → 0.595), mostly 4–12 months ahead.
- **CV:** `uc_F` 0.580, `airline_F` 0.595, `ets_damped` 0.780, `lgbm` 0.804, seasonal naive 0.955. The best model beats seasonal naive significantly at 1 and 3 months only. Domestic freight is the hard series (MASE 1.05 against 0.34–0.39 for total and international).
- **Combination:** the pre-registered rule (best model of each of the three best families) gave `uc_F` + `airline_F` + `ets_damped`, which is worse (0.630) than `uc_F` alone, because ETS is weak on domestic freight.
- **Frozen:** final model `uc_F_mint` (`uc_F`, MinT-reconciled; the four reconciliation methods are within 0.003).
- **Holdout (once):** the final model **fails**: MASE 1.29 against 1.19 for seasonal naive, average error 10.5%. Every model under-forecast; the final model's total was 7.5–14% too low in 11 of 12 months. Freight barely grew in 2025 (+2.7%), then ran 9–23% above a year earlier from Apr 2026 (international 10–36%). The 80% intervals covered 31% of outcomes. The statistical models are within 0.01 of each other, so the frozen choice stands.
- **Final forecasts:** next 12 months against the last 12: total +8.0% (about 1.34M tonnes), international +14.7%, domestic −5.1%. International carries forward the Sep – Oct 2026 jump (+27% and +36% on a year earlier), which is only two months old: the main risk for the live test.
- **Live test:** 42 forecasts frozen on 3 Dec 2026 at 22:17 in `live_test_freight.csv` (SHA-256 in `live_test_freight_manifest.json`). `scripts/score_live_test.py` scores both live tests.

## 11. Risks and how the plan handles them

| Risk | Mitigation |
|---|---|
| Only 43–55 post-COVID rows: overfitting | Few regressors, AICc, pooled ML with heavy regularisation, rolling CV only, holdout scored once |
| Event dummies make accuracy look better than it is | Ex-ante evaluation is the headline (Section 5.2) |
| Step dummies vs a stochastic trend are hard to separate (`ev_pak_airspace` has 18 months after it, `ev_noida_open` only 5) | Report CIs; treat Noida as a scenario lever, not an estimate |
| Seasonality changed after COVID | Stochastic seasonal (design B) or post-COVID-only training (design A), chosen by CV |
| Long-horizon uncertainty | Annual scenarios with ranges, not monthly point forecasts beyond Dec 2027 |
| Last 12 months are provisional | AAI revisions have been negligible; re-run when revised figures arrive |
| A new shock in the forecast period (another airline failure, airspace change) | Cannot be forecast; scenarios and intervals carry it, and the event list can be extended |
| Prophet not installing on Python 3.13 | The UC model covers the same components; Prophet is optional |

## 12. Choices for the team (defaults used unless changed)

| Choice | Default |
|---|---|
| Strategic horizon | FY2034-35 |
| Freight | Stretch goal, after passengers and movements are done *(done: final model `uc_F_mint`, notebook 08)* |
| Capacity thresholds reported | 80%, 90%, 100% of 100 MPPA and of ~2,000 movements/day |
| Point forecast | Equal-weight combination of the top 3 models, MinT-reconciled *(step 4: OLS reconciliation chosen on the CV)* |
