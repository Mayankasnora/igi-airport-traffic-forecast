# %% [markdown]
# # IGI Airport: Baselines and the Evaluation Harness (modelling step 1)
#
# This notebook builds the evaluation machinery that every later model is judged with, and sets the bar those models must clear. It implements Sections 4–5 of [`reports/modelling_plan.md`](../reports/modelling_plan.md).
#
# | | |
# |---|---|
# | Modelled quantity | `y = log(value per day)`; forecasts are converted back to monthly totals |
# | Series | Passengers and aircraft movements × domestic / international / total (6 series) |
# | Model-selection data | Design A: Apr 2022 – Oct 2025. Design B: Jan 2016 – Oct 2025 with the COVID months (Mar 2020 – Mar 2022) treated as missing |
# | Rolling origins | Mar 2024 … Sep 2025 (19 origins), expanding window, horizons 1–12, never past Oct 2025 |
# | Holdout | Nov 2025 – Oct 2026. **Not used here**; it is scored once, in the evaluation notebook |
# | Shared code | [`scripts/ts_lib.py`](../scripts/ts_lib.py) |

# %%
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
import ts_lib as T  # noqa: E402

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
T.set_style()
mr = T.load()
print(f"Targets: {mr.passengers_total.first_valid_index():%b %Y} to {mr.passengers_total.last_valid_index():%b %Y}")

# %% [markdown]
# ## 1. Rolling-origin design
# Each origin is a month-end at which a forecaster would stand. The model is fitted on everything up to the origin and forecasts the next 12 months, cut off at Oct 2025 so the holdout stays unseen. The first origin leaves 24 post-COVID months for training (two full seasonal cycles). Later origins have fewer horizons available before Oct 2025.

# %%
orig = pd.DataFrame({
    "training months (design A)": [len(pd.date_range(T.POST_START, o, freq="MS")) for o in T.CV_ORIGINS],
    "horizons available": [len(T.future_index(o, T.H_MAX, T.SELECT_END)) for o in T.CV_ORIGINS],
}, index=T.CV_ORIGINS.strftime("%b %Y")).rename_axis("origin")
display(orig.T)
n_h = {h: int((orig["horizons available"] >= h).sum()) for h in (1, 3, 6, 12)}
print("Forecasts per series at horizon h:", n_h)

# %% [markdown]
# ## 2. Harness checks
# Before any model is compared, the harness itself is tested:
# * **No leakage:** forecasts made at an origin must not change when every value after the origin is corrupted. For ex-ante runs the unknown regressors (events, fog) are corrupted too.
# * **Seasonal naive** must reproduce last year's same-month value exactly (per day, rescaled to the target month's length).
# * **No CV forecast** may target a holdout month.
# * **Metrics:** a perfect forecast must score 0 and full interval coverage.
# * **Diebold–Mariano test:** identical errors give p = 1; halving the errors must be significant.

# %%
models = {
    "seasonal_naive": (T.seasonal_naive, "A"),
    "ets_damped": (T.ets(damped=True), "A"),
    "airline_A": (T.sarimax((0, 1, 1), (0, 1, 1, 12)), "A"),
    "airline_B": (T.sarimax((0, 1, 1), (0, 1, 1, 12)), "B"),
}
checks = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for name, (fn, design) in models.items():
        y = T.log_per_day(mr, "passengers_total", design)
        for o in ["2024-03-01", "2025-06-01"]:
            checks.append((f"No leakage: {name}, origin {o[:7]}", T.leakage_test(fn, y, pd.Timestamp(o))))
    X_demo = mr[["ev_go_first", "ev_op_sindoor", "ev_runway_1028", "ev_pak_airspace",
                 "diwali_pre10", "diwali_post10", "fog_hours_adj"]]
    y = T.log_per_day(mr, "passengers_total", "A")
    checks.append(("No leakage: SARIMAX with event, calendar and fog regressors (ex-ante)",
                   T.leakage_test(T.sarimax(), y, pd.Timestamp("2025-06-01"), X=X_demo)))
    sn, _ = T.run_cv({"seasonal_naive": models["seasonal_naive"]}, mr, series=["passengers_total"])

prev = sn.date - pd.DateOffset(months=12)
expected = (mr.passengers_total.reindex(prev).to_numpy() / prev.dt.days_in_month.to_numpy()
            * sn.date.dt.days_in_month.to_numpy())
checks.append(("Seasonal naive = same month last year (per day)", bool(np.allclose(sn.forecast, expected))))
checks.append(("No CV forecast targets a month after Oct 2025", bool(sn.date.max() <= T.SELECT_END)))
perfect = sn.assign(forecast=sn.actual, lo80=sn.actual * 0.9, hi80=sn.actual * 1.1,
                    lo95=sn.actual * 0.8, hi95=sn.actual * 1.2)
ps = T.score(perfect, mr)
checks.append(("Perfect forecast scores MASE 0 and full coverage", bool(ps.ase.max() == 0 and ps.in95.min() == 1)))
e = np.random.default_rng(1).normal(size=40)
checks.append(("DM test: identical errors give p = 1", T.dm_test(e, e)[1] == 1))
checks.append(("DM test: halving the errors is significant (p < 0.001)", T.dm_test(e / 2, e, h=3)[1] < 0.001))
display(pd.DataFrame(checks, columns=["check", "passed"]))
assert all(p for _, p in checks), "harness check failed"

# %% [markdown]
# ## 3. Baseline models
# | Model | Design | Specification |
# |---|---|---|
# | `seasonal_naive` | A | Same month last year (per day). Interval width from the in-sample seasonal differences |
# | `ets_damped` | A | ETS(A, Ad, A) on `y`: additive errors, damped additive trend, additive seasonality |
# | `airline_A` | A | SARIMA(0,1,1)(0,1,1)₁₂ on `y`, post-COVID data only |
# | `airline_B` | B | The same airline model on Jan 2016 onwards, with the COVID months as missing values (the Kalman filter skips them) |
#
# `airline_A` vs `airline_B` is the first test of training design A against design B. None of the baselines uses regressors, so the ex-ante and ex-post results are identical.

# %%
cv, runlog = T.run_cv(models, mr)
scored = T.score(cv, mr)
T.save_cv(cv)
display(runlog.groupby("model").agg(series=("series", "count"), fits=("fits", "sum"), seconds=("seconds", "sum"),
                                    convergence_warnings=("convergence_warnings", "sum")))
print(f"{len(cv):,} forecasts saved to data/processed/cv_results.csv")

# %% [markdown]
# ## 4. Leaderboard
# **MASE** < 1 means the model beats the in-sample seasonal-naive error of its own training window. MASE is averaged over origins within each series and horizon, then equally over the 12 horizons and the 6 series. Interval coverage should be close to 80% and 95%.

# %%
lb = T.leaderboard(scored)
display(lb.round(2))

by_series = T.leaderboard(scored, by=("model", "series")).MASE.unstack("series")[T.SERIES]
by_series.columns = [T.LABEL[c] for c in by_series.columns]
by_series = by_series.loc[lb.index]
print("MASE by series")
display(by_series.round(2))

by_h = scored.groupby(["model", "series", "horizon"]).ase.mean().groupby(["model", "horizon"]).mean().unstack("horizon")
by_h = by_h.loc[lb.index]
print("MASE by horizon (average of the 6 series)")
display(by_h[[1, 3, 6, 9, 12]].round(2))

# %%
fig, ax = plt.subplots(figsize=(9, 5))
ax.axhline(1, color=T.REF, lw=1, ls="--")
ax.text(1, 1.015, "MASE = 1: in-sample seasonal-naive error", color=T.INK2, fontsize=8, va="bottom")
for m in lb.index:
    s = by_h.loc[m]
    ax.plot(s.index, s.values, color=T.MODEL_C[m], marker="o", ms=4)
T.end_labels(ax, [(m, by_h.loc[m, 12]) for m in lb.index], x=12, min_gap=0.045)
ax.set_xticks(range(1, 13))
ax.set_xlim(0.7, 14.3)
ax.set_xlabel("Forecast horizon (months ahead)")
ax.set_title("Baseline accuracy by horizon: MASE, average of 6 series (lower is better)")
fig.tight_layout()
T.save(fig, "model_01_baseline_mase_by_horizon")
plt.show()

# %% [markdown]
# ### 4.1 Why the ETS intervals are too narrow
# ETS has good point forecasts but its 80% interval contains only about a third of the actuals. With the default set-up, statsmodels estimates 18 parameters (14 initial states plus 4 smoothing and damping parameters) from 24–42 months. The model then fits the training data almost perfectly, so its error variance, and with it the interval width, is badly underestimated. Setting the initial states heuristically leaves only 4 estimated parameters. This diagnostic is not saved to the CV results.

# %%
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cv_h, _ = T.run_cv({"ets_damped_heuristic": (T.ets(damped=True, init="heuristic"), "A")}, mr)
ets_cmp = T.leaderboard(pd.concat([scored[scored.model == "ets_damped"], T.score(cv_h, mr)]))
display(ets_cmp.round(2))

# %% [markdown]
# ### 4.2 A caveat on the size of MASE
# The MASE scale is the seasonal-naive error over post-COVID month pairs in each training window. At early origins those pairs compare 2023 with 2022, when traffic was still recovering, so the scale is large. For international passengers it is about 20% of the monthly level at the first origin. MASE values (especially for international series) therefore look flattering in absolute terms. They are still fair for **ranking**, because every model is divided by the same scale. MAPE gives the absolute size of the errors.

# %%
sc = pd.DataFrame({T.LABEL[s]: [T.naive_scales(mr, s, o)[0] / mr[s].loc[:o].iloc[-12:].mean() * 100
                                for o in T.CV_ORIGINS[[0, 12, 18]]] for s in T.SERIES},
                  index=T.CV_ORIGINS[[0, 12, 18]].strftime("%b %Y")).rename_axis("origin")
print("MASE scale as % of the average monthly level over the last 12 training months")
display(sc.round(1))

# %% [markdown]
# ## 5. Where the errors come from
# The CV targets run from Apr 2024 to Oct 2025, so they include the Apr–Oct 2025 shocks found in the EDA (airspace closure, Operation Sindoor, the AI171 cuts, the runway 10/28 closure). None of the baselines can know about them. The chart shows the short-horizon errors by target month, averaged over the four baselines.

# %%
short = scored[scored.horizon <= 3].copy()
short["pct"] = (short.actual / short.forecast - 1) * 100
err_m = short.groupby(["series", "date"]).pct.mean().unstack("series")
EVENT = (pd.Timestamp("2025-04-01"), pd.Timestamp("2025-10-01"))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, metric, title in zip(axes, ["passengers", "aircraft_movements"], ["Passengers", "Aircraft movements"]):
    ax.axvspan(EVENT[0] - pd.Timedelta(days=15), EVENT[1] + pd.Timedelta(days=15), color=T.SHADE, lw=0, zorder=0)
    ax.axhline(0, color=T.REF, lw=1)
    for seg in ["domestic", "international"]:
        s = err_m[f"{metric}_{seg}"]
        ax.plot(s.index, s.values, color=T.C[seg], marker="o", ms=3, label=seg.title())
    ax.set_title(f"{title}: actual vs forecast, %")
    ax.text(EVENT[0], 0.03, "Apr–Oct 2025 shocks", transform=ax.get_xaxis_transform(), fontsize=8, color=T.INK2)
    T.month_axis(ax)
axes[0].legend(loc="lower left")
fig.suptitle("Baseline forecast errors by target month (horizons 1–3, average of 4 baselines)",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
T.save(fig, "model_02_baseline_errors_by_month")
plt.show()

in_ev = scored.date.between(*EVENT)
share = pd.DataFrame({
    "share of forecasts %": scored.groupby(in_ev).size() / len(scored) * 100,
    "share of total scaled error %": scored.groupby(in_ev).ase.sum() / scored.ase.sum() * 100,
    "mean MASE": scored.groupby(in_ev).ase.mean(),
}, index=[False, True]).rename(index={False: "other months", True: "Apr–Oct 2025"})
display(share.round(1))

pct = scored[scored.horizon <= 3].assign(pct=lambda d: (d.actual / d.forecast - 1) * 100)
print("Average % error before the shocks (Apr 2024 - Mar 2025, horizons 1-3; positive = forecast too low):")
display(pct[pct.date.between("2024-04-01", "2025-03-01")].groupby("series").pct.mean()
        .rename(index=T.LABEL).round(1).to_frame("mean % error"))
print("Oct 2025, horizons 1-3 (models trained on the depressed Jun-Sep 2025 months):")
display(pct[pct.date == "2025-10-01"].groupby(["model", "series"]).pct.mean().unstack()
        [["passengers_domestic", "aircraft_movements_domestic"]].rename(columns=T.LABEL).round(1))

# %% [markdown]
# ## 6. Example: forecasts made in Oct 2024
# The last origin with a full 12-month horizon inside the selection window. It shows what a forecaster standing in Oct 2024 would have expected for 2025, against what happened.

# %%
best = [m for m in lb.index if m != "seasonal_naive"][0]
o = pd.Timestamp("2024-10-01")
fig, ax = plt.subplots(figsize=(10, 5))
act = mr.passengers_total.loc["2023-01-01":T.SELECT_END] / 1e6
f = cv[(cv.origin == o) & (cv.series == "passengers_total") & (cv.model == best)].set_index("date")
sn_o = cv[(cv.origin == o) & (cv.series == "passengers_total") & (cv.model == "seasonal_naive")].set_index("date")
ax.fill_between(f.index, f.lo95 / 1e6, f.hi95 / 1e6, color=T.MODEL_C[best], alpha=0.12, lw=0)
ax.fill_between(f.index, f.lo80 / 1e6, f.hi80 / 1e6, color=T.MODEL_C[best], alpha=0.22, lw=0)
ax.plot(act.index, act.values, color=T.INK, label="Actual")
ax.plot(f.index, f.forecast / 1e6, color=T.MODEL_C[best], label=f"{best} (80% and 95% intervals)")
ax.plot(sn_o.index, sn_o.forecast / 1e6, color=T.REF, ls="--", label="seasonal_naive")
ax.axvline(o, color=T.REF, lw=1)
ax.text(o, 0.97, " origin: Oct 2024", transform=ax.get_xaxis_transform(), fontsize=8, color=T.INK2, va="top")
ax.set_title("Total passengers per month, millions: forecasts made in Oct 2024")
ax.legend(loc="upper left")
T.month_axis(ax)
fig.tight_layout()
T.save(fig, "model_03_baseline_forecast_oct2024")
plt.show()
gap = (f.forecast.loc["2025-04-01":] - mr.passengers_total.loc["2025-04-01":T.SELECT_END]).sum()
print(f"{best}, origin Oct 2024: Apr–Oct 2025 over-forecast by {gap / 1e6:.2f}M passengers "
      f"({gap / mr.passengers_total.loc['2025-04-01':T.SELECT_END].sum():.1%})")

# %% [markdown]
# ## 7. Is any difference significant? (Diebold–Mariano, HLN correction)
# The loss is the MASE-scaled absolute error averaged over the 6 series at each origin, giving one loss difference per origin and horizon. With 8–19 origins the test has little power, so "no significant difference" is the expected result for close models.

# %%
pairs = [("airline_A", "airline_B"), (best, "seasonal_naive"), ("ets_damped", "airline_A")]
for m1, m2 in dict.fromkeys(pairs):
    if m1 == m2:
        continue
    print(f"{m1} vs {m2}")
    display(T.compare_models(scored, m1, m2).round(3))

# %% [markdown]
# ## 8. Results
#
# **The harness works.** All 14 checks pass: no leakage (including ex-ante regressors), the seasonal-naive identity, no forecast in the holdout, metric sanity and DM sanity. The 3,888 baseline forecasts are saved to `data/processed/cv_results.csv` for the evaluation notebook.
#
# **Leaderboard (MASE, average of 6 series and 12 horizons):**
#
# | Model | MASE | MAPE % | 80% / 95% PI coverage |
# |---|---|---|---|
# | `airline_B` (full sample, COVID as missing) | **0.75** | 5.3 | 82 / 94 |
# | `ets_damped` | 0.78 | 5.0 | 34 / 49 |
# | `seasonal_naive` | 0.90 | 5.8 | 82 / 97 |
# | `airline_A` (post-COVID only) | 0.99 | 7.3 | 65 / 86 |
#
# **Findings**
# 1. **Design B beats design A.** The same airline model is better at every horizon when it keeps the pre-COVID history with the COVID months treated as missing. The difference is significant at 12 months (DM p = 0.001). With post-COVID data only, the airline model's error grows fast with the horizon (MASE 1.56 at 12 months, worse than seasonal naive from about 6 months). This is early evidence for design B in the main model.
# 2. **Short horizons are easy; long horizons are not.** `airline_B` is far better than seasonal naive one month ahead (0.33 vs 0.92, p < 0.001). The advantage shrinks with the horizon, and from 10 months on only ETS stays (slightly) below seasonal naive (0.79 vs 0.83 at 12 months). No baseline is significantly better than seasonal naive beyond one month ahead.
# 3. **ETS gives good point forecasts but unusable intervals** (80% interval covers 34%). It overfits: 18 parameters from 24–42 months. Heuristic initialisation brings coverage to 67% / 83% and halves the interval score, for a small point-accuracy cost (MASE 0.80). If ETS joins the final combination, only its point forecasts should be used.
# 4. **`airline_B` and seasonal naive have honest intervals** (close to 80% and 95%). `airline_A`'s intervals are too narrow.
# 5. **Domestic movements are the hardest series** (MASE 1.36–1.68 for every model), because the runway 10/28 closure hit flights directly.
# 6. **The 2025 shocks dominate the errors.** Apr–Oct 2025 has 52% of the forecasts but 61% of the total error (mean MASE 1.0 vs 0.7 in other months). From Oct 2024, `airline_B` over-forecast Apr–Oct 2025 by 2.9M passengers (6.6%).
# 7. **Before the shocks, every baseline was too low** by 2–3% on average (Apr 2024 – Mar 2025): traffic was growing faster than last year's pattern.
# 8. **Shocks also contaminate forecasts made after them.** In Oct 2025, the models fitted to the depressed Jun–Sep months forecast domestic passengers about 9% too low, carrying the dip forward just as the runway closure ended. Seasonal naive, which ignores recent months, was only 1.3% off. This is exactly what the event dummies in step 2 are for: they let a model treat a closure as temporary instead of as a new level.
#
# **The bar for step 2.** The component model must beat `airline_B` overall (MASE 0.75), match or beat seasonal naive at 9–12 months (0.83–0.90), and keep honest intervals. Following finding 1, it should be fitted with design B (full sample, COVID as missing), with design A as the comparison.
