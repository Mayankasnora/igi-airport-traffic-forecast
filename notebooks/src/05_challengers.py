# %% [markdown]
# # IGI Airport: Challenger Models (modelling step 3)
#
# Step 2 selected **`uc_B`** (unobserved components, all data with the COVID months missing): MASE **0.71**. This notebook tests whether other model families beat it. The evaluation is the same as before: 19 rolling origins (Mar 2024 – Sep 2025), horizons 1–12, nothing past Oct 2025. The holdout stays untouched.
#
# | Question | Model |
# |---|---|
# | 1. Does a richer SARIMA beat the airline model? | `sarima_auto_B`: orders chosen by AICc at every origin |
# | 2. Does handling COVID with dummies (design C) work? | `airline_C`: airline model on the full sample with COVID dummies |
# | 3. Do domestic and international traffic help forecast each other? | `var`: vector autoregression on monthly changes |
# | 4. Can machine learning beat the statistical models? | `lgbm`: LightGBM, one model for all six series |
# | 5. Can machine learning correct the statistical model's errors? | `hybrid_uc_lgbm`: `uc_B` + LightGBM trained on `uc_B`'s errors |
#
# **No deep learning** (LSTM and other neural networks): it is outside the course scope, and with about 55 post-COVID months per series it would be unlikely to win anyway.
#
# **No event regressors** in any step-3 model: step 2 showed that they make ex-ante forecasts worse.

# %%
import sys
import time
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
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)
T.set_style()
mr = T.load()
N_JOBS = 8
STEP3 = ["sarima_auto_B", "airline_C", "var", "lgbm", "hybrid_uc_lgbm"]
COVID_X = ["covid_period", "covid_domestic_ban", "covid_intl_sched_suspended", "covid_second_wave"]
previous = pd.read_csv(T.CV_FILE, parse_dates=["origin", "date"])
previous = previous[~previous.model.isin(STEP3)]
print(f"Forecasts from steps 1-2 loaded: {len(previous):,} rows, {previous.model.nunique()} models")

# %% [markdown]
# ## 1. Model specifications
#
# | Model | Data (design) | Specification | Intervals |
# |---|---|---|---|
# | `sarima_auto_B` | B: all months, COVID months missing | SARIMA(p,1,q)(P,1,Q)₁₂ with p, q ≤ 2 and P, Q ≤ 1. All 36 candidates are fitted at every origin and the lowest **AICc** wins (an auto-ARIMA grid search) | Model-based (normal) |
# | `airline_C` | C: all months, COVID months kept | SARIMA(0,1,1)(0,1,1)₁₂ with 4 COVID dummies as regressors: COVID period, domestic flight ban, international suspension, second wave | Model-based (normal) |
# | `var` | B: all months except those next to the COVID gap | VAR(p) on the monthly changes of log domestic and log international traffic (one VAR for passengers, one for movements). Each equation: constant, 11 month dummies, a post-COVID intercept shift and p lags of both series; p ≤ 3 chosen by AIC at every origin. Estimated by OLS equation by equation. The total is domestic + international | 2,000 simulated paths |
# | `lgbm` | Pre- and post-COVID rows, rows touching COVID dropped | LightGBM gradient-boosted trees. **One model per horizon** (h = 1–12, the *direct* strategy), each trained on **all six series together** (about 250–400 rows instead of about 60 per series). Target: the log change from the origin, y(t+h) − y(t) | Empirical, from its own earlier errors |
# | `hybrid_uc_lgbm` | B | `uc_B` forecast + a LightGBM prediction of `uc_B`'s error at that horizon | `uc_B`'s, shifted by the correction |
#
# **LightGBM features** (all known at the origin):
#
# | Feature | Meaning |
# |---|---|
# | `d1`, `d2`, `d3` | Last three monthly changes |
# | `yoy` | Growth over the last 12 months |
# | `last_year_change` | Change over the same months one year earlier, y(t+h−12) − y(t−12). It carries the seasonal pattern |
# | `two_years_ago_change` | The same, two years earlier |
# | `target_month` | Calendar month being forecast |
# | `post_covid` | Regime flag |
# | `diwali_pre_shift`, `diwali_post_shift` | How many more Diwali-window days fall in the target month than in the origin month, compared with a year earlier |
# | `series` | Which of the six series (categorical) |
#
# **Why the target is a change, not a level:** trees predict by averaging training values, so they cannot forecast a level higher than any level they have seen. A change can be learned from any period.
#
# **Hyperparameters are fixed in advance, not tuned.** With only 19 origins, tuning on the CV would overfit it. The settings are deliberately conservative: shallow trees (4 leaves), at least 10 rows per leaf, small learning rate. The loss is absolute error (L1), which gives a median forecast and is less affected by the 2025 shocks.
#
# **LightGBM intervals** use the model's own track record: the 80% and 95% half-widths at horizon h are quantiles of its absolute errors on all earlier h-month forecasts whose target month is already observed (pooled over the six series). The earlier forecasts come from pre-COVID pseudo-origins (2018–2019) and from post-COVID origins starting in Apr 2023. Forecasts made in the first year after reopening are left out: traffic was still recovering from COVID, so those errors say little about later years.
#
# **Hybrid, revised after a first run.** The first version also learned from pre-COVID `uc_B` errors. At the early origins, the only long-horizon examples were then forecasts made in 2018 for 2019 (the Jet Airways collapse), by a `uc_B` fitted on just two or three years of data. The residual model learned "subtract 17%" and applied it to 2025. The hybrid now learns only from post-COVID `uc_B` errors (origins from Apr 2023). When fewer than 60 earlier errors exist for a horizon (10 origins × 6 series), no correction is applied and the hybrid equals `uc_B`.
#
# **Changes from the plan:**
# * **VAR:** the plan used post-COVID data only. At the first origin that gives 23 monthly changes for 14 coefficients per equation, too few to estimate. Pre-COVID months are added, with a post-COVID intercept shift, as for LightGBM.
# * **LightGBM has no event features.** Step 2 showed events make ex-ante forecasts worse, and each event covers only a handful of rows, below the 10-row minimum per leaf.
# * **Design C** is tested with the airline model only. The ML models drop COVID rows by design (plan, Section 4).

# %%
print("LightGBM settings:", {k: v for k, v in T.GBM_PARAMS.items() if k not in ("verbose", "n_jobs", "deterministic")})
print("Hybrid residual model:", {k: T.HYBRID_PARAMS[k] for k in ("n_estimators", "min_child_samples")},
      f"| minimum earlier errors per horizon: {T.HYBRID_MIN_ROWS}")

# %% [markdown]
# ## 2. Leakage checks
# Each new model forecasts from the Jul 2025 origin twice: once with the real data and once with every value after Jul 2025 corrupted (multiplied by e⁵). The forecasts must be identical. For LightGBM and the hybrid this also covers the earlier forecasts behind the intervals and the residual model.

# %%
checks = []
o = pd.Timestamp("2025-07-01")
t0 = time.perf_counter()
checks.append(("No leakage: sarima_auto_B (passengers, total)",
               T.leakage_test(T.auto_sarima(), T.log_per_day(mr, "passengers_total", "B"), o)))
checks.append(("No leakage: airline_C with COVID dummies (passengers, total)",
               T.leakage_test(T.sarimax(), T.log_per_day(mr, "passengers_total", "C"), o, X=mr[COVID_X])))
panel = {"var": lambda m, oo: T.var_cv(m, oo, last=T.DATA_END),
         "lgbm": lambda m, oo: T.gbm_cv(m, oo, last=T.DATA_END, n_jobs=N_JOBS),
         "hybrid_uc_lgbm": lambda m, oo: T.hybrid_cv(m, oo, last=T.DATA_END, n_jobs=6)}
for name, fn in panel.items():
    checks.append((f"No leakage: {name} (all six series)", T.leakage_test_panel(fn, mr, o)))
display(pd.DataFrame(checks, columns=["check", "passed"]))
print(f"{time.perf_counter() - t0:.0f} s")
assert all(p for _, p in checks), "leakage check failed"

# %% [markdown]
# ## 3. Cross-validation

# %%
timing = {}
t0 = time.perf_counter()
cv_sar, log_sar = T.run_cv({"sarima_auto_B": (T.auto_sarima(), "B")}, mr, n_jobs=6)
timing["sarima_auto_B"] = time.perf_counter() - t0
t0 = time.perf_counter()
cv_c, log_c = T.run_cv({"airline_C": (T.sarimax(), "C")}, mr, X=mr[COVID_X], n_jobs=6)
timing["airline_C"] = time.perf_counter() - t0
t0 = time.perf_counter()
cv_var = T.var_cv(mr)
timing["var"] = time.perf_counter() - t0
t0 = time.perf_counter()
cv_gbm, gbm_imp = T.gbm_cv(mr, n_jobs=N_JOBS, details=True)
timing["lgbm"] = time.perf_counter() - t0
t0 = time.perf_counter()
cv_hyb, hyb_info = T.hybrid_cv(mr, n_jobs=6, details=True)
timing["hybrid_uc_lgbm"] = time.perf_counter() - t0

cv3 = pd.concat([cv_sar, cv_c, cv_var, cv_gbm, cv_hyb], ignore_index=True)
T.save_cv(cv3)
print("Wall-clock seconds:", {k: round(v) for k, v in timing.items()})
print("Convergence warnings:", int(log_sar.convergence_warnings.sum() + log_c.convergence_warnings.sum()))
print(f"{len(cv3):,} forecasts saved to data/processed/cv_results.csv")

# %% [markdown]
# **Output and consistency checks.** Every model must produce the same CV output (the step-3 checkpoint in the plan). The hybrid's base must be exactly `uc_B`, and the VAR's domestic + international must equal its total.

# %%
uc = previous[previous.model == "uc_B"]
keys = set(zip(uc.origin, uc.horizon, uc.series))
fmt = []
for m, g in cv3.groupby("model"):
    fmt.append((f"Same rows as uc_B (origin x horizon x series): {m}",
                len(g) == len(uc) and set(zip(g.origin, g.horizon, g.series)) == keys and g[T.COLS].notna().all().all()))
mh = cv_hyb.merge(uc, on=["origin", "date", "series"], suffixes=("", "_uc"))
fmt.append(("Hybrid base forecast = uc_B forecast",
            bool(np.allclose(mh.forecast * np.exp(-mh.correction), mh.forecast_uc, rtol=1e-9))))
pv = cv_var.pivot_table(index=["origin", "date"], columns="series", values="forecast")
gap = max((pv[f"{m}_domestic"] + pv[f"{m}_international"] - pv[f"{m}_total"]).abs().max() / pv[f"{m}_total"].min()
          for m in ("passengers", "aircraft_movements"))
fmt.append(("VAR: domestic + international = total", gap < 1e-9))
display(pd.DataFrame(fmt, columns=["check", "passed"]))
assert all(p for _, p in fmt), "format check failed"

# %% [markdown]
# ## 4. Leaderboard (ex-ante, all models so far)

# %%
allcv = pd.concat([previous, cv3], ignore_index=True)
ea = T.score(allcv[allcv["mode"] == "ex_ante"], mr)
lb = T.leaderboard(ea)
lb.insert(0, "step", ["3" if m in STEP3 else ("2" if m.startswith(("uc_", "prophet")) else "1") for m in lb.index])
display(lb.round(2))
by_h = ea.groupby(["model", "series", "horizon"]).ase.mean().groupby(["model", "horizon"]).mean().unstack("horizon")
print("MASE by horizon (average of the 6 series)")
display(by_h.loc[lb.index, [1, 3, 6, 9, 12]].round(2))
by_series = T.leaderboard(ea, by=("model", "series")).MASE.unstack("series")[T.SERIES].loc[lb.index]
by_series.columns = [T.LABEL[c] for c in by_series.columns]
print("MASE by series")
display(by_series.round(2))

# %%
SHOW = {"sarima_auto_B": "SARIMA, orders by AICc", "var": "VAR (domestic + international)",
        "lgbm": "LightGBM, global direct", "hybrid_uc_lgbm": "Hybrid: uc_B + LightGBM on its errors"}
fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True, sharey=True)
for ax, (m, title) in zip(axes.flat, SHOW.items()):
    lines = [("seasonal naive", "seasonal_naive", T.REF, ":"), ("uc_B", "uc_B", T.MODEL_C["uc_B"], "-"),
             (m, m, T.INK, "-")]
    for _, mm, col, ls in lines:
        s_ = by_h.loc[mm]
        ax.plot(s_.index, s_.values, color=col, ls=ls, lw=2 if ls == "-" else 1.6,
                marker="o" if mm == m else None, ms=3.5)
    T.end_labels(ax, [(lab, by_h.loc[mm, 12]) for lab, mm, _, _ in lines], x=12, min_gap=0.07)
    ax.axhline(1, color=T.GRID, lw=1)
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(1, 13))
    ax.set_xlim(0.7, 15.8)
for ax in axes[1]:
    ax.set_xlabel("Forecast horizon (months ahead)")
for ax in axes[:, 0]:
    ax.set_ylabel("MASE")
fig.suptitle("Challengers vs uc_B: MASE by horizon, average of 6 series (lower is better)", x=0.01, ha="left",
             fontweight="bold", fontsize=11)
fig.tight_layout()
T.save(fig, "model_07_challengers_mase_by_horizon")
plt.show()

# %% [markdown]
# ## 5. Diebold–Mariano tests (HLN correction) against `uc_B`

# %%
for m1, m2 in [("sarima_auto_B", "uc_B"), ("sarima_auto_B", "airline_B"), ("var", "uc_B"), ("lgbm", "uc_B"),
               ("hybrid_uc_lgbm", "uc_B"), ("lgbm", "airline_B")]:
    print(f"{m1} vs {m2}")
    display(T.compare_models(ea, m1, m2).round(3))

# %% [markdown]
# ## 6. Inside the models
# ### 6.1 SARIMA: which orders does AICc choose?
# Count of origins (out of 19) at which each order was chosen.

# %%
orders = cv_sar[cv_sar.horizon == 1].assign(series=lambda d: d.series.map(T.LABEL))
display(pd.crosstab(orders.note, orders.series).rename_axis(index="order (p,d,q)(P,D,Q)", columns=None))

# %% [markdown]
# ### 6.2 Design C: why COVID dummies are not enough
# Four dummies cannot describe the path of COVID traffic (a collapse, a partial reopening, a second wave and a gradual recovery). The leftover COVID swings stay in the model's errors. The table compares the airline model fitted to total passengers up to Sep 2025 with the COVID months as missing (B) and as data with dummies (C).

# %%
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402

rows = []
for d, X_ in [("B: COVID months missing", None), ("C: COVID dummies", mr[COVID_X])]:
    y_ = T.log_per_day(mr, "passengers_total", d[0]).loc[:T.CV_ORIGINS[-1]]
    r = SARIMAX(y_, exog=None if X_ is None else X_.loc[y_.index], order=(0, 1, 1),
                seasonal_order=(0, 1, 1, 12)).fit(disp=False)
    rows.append({"design": d, "residual sd (% per month)": np.sqrt(r.params["sigma2"]) * 100,
                 "MA(1)": r.params["ma.L1"], "seasonal MA(1)": r.params["ma.S.L12"]})
display(pd.DataFrame(rows).set_index("design").round(3))

# %% [markdown]
# ### 6.3 VAR: lag orders and Granger causality
# Lag orders chosen by AIC across the 19 origins, then Granger-causality F-tests inside the VAR on data up to Sep 2025 (the last origin). H0: the lags of one segment do not help forecast the other.

# %%
print("Lag order chosen (number of origins out of 19):")
first = cv_var[(cv_var.horizon == 1) & cv_var.series.str.endswith("_domestic")]
display(pd.crosstab(first.note, first.series.str.rsplit("_", n=1).str[0]).rename_axis(index="lags", columns=None))
g_rows = []
for metric in ("passengers", "aircraft_movements"):
    dom, intl = f"{metric}_domestic", f"{metric}_international"
    Y = pd.concat([T.log_per_day(mr, c, "B") for c in (dom, intl)], axis=1).loc[:T.CV_ORIGINS[-1]]
    p = T.var_select(Y)
    fit = T.var_fit(Y, p)
    rho = np.corrcoef(fit["resid"].T)[0, 1]
    for cause, effect in [(intl, dom), (dom, intl)]:
        F, pv_ = T.var_granger(Y, p, cause, effect)
        g_rows.append({"metric": metric, "lags": p, "test": f"{cause.rsplit('_', 1)[1]} → {effect.rsplit('_', 1)[1]}",
                       "F": F, "p": pv_, "rows": len(fit["X"]), "residual correlation": rho})
display(pd.DataFrame(g_rows).round(3))

# %% [markdown]
# ### 6.4 LightGBM: what does it use?
# Share of the total gain (the loss reduction from splits on each feature), averaged over the 19 origins. At 12 months ahead `last_year_change` is the same number as `yoy` (both are y(t) − y(t−12)); LightGBM then always splits on `yoy`, so the 12-month gain of that information appears under `yoy`.

# %%
feats = [c for c in gbm_imp.columns if c not in ("origin", "horizon", "rows")]
share = gbm_imp.set_index(["origin", "horizon"])[feats]
share = share.div(share.sum(axis=1), axis=0).groupby("horizon").mean() * 100
print("Training rows per model (first and last origin):",
      gbm_imp.groupby("horizon").rows.agg(["min", "max"]).loc[[1, 6, 12]].to_dict("index"))
display(share.loc[[1, 3, 6, 12]].T.sort_values(1, ascending=False).round(1))

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
order = share.loc[[1, 6, 12]].mean().sort_values().index
for ax, h in zip(axes, [1, 6, 12]):
    ax.barh(order, share.loc[h, order], color=T.INK2, height=0.6)
    ax.set_title(f"{h} month{'s' if h > 1 else ''} ahead", fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=T.GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of total gain")
fig.suptitle("LightGBM: share of gain by feature, average of 19 origins", x=0.01, ha="left", fontweight="bold",
             fontsize=11)
fig.tight_layout()
T.save(fig, "model_08_lgbm_feature_importance")
plt.show()
cov = ea[ea.model == "lgbm"].groupby("horizon")[["in80", "in95"]].mean().mul(100).T
cov.index = ["80% interval covers %", "95% interval covers %"]
print("LightGBM interval coverage by horizon:")
display(cov.round(0))

# %% [markdown]
# ### 6.5 Hybrid: how large are the corrections?

# %%
info = hyb_info.copy()
applied = info.groupby("horizon").applied.mean() * 100
corr = cv_hyb.groupby("horizon").correction.agg(lambda c: (np.exp(c.abs()) - 1).mean() * 100)
corr_on = cv_hyb[cv_hyb.correction != 0].groupby("horizon").correction.agg(lambda c: (np.exp(c) - 1).mean() * 100)
tab = pd.DataFrame({"origins with a correction %": applied, "mean |correction| %": corr,
                    "mean correction % (where applied)": corr_on})
display(tab.loc[[1, 2, 3, 6, 9, 12]].round(2))
hf = [c for c in T.HYBRID_FEATURES]
hs = info[info.applied].set_index(["origin", "horizon"])[hf]
print("Share of gain by feature (%), averaged over all models fitted:")
display((hs.div(hs.sum(axis=1), axis=0).mean() * 100).sort_values(ascending=False).round(1).to_frame("gain %").T)

# %% [markdown]
# ### 6.6 Do the best models make different errors?
# A combination helps only if its members make different mistakes. The table shows the correlation of the log forecast errors (all origins, horizons and series), then where LightGBM beats `uc_B` over time (MASE difference by quarter of the target month; negative = LightGBM better).

# %%
k = ["origin", "horizon", "series"]
err = ea.assign(log_error=np.log(ea.actual / ea.forecast)).pivot_table(index=k, columns="model", values="log_error")
top = lb.index[:5].tolist()
display(err[top].corr().round(2))
d = ea[ea.model.isin(["uc_B", "lgbm"])].pivot_table(index=k + ["date"], columns="model", values="ase").reset_index()
q = (d.lgbm - d.uc_B).groupby(d.date.dt.to_period("Q")).mean()
display(q.to_frame("MASE lgbm − uc_B").T.round(2))

# %% [markdown]
# ## 7. Results
#
# **Checks.** All pass. There is no leakage for any of the five new models, including the earlier forecasts behind LightGBM's intervals and the hybrid's residual model. Every model produces the same 972-row CV output (the step-3 checkpoint). The hybrid's base is exactly `uc_B`, and the VAR's domestic + international equals its total.
#
# **Leaderboard (ex-ante, MASE averaged over 6 series and 12 horizons):**
#
# | Model | MASE | MAPE % | 80% / 95% PI coverage | vs `uc_B` (Diebold–Mariano, 5%) |
# |---|---|---|---|---|
# | **`uc_B`** (step 2) | **0.71** | 4.9 | 82 / 94 | — |
# | `lgbm` | 0.74 | 4.8 | 92 / 99 | no significant difference at any horizon |
# | `airline_B` (step 1) | 0.75 | 5.3 | 82 / 94 | no significant difference |
# | `sarima_auto_B` | 0.75 | 5.4 | 82 / 94 | no significant difference |
# | `hybrid_uc_lgbm` | 0.80 | 5.5 | 79 / 91 | no significant difference |
# | `seasonal_naive` | 0.90 | 5.8 | 82 / 97 | |
# | `var` | 0.97 | 7.9 | 65 / 84 | worse at every horizon (p ≤ 0.04) |
# | `airline_C` | 1.04 | 7.4 | 100 / 100 | worse than seasonal naive → dropped |
#
# **Answers to the five questions**
# 1. **A richer SARIMA does not help.** For the domestic and total series, AICc picks (0,1,0)(0,1,1)₁₂ at almost every origin: the airline model without its non-seasonal MA term. International series get an AR term or richer orders. Accuracy is the same as the airline model (0.751 vs 0.750, DM p ≥ 0.11). The simpler airline model stays as the SARIMA representative.
# 2. **COVID dummies (design C) fail.** The model is worse than seasonal naive (1.04). Four dummies cannot describe the COVID path, so the leftover swings stay in the errors. The residual sd rises from 3.2% to 25% per month, and the seasonal MA term reaches −1, which removes the seasonal pattern. The intervals cover 100% only because they are uselessly wide (Winkler 19.7 vs 5.3). This confirms design B.
# 3. **The VAR is significantly worse than `uc_B` at every horizon** (0.97). Granger tests find no reliable lead–lag link: only domestic → international passengers is borderline (p = 0.049); the other three directions are not significant, as in the EDA. The two segments **share shocks** (residual correlation 0.33–0.35) rather than lead each other. A VAR with fixed month effects and one drift cannot follow level shifts the way `uc_B`'s random-walk level can. Dropped.
# 4. **LightGBM comes second (0.74).** It is not significantly different from `uc_B`, and it fails in different places:
#    - worse one to three months ahead (0.38 vs 0.32 at one month), but **better 12 months ahead** (0.93 vs 1.05);
#    - better for domestic and total passengers (0.78 vs 0.90; 0.55 vs 0.60), worse for domestic and total movements;
#    - worse in the calm year 2024, **better during the 2025 shocks** (Apr–Sep 2025).
#
#    It relies mainly on the seasonal-analogue features (last year's and two years ago's change over the same months), the target month and 12-month growth. Diwali and series identity matter only 12 months ahead (about 10% of the gain each); the regime flag hardly matters. Its intervals are about right one to three months ahead (80% intervals cover 80–84%, 95% intervals 95–98%) but **too wide at long horizons**: from eight months on, both cover 100%. At the early origins the long-horizon errors come mostly from pre-COVID forecasts by models trained on two years of data. The intervals are conservative rather than misleading; step 4 can recalibrate them.
# 5. **The hybrid does not help** (0.80; not significantly worse than `uc_B`). Machine learning finds no usable structure in `uc_B`'s errors:
#    - **One to two months ahead:** corrections are below 1%.
#    - **Three to nine months ahead:** the residual model learned from 2023–24 that `uc_B` under-forecast and added 1–3%, just as the 2025 shocks needed the opposite.
#    - **Twelve months ahead:** there were never enough post-COVID errors, so the hybrid equals `uc_B`.
#
# **What this means.** The statistical component model remains the best single model. Machine learning alone comes close, and its errors are the least like `uc_B`'s (correlation 0.82, against 0.97 for the airline model). That is the case for **combining** them. The "hybrid statistical and ML framework" of the project title is then delivered by the combination (statistical and ML forecasts averaged) rather than by correcting residuals, which this step tested and rejected.
#
# **Pre-registered for step 4.** The combination uses the top 3 by ex-ante CV MASE: **`uc_B` (0.714), `lgbm` (0.744) and `airline_B` (0.750)**. `sarima_auto_B` (0.751) is not better and is more complex. Plan rule: equal-weight mean in log space, then hierarchical reconciliation; the holdout is scored once. Dropped: `var`, `airline_C`, `hybrid_uc_lgbm` (kept in `cv_results.csv` for the record).
