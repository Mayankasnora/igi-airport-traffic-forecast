# %% [markdown]
# # IGI Airport: The Component Model (modelling step 2)
#
# This notebook fits the five-component idea from the plan ([`reports/modelling_plan.md`](../reports/modelling_plan.md), Section 2):
#
# `log(pax/day) = Trend + Seasonality + Calendar + Events + noise`
#
# It answers five questions:
# 1. Which training design works better: **post-COVID only (A)** or **full sample with COVID months missing (B)**?
# 2. Which **trend** works better: stochastic slope or fixed slope?
# 3. Do the **calendar, event and fog regressors** improve forecasts?
# 4. **How large was each event?** (the event-impact table, checked against operator statements)
# 5. Does **Prophet**, the second component model, agree?
#
# Evaluation is the same as in [`02_baselines_cv.ipynb`](02_baselines_cv.ipynb): 19 rolling origins (Mar 2024 – Sep 2025), horizons 1–12, nothing past Oct 2025. The holdout is untouched.

# %%
import logging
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
for name in ("cmdstanpy", "prophet"):
    logging.getLogger(name).setLevel(logging.ERROR)
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)
T.set_style()
mr = T.load()
N_JOBS = 8
BASELINES = ["seasonal_naive", "ets_damped", "airline_A", "airline_B"]
baselines = pd.read_csv(T.CV_FILE, parse_dates=["origin", "date"])
baselines = baselines[baselines.model.isin(BASELINES)]
print(f"Baseline forecasts loaded: {len(baselines):,} rows")

# %% [markdown]
# ## 1. Model specification
# **Unobserved Components (UC)**, estimated by maximum likelihood with the Kalman filter (statsmodels):
#
# | Component | Form |
# |---|---|
# | Trend | Random-walk level with a slope: **stochastic** slope (`llt`, local linear trend) or **fixed** slope (`lldt`) |
# | Seasonality | Trigonometric, 6 harmonics (a full monthly pattern), **stochastic**, so the pattern can change over time (as it did after COVID) |
# | Calendar | `diwali_pre10`, `diwali_post10` (days of the 10-day windows before and after Diwali that fall in the month), for domestic and total series |
# | Events | The verified dummies that apply to the series' segment (domestic events for domestic series, all for totals) |
# | Noise | Irregular term |
#
# The plan also had an **AR(1)** term for short-term momentum. In a trial fit its variance collapses to almost zero and it does not improve the likelihood: the random-walk level already carries the momentum. It is dropped (table below).
#
# **Prophet**: piecewise-linear trend with automatic changepoints, yearly Fourier seasonality of order 5 (fixed over time), the same regressors when used. Intervals come from Prophet's predictive samples.
#
# **Ex-ante rule for events (revised).** The plan set future pulse dummies to 0. A first run showed this is unrealistic for events still running at the origin: the model learns the event's size from one or two months and then forecasts an instant rebound. The rule now uses only what was known at the origin:
# * a pulse still running at the origin is left out (the stochastic level absorbs it until it ends);
# * a pulse that has ended is set to 0 in the future;
# * a step that has started is carried forward as 1.
#
# Ex-post runs use the actual future values.

# %%
from statsmodels.tsa.statespace.structural import UnobservedComponents  # noqa: E402

s = "aircraft_movements_domestic"
y = T.log_per_day(mr, s, "B").loc[:T.SELECT_END]
X = T.regressor_set(mr, s).loc[y.index]
X = X.loc[:, X[y.notna()].nunique() > 1]
rows = []
for trend in ["llt", "lldt"]:
    for ar in [None, 1]:
        r = UnobservedComponents(y, level=T.UC_TRENDS[trend], exog=X, freq_seasonal=[{"period": 12, "harmonics": 6}],
                                 stochastic_freq_seasonal=[True], autoregressive=ar).fit(disp=False, maxiter=1000)
        rows.append(dict(trend=trend, AR1=ar is not None, log_likelihood=r.llf, AIC=r.aic,
                         sigma2_level=r.params["sigma2.level"], sigma2_AR=r.params.get("sigma2.ar", np.nan)))
print(f"Trial fits: {T.LABEL[s]}, design B, data to Oct 2025")
display(pd.DataFrame(rows).style.format({"log_likelihood": "{:.1f}", "AIC": "{:.1f}", "sigma2_level": "{:.1e}",
                                         "sigma2_AR": "{:.1e}"}, na_rep="—"))

# %% [markdown]
# ## 2. Harness checks for the new models
# The leakage test from notebook 02 is repeated with regressors (events, Diwali, fog). It uses the Jul 2025 origin, when the runway closure was still running. The ex-ante rule is also checked directly.

# %%
checks = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for s in ["aircraft_movements_domestic", "passengers_international"]:
        Xs = T.regressor_set(mr, s, extra=["fog_hours_adj"] if s.endswith("domestic") else [])
        for name, fn in [("UC", T.uc("lldt")), ("Prophet", T.prophet(samples=200))]:
            for d in ["A", "B"]:
                ys = T.log_per_day(mr, s, d)
                checks.append((f"No leakage: {name}, design {d}, {T.LABEL[s]}",
                               T.leakage_test(fn, ys, pd.Timestamp("2025-07-01"), X=Xs)))
Xd = T.regressor_set(mr, "aircraft_movements_domestic")
yd = T.log_per_day(mr, "aircraft_movements_domestic", "B")


def kept(o):
    return T.split_regressors(Xd, yd.loc[:o], T.future_index(o, 3, T.DATA_END), "ex_ante")


checks.append(("Ex-ante: runway closure left out while running (origin Aug 2025)",
               "ev_runway_1028" not in kept("2025-08-01")[0].columns))
checks.append(("Ex-ante: runway closure used once ended (origin Oct 2025)",
               "ev_runway_1028" in kept("2025-10-01")[0].columns))
checks.append(("Ex-ante: an ended pulse is 0 in the future", bool((kept("2025-10-01")[1]["ev_runway_1028"] == 0).all())))
display(pd.DataFrame(checks, columns=["check", "passed"]))
assert all(p for _, p in checks), "check failed"

# %% [markdown]
# ## 3. Cross-validation
# | Model | Design | Trend | Regressors |
# |---|---|---|---|
# | `uc_B` | B | fixed slope | none |
# | `uc_B_llt` | B | stochastic slope | none |
# | `uc_A` | A | fixed slope | none |
# | `uc_B_events` | B | fixed slope | events + Diwali (ex-ante and ex-post) |
# | `prophet_B` | B | piecewise linear | none |
# | `prophet_A` | A | piecewise linear | none |
#
# The trend type and the regressors were chosen with a small exploratory grid (fixed vs stochastic slope, with and without regressors); the table keeps the informative variants.

# %%
runs = [
    ({"uc_B": (T.uc("lldt"), "B"), "uc_B_llt": (T.uc("llt"), "B"), "uc_A": (T.uc("lldt"), "A"),
      "prophet_B": (T.prophet(), "B"), "prophet_A": (T.prophet(), "A")}, None, ("ex_ante",)),
    ({"uc_B_events": (T.uc("lldt"), "B")}, lambda s: T.regressor_set(mr, s), ("ex_ante", "ex_post")),
]
cvs, logs = [], []
for models, X_, modes in runs:
    cv, log = T.run_cv(models, mr, X=X_, modes=modes, n_jobs=N_JOBS)
    cvs.append(cv)
    logs.append(log)
cv2 = pd.concat(cvs, ignore_index=True)
T.save_cv(cv2)
display(pd.concat(logs).groupby("model").agg(series=("series", "count"), fits=("fits", "sum"),
                                             cpu_seconds=("seconds", "sum"),
                                             convergence_warnings=("convergence_warnings", "sum")))
print(f"{len(cv2):,} forecasts saved to data/processed/cv_results.csv")

allcv = pd.concat([baselines, cv2], ignore_index=True)
ea = T.score(allcv[allcv["mode"] == "ex_ante"], mr)
ep = T.score(allcv[(allcv["mode"] == "ex_post")], mr).assign(model="uc_B_events (ex-post)")

# %% [markdown]
# ## 4. Leaderboard (ex-ante)

# %%
lb = T.leaderboard(pd.concat([ea, ep]))
display(lb.round(2))
both = pd.concat([ea, ep])
by_h = both.groupby(["model", "series", "horizon"]).ase.mean().groupby(["model", "horizon"]).mean().unstack("horizon")
print("MASE by horizon (average of the 6 series)")
display(by_h.loc[lb.index, [1, 3, 6, 9, 12]].round(2))
by_series = T.leaderboard(both, by=("model", "series")).MASE.unstack("series")[T.SERIES].loc[lb.index]
by_series.columns = [T.LABEL[c] for c in by_series.columns]
print("MASE by series")
display(by_series.round(2))

# %%
fig, ax = plt.subplots(figsize=(9.5, 5))
styles = {"uc_B": ("-", T.MODEL_C["uc_B"]), "uc_B_events": ("--", T.MODEL_C["uc_B_events"]),
          "prophet_B": ("-", T.MODEL_C["prophet_B"]), "airline_B": ("--", T.REF), "seasonal_naive": (":", T.REF)}
for m, (ls, col) in styles.items():
    s_ = by_h.loc[m]
    ax.plot(s_.index, s_.values, color=col, ls=ls, marker="o" if ls == "-" else None, ms=4)
T.end_labels(ax, [(m, by_h.loc[m, 12]) for m in styles], x=12, min_gap=0.045)
ax.axhline(1, color=T.GRID, lw=1)
ax.set_xticks(range(1, 13))
ax.set_xlim(0.7, 14.3)
ax.set_xlabel("Forecast horizon (months ahead)")
ax.set_title("Component models vs baselines: MASE by horizon, average of 6 series (lower is better)")
fig.tight_layout()
T.save(fig, "model_04_component_mase_by_horizon")
plt.show()

# %% [markdown]
# ## 5. Design and trend (Diebold–Mariano, HLN correction)

# %%
for m1, m2 in [("uc_B", "uc_A"), ("uc_B", "uc_B_llt"), ("uc_B", "airline_B"), ("uc_B", "seasonal_naive"),
               ("uc_B", "prophet_B")]:
    print(f"{m1} vs {m2}")
    display(T.compare_models(ea, m1, m2).round(3))

# %% [markdown]
# ## 6. Do the regressors improve forecasts?
# ### 6.1 Events and Diwali

# %%
print("uc_B (no regressors) vs uc_B_events, ex-ante")
display(T.compare_models(ea, "uc_B", "uc_B_events").round(3))

# One event at a time: added alone to uc_B, and removed from the full event set (ex-ante, events only)
EVENTS = ["ev_jet_airways", "ev_go_first", "ev_pak_airspace", "ev_op_sindoor", "ev_ai_widebody_cuts"]
abl = []
for e in EVENTS:
    def only(s, e=e):
        return mr[[e]] if e in T.series_events(s) else None

    def minus(s, e=e):
        X = T.regressor_set(mr, s, calendar=False).drop(columns=[e], errors="ignore")
        return X if X.shape[1] else None
    for label, X_ in [("added alone", only), ("removed from the set", minus)]:
        cv_e, _ = T.run_cv({f"{e}|{label}": (T.uc("lldt"), "B")}, mr, X=X_, n_jobs=N_JOBS)
        abl.append(T.score(cv_e, mr))
cv_all, _ = T.run_cv({"all events|": (T.uc("lldt"), "B")}, mr, X=lambda s: T.regressor_set(mr, s, calendar=False),
                     n_jobs=N_JOBS)
abl_lb = T.leaderboard(pd.concat(abl + [T.score(cv_all, mr)])).MASE
base = lb.loc["uc_B", "MASE"]
abl_tab = pd.DataFrame({"MASE": abl_lb, "change vs uc_B": abl_lb - base})
abl_tab.index = pd.MultiIndex.from_tuples([tuple(i.split("|")) for i in abl_tab.index], names=["event", "test"])
display(abl_tab.sort_index().round(3))

# %% [markdown]
# Where does the event model lose? The chart shows, for each target month, how much larger the 1–3-month-ahead error of `uc_B_events` is than that of `uc_B`.

# %%
k = ["series", "origin", "date"]
sh = ea[ea.horizon <= 3]
diff = (sh[sh.model == "uc_B_events"].set_index(k).ase - sh[sh.model == "uc_B"].set_index(k).ase).groupby("date").mean()
fig, ax = plt.subplots(figsize=(10, 4))
ax.axvspan(pd.Timestamp("2025-03-17"), pd.Timestamp("2025-10-15"), color=T.SHADE, lw=0, zorder=0)
ax.bar(diff.index, diff.values, width=20, color=np.where(diff.values > 0, "#ec4647", "#257de0"))
ax.axhline(0, color=T.REF, lw=1)
ax.text(pd.Timestamp("2025-04-01"), 0.95, "Apr–Oct 2025 shocks", transform=ax.get_xaxis_transform(), fontsize=8, color=T.INK2)
T.month_axis(ax)
ax.set_title("Error of uc_B_events minus uc_B, MASE units (1–3 months ahead; red = events model worse)")
fig.tight_layout()
T.save(fig, "model_05_events_error_by_month")
plt.show()

# %% [markdown]
# ### 6.2 Calendar and fog, one at a time
# Each regressor is added on its own to `uc_B`:
# * **Diwali windows** (`diwali_pre10`, `diwali_post10`) for the domestic and total series.
# * **Eid** (`eid_month`) for all series. Eid moves about 11 days earlier each year, so it can be separated from seasonality.
# * **Fog** (`fog_hours_adj`, coverage-adjusted hours below 1,000 m visibility) for the domestic series. Ex-ante, future fog is the training-period average for that month.
#
# **Holi is not tested.** It falls in March in every year of the data, so `holi_month` is the same as a March dummy and cannot be separated from the seasonal pattern. A regression would report a "significant" Holi effect that is really the March seasonal effect.
#
# The plan's rule: keep a regressor only if it lowers CV error **and** its coefficient is significant.

# %%
dom = [s for s in T.SERIES if s.endswith("domestic")]
hist = mr.loc[:T.DATA_END]
print("Months in which Holi falls, 2016-2026:", sorted(set(hist.index[hist.holi_month > 0].strftime("%b"))),
      "| Eid:", sorted(set(hist.index[hist.eid_month > 0].strftime("%b"))))
TESTS = [("Diwali windows", lambda s: T.regressor_set(mr, s, events=False), T.SERIES),
         ("Eid", lambda s: mr[["eid_month"]], T.SERIES),
         ("Fog", lambda s: mr[["fog_hours_adj"]], dom)]
rows, coef = [], []
for name, X_, ser in TESTS:
    cv_t, _ = T.run_cv({f"uc_B + {name}": (T.uc("lldt"), "B")}, mr, series=ser, X=X_, n_jobs=N_JOBS)
    n = n_sig = 0
    for s in ser:
        Xs = X_(s)
        if Xs is None:
            continue
        yy = T.log_per_day(mr, s, "B").loc[:T.SELECT_END]
        r = T.uc_model(yy, Xs.loc[yy.index], "lldt").fit(disp=False, maxiter=1000)
        for c in Xs.columns:
            scale = 100 if c == "fog_hours_adj" else (10 if c in T.CALENDAR else 1)
            p = r.pvalues[f"beta.{c}"]
            coef.append(dict(test=name, regressor=c, series=T.LABEL[s],
                             effect_pct=(np.exp(scale * r.params[f"beta.{c}"]) - 1) * 100, p=p))
            n, n_sig = n + 1, n_sig + int(p < 0.05)
    rows.append({"test": name, "series": len(ser),
                 "MASE with": T.leaderboard(T.score(cv_t, mr)).MASE.iloc[0],
                 "MASE without (uc_B)": T.leaderboard(ea[(ea.model == "uc_B") & ea.series.isin(ser)]).MASE.iloc[0],
                 "significant coefficients": f"{n_sig} of {n}"})
display(pd.DataFrame(rows).set_index("test").round(3))
print("Coefficients (design B, data to Oct 2025). Effect %: Diwali per 10 days in the window, Eid per month with Eid, "
      "fog per 100 fog hours")
display(pd.DataFrame(coef).round(3))

# %% [markdown]
# ## 7. Event impacts
# The event model is fitted to each series on all data up to Oct 2025 (design B). Each coefficient is the **% change in traffic in a month fully covered by the event** (for Diwali: per 10 days of the window in the month), with a 95% confidence interval. The IndiGo disruption (Dec 2025) and the Noida opening (Jun 2026) fall in the holdout; they are estimated in the final refit (step 6).

# %%
rows, fits = [], {}
for s in T.SERIES:
    yy = T.log_per_day(mr, s, "B").loc[:T.SELECT_END]
    XX = T.regressor_set(mr, s).loc[yy.index]
    XX = XX.loc[:, XX[yy.notna()].nunique() > 1]
    res = T.uc_model(yy, XX, "lldt").fit(disp=False, maxiter=1000)
    fits[s] = (yy, XX, res)
    for c in XX.columns:
        b, se, kk = res.params[f"beta.{c}"], res.bse[f"beta.{c}"], (10 if c in T.CALENDAR else 1)
        rows.append(dict(event=c, series=s, effect_pct=(np.exp(kk * b) - 1) * 100,
                         ci_low=(np.exp(kk * (b - 1.96 * se)) - 1) * 100, ci_high=(np.exp(kk * (b + 1.96 * se)) - 1) * 100,
                         p=res.pvalues[f"beta.{c}"]))
imp = pd.DataFrame(rows).assign(estimated_through="2025-10")
imp.to_csv(T.DATA / "event_impacts.csv", index=False)
cell = imp.assign(txt=lambda d: d.effect_pct.map("{:+.1f}".format) + " [" + d.ci_low.map("{:+.0f}".format) + ", "
                  + d.ci_high.map("{:+.0f}".format) + "]" + np.where(d.p < 0.05, " *", ""))
tab = cell.pivot(index="event", columns="series", values="txt")[T.SERIES].fillna("—")
tab.columns = [T.LABEL[c] for c in tab.columns]
order = [c for c in ["ev_jet_airways", "ev_go_first", "ev_pak_airspace", "ev_op_sindoor", "ev_ai_widebody_cuts",
                     "ev_runway_1028", "diwali_pre10", "diwali_post10"] if c in tab.index]
print("Effect % [95% CI]; * = p < 0.05. Saved to data/processed/event_impacts.csv")
display(tab.loc[order])

# %% [markdown]
# **External check: runway 10/28.** Operators said about 114 of roughly 1,500 daily flights were cancelled during the closure (about −7.5%). The model's estimate for movements should be of that order. It will be somewhat larger, because the closure overlapped the Terminal 2 closure (Apr–Oct 2025) and Air India's cuts, which the runway dummy partly absorbs.

# %%
rw = imp[imp.event == "ev_runway_1028"].set_index("series").loc[:, ["effect_pct", "ci_low", "ci_high", "p"]]
rw.index = [T.LABEL[i] for i in rw.index]
rw["operator statement"] = ["" if "Movements" not in i else "≈ −7.5% (114 of ~1,500 daily flights)" for i in rw.index]
display(rw.round(2))

# %% [markdown]
# ## 8. The components of total passengers
# The fitted event model splits total passengers (log per day) into its parts. Notes on reading the chart:
# * The trend and seasonal parts are hidden in the COVID months: there is no data there, and the smoother only interpolates.
# * The Jet Airways step is shown only up to Feb 2020. After the COVID gap the level re-anchors, so a permanent step from 2019 cannot be separated from it.
# * There is no "irregular" panel. The estimated irregular variance is practically zero: the random-walk level absorbs the month-to-month noise. It is this model's short-term-dynamics component (the role the plan gave to AR(1)).
# * For the total series the four overlapping 2025 events are poorly separated (very wide intervals in Section 7), so the size of the 2025 event bars and the 2025 trend level are uncertain.

# %%
yy, XX, res = fits["passengers_total"]
idx = yy.index
in_cv = (idx >= T.COVID[0]) & (idx <= T.COVID[1])
lvl = pd.Series(res.level.smoothed, index=idx).mask(in_cv)
seas = pd.Series(res.freq_seasonal[0].smoothed, index=idx).mask(in_cv)
beta = res.params[[f"beta.{c}" for c in XX.columns]]
X_show = XX.copy()
X_show.loc[X_show.index >= T.COVID[0], "ev_jet_airways"] = 0.0
ev_cols = [c for c in XX.columns if c.startswith("ev_")]
ev_eff = pd.Series(X_show[ev_cols].to_numpy() @ beta[[f"beta.{c}" for c in ev_cols]].to_numpy(), index=idx)
cal_eff = pd.Series(XX[T.CALENDAR].to_numpy() @ beta[[f"beta.{c}" for c in T.CALENDAR]].to_numpy(), index=idx)
print("Variances (log scale): level", f"{res.params['sigma2.level']:.1e}", "| irregular",
      f"{res.params['sigma2.irregular']:.1e}", "| seasonal", f"{res.params['sigma2.freq_seasonal_12(6)']:.1e}")
print(f"Month-to-month level noise: about {np.sqrt(res.params['sigma2.level']) * 100:.1f}% (1 sd)")

fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.4, 1.3]})
for ax in axes:
    ax.axvspan(T.COVID[0], T.COVID[1], color=T.SHADE, lw=0, zorder=0)
a = axes[0]
a.plot(idx, np.exp(yy) / 1e3, color=T.INK, lw=1.4, label="Actual")
a.plot(idx, np.exp(lvl) / 1e3, color=T.C["total"], lw=2.4, label="Trend level (without season, events and Diwali)")
a.set_title("Total passengers per day, thousands")
a.legend(loc="upper left")
a.text(pd.Timestamp("2020-04-15"), 0.06, "COVID: no data", transform=a.get_xaxis_transform(), fontsize=8, color=T.INK2)
axes[1].plot(idx, (np.exp(seas) - 1) * 100, color=T.C["total"])
axes[1].axhline(0, color=T.REF, lw=1)
axes[1].set_title("Seasonal effect, % (allowed to change over time, but estimated as almost constant)")
axes[2].bar(idx, (np.exp(ev_eff) - 1) * 100, width=25, color=T.INK2, label="Events")
axes[2].plot(idx, (np.exp(cal_eff) - 1) * 100, color=T.C["total"], lw=1.4, label="Diwali")
axes[2].axhline(0, color=T.REF, lw=1)
axes[2].set_title("Events and Diwali, %")
axes[2].legend(loc="lower left")
fig.tight_layout()
T.save(fig, "model_06_uc_components_passengers_total")
plt.show()

amp = (np.exp(seas) - 1) * 100
amp_rows = {}
for s in ["passengers_domestic", "passengers_international", "passengers_total"]:
    y_, _, r_ = fits[s]
    a_ = (np.exp(pd.Series(r_.freq_seasonal[0].smoothed, index=y_.index).where(y_.notna())) - 1) * 100
    amp_rows[T.LABEL[s]] = a_.groupby(a_.index.year).agg(lambda v: v.max() - v.min() if v.notna().sum() == 12 else np.nan)
print("Seasonal amplitude (peak minus trough, % points), full calendar years with data:")
display(pd.DataFrame(amp_rows).dropna().T.round(1))

# %% [markdown]
# ## 9. Prophet cross-check: seasonality
# Prophet's seasonal pattern is fixed: one pattern estimated over 2016–2025. The UC pattern can change. The table compares the monthly effects (total passengers, %).

# %%
from prophet import Prophet  # noqa: E402

yb = T.log_per_day(mr, "passengers_total", "B").loc[:T.SELECT_END]
pm = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
pm.add_seasonality(name="yearly", period=365.25, fourier_order=5)
pm.fit(pd.DataFrame({"ds": yb.index, "y": yb.to_numpy()}).dropna())
p_seas = pm.predict(pd.DataFrame({"ds": pd.date_range("2025-01-01", periods=12, freq="MS")})).yearly.to_numpy()
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
cmp = pd.DataFrame({
    "UC, 2019": amp.loc["2019"].to_numpy(),
    "UC, Nov 2024 – Oct 2025": amp.loc["2024-11-01":"2025-10-01"].groupby(lambda d: d.month).mean().sort_index().to_numpy(),
    "Prophet (fixed)": (np.exp(p_seas) - 1) * 100,
}, index=months)
cmp.loc["peak − trough"] = cmp.max() - cmp.min()
display(cmp.round(1).T)

# %% [markdown]
# ## 10. Results
#
# **Checks.** All 11 pass: no leakage for UC and Prophet with events, Diwali and fog regressors in both designs, and the revised ex-ante rule behaves as intended.
#
# **Leaderboard (ex-ante, MASE averaged over 6 series and 12 horizons):**
#
# | Model | MASE | MAPE % | 80% / 95% PI coverage |
# |---|---|---|---|
# | **`uc_B`** (UC, fixed slope, design B, no regressors) | **0.71** | 4.9 | 82 / 94 |
# | `airline_B` (best baseline) | 0.75 | 5.3 | 82 / 94 |
# | `uc_B_events` (ex-post: 0.77) | 0.78 | 5.3 | 78 / 91 |
# | `uc_B_llt` (stochastic slope) | 0.80 | 6.0 | 83 / 94 |
# | `seasonal_naive` | 0.90 | 5.8 | 82 / 97 |
# | `prophet_B` | 0.98 | 7.3 | 40 / 67 |
# | `uc_A` | 1.08 | 8.8 | 50 / 70 |
# | `prophet_A` | 2.07 | 15.6 | 54 / 70 |
#
# **Decisions**
# 1. **Design B** (all data, COVID months missing). UC with design B beats design A at every horizon, significantly at 12 months (p = 0.001), as the airline model did in step 1. Post-COVID-only models also have intervals that are far too narrow.
# 2. **Fixed slope**, not stochastic: 0.71 vs 0.80, significant at 3 months (p = 0.002).
# 3. **No AR(1)**: its variance collapses to almost zero and AIC gets worse. The random-walk level already carries short-term momentum.
# 4. **`uc_B` is the best model so far.** It beats `airline_B` at every horizon, but not significantly (p = 0.26–0.52), and its intervals are honest. It is significantly better than seasonal naive one month ahead (p < 0.001). Beyond about 10 months seasonal naive is still hard to beat (0.83 vs 1.05 at 12 months; not significant).
# 5. **No regressor earns its place in the forecasting model:**
#    - **Events + Diwali:** worse (0.78 vs 0.71). No single event helps: added alone, each costs 0–0.017; removing any one from the set still leaves the model worse than with none. Even with the actual future events (ex-post) it scores 0.77. The losses are concentrated in May–Aug 2025 (chart in 6.1). The 2025 shocks overlapped, so a model that treats each one as temporary expects a rebound that did not come, while a model that carries the latest level forward does better. The CV has no origin after the runway reopened, so it cannot test the case where event dummies should help most: forecasting the recovery.
#    - **Diwali:** no CV gain (0.721 vs 0.714). The signs are as expected (the 10 days before Diwali −2 to −5%, the 10 days after +2 to +4%), but none is significant on its own.
#    - **Eid:** 0.710 vs 0.714, 0 of 6 coefficients significant → dropped.
#    - **Holi:** always in March in 2016–2026, so it cannot be separated from the March seasonal effect → not testable, dropped.
#    - **Fog:** domestic MASE 1.070 vs 1.088, not significant (−0.9% domestic flights per 100 fog hours, p = 0.11) → dropped, as the EDA expected.
# 6. **Prophet is dropped as a forecasting candidate.** It is worse in both designs (0.98 and 2.07) and its intervals are far too narrow (40% coverage at 80%). Its seasonal shape agrees with UC (Feb and Dec peaks, Jul–Sep trough), but its fixed pattern puts more weight on Oct–Nov and less on Jan–Mar.
#
# **Pre-registered for the holdout (step 4).** `uc_B` is the selected component model. `uc_B_events` will be scored alongside it as a declared secondary comparison, to test whether event dummies help once the shocks are over (Nov 2025 – Oct 2026). That result will be reported but will not change the selection.
#
# **Event impacts** (data to Oct 2025; table in Section 7, saved to `data/processed/event_impacts.csv`):
# - **Runway 10/28 closure:** −11.7% domestic flights [−18, −5], −8.0% total flights [−17, +2]. The operators' −7.5% lies inside both intervals. The domestic estimate is larger, probably because the Terminal 2 closure overlapped it.
# - **Go First:** −6.0% domestic flights (significant), but passengers only −2.7% (not significant). The flights went; most passengers moved to other airlines.
# - **Pakistan airspace closure:** −9.2% international passengers [−16, −2].
# - **Jet Airways:** −6.9% international flights [−12, −1].
# - **Operation Sindoor and the AI171 cuts:** too imprecise to state. They cover only part of a month and overlap other events.
# - **Totals:** the estimates for the 2025 events on the total series are unreliable (very wide intervals) because four events overlap in the same months. Use the segment series.
#
# **Seasonality is stable once the level can move.** The seasonal swing (peak minus trough) is about 8.5 points for domestic passengers, 15 for international and 9 for the total, and barely changed between 2016 and 2024. The EDA's larger post-COVID change (domestic 6 → 16 index points, by ratio to a moving-average trend) seems to come mostly from the 2022–23 recovery and the 2025 shocks, which that method counts as seasonality. This qualifies EDA finding 4. It is also why design B, which reuses the pre-COVID seasonal pattern, wins.
#
# **The bar for step 3:** MASE 0.71 (`uc_B`) with honest intervals.
