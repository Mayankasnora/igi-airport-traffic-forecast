# %% [markdown]
# # IGI Airport: Freight Forecasts (stretch goal)
#
# The plan ([`reports/modelling_plan.md`](../reports/modelling_plan.md), Section 1) lists freight (tonnes: domestic, international, total) as a stretch goal: *same pipeline, little extra effort*. This notebook runs the passenger pipeline (steps 1–4 and 6) on the three freight series:
# 1. rolling-origin CV with the same 19 origins (Mar 2024 – Sep 2025), horizons 1–12 and metrics;
# 2. selection, combination and reconciliation (domestic + international = total) on the CV only;
# 3. **freeze** the choices in `data/processed/model_selection_freight.json`, then score the **holdout** (Nov 2025 – Oct 2026) **once**;
# 4. final forecasts Nov 2026 – Dec 2027 from data through Oct 2026, saved as a **live test** (`live_test_freight.csv` and its SHA-256 manifest) before AAI publishes Nov 2026.
#
# Nothing from steps 1–6 is changed: freight has its own files (`cv_results_freight.csv`, `holdout_results_freight.csv`, `model_selection_freight.json`, `forecasts_freight_monthly.csv`).
#
# **One freight-specific change: design F.** Freight fell much less, and for much less time, than passengers during COVID (cargo flights kept flying). Total freight was below 80% of the same month in 2019 only from **Mar to Aug 2020**; from Sep 2020 it was at 83–105%. Design B (Mar 2020 – Mar 2022 missing) would throw away about 19 roughly normal months, so freight also gets **design F**: only Mar – Aug 2020 missing. Section 1 shows the numbers. Design F was fixed from this table before any model was run; the CV decides whether it helps.
#
# **Candidates** (the step-1 baselines and the members of the passenger model; no deep learning):
#
# | Model | Design | What it is |
# |---|---|---|
# | `seasonal_naive` | A | Same month last year: the floor every model must beat |
# | `ets_damped` | A | ETS(A, Ad, A), post-COVID data only |
# | `airline_A`, `airline_B`, `airline_F` | A, B, F | SARIMA(0,1,1)(0,1,1)12 |
# | `uc_B`, `uc_F` | B, F | Unobserved components: random-walk level, fixed slope, stochastic trigonometric seasonal |
# | `lgbm` | B | Global LightGBM over the three freight series, one model per horizon, settings fixed in step 3 |
#
# **Rules fixed before this notebook was run:**
# 1. **Ranking:** mean ex-ante MASE over 12 horizons and 3 series. Models that do not beat seasonal naive are dropped.
# 2. **Combination:** the geometric mean (mean in log space) of the **three best surviving model families** (ETS, SARIMA, UC, LightGBM), each represented by its best variant. One variant per family keeps the members different from each other, the reason for combining.
# 3. **Reconciliation and final model:** the combination and the best single model are each reconciled with bottom-up, OLS, WLS and MinT-shrink. The **final model is the reconciled forecast with the lowest CV MASE** (a final model must be coherent).
# 4. **Holdout:** one origin (Oct 2025), scored once for the final model, its base forecast, the members, the best single model and seasonal naive. Nothing is changed afterwards.

# %%
import json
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
FS = T.FREIGHT                                   # freight_tonnes_{domestic, international, total}
METRIC = ("freight_tonnes",)
STAT = {"seasonal_naive": (T.seasonal_naive, "A"), "ets_damped": (T.ets(damped=True), "A"),
        "airline_A": (T.sarimax(), "A"), "airline_B": (T.sarimax(), "B"), "airline_F": (T.sarimax(), "F"),
        "uc_B": (T.uc("lldt"), "B"), "uc_F": (T.uc("lldt"), "F")}
FAMILY = {"ets_damped": "ETS", "airline_A": "SARIMA", "airline_B": "SARIMA", "airline_F": "SARIMA",
          "uc_B": "UC", "uc_F": "UC", "lgbm": "LightGBM"}
print(f"Freight data {mr[FS].dropna().index.min():%b %Y} - {mr[FS].dropna().index.max():%b %Y}; "
      f"{len(STAT) + 1} candidate models")

# %% [markdown]
# ## 1. How long was freight disrupted by COVID?
# Freight per day as a % of the same month in 2019, Mar 2020 – Mar 2022, with total passengers for contrast.

# %%
rows = FS + ["passengers_total"]
pdy = mr[rows].loc[:T.DATA_END].div(mr.loc[:T.DATA_END].index.days_in_month, axis=0)
b19 = pdy.loc["2019"].set_axis(range(1, 13))
win = pdy.loc[T.COVID[0]:T.COVID[1]]
pct = pd.DataFrame(win.to_numpy() / b19.loc[win.index.month].to_numpy() * 100, index=win.index, columns=rows)
tab = pct.T.round(0)
tab.columns = tab.columns.strftime("%b %y")
tab.index = [T.LABEL.get(r, r) for r in rows]
display(tab)
below = pct.index[pct["freight_tonnes_total"] < 80]
print(f"Total freight below 80% of 2019: {below.min():%b %Y} - {below.max():%b %Y} ({len(below)} months)")
assert list(below) == list(pd.date_range(*T.FREIGHT_COVID, freq="MS"))

# %% [markdown]
# ## 2. Leakage checks
# As in steps 1–3: each check forecasts from the Jul 2025 origin with the real data and with every value after Jul 2025 corrupted. The forecasts must be identical. The LightGBM check covers all three freight series and the earlier forecasts behind its intervals.

# %%
o = pd.Timestamp("2025-07-01")
yF = T.log_per_day(mr, "freight_tonnes_total", "F")
checks = [("Design F: exactly Mar - Aug 2020 missing",
           list(yF.index[yF.isna()]) == list(pd.date_range(*T.FREIGHT_COVID, freq="MS")))]
for name in ("airline_F", "uc_F"):
    fn, d = STAT[name]
    checks.append((f"No leakage: {name} (freight, total)",
                   T.leakage_test(fn, T.log_per_day(mr, "freight_tonnes_total", d), o)))
checks.append(("No leakage: lgbm (three freight series)",
               T.leakage_test_panel(lambda m, oo: T.gbm_cv(m, oo, last=T.DATA_END, n_jobs=N_JOBS, series=FS), mr, o)))
display(pd.DataFrame(checks, columns=["check", "passed"]))
assert all(p for _, p in checks), "leakage check failed"

# %% [markdown]
# ## 3. Cross-validation

# %%
t0 = time.perf_counter()
cv_stat, runlog = T.run_cv(STAT, mr, series=FS, n_jobs=N_JOBS)
cv_gbm, gbm_imp = T.gbm_cv(mr, n_jobs=N_JOBS, details=True, series=FS)
cv = pd.concat([cv_stat, cv_gbm], ignore_index=True)
T.save_cv(cv, T.FREIGHT_CV_FILE)
print(f"{len(cv):,} forecasts saved to data/processed/{T.FREIGHT_CV_FILE.name} "
      f"({time.perf_counter() - t0:.0f} s); convergence warnings: {int(runlog.convergence_warnings.sum())}")
display(runlog[runlog.convergence_warnings > 0])

# %%
want = {(oo, d, s) for oo in T.CV_ORIGINS for d in T.future_index(oo, T.H_MAX, T.SELECT_END) for s in FS}
keys = {m: set(zip(g.origin, g.date, g.series)) for m, g in cv.groupby("model")}
out_checks = {
    f"every model has the same {len(want)} forecasts (19 origins, h = 1-12, 3 series)": all(k == want for k in keys.values()),
    "no target after Oct 2025 (holdout kept out)": cv.date.max() <= T.SELECT_END,
    "every target has an actual value": cv.actual.notna().all(),
    "lo95 <= lo80 <= forecast <= hi80 <= hi95": bool(((cv.lo95 <= cv.lo80) & (cv.lo80 <= cv.forecast)
                                                      & (cv.forecast <= cv.hi80) & (cv.hi80 <= cv.hi95)).all()),
}
for k, v in out_checks.items():
    print(f"{'PASS' if v else 'FAIL'}  {k}")
assert all(out_checks.values())

# %% [markdown]
# ## 4. Leaderboard (rule 1)

# %%
ea = T.score(cv, mr)
lb = T.leaderboard(ea)
sn = lb.loc["seasonal_naive", "MASE"]
lb["beats seasonal naive"] = np.where(lb.index == "seasonal_naive", "—", np.where(lb.MASE < sn, "yes", "no → dropped"))
display(lb.round(3))
by_series = T.leaderboard(ea, by=("model", "series")).MASE.unstack("series")[FS].loc[lb.index]
by_series.columns = [T.LABEL[c] for c in by_series.columns]
display(by_series.round(2))

# %% [markdown]
# **Does design F help?** Diebold–Mariano tests (HLN correction) of each design-F model against its design-B version, and of the best model against seasonal naive, at 1, 3, 6 and 12 months.

# %%
ok = lb[(lb.index != "seasonal_naive") & (lb.MASE < sn)]
BEST = ok.MASE.idxmin()
for m1, m2 in [("uc_F", "uc_B"), ("airline_F", "airline_B"), (BEST, "seasonal_naive")]:
    print(f"{m1} vs {m2}")
    display(T.compare_models(ea, m1, m2).round(3))

# %% [markdown]
# ## 5. The combination (rule 2)

# %%
fam = ok.assign(family=ok.index.map(FAMILY))
per_family = fam.loc[fam.groupby("family").MASE.idxmin()].sort_values("MASE")
display(per_family[["family", "MASE"]].round(3))
MEMBERS = list(per_family.index[:3])
assert len(MEMBERS) >= 2, "fewer than two model families beat seasonal naive: no combination"
combo = T.combine(cv, MEMBERS)
ec = T.score(combo, mr)
print(f"Members: {MEMBERS}; best single model: {BEST}")
display(T.leaderboard(pd.concat([ea[ea.model.isin(MEMBERS + [BEST, "seasonal_naive"])], ec])).round(3))

# %% [markdown]
# ## 6. Reconciliation and the final model (rule 3)
# The four methods are those of step 4 (OLS moves all three series by the least total squared change; WLS lets the total move more; MinT-shrink weights by the covariance of `uc_B`'s one-step errors; bottom-up sets total = domestic + international). Intervals come from 4,000 correlated draws, each reconciled.

# %%
rec_c, rinfo = T.reconcile(combo, mr, metrics=METRIC, details=True)
rec = pd.concat([rec_c, T.reconcile(cv[cv.model == BEST], mr, metrics=METRIC)], ignore_index=True)
er = T.score(rec, mr)
lb_rec = T.leaderboard(er)
FINAL = lb_rec.MASE.idxmin()
BASE, RECON = FINAL.rsplit("_", 1)
display(T.leaderboard(pd.concat([ec, ea[ea.model == BEST], er])).round(4))
print("MinT: months of one-step errors, shrinkage intensity and the domestic-international error correlation")
display(rinfo[["months", "shrinkage", "corr_dom_intl"]].agg(["min", "max"]).round(2))
p = rec.pivot_table(index=["model", "origin", "date"], columns="series", values="forecast")
gap = (p["freight_tonnes_domestic"] + p["freight_tonnes_international"] - p["freight_tonnes_total"]).abs().max()
print(f"Largest |domestic + international - total| after reconciliation: {gap:.2e} tonnes")
assert gap < 1e-3
print(f"Final model (lowest CV MASE among the reconciled forecasts): {FINAL} = {BASE} reconciled with {RECON}")

# %% [markdown]
# ## 7. Freeze the choices
# Written to `data/processed/model_selection_freight.json` **before** the holdout is computed. The holdout and the final forecasts read their choices from this file. The choices were frozen on the first run (3 Dec 2026, 22:17). A re-run recomputes the CV and stops if it no longer gives the same choices; if it does, the file keeps its original time.

# %%
both = pd.concat([ea, ec, er])
cvm = T.leaderboard(both).MASE
selection = {
    "frozen_on": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
    "series": FS,
    "final_model": FINAL,
    "base_forecast": BASE,
    "reconciliation": RECON,
    "combination_members": MEMBERS,
    "combination_method": "geometric mean of monthly totals (mean in log space), point and interval bounds",
    "best_single_model": BEST,
    "designs": {m: d for m, (_, d) in STAT.items()} | {"lgbm": "B"},
    "freight_covid_months_missing_in_design_F": [str(T.FREIGHT_COVID[0].date()), str(T.FREIGHT_COVID[1].date())],
    "cv_mase": {m: round(float(cvm[m]), 4) for m in [FINAL, "combo", BEST] + MEMBERS + ["seasonal_naive"]},
    "holdout_models": sorted(set([FINAL, BASE, BEST, "combo", "seasonal_naive"] + MEMBERS)),
}
if T.FREIGHT_SELECTION_FILE.exists():           # a re-run must reproduce the frozen choices exactly
    old = json.loads(T.FREIGHT_SELECTION_FILE.read_text())
    new = json.loads(json.dumps(selection))
    if {k: v for k, v in old.items() if k != "frozen_on"} != {k: v for k, v in new.items() if k != "frozen_on"}:
        raise RuntimeError("the CV no longer reproduces the frozen choices in model_selection_freight.json")
    selection["frozen_on"] = old["frozen_on"]
    print(f"Re-run: the CV reproduces the choices frozen on {old['frozen_on']}; the file is unchanged.")
T.FREIGHT_SELECTION_FILE.write_text(json.dumps(selection, indent=2))
print(json.dumps(selection, indent=2))

# %% [markdown]
# ## 8. The holdout: Nov 2025 – Oct 2026, scored once
# One origin (Oct 2025), forecasts 1–12 months ahead, every model refitted on data up to Oct 2025 exactly as at a CV origin.

# %%
frozen = json.loads(T.FREIGHT_SELECTION_FILE.read_text())
FINAL, BASE, RECON = frozen["final_model"], frozen["base_forecast"], frozen["reconciliation"]
MEMBERS, BEST = frozen["combination_members"], frozen["best_single_model"]
need = sorted(set(MEMBERS + [BEST, "seasonal_naive"]))
ho, _ = T.holdout_forecasts({m: STAT[m] for m in need if m != "lgbm"}, mr, series=FS, n_jobs=N_JOBS)
parts = [ho] + ([T.gbm_cv(mr, [T.SELECT_END], last=T.DATA_END, n_jobs=N_JOBS, series=FS)] if "lgbm" in need else [])
ho_all = pd.concat(parts, ignore_index=True)
ho_combo = T.combine(ho_all, MEMBERS)
ho_base = ho_combo if BASE == "combo" else ho_all[ho_all.model == BASE]
ho_rec = T.reconcile(ho_base, mr, methods=(RECON,), metrics=METRIC)
holdout = pd.concat([ho_all, ho_combo, ho_rec], ignore_index=True)
T.save_cv(holdout, T.FREIGHT_HOLDOUT_FILE)
assert holdout.date.min() == T.HOLDOUT[0] and holdout.date.max() == T.HOLDOUT[1] and holdout.actual.notna().all()
print(f"{len(holdout)} holdout forecasts saved to data/processed/{T.FREIGHT_HOLDOUT_FILE.name}")

hs = T.score(holdout, mr)
hlb = T.leaderboard(hs)
hlb.insert(0, "CV MASE", [cvm.get(m, np.nan) for m in hlb.index])
print("Holdout leaderboard (one origin: 12 months x 3 series)")
display(hlb.round(3))
hby_s = T.leaderboard(hs, by=("model", "series")).MASE.unstack("series")[FS].loc[hlb.index]
hby_s.columns = [T.LABEL[c] for c in hby_s.columns]
display(hby_s.round(2))

# %% [markdown]
# **Month by month:** % error of the final model's median (forecast minus actual, % of actual) for each series, and of seasonal naive for the total.

# %%
pe = hs[(hs.model == FINAL) | ((hs.model == "seasonal_naive") & (hs.series == "freight_tonnes_total"))].assign(
    error_pct=lambda d: (d.forecast / d.actual - 1) * 100,
    col=lambda d: np.where(d.model == FINAL, d.series.map(T.LABEL), "Seasonal naive, total"))
tab = pe.pivot_table(index="date", columns="col", values="error_pct").round(1)
tab.index = tab.index.strftime("%b %Y")
display(tab)

# %% [markdown]
# ## 9. Final forecasts Nov 2026 – Dec 2027 and the live test
# The frozen model refitted on all data up to Oct 2026, exactly as in step 6. If LightGBM is a member it covers 12 months (to Oct 2027), and Nov – Dec 2027 average the other members. The point forecast is the median; `mean` = median × exp(σ²/2) is for annual sums, and for the reconciled model the total's mean is the sum of the domestic and international means.

# %%
ORIGIN, H = T.DATA_END, 14
assert mr.loc[mr.index > ORIGIN, FS].isna().all().all()          # nothing after the origin is known
need_f = sorted(set(MEMBERS + ([BASE] if BASE != "combo" else [])))
stat_f, runlog_f = T.run_cv({m: STAT[m] for m in need_f if m != "lgbm"}, mr, series=FS, origins=[ORIGIN], h_max=H,
                            last=T.FORECAST_END, n_jobs=N_JOBS)
parts = [stat_f] + ([T.gbm_cv(mr, [ORIGIN], last=T.FORECAST_END, n_jobs=N_JOBS, series=FS)] if "lgbm" in need_f else [])
base = pd.concat(parts, ignore_index=True)
combo_f = T.combine(base, MEMBERS, min_members=max(len(MEMBERS) - 1, 1) if "lgbm" in MEMBERS else None)
base_f = combo_f if BASE == "combo" else base[base.model == BASE]
rec_f = T.reconcile(base_f, mr, methods=(RECON,), metrics=METRIC)
allf = T.add_mean(pd.concat([base, combo_f, rec_f], ignore_index=True), coherent=(FINAL,), metrics=METRIC)
final = allf[allf.model == FINAL].copy()
n_months = 12 if BASE == "lgbm" else H
months = pd.date_range(T._months(ORIGIN, 1), periods=n_months, freq="MS")
wide = {c: final.pivot(index="date", columns="series", values=c) for c in ("forecast", "mean")}
gap = {c: ((w["freight_tonnes_domestic"] + w["freight_tonnes_international"] - w["freight_tonnes_total"]).abs()
           / w["freight_tonnes_total"]).max() for c, w in wide.items()}
fchecks = {
    f"{3 * n_months} forecasts: {n_months} months x 3 series": len(final) == 3 * n_months and set(final.date) == set(months),
    "domestic + international = total (median and mean)": max(gap.values()) < 1e-9,
    "lo95 <= lo80 <= median <= hi80 <= hi95": bool(((final.lo95 <= final.lo80) & (final.lo80 <= final.forecast)
                                                    & (final.forecast <= final.hi80) & (final.hi80 <= final.hi95)).all()),
    "mean >= median, by less than 2%": bool(((final["mean"] >= final.forecast * (1 - 1e-12))
                                             & (final["mean"] < final.forecast * 1.02)).all()),
    "no actual value exists for any forecast month": final.actual.isna().all(),
}
for k, v in fchecks.items():
    print(f"{'PASS' if v else 'FAIL'}  {k}")
assert all(fchecks.values())

# %% [markdown]
# **Growth implied by each model:** the next 12 months (Nov 2026 – Oct 2027, sum of the means) against the last 12 months of actual freight (Nov 2025 – Oct 2026), in %.

# %%
last12 = mr.loc[T._months(ORIGIN, -11):ORIGIN, FS].sum()
nxt = allf[allf.date <= T._months(ORIGIN, 12)].groupby(["model", "series"])["mean"].sum().unstack("series")[FS]
growth = ((nxt / last12 - 1) * 100)
growth.columns = [T.LABEL[c] for c in growth.columns]
display(growth.round(1))
print("Last 12 months, actual (thousand tonnes): " + ", ".join(f"{T.LABEL[s]} {last12[s] / 1e3:,.1f}" for s in FS))

# %% [markdown]
# **Month by month:** the final model's median against the same month a year earlier (actual, or this forecast for Nov – Dec 2026), in %.

# %%
fm = wide["forecast"][FS]
prev = pd.concat([mr.loc[:ORIGIN, FS], fm]).reindex(fm.index - pd.DateOffset(years=1))
yoy = (fm / prev.to_numpy() - 1) * 100
yoy.index = yoy.index.strftime("%b %Y")
yoy.columns = [T.LABEL[c] for c in yoy.columns]
display(yoy.round(1))

# %% [markdown]
# **Saved files.** `forecasts_freight_monthly.csv` has every model's forecasts with the same columns as `forecasts_monthly.csv`. The live test is the final model's forecasts in `live_test_freight.csv`, stamped with the date and time, with its SHA-256 hash in `live_test_freight_manifest.json`. As in step 6, the function refuses to write once AAI data after Oct 2026 is in the dataset and never overwrites an existing file; `scripts/score_live_test.py` scores both live tests.

# %%
out = allf.rename(columns={"forecast": "median"})[["date", "series", "model", "median", "mean", "lo80", "hi80",
                                                    "lo95", "hi95"]].copy()
out["reconciled"] = out.model == FINAL
out.sort_values(["model", "series", "date"]).to_csv(T.FREIGHT_FORECAST_FILE, index=False, date_format="%Y-%m-%d")
print(f"{len(out)} rows saved to data/processed/{T.FREIGHT_FORECAST_FILE.name}")
man = T.save_live_test(final, FINAL, live_file=T.LIVE_FREIGHT_FILE, manifest=T.LIVE_FREIGHT_MANIFEST)
print(json.dumps(man, indent=2))
live = pd.read_csv(T.LIVE_FREIGHT_FILE, parse_dates=["date"]).merge(final[["date", "series", "forecast"]],
                                                                   on=["date", "series"])
print(f"Frozen file vs this run: {len(live)} forecasts, largest relative difference "
      f"{(live['median'] / live.forecast - 1).abs().max():.1e}")

# %% [markdown]
# ## 10. Charts

# %%
by_h = both.groupby(["model", "series", "horizon"]).ase.mean().groupby(["model", "horizon"]).mean().unstack("horizon")
print(f"{BASE} without reconciliation vs {FINAL}: largest difference in MASE at any horizon "
      f"{(by_h.loc[BASE] - by_h.loc[FINAL]).abs().max():.3f} (not drawn: the lines overlap)")
show = list(dict.fromkeys([FINAL, "combo"] + [m for m in MEMBERS + [BEST] if m not in (FINAL, BASE)]))
palette = ["#f2a600", "#008a17", "#6a4ce2", "#257de0"]          # validated categorical order (subset)
fig, ax = plt.subplots(figsize=(9.5, 5))
for i, m in enumerate(show):
    s_ = by_h.loc[m]
    if m == FINAL:
        ax.plot(s_.index, s_.values, color=T.INK, lw=2.4, marker="o", ms=4, label=f"final ({m})", zorder=5)
    else:
        ax.plot(s_.index, s_.values, color=palette[(i - 1) % len(palette)], lw=1.8,
                label="combination (rule 2)" if m == "combo" else m)
sn_h = by_h.loc["seasonal_naive"]
ax.plot(sn_h.index, sn_h.values, color=T.REF, lw=1.8, ls=":", label="seasonal naive")
ax.legend(loc="lower right", fontsize=9)
ax.set_xticks(range(1, 13))
ax.set_xlabel("Forecast horizon (months ahead)")
ax.set_ylabel("MASE")
ax.set_title("Freight: MASE by horizon, average of 3 series, CV (lower is better)")
fig.tight_layout()
T.save(fig, "model_16_freight_cv_mase_by_horizon")
plt.show()

# %%
fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4), sharex=True)
ho_fin = holdout[holdout.model == FINAL].set_index("date")
fin = final.set_index("date")
for j, seg in enumerate(T.SEGMENTS):
    s, col = f"freight_tonnes_{seg}", T.C[seg]
    hist = mr[s].loc["2024-01-01":ORIGIN]
    hist = hist / hist.index.days_in_month
    for i, (f, oo, what) in enumerate([(ho_fin[ho_fin.series == s], T.SELECT_END, "holdout, from Oct 2025"),
                                        (fin[fin.series == s], ORIGIN, "final, from Oct 2026")]):
        ax = axes[i, j]
        dd = f.index.days_in_month.to_numpy()
        ax.fill_between(f.index, f.lo95 / dd, f.hi95 / dd, color=col, alpha=0.12, lw=0)
        ax.fill_between(f.index, f.lo80 / dd, f.hi80 / dd, color=col, alpha=0.22, lw=0)
        ax.plot(f.index, f.forecast / dd, color=col, lw=2)
        ax.plot(hist.index, hist, color=T.INK, lw=1.4)
        ax.axvline(oo + pd.Timedelta(days=15), color=T.REF, lw=0.8, ls=":")
        ax.set_title(f"{T.LABEL[s]}: {what}", fontsize=10)
        T.month_axis(ax, interval=6)
for i in range(2):
    axes[i, 0].set_ylabel("tonnes per day")
fig.suptitle(f"Freight forecasts ({FINAL}), per day, 80% and 95% intervals; black = actual",
             x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout()
T.save(fig, "model_17_freight_forecasts")
plt.show()

# %% [markdown]
# ## 11. Results
#
# ### On the CV (19 origins; all choices made here)
# * **Design F helps a little.** Keeping Sep 2020 – Mar 2022 (freight was at 83–105% of 2019 then) lowers the CV MASE of both models that can use those months: UC 0.594 → 0.580 and airline 0.654 → 0.595. The gain is at 4–9 months for UC and at 4–12 months for the airline model (12 months: 0.94 → 0.83); at 1–3 months the two designs tie. Only one test is significant (airline at 6 months, DM p = 0.04), so the evidence is suggestive, not conclusive.
# * **Ranking:** `uc_F` 0.580, `uc_B` 0.594, `airline_F` 0.595, `airline_B` 0.654, `ets_damped` 0.780, `lgbm` 0.804, seasonal naive 0.955. Only `airline_A` (1.235) is dropped: with post-COVID data only, its error grows to 1.86 at 12 months.
# * **Domestic freight is the hard series.** The best models score 0.34–0.39 on total and international freight but 1.05 on domestic (seasonal naive: 1.78).
# * **The best model beats seasonal naive clearly only in the short run:** 0.45 vs 0.99 at 1 month and 0.41 vs 1.01 at 3 months (p < 0.001); at 6 and 12 months the gap (0.56 vs 1.05, 0.79 vs 0.84) is not significant.
# * **The combination did not help.** Rule 2 took the best model of each of the three best families: `uc_F`, `airline_F` and `ets_damped`. The combination (0.630) is worse than `uc_F` alone, because `ets_damped` is weak on domestic freight (MASE 1.54; its 80% intervals cover 35%). `uc_F` and `airline_F` are close to each other, so there was little to gain.
# * **Reconciliation barely matters:** the four methods applied to `uc_F` are within 0.003 of each other (MinT 0.5810, WLS 0.5819, OLS 0.5821, bottom-up 0.5835). MinT is the lowest.
# * **Frozen:** final model **`uc_F_mint`** (`uc_F`, MinT-reconciled), written to `model_selection_freight.json` before the holdout was computed. Its CV intervals are too wide: they cover 97% (80%) and 99.5% (95%).
# * 17 of the 399 model fits gave convergence warnings (airline and UC models). They were kept as they are, as in steps 1–3.
#
# ### On the holdout (Nov 2025 – Oct 2026; scored once, nothing changed afterwards)
#
# | Model | CV MASE | Holdout MASE | Holdout MAPE % | 80% / 95% coverage |
# |---|---|---|---|---|
# | `seasonal_naive` | 0.955 | **1.185** | 9.7 | 83 / 97 |
# | `combo` | 0.630 | 1.284 | 10.5 | 28 / 69 |
# | `uc_F` | 0.580 | 1.286 | 10.5 | 31 / 83 |
# | **`uc_F_mint` (final)** | **0.581** | 1.287 | 10.5 | 31 / 89 |
# | `airline_F` | 0.595 | 1.291 | 10.5 | 31 / 83 |
# | `ets_damped` | 0.780 | 1.291 | 10.8 | 25 / 42 |
#
# 1. **The final model fails the holdout.** No model beat seasonal naive: the final model scores 1.29 against 1.19, with an average error of 10.5% (4.5% on the CV).
# 2. **Why: freight grew much faster after the origin than before it.** The models started from Oct 2025, after a year in which freight barely grew (2025: +2.7%; Sep and Oct 2025 were 4–7% below 2024). From Apr 2026 total freight ran 9–23% above a year earlier, and international freight 10–36% above. Every model under-forecast: the final model's total was 7.5–14% too low in 11 of the 12 months (Mar 2026: −1.3%). Nothing like that happened at the 19 CV origins. The cause of the 2026 surge is not researched here.
# 3. **The intervals were too narrow for that year:** the final model's 80% intervals covered 31% of outcomes (CV: 97%) and its 95% intervals 89%.
# 4. **Domestic** forecasts were 4–12% too low for Nov 2025 – May 2026; the error then shrank to −4 to −5% (Jun – Aug 2026) and turned to +3 to +5% (Sep – Oct 2026).
#
# The statistical models land within 0.01 of each other on the holdout, so it says nothing against the CV ranking and the frozen choice stands. What it does say: when freight's trend shifts, monthly forecasts a year ahead can be off by 8–14%, more than twice the CV's average error.
#
# ### Final forecasts (Nov 2026 – Dec 2027) and the live test
# * **Next 12 months against the last 12 (sum of means):** total **+8.0%** (1.24 → about 1.34 million tonnes), international **+14.7%**, domestic **−5.1%**. The members agree on the total (+7.0 to +7.5%) but not on international (`airline_F` +15.4%, `ets_damped` +31.4%).
# * **International** carries forward the jump of Sep – Oct 2026 (about 2,600 tonnes a day, 27% and 36% above a year earlier). Against the same month a year earlier it is +12 to +19% until Aug 2027 (Mar 2027: +33%, against a weak Mar 2026), then +4 to +6% once compared with the high Sep – Oct 2026. The jump is only two months old. If it fades, these forecasts are too high: the opposite risk to the holdout year.
# * **Domestic** is 4–11% below a year earlier until Aug 2027, then 2.5–4.5% above. In 2024 and 2025, Sep – Oct were domestic freight's strongest months (17% and 6% above the year's average). In 2026 they were not (0% against the Jan – Oct average), so the model reads the underlying level as having slipped.
# * **Live test:** the final model's 42 forecasts were frozen in `data/processed/live_test_freight.csv` on 3 Dec 2026 at 22:17, with the SHA-256 hash in `live_test_freight_manifest.json`, before AAI published Nov 2026. `scripts/score_live_test.py` now scores both live tests (passengers and movements, and freight).
