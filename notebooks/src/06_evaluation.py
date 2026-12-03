# %% [markdown]
# # IGI Airport: Evaluation, Combination and the Holdout (modelling step 4)
#
# Steps 1–3 compared 15 models on rolling-origin cross-validation (CV). This notebook:
# 1. applies the selection rules fixed in the plan ([`reports/modelling_plan.md`](../reports/modelling_plan.md), Section 5.4);
# 2. builds the **combination** pre-registered in step 3: the equal-weight mean of `uc_B`, `lgbm` and `airline_B`;
# 3. makes the forecasts **coherent** (domestic + international = total) and chooses the reconciliation method;
# 4. checks the residuals of the statistical members;
# 5. **freezes every choice in a file**, and only then
# 6. scores the **holdout** (Nov 2025 – Oct 2026) **once**.
#
# **Rules fixed before this notebook was run:**
# * **Final model:** the combination, unless its CV MASE is higher than `uc_B`'s, in which case `uc_B` (plan, Section 12).
# * **Combination:** geometric mean of the members' monthly totals (the mean in log space), for the point forecast and for each interval bound (quantile averaging).
# * **Reconciliation:** among bottom-up, OLS, WLS (structural) and MinT-shrink, the method with the lowest CV MASE. *Change from the plan:* the plan chose the method on the holdout. That would use the holdout for a decision and then report the same holdout as an unbiased test, so the choice is made on the CV instead.
# * **Holdout:** forecasts from the Oct 2025 origin for Nov 2025 – Oct 2026, for the final model, its members, `uc_B_events` (the secondary comparison declared in step 2) and seasonal naive. Nothing is changed afterwards.

# %%
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
import ts_lib as T  # noqa: E402

warnings.filterwarnings("ignore")
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)
T.set_style()
mr = T.load()
N_JOBS = 8
MEMBERS = ["uc_B", "lgbm", "airline_B"]
cv = pd.read_csv(T.CV_FILE, parse_dates=["origin", "date"])
cv = cv[cv["mode"] == "ex_ante"]
print(f"CV forecasts: {len(cv):,} rows, {cv.model.nunique()} models")

# %% [markdown]
# ## 1. Selection rules on the CV
# Rule 1 ranks by mean ex-ante MASE over 12 horizons and 6 series. Rule 2 drops any model that does not beat seasonal naive.

# %%
ea = T.score(cv, mr)
lb = T.leaderboard(ea)
sn = lb.loc["seasonal_naive", "MASE"]
lb["beats seasonal naive"] = np.where(lb.index == "seasonal_naive", "—", np.where(lb.MASE < sn, "yes", "no → dropped"))
display(lb.round(3))

# %% [markdown]
# ## 2. The combination
# Why combine: the members make different errors (step 3: LightGBM's errors correlate 0.82 with `uc_B`'s), so averaging cancels part of them. Averaging also reduces the risk of having picked the wrong single model from only 19 origins.

# %%
combo = T.combine(cv, MEMBERS)
ec = T.score(combo, mr)
lb2 = T.leaderboard(pd.concat([ea[ea.model.isin(MEMBERS + ["seasonal_naive"])], ec]))
display(lb2.round(3))
both = pd.concat([ea, ec])
by_h = both.groupby(["model", "series", "horizon"]).ase.mean().groupby(["model", "horizon"]).mean().unstack("horizon")
display(by_h.loc[lb2.index, [1, 3, 6, 9, 12]].round(3))
by_series = T.leaderboard(both[both.model.isin(lb2.index)], by=("model", "series")).MASE.unstack("series")[T.SERIES]
by_series.columns = [T.LABEL[c] for c in by_series.columns]
display(by_series.loc[lb2.index].round(2))

# %%
for m in MEMBERS:
    print(f"combo vs {m}")
    display(T.compare_models(both, "combo", m).round(3))

# %%
fig, ax = plt.subplots(figsize=(9.5, 5))
lines = [("combo", T.INK, "-", 2.4), ("uc_B", T.MODEL_C["uc_B"], "-", 2), ("lgbm", T.REF, "--", 1.8),
         ("airline_B", T.REF, ":", 1.8)]
for m, col, ls, lw in lines:
    s_ = by_h.loc[m]
    ax.plot(s_.index, s_.values, color=col, ls=ls, lw=lw, marker="o" if m == "combo" else None, ms=4)
T.end_labels(ax, [("combination" if m == "combo" else m, by_h.loc[m, 12]) for m, *_ in lines], x=12, min_gap=0.035)
ax.set_xticks(range(1, 13))
ax.set_xlim(0.7, 14.6)
ax.set_xlabel("Forecast horizon (months ahead)")
ax.set_ylabel("MASE")
ax.set_title("Combination vs its members: MASE by horizon, average of 6 series, CV (lower is better)")
fig.tight_layout()
T.save(fig, "model_09_combination_mase_by_horizon")
plt.show()

# %% [markdown]
# ## 3. Reconciliation: making domestic + international = total
# Each model forecasts the three series of a hierarchy separately, so the forecasts do not add up. Reconciliation adjusts them, in monthly totals, so that they do. All methods have the form *reconciled = S G × base*, where S says total = domestic + international:
#
# | Method | What it does |
# |---|---|
# | Bottom-up (`bu`) | Keeps domestic and international, sets total = their sum |
# | OLS (`ols`) | Moves all three series by the least total squared change |
# | WLS, structural (`wls`) | As OLS, but the total (2 bottom series) is allowed to move twice as much in variance terms |
# | MinT-shrink (`mint`) | Weights by the covariance of one-step errors (from `uc_B`, Oct 2022 to the origin), shrunk towards its diagonal; the minimum-variance method of Wickramasuriya et al. (2019) |
#
# Intervals: 4,000 joint draws of the three base forecasts (log-normal, matching each interval, correlated like `uc_B`'s one-step errors) are each reconciled, and the quantiles are taken. Everything at an origin uses data up to that origin only.

# %%
rec, rinfo = T.reconcile(combo, mr, details=True)
er = T.score(rec, mr)
lb3 = T.leaderboard(pd.concat([ec, er]))
display(lb3.round(4))
print("MinT: months of one-step errors, shrinkage intensity and the domestic-international error correlation")
display(rinfo.groupby("metric")[["months", "shrinkage", "corr_dom_intl"]].agg(["min", "max"]).round(2))

coh = []
for m, g in rec.groupby("model"):
    p = g.pivot_table(index=["origin", "date"], columns="series", values=["forecast", "lo95", "hi95"])
    gap = max((p["forecast"][f"{k}_domestic"] + p["forecast"][f"{k}_international"] - p["forecast"][f"{k}_total"]).abs().max()
              for k in T.METRICS)
    inside = ((p["lo95"] <= p["forecast"]) & (p["forecast"] <= p["hi95"])).all().all()
    coh.append((f"{m}: domestic + international = total, intervals contain the forecast", gap < 1e-3 and inside))
display(pd.DataFrame(coh, columns=["check", "passed"]))
assert all(p for _, p in coh), "coherence check failed"
RECON = lb3.drop(index="combo").MASE.idxmin().split("_", 1)[1]
print(f"Chosen reconciliation method (lowest CV MASE): {RECON}")

# %% [markdown]
# ## 4. Residual checks on the statistical members
# Rule 4 of the plan. Each member is fitted to data up to Oct 2025 (the end of the selection window). The one-step standardised residuals are tested in two COVID-free windows: pre-COVID from Feb 2017 (after the first 13 months, which the filter needs to settle) and post-COVID from Oct 2022 (six months after the gap). Ljung–Box (12 lags) asks whether autocorrelation is left; Jarque–Bera asks whether the residuals are normal.

# %%
rows = []
for s in T.SERIES:
    y = T.log_per_day(mr, s, "B").loc[:T.SELECT_END]
    fits = {"uc_B": T.uc_model(y, None, "lldt").fit(disp=False, maxiter=1000),
            "airline_B": SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)}
    for m, r in fits.items():
        z = pd.Series(r.filter_results.standardized_forecasts_error[0], index=y.index)
        for w, (a, b) in {"pre-COVID": ("2017-02-01", "2020-02-01"), "post-COVID": ("2022-10-01", T.SELECT_END)}.items():
            zz = z.loc[a:b].dropna()
            rows.append({"model": m, "series": T.LABEL[s], "window": w, "n": len(zz),
                         "Ljung-Box p": acorr_ljungbox(zz, lags=[12]).lb_pvalue.iloc[0],
                         "Jarque-Bera p": jarque_bera(zz)[1]})
resid = pd.DataFrame(rows)
display(resid.pivot_table(index=["model", "series"], columns="window", values=["Ljung-Box p", "Jarque-Bera p"],
                          sort=False).round(3))
print("Share of tests with p < 0.05:", resid[["Ljung-Box p", "Jarque-Bera p"]].lt(0.05).mean().round(2).to_dict())

# %% [markdown]
# ## 5. Freeze the choices
# Everything decided on the CV is written to `data/processed/model_selection.json` **before** the holdout is computed. The holdout section reads its choices from this file.

# %%
final = f"combo_{RECON}" if lb2.loc["combo", "MASE"] <= lb.loc["uc_B", "MASE"] else "uc_B"
selection = {
    "frozen_on": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
    "final_model": final,
    "combination_members": MEMBERS,
    "combination_method": "geometric mean of monthly totals (mean in log space), point and interval bounds",
    "reconciliation": RECON,
    "cv_mase": {"final": round(float(lb3.loc[final, "MASE"] if final in lb3.index else lb.loc[final, "MASE"]), 4),
                "combo_unreconciled": round(float(lb2.loc["combo", "MASE"]), 4),
                **{m: round(float(lb.loc[m, "MASE"]), 4) for m in MEMBERS + ["seasonal_naive"]}},
    "holdout_models": ["seasonal_naive", "airline_B", "uc_B", "lgbm", "combo", f"combo_{RECON}",
                       "uc_B_events (ex-ante, ex-post)"],
}
T.SELECTION_FILE.write_text(json.dumps(selection, indent=2))
print(json.dumps(selection, indent=2))

# %% [markdown]
# ## 6. The holdout: Nov 2025 – Oct 2026, scored once
# One origin (Oct 2025), forecasts 1–12 months ahead. Every model is refitted on all data up to Oct 2025, exactly as at a CV origin. The holdout contains two events no training fold has seen: the **IndiGo crew-rules disruption** (2–10 Dec 2025) and the **opening of Noida airport** (15 Jun 2026).

# %%
frozen = json.loads(T.SELECTION_FILE.read_text())
members, recon_method, final = frozen["combination_members"], frozen["reconciliation"], frozen["final_model"]
ho, _ = T.holdout_forecasts({"seasonal_naive": (T.seasonal_naive, "A"),
                             "airline_B": (T.sarimax((0, 1, 1), (0, 1, 1, 12)), "B"),
                             "uc_B": (T.uc("lldt"), "B")}, mr, n_jobs=N_JOBS)
ho_ev, _ = T.holdout_forecasts({"uc_B_events": (T.uc("lldt"), "B")}, mr, X=lambda s: T.regressor_set(mr, s),
                               modes=("ex_ante", "ex_post"), n_jobs=N_JOBS)
ho_gbm = T.gbm_cv(mr, [T.SELECT_END], last=T.DATA_END, n_jobs=N_JOBS)
ho_all = pd.concat([ho, ho_ev, ho_gbm], ignore_index=True)
ho_ea = ho_all[ho_all["mode"] == "ex_ante"]
ho_combo = T.combine(ho_ea, members)
ho_rec = T.reconcile(ho_combo, mr, methods=(recon_method,))
holdout = pd.concat([ho_all, ho_combo, ho_rec], ignore_index=True)
T.save_cv(holdout, T.HOLDOUT_FILE)
assert holdout.date.min() == T.HOLDOUT[0] and holdout.date.max() == T.HOLDOUT[1] and holdout.actual.notna().all()
print(f"{len(holdout):,} holdout forecasts saved to data/processed/holdout_results.csv")

# %%
hs = T.score(holdout.assign(model=np.where(holdout["mode"] == "ex_post", holdout.model + " (ex-post)", holdout.model)), mr)
hlb = T.leaderboard(hs)
hlb.insert(0, "CV MASE", [lb3.MASE.get(m, lb2.MASE.get(m, lb.MASE.get(m, np.nan))) for m in hlb.index])
print("Holdout leaderboard (one origin: 12 months x 6 series)")
display(hlb.round(3))
hby_h = hs.groupby(["model", "horizon"]).ase.mean().unstack("horizon")
display(hby_h.loc[hlb.index, [1, 3, 6, 9, 12]].round(2))
hby_s = T.leaderboard(hs, by=("model", "series")).MASE.unstack("series")[T.SERIES].loc[hlb.index]
hby_s.columns = [T.LABEL[c] for c in hby_s.columns]
display(hby_s.round(2))

# %% [markdown]
# **Month by month.** Percentage error of the final model and of `uc_B` (forecast minus actual, % of actual), for the total series. With a single origin, differences between models are indicative only: there are 12 months, strongly correlated with each other, so no significance test is run.

# %%
pe = hs[hs.model.isin([final, "uc_B", "seasonal_naive"]) & hs.series.str.endswith("total")].assign(
    error_pct=lambda d: (d.forecast / d.actual - 1) * 100)
tab = pe.pivot_table(index="date", columns=["series", "model"], values="error_pct").round(1)
tab.index = tab.index.strftime("%b %Y")
display(tab)

# %%
fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4), sharex=True)
fin = holdout[holdout.model == final].set_index("date")
for i, metric in enumerate(T.METRICS):
    for j, seg in enumerate(T.SEGMENTS):
        ax, s = axes[i, j], f"{metric}_{seg}"
        hist = mr[s].loc["2024-01-01":T.DATA_END]
        f = fin[fin.series == s]
        k = 1e6 if metric == "passengers" else 1e3
        col = T.C[seg]
        ax.fill_between(f.index, f.lo95 / k, f.hi95 / k, color=col, alpha=0.12, lw=0)
        ax.fill_between(f.index, f.lo80 / k, f.hi80 / k, color=col, alpha=0.22, lw=0)
        ax.plot(f.index, f.forecast / k, color=col, lw=2)
        ax.plot(hist.index, hist / k, color=T.INK, lw=1.4)
        for d in ["2025-12-01", "2026-06-01"]:
            ax.axvline(pd.Timestamp(d), color=T.REF, lw=0.8, ls=":")
        ax.set_title(f"{T.LABEL[s]} ({'millions' if metric == 'passengers' else 'thousands'})", fontsize=10)
        T.month_axis(ax, interval=6)
axes[0, 0].text(pd.Timestamp("2025-12-10"), 0.04, "IndiGo", transform=axes[0, 0].get_xaxis_transform(), fontsize=8,
                color=T.INK2)
axes[0, 0].text(pd.Timestamp("2026-06-10"), 0.04, "Noida opens", transform=axes[0, 0].get_xaxis_transform(),
                fontsize=8, color=T.INK2)
fig.suptitle(f"Holdout: final model ({final}) forecast from Oct 2025, 80% and 95% intervals; black = actual",
             x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout()
T.save(fig, "model_10_holdout_forecasts")
plt.show()

# %% [markdown]
# ## 7. Results
#
# ### On the CV (19 origins; choices made here)
# * **Selection rules.** 8 of the other 14 models beat seasonal naive. Dropped: `var`, `prophet_B`, `airline_A`, `airline_C`, `uc_A`, `prophet_A`.
# * **The combination is the best model on the CV:** MASE 0.695 against 0.714 for `uc_B`, the best single model. It gains at 6–12 months (0.98 vs 1.05 at 12 months) and loses a little at 1–3 months. The difference from `uc_B` is not significant at any horizon (DM p = 0.21–0.96); no pair of the top models differs significantly on 19 origins. Its intervals are somewhat wide (cover 88% / 97%), inherited from LightGBM.
# * **Reconciliation barely changes accuracy.** All four methods land within 0.004 of each other (OLS 0.6916, WLS 0.6919, MinT 0.6944, bottom-up 0.6950), and all are slightly better than the unreconciled combination (0.6955). OLS has the lowest CV MASE and is chosen. Its main value is coherence: domestic + international = total exactly, at every origin and horizon.
# * **Residual checks** (`uc_B` and `airline_B`, 24 tests each): Ljung–Box rejects in 1 of 24 (international movements before COVID, the Jet Airways year), so no autocorrelation is left over. Jarque–Bera rejects in 7 of 24, almost all post-COVID passenger series: the 2025 shocks give the errors heavy tails. Normal intervals can therefore be too narrow during shocks, although the CV coverage of `uc_B` was on target (82% / 94%).
# * **Frozen:** final model `combo_ols` (`uc_B` + `lgbm` + `airline_B`, OLS-reconciled), written to `data/processed/model_selection.json` before the holdout was computed.
#
# ### On the holdout (Nov 2025 – Oct 2026; scored once, nothing changed afterwards)
#
# | Model | CV MASE | Holdout MASE | Holdout MAPE % | 80% / 95% coverage |
# |---|---|---|---|---|
# | `airline_B` | 0.750 | **0.668** | 4.1 | 94 / 94 |
# | `uc_B` | 0.714 | 0.749 | 4.6 | 94 / 94 |
# | **`combo_ols` (final)** | **0.692** | 0.768 | 4.7 | 94 / 94 |
# | `seasonal_naive` | 0.904 | 0.833 | 4.9 | 89 / 94 |
# | `lgbm` | 0.744 | 0.969 | 5.8 | 82 / 97 |
# | `uc_B_events` (ex-ante = ex-post) | 0.776 | 1.324 | 8.6 | 56 / 81 |
#
# 1. **The final model passes, but does not win.** It beats the seasonal-naive floor (0.77 vs 0.83), its average error over the year ahead is 4.7%, and its 95% intervals cover 94% of the outcomes (the 80% intervals are too wide: 94%). `airline_B` and `uc_B` did better. The gap comes from LightGBM (0.97 on the holdout, 1.44 six months ahead), which pulled the combination down.
# 2. **One origin is weak evidence.** The holdout is 12 strongly correlated months from a single origin, dominated by two events no model could know about. The CV over 19 origins remains the better guide to ranking, so the frozen choice stands. The holdout's job is an honest estimate of the error to expect, and it gives one: about 4–5% a year ahead.
# 3. **What the holdout year looked like.** Every model **under-forecast Nov 2025 – May 2026**: the final model's total-passenger forecast was 3–9% too low in six of those seven months (December, the IndiGo month, was close). Traffic rebounded faster after the runway reopened than a model trained on the depressed 2025 level expected. The models then **over-forecast Jul – Oct 2026** (final model, total passengers: 4–7% too high), after Noida airport opened in June and took domestic traffic. Seasonal naive did well in late 2026 partly by coincidence: the 2025 months it copies were depressed by the runway closure, and the 2026 months by Noida.
# 4. **The event model (the secondary comparison declared in step 2) is the best model 1–3 months ahead** (MASE 0.28 at 1 month and 0.45 at 3 months, against 1.04–1.28 and 0.75–0.99 for the others). Knowing the runway closure had ended, it expected the rebound, which is exactly the case step 2 said the CV could not test. But it is the worst model 9–12 months ahead (2.1–2.8), because it carried the event-free level into the Noida period. Its ex-post forecasts equal its ex-ante ones: IndiGo and Noida were not in the training data, so their effects could not be estimated. As declared, this does not change the selection. It does suggest that event knowledge is valuable for short-term forecasts just after a shock ends.
#
# **For step 6 (final forecasts):** the final refit uses all data up to Oct 2026, which now includes five months after Noida opened. `uc_B`'s stochastic level absorbs that step automatically. The live-test file must be saved before AAI publishes the Nov 2026 figures.
