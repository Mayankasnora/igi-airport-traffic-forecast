# %% [markdown]
# # IGI Airport: COVID Counterfactual (modelling step 5, Objective 3)
#
# **Question:** how many passengers did COVID cost IGI, and is traffic back on its old path?
#
# **Approach** (plan, Section 6): fit models to the **pre-COVID data only** (Jan 2016 – Feb 2020) and let them forecast Mar 2020 – Oct 2026, as if COVID had not happened. Each model gives 1,000 simulated paths, and so a distribution of the counterfactual and of everything computed from it:
# 1. **Passengers lost** in the COVID years (Mar 2020 – Mar 2022), and in total up to Oct 2026.
# 2. **How far below the old path** traffic is now (the last 12 months).
# 3. **Level loss or growth loss?** Over the last three years, is traffic growing at the old rate on a lower path (a one-off loss), or falling further behind (lasting damage)?
#
# **Design, fixed before the results were seen:**
#
# | Main model | Trend | Jet Airways (stopped flying 17 Apr 2019) |
# |---|---|---|
# | ETS damped, ETS(A,Ad,A) | Damped: growth fades | Jet effect removed before fitting and added back (the UC estimate, since ETS takes no regressors) |
# | SARIMA airline, (0,1,1)(0,1,1)₁₂ | Implied by double differencing | Step regressor |
# | UC: random-walk level, fixed slope, trigonometric seasonal (as `uc_B`) | Fixed growth rate | Step regressor |
# | ETS undamped, ETS(A,A,A) | Locally linear | As ETS damped |
#
# * **The answer is the range across the four main models**, because the trend assumption dominates it (plan, Section 6).
# * **Sensitivity:**
#   * without the Jet adjustment (SARIMA, UC, ETS damped);
#   * training data ending Mar 2019, before Jet's collapse and the 2019 slowdown (SARIMA, UC, ETS damped).
# * **The counterfactual world still loses Jet Airways:** the Jet step stays at 1 in the forecasts. Only COVID is removed.
# * **The gap window** for the level-vs-growth test is Nov 2023 – Oct 2026, the last three full years. All three passenger series were back above their 2019 level by Jun 2023 (EDA), so the window leaves out the rebound.
# * **The modelled quantity** is log passengers per day, as everywhere else. ETS uses heuristic initial states (first two years), which overfits less on four years of data.
# * **The ranges are somewhat too narrow.** The paths include each model's random shocks but not the uncertainty in its estimated parameters.

# %%
import sys
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from statsmodels.stats.diagnostic import acorr_ljungbox

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
import ts_lib as T  # noqa: E402

warnings.filterwarnings("ignore")
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)
T.set_style()
mr = T.load()

SER = ["passengers_total", "passengers_domestic", "passengers_international"]
N_SIM = 1000
JET = mr["ev_jet_airways"]
COVID_M = pd.date_range(T.COVID[0], T.COVID[1], freq="MS")             # Mar 2020 - Mar 2022, 25 months
AFTER = pd.date_range(T.COVID[0], T.DATA_END, freq="MS")                # Mar 2020 - Oct 2026
FIRST12, LAST12 = AFTER[:12], AFTER[-12:]                               # Mar 2020 - Feb 2021, Nov 2025 - Oct 2026
GAP_M = pd.date_range(*T.CF_GAP, freq="MS")                             # Nov 2023 - Oct 2026
MAR19 = pd.Timestamp("2019-03-01")
MODELS = {   # name: (kind, last training month, Jet Airways handling)
    "ets_damped_jet": ("ets_damped", T.CF_TRAIN_END, "offset"),
    "airline_jet": ("airline", T.CF_TRAIN_END, "step"),
    "uc_jet": ("uc", T.CF_TRAIN_END, "step"),
    "ets_jet": ("ets", T.CF_TRAIN_END, "offset"),
    "ets_damped_nojet": ("ets_damped", T.CF_TRAIN_END, "none"),
    "airline_nojet": ("airline", T.CF_TRAIN_END, "none"),
    "uc_nojet": ("uc", T.CF_TRAIN_END, "none"),
    "ets_damped_to_mar19": ("ets_damped", MAR19, "none"),
    "airline_to_mar19": ("airline", MAR19, "none"),
    "uc_to_mar19": ("uc", MAR19, "none"),
}
MAIN = ["ets_damped_jet", "airline_jet", "uc_jet", "ets_jet"]
NAME = {"ets_damped_jet": "ETS damped", "airline_jet": "SARIMA airline", "uc_jet": "UC", "ets_jet": "ETS undamped",
        "ets_damped_nojet": "ETS damped, no Jet adjustment", "airline_nojet": "SARIMA airline, no Jet step",
        "uc_nojet": "UC, no Jet step", "ets_damped_to_mar19": "ETS damped, data to Mar 2019",
        "airline_to_mar19": "SARIMA airline, data to Mar 2019", "uc_to_mar19": "UC, data to Mar 2019"}
COL = {"ets_damped_jet": "#6a4ce2", "airline_jet": "#f2a600", "uc_jet": "#ec4647", "ets_jet": "#008a17"}
act = mr[SER].loc[:T.DATA_END]
print(f"Training: {act.index[0]:%b %Y} - {T.CF_TRAIN_END:%b %Y} ({len(act.loc[:T.CF_TRAIN_END])} months); "
      f"counterfactual: {AFTER[0]:%b %Y} - {AFTER[-1]:%b %Y} ({len(AFTER)} months); {N_SIM:,} paths per model")

# %% [markdown]
# ## 1. The pre-COVID data
# Calendar-year totals. Growth was fast in 2016–18 and then stalled in 2019, when Jet Airways stopped flying. How much of that stall a model treats as trend decides how high its counterfactual goes.

# %%
pre = act.loc["2016":"2019"]
cy = pre.groupby(pre.index.year).sum()
tab = pd.concat({"passengers (M)": cy / 1e6, "growth %": cy.pct_change() * 100}, axis=1)
tab.columns = [f"{T.LABEL[s]}: {k}" for k, s in tab.columns]
display(tab.round(1))

# %% [markdown]
# ## 2. Fit the models and simulate the counterfactual
# `uc_jet` runs first for each series, because its Jet Airways estimate is used to adjust the ETS models.

# %%
beta_jet, P, INFO = {}, {}, {}
for s in SER:
    for name in ["uc_jet"] + [m for m in MODELS if m != "uc_jet"]:
        kind, end, jet = MODELS[name]
        y = T.log_per_day(mr, s, "C").loc[:end]
        dates = pd.date_range(T._months(end, 1), T.DATA_END, freq="MS")
        kw = {}
        if jet == "step":
            kw = dict(X=JET.loc[y.index].to_frame(), X_future=JET.loc[dates].to_frame())
        elif jet == "offset":
            kw = dict(offset=beta_jet[s] * JET, offset_future=beta_jet[s] * JET.loc[dates].to_numpy())
        paths, info = T.cf_simulate(kind, y, len(dates), n_sim=N_SIM, **kw)
        P[name, s] = pd.DataFrame((np.exp(paths) * dates.days_in_month.to_numpy()).T, index=dates)  # months x paths
        INFO[name, s] = info
        if name == "uc_jet":
            beta_jet[s] = info["params"]["beta.ev_jet_airways"]
conv = {f"{n} / {s}": i["converged"] for (n, s), i in INFO.items()}
print(f"{len(P)} models fitted; not converged: {[k for k, v in conv.items() if not v] or 'none'}")

# %% [markdown]
# **The Jet Airways effect** (% change in passengers once Jet had stopped, with 95% CI), as estimated by the two models that take it as a regressor. The UC estimate is the one given to the ETS models.

# %%
def jet_pct(name, s, key):
    b, se = INFO[name, s]["params"][key], INFO[name, s]["bse"][key]
    return f"{np.expm1(b) * 100:.1f} ({np.expm1(b - 1.96 * se) * 100:.1f} to {np.expm1(b + 1.96 * se) * 100:.1f})"


display(pd.DataFrame({"SARIMA airline": [jet_pct("airline_jet", s, "ev_jet_airways") for s in SER],
                      "UC": [jet_pct("uc_jet", s, "beta.ev_jet_airways") for s in SER]},
                     index=[T.LABEL[s] for s in SER]))
ets_par = pd.DataFrame({(NAME[n], T.LABEL[s]): INFO[n, s]["params"] for n in ("ets_damped_jet", "ets_jet") for s in SER}).T
display(ets_par.round(3))

# %% [markdown]
# ## 3. Checks
# **Residuals.** Ljung–Box test (12 lags) on each main model's training residuals, after the first 13 months (start-up of the differencing and the filters). Shown are p-values: below 0.05 means autocorrelation is left over. There are only 37 residuals per model.

# %%
lb = pd.DataFrame({T.LABEL[s]: {NAME[n]: acorr_ljungbox(INFO[n, s]["resid"].iloc[13:], lags=[12]).lb_pvalue.iloc[0]
                                for n in MAIN} for s in SER})
display(lb.round(3))

# %% [markdown]
# **The Mar 2019 models, out of sample.** Trained before Jet's collapse, they forecast Apr 2019 – Feb 2020 without knowing about it. Their miss over those 11 pre-COVID months shows how far the 2019 slump fell below the 2016–18 path, and can be compared with the Jet effect above.

# %%
pre_m = pd.date_range("2019-04-01", T.CF_TRAIN_END, freq="MS")
miss = pd.DataFrame({T.LABEL[s]: {NAME[n]: (act.loc[pre_m, s].sum() / P[n, s].loc[pre_m].median(axis=1).sum() - 1) * 100
                                  for n in ("ets_damped_to_mar19", "airline_to_mar19", "uc_to_mar19")} for s in SER})
print("Actual vs counterfactual median, Apr 2019 - Feb 2020, %")
display(miss.round(1))

# %% [markdown]
# ## 4. Passengers lost
# For each path, passengers lost = counterfactual minus actual, summed over the months. The result is the median across the 1,000 paths, with the 80% range and, in square brackets, the 95% range, in millions.
#
# For comparison, the EDA's naive path (each month of 2019, grown at the 2016–19 average rate) is recomputed. The EDA called it an upper bound.

# %%
def qtl(v, ps=(0.5, 0.1, 0.9, 0.025, 0.975)):
    return np.quantile(np.asarray(v, float), ps)


def rolling12(name, s):
    """Passengers over the 12 months to each month, under the counterfactual: actual months before the
    model's forecast start, simulated months after it (months x paths)."""
    L = P[name, s]
    pre = act[s].loc[:T._months(L.index[0], -1)]
    full = pd.concat([pd.DataFrame(np.repeat(pre.to_numpy()[:, None], L.shape[1], axis=1), index=pre.index), L])
    return full.rolling(12).sum().loc[L.index]


rows = []
for name in MODELS:
    for s in SER:
        L = P[name, s]
        lost_c = L.loc[COVID_M].sub(act.loc[COVID_M, s], axis=0).sum()
        lost_d = L.loc[AFTER].sub(act.loc[AFTER, s], axis=0).sum()
        pct12 = act.loc[LAST12, s].sum() / L.loc[LAST12].sum() * 100
        g_cf = (L.loc[LAST12].sum() / L.loc[FIRST12].sum()) ** (12 / (len(AFTER) - 12)) - 1
        r = dict(model=name, series=s, group="main" if name in MAIN else "sensitivity")
        for key, v in [("lost_covid", lost_c / 1e6), ("lost_to_date", lost_d / 1e6), ("last12_pct", pct12),
                       ("cf_growth_pct", g_cf * 100)]:
            r.update(dict(zip([f"{key}_{k}" for k in ("median", "lo80", "hi80", "lo95", "hi95")], qtl(v))))
        rows.append(r)
S = pd.DataFrame(rows)

# naive path from the EDA: same month of 2019 x (1 + 2016-19 growth rate) ^ years after 2019
g_naive = (cy.loc[2019] / cy.loc[2016]) ** (1 / 3) - 1
naive = pd.DataFrame({s: act[s].loc["2019"].to_numpy()[AFTER.month - 1] * (1 + g_naive[s]) ** (AFTER.year - 2019)
                      for s in SER}, index=AFTER)
naive_lost = (naive.loc[COVID_M] - act.loc[COVID_M]).sum() / 1e6
naive_pct = act.loc[LAST12].sum() / naive.loc[LAST12].sum() * 100


def fmt(r, key, d=1, br=True):
    f = f"{{:.{d}f}}"
    out = f"{f.format(r[key + '_median'])} ({f.format(r[key + '_lo80'])}-{f.format(r[key + '_hi80'])})"
    return out + (f" [{f.format(r[key + '_lo95'])}-{f.format(r[key + '_hi95'])}]" if br else "")


def table(key, d=1, br=True, models=MODELS):
    t = S[S.model.isin(models)].assign(v=lambda x: [fmt(r, key, d, br) for _, r in x.iterrows()]) \
        .pivot(index="model", columns="series", values="v").loc[list(models), SER]
    t.index, t.columns = [NAME[m] for m in t.index], [T.LABEL[c] for c in t.columns]
    return t


print("Passengers lost, Mar 2020 - Mar 2022 (millions): median (80% range) [95% range]")
t = table("lost_covid")
t.loc["Naive path (EDA)"] = [f"{naive_lost[s]:.1f}" for s in SER]
display(t)
print("Passengers lost, Mar 2020 - Oct 2026 (millions)")
display(table("lost_to_date", br=False))
print("Check: domestic + international vs total, median lost Mar 2020 - Mar 2022 (millions)")
m = S.set_index(["model", "series"]).lost_covid_median.unstack()
display(pd.DataFrame({"total": m.passengers_total, "domestic + international":
                      m.passengers_domestic + m.passengers_international}).loc[MAIN].rename(index=NAME).round(1))

# %% [markdown]
# ## 5. How far below the old path is traffic now?
# Passengers in the last 12 months (Nov 2025 – Oct 2026) as a % of the counterfactual for the same months, and the counterfactual's average growth from 2020–21 to 2025–26 (first 12 vs last 12 months, % a year).

# %%
print("Last 12 months as % of the counterfactual: median (80% range)")
t = table("last12_pct", d=0, br=False)
t.loc["Naive path (EDA)"] = [f"{naive_pct[s]:.0f}" for s in SER]
display(t)
print("Growth of the counterfactual, % a year: median (80% range)")
display(table("cf_growth_pct", br=False))

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.9))
for ax, s in zip(axes, SER):
    ax.axvspan(T.COVID[0], T.COVID[1] + pd.offsets.MonthEnd(0), color=T.SHADE, lw=0, zorder=0)
    a = act[s].rolling(12).sum().loc["2017-01-01":] / 1e6
    R = rolling12("uc_jet", s) / 1e6
    lo, hi = np.quantile(R.to_numpy(), [0.1, 0.9], axis=1)
    ax.fill_between(R.index, lo, hi, color=COL["uc_jet"], alpha=0.12, lw=0, label="UC, 80% range")
    for name in MAIN:
        med = rolling12(name, s).median(axis=1) / 1e6
        ax.plot(med.index, med, color=COL[name], lw=1.8, label=NAME[name])
    ax.plot(a.index, a, color=T.INK, lw=1.6, label="Actual")
    ax.set_title(f"{T.LABEL[s]}, last 12 months (millions)", fontsize=10)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(bottom=0)
axes[0].text(T.COVID[0], 0.03, " COVID", transform=axes[0].get_xaxis_transform(), fontsize=8, color=T.INK2)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.92), ncol=6, fontsize=9)
fig.suptitle("Counterfactual without COVID: models fitted to Jan 2016 - Feb 2020, medians of 1,000 paths",
             x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.86))
T.save(fig, "model_13_counterfactual_paths")
plt.show()

# %%
SHORT = {"ets_damped_jet": "ETS damped", "airline_jet": "SARIMA", "uc_jet": "UC", "ets_jet": "ETS"}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), sharey=True)
for ax, s in zip(axes, SER):
    a = act[s].rolling(12).sum().loc[AFTER].to_numpy()
    ax.axvspan(T.COVID[0], T.COVID[1] + pd.offsets.MonthEnd(0), color=T.SHADE, lw=0, zorder=0)
    ax.axvline(GAP_M[0], color=T.REF, lw=0.8, ls=":")
    ax.axhline(100, color=T.INK2, lw=1, ls="--")
    ends = []
    for name in MAIN:
        ratio = a[:, None] / rolling12(name, s).to_numpy() * 100
        med = np.median(ratio, axis=1)
        if name == "uc_jet":
            lo, hi = np.quantile(ratio, [0.1, 0.9], axis=1)
            ax.fill_between(AFTER, lo, hi, color=COL[name], alpha=0.12, lw=0)
        ax.plot(AFTER, med, color=COL[name], lw=1.8, label=NAME[name])
        ends.append((SHORT[name], med[-1]))
    T.end_labels(ax, ends, AFTER[-1], min_gap=6)
    ax.set_title(f"{T.LABEL[s]}: actual as % of the counterfactual", fontsize=10)
    ax.text(GAP_M[0], 0.03, " gap window", transform=ax.get_xaxis_transform(), fontsize=8, color=T.INK2)
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(AFTER[0], AFTER[-1] + pd.Timedelta(days=330))
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.92), ncol=4, fontsize=9)
fig.suptitle("Traffic over the last 12 months as % of the no-COVID path; flat after recovery = level loss, falling = "
             "growth loss; shaded = UC 80% range", x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.86))
T.save(fig, "model_14_counterfactual_ratio")
plt.show()

# %% [markdown]
# ## 6. Level loss or growth loss?
# Over the gap window (Nov 2023 – Oct 2026), the monthly log gap `log(actual / counterfactual median)` is regressed on time. The slope is how fast traffic is closing on (> 0) or falling behind (< 0) the old path, in % a year, with Newey–West standard errors (12 lags).
#
# * **Raw:** time only.
# * **Event-adjusted:** adds the post-COVID event dummies of the series (Pakistan airspace, Operation Sindoor, the AI171 wide-body cuts, the runway 10/28 closure, the IndiGo disruption and Noida). These shocks have nothing to do with COVID.
#
# The constant of the event-adjusted fit is the gap at Oct 2026 with the event effects removed. The verdict uses the event-adjusted slope: a 95% CI that includes 0 is read as a **level loss** (growth back at the old rate); a CI entirely below 0 as a **growth loss**; entirely above 0 as **catching up**.
#
# To make the verdicts easy to read, the table also shows two growth rates over the window: the **old path's growth** (the counterfactual median) and the **actual growth with the event effects removed**, which is (1 + old path growth) × (1 + slope) − 1. The actual data is the same for every model, so the verdicts differ only through the old path.

# %%
gap_rows = []
for name in MAIN:
    for s in SER:
        med = P[name, s].loc[GAP_M].median(axis=1)
        gap = np.log(act.loc[GAP_M, s] / med)
        ev = [c for c in T.series_events(s) if c != "ev_jet_airways"]
        raw, adj = T.cf_gap_trend(gap), T.cf_gap_trend(gap, mr[ev])
        verdict = "growth loss" if adj["slope_hi"] < 0 else "catching up" if adj["slope_lo"] > 0 else "level loss"
        old_g = ((med.loc[GAP_M[-12:]].sum() / med.loc[GAP_M[:12]].sum()) ** 0.5 - 1) * 100
        gap_rows.append(dict(model=name, series=s, old_growth=old_g,
                             actual_growth_adj=((1 + old_g / 100) * (1 + adj["slope"] / 100) - 1) * 100,
                             raw_slope=raw["slope"], raw_lo=raw["slope_lo"], raw_hi=raw["slope_hi"],
                             adj_slope=adj["slope"], adj_lo=adj["slope_lo"], adj_hi=adj["slope_hi"], adj_p=adj["p"],
                             gap_now=adj["level"], gap_now_lo=adj["level_lo"], gap_now_hi=adj["level_hi"],
                             events=", ".join(e[3:] for e in adj["events"]), verdict=verdict))
G = pd.DataFrame(gap_rows)
show = pd.DataFrame({
    "model": G.model.map(NAME), "series": G.series.map(T.LABEL),
    "old path growth %/yr": G.old_growth.round(1),
    "actual growth excl. events %/yr": G.actual_growth_adj.round(1),
    "raw slope %/yr (95% CI)": [f"{r.raw_slope:+.1f} ({r.raw_lo:+.1f} to {r.raw_hi:+.1f})" for r in G.itertuples()],
    "event-adjusted slope %/yr (95% CI)": [f"{r.adj_slope:+.1f} ({r.adj_lo:+.1f} to {r.adj_hi:+.1f})" for r in G.itertuples()],
    "gap at Oct 2026 excl. events %": [f"{r.gap_now:.0f} ({r.gap_now_lo:.0f} to {r.gap_now_hi:.0f})" for r in G.itertuples()],
    "verdict": G.verdict})
display(show.sort_values(["series", "model"]).set_index(["series", "model"]))
print("Event dummies used: " + "; ".join(f"{T.LABEL[s]}: {G[G.series == s].events.iloc[0]}" for s in SER))
raw_g = (act.loc[GAP_M[-12:]].sum() / act.loc[GAP_M[:12]].sum()) ** 0.5 - 1
print("Actual growth over the window, shocks included (Nov 2023 - Oct 2024 to Nov 2025 - Oct 2026, % a year): "
      + ", ".join(f"{T.LABEL[s]} {raw_g[s] * 100:.1f}" for s in SER))

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
order = MAIN + [m for m in MODELS if m not in MAIN]
ypos = {m: -(i + (1 if m not in MAIN else 0)) for i, m in enumerate(order)}
tot = S[S.series == "passengers_total"].set_index("model")
for ax, key, ref, xlabel in [(axes[0], "lost_covid", naive_lost["passengers_total"], "millions of passengers"),
                             (axes[1], "last12_pct", naive_pct["passengers_total"], "% of the counterfactual")]:
    for m in order:
        r, y, c = tot.loc[m], ypos[m], COL.get(m, T.INK2)
        ax.plot([r[f"{key}_lo95"], r[f"{key}_hi95"]], [y, y], color=c, lw=1.4, solid_capstyle="round")
        ax.plot([r[f"{key}_lo80"], r[f"{key}_hi80"]], [y, y], color=c, lw=5, solid_capstyle="round")
        ax.plot(r[f"{key}_median"], y, "o", color=c, ms=8, mec="white", mew=1.5)
    ax.axvline(ref, color=T.REF, lw=1.2, ls="--")
    ax.text(ref, 0.6, " naive path (EDA)", fontsize=8, color=T.INK2, va="bottom")
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=T.GRID)
    ax.grid(axis="y", visible=False)
axes[1].axvline(100, color=T.INK2, lw=1)
XMAX = 250                                         # one sensitivity range runs far beyond: clip and say so
axes[1].set_xlim(0, XMAX)
for m in order:
    if tot.loc[m, "last12_pct_hi95"] > XMAX:
        axes[1].annotate(f"95% range to {tot.loc[m, 'last12_pct_hi95']:.0f}% →", (XMAX, ypos[m] + 0.32), ha="right",
                         fontsize=8, color=T.INK2)
axes[0].set_yticks([ypos[m] for m in order])
axes[0].set_yticklabels([NAME[m] for m in order], fontsize=9)
axes[0].set_ylim(min(ypos.values()) - 0.7, 1.3)
axes[0].text(axes[0].get_xlim()[0], -4.5, "Sensitivity", fontsize=8, color=T.INK2, va="center")
axes[0].set_title("Passengers lost, Mar 2020 - Mar 2022", fontsize=10)
axes[1].set_title("Last 12 months (Nov 2025 - Oct 2026) as % of the counterfactual", fontsize=10)
fig.suptitle("Total passengers: median, 80% range (thick) and 95% range (thin) across 1,000 paths per model",
             x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
T.save(fig, "model_15_counterfactual_lost")
plt.show()

# %% [markdown]
# ## 7. Saved outputs
# * `data/processed/counterfactual.csv`: every model's monthly counterfactual from its first forecast month to Oct 2026, with the columns fixed in the plan plus the 80% range: `date, series, model, actual, cf_median, cf_lo80, cf_hi80, cf_lo95, cf_hi95`.
# * `data/processed/counterfactual_summary.csv`: one row per model and series, with passengers lost (Mar 2020 – Mar 2022 and to Oct 2026, millions), the last 12 months as % of the counterfactual, the counterfactual's growth, and the gap-trend results for the main models.

# %%
out = []
for (name, s), L in P.items():
    q = np.quantile(L.to_numpy(), [0.5, 0.1, 0.9, 0.025, 0.975], axis=1)
    out.append(pd.DataFrame({"date": L.index, "series": s, "model": name, "actual": act[s].reindex(L.index).to_numpy(),
                             "cf_median": q[0], "cf_lo80": q[1], "cf_hi80": q[2], "cf_lo95": q[3], "cf_hi95": q[4]}))
cf = pd.concat(out, ignore_index=True)
cf.to_csv(T.CF_FILE, index=False, date_format="%Y-%m-%d")
summary = S.merge(G.drop(columns="events"), on=["model", "series"], how="left")
summary.to_csv(T.CF_SUMMARY_FILE, index=False)
print(f"{len(cf):,} rows -> data/processed/{T.CF_FILE.name}; {len(summary)} rows -> data/processed/{T.CF_SUMMARY_FILE.name}")

# %% [markdown]
# ## 8. Results
#
# ### How many passengers did COVID cost?
# * **About 92–109 million passengers in Mar 2020 – Mar 2022** (medians of the four main models; 80% ranges from 75M to 132M).
#   * That is 1.3 to 1.6 years of 2019 traffic (68.5M).
#   * Domestic accounts for 64–77M and international for 27–30M.
# * **This answer is robust.** Over the first two years the models' trends have not had time to diverge much. The Jet Airways adjustment changes it by 2–3M. Training only to Mar 2019 gives 68–96M.
# * **The EDA's naive figure (95M) is not an upper bound** (as the EDA expected): three of the four models give more.
#   * The naive path grows at the 2016–19 average (7.2% a year), which includes the 2019 drop when Jet Airways stopped flying.
#   * The models treat that drop as a one-off step (Jet: −5% of total passengers, not significant) and keep the faster underlying growth of early 2020.
# * **The cumulative loss to Oct 2026 is not well determined:** 124M (ETS damped) to 358M (ETS undamped), with 80% ranges from 28M to 594M. After 2022 the answer depends almost entirely on the trend assumed.
#
# ### Is traffic back on its old path?
# * **It depends on the old path, and the four models disagree.** In the last 12 months traffic was:
#   * **96%** of the damped-ETS path (growth fading after 2019);
#   * **50–58%** of the undamped paths (UC, SARIMA, ETS), which continue the 2016–18 boom at 10–14% a year.
#   * The naive path gives 73%.
# * **The gap is domestic.** International traffic is at or above its old path in three of the four models (96–127%; UC: 82%), because international growth had already flattened in 2019. Domestic traffic is at 47–51% of the boom path, and at 92% of the damped one.
#
# ### Level loss or growth loss?
# * **Underlying post-COVID growth is about 7–8% a year for total passengers** (Nov 2023 – Oct 2026, with the 2025–26 shocks removed). It is 6.6–7.1% for domestic and 5.0–5.8% for international. With the shocks, growth was only 2.5% a year.
#   * This number is the same in every model, because it comes from the actual data.
# * **Against the long-run pre-COVID rate, it is mostly a level loss.** The 2016–19 average was 7.2% (total), 7.1% (domestic) and 7.3% (international). Total and domestic traffic grow about as fast as before COVID, on a lower path. International grows about 2 points slower.
# * **Against the 2016–18 boom, it is a growth loss.** The undamped paths grow at 10–14% a year, and traffic falls further behind them by 2–5 points a year:
#   * UC: −2.9% a year (95% CI −4.4 to −1.4);
#   * ETS undamped: −5.3%;
#   * SARIMA: −1.6%, borderline.
# * **Against the damped path, traffic is catching up** (+5.9% a year), because that path grows only about 1% a year by 2024–26.
# * **The data cannot settle which old path is right.** Four years of pre-COVID data cover an unusual boom that was already slowing in 2019.
#   * The firm conclusions are a large one-off loss, plus underlying growth back at the 2016–19 average but not at the 2016–18 pace.
#
# ### Checks and caveats
# * **Residuals:** no autocorrelation is left in the main models' training residuals (Ljung–Box p = 0.16–0.77). The total's counterfactual loss is within 4M of domestic + international.
# * **The training end matters.**
#   * Models trained only to Mar 2019 under-predicted Apr 2019 – Feb 2020 by 2–7%, even though Jet Airways stopped flying in that period.
#   * Their trend was pulled down by the weak months just before, probably because Jet Airways was already cutting flights before its final suspension. The event calendar records only the suspension date.
# * **Unknowable truth:** a world without COVID cannot be observed, so the models cannot be validated on it. The spread across models is the honest uncertainty.
# * **The ranges are too narrow:**
#   * they leave out parameter uncertainty;
#   * the pre-COVID sample is short (50 months);
#   * the event-adjusted growth relies on event estimates from a 36-month window with up to six event dummies.
