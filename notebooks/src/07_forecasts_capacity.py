# %% [markdown]
# # IGI Airport: Final Forecasts and Capacity Scenarios (modelling step 6)
#
# Step 4 froze the final model in `data/processed/model_selection.json`: **`combo_ols`**, the equal-weight combination (in log space) of `uc_B`, `lgbm` and `airline_B`, reconciled with OLS so that domestic + international = total. This notebook:
# 1. refits it on **all data up to Oct 2026** and forecasts **Nov 2026 – Dec 2027** month by month, with 80% and 95% intervals;
# 2. saves those forecasts as the **live test**: a file stamped with the date and a SHA-256 hash, written before AAI publishes the Nov 2026 figures, so the forecasts can be scored honestly as each month comes out;
# 3. compares traffic today with the airport's capacity (about 100 million passengers a year after Phase 3A, about 2,000 aircraft movements a day);
# 4. builds **annual scenarios** to FY2034-35 and reports the year each capacity threshold (80%, 90%, 100%) is crossed, with uncertainty.
#
# **No model choice is made here.** The model, its members and the combination and reconciliation methods are read from the frozen file, and the holdout is not used again. The scenario assumptions in Section 4 are stated before the scenario results are computed.

# %%
import json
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
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)
T.set_style()
mr = T.load()
N_JOBS = 8
frozen = json.loads(T.SELECTION_FILE.read_text())
FINAL, MEMBERS, RECON = frozen["final_model"], frozen["combination_members"], frozen["reconciliation"]
ORIGIN, H = T.DATA_END, 14
assert mr.loc[mr.index > ORIGIN, T.SERIES].isna().all().all()      # nothing after the origin is known
print(f"Final model {FINAL} (frozen {frozen['frozen_on']}): members {MEMBERS}, reconciliation {RECON}")
print(f"Origin {ORIGIN:%b %Y}; forecasts {T._months(ORIGIN, 1):%b %Y} - {T.FORECAST_END:%b %Y} ({H} months)")

# %% [markdown]
# ## 1. Final refit and forecasts to Dec 2027
# Each member is fitted exactly as in the CV, now on all data up to Oct 2026 (design B: the COVID months are missing):
# * `uc_B` and `airline_B` forecast all 14 months (Nov 2026 – Dec 2027);
# * `lgbm` has one model per horizon for 1–12 months (step 3), so it covers Nov 2026 – Oct 2027 only. Nov and Dec 2027 are therefore the combination of the other two members. The size of the step this can cause is checked below.
#
# The combination is then reconciled with OLS. The point forecast is the **median** (plain `exp` of the log forecast). A bias-adjusted **mean** is added for summing months into annual totals (plan, Section 1): `mean = median × exp(σ²/2)`, with σ from the width of the 80% interval. For the reconciled model, the total's mean is the sum of the domestic and international means.

# %%
stat, runlog = T.run_cv({"uc_B": (T.uc("lldt"), "B"), "airline_B": (T.sarimax((0, 1, 1), (0, 1, 1, 12)), "B")},
                        mr, origins=[ORIGIN], h_max=H, last=T.FORECAST_END, n_jobs=N_JOBS)
gbm = T.gbm_cv(mr, [ORIGIN], h_max=T.H_MAX, last=T.FORECAST_END, n_jobs=N_JOBS)
base = pd.concat([stat, gbm], ignore_index=True)
combo = T.combine(base, MEMBERS, min_members=2)
rec = T.reconcile(combo, mr, methods=(RECON,))
allf = T.add_mean(pd.concat([base, combo, rec], ignore_index=True), coherent=(FINAL,))
final = allf[allf.model == FINAL].copy()
display(runlog)
print(f"{len(allf)} forecasts: " + ", ".join(f"{m} {n}" for m, n in allf.model.value_counts().sort_index().items()))

# %% [markdown]
# **Checks.**

# %%
months = pd.date_range(T._months(ORIGIN, 1), T.FORECAST_END, freq="MS")
wide = {c: final.pivot(index="date", columns="series", values=c) for c in ("forecast", "mean")}
gap = {c: max(((w[f"{m}_domestic"] + w[f"{m}_international"] - w[f"{m}_total"]).abs() / w[f"{m}_total"]).max()
              for m in T.METRICS) for c, w in wide.items()}
span = base.groupby("model").date.agg(["min", "max"])
checks = {
    "84 forecasts: 14 months x 6 series": len(final) == 84 and set(final.date) == set(months),
    "domestic + international = total (median)": gap["forecast"] < 1e-9,
    "domestic + international = total (mean)": gap["mean"] < 1e-9,
    "lo95 <= lo80 <= median <= hi80 <= hi95": bool((final.lo95 <= final.lo80).all() & (final.lo80 <= final.forecast).all()
                                                   & (final.forecast <= final.hi80).all() & (final.hi80 <= final.hi95).all()),
    "mean >= median, by less than 2%": bool(((final["mean"] >= final.forecast * (1 - 1e-12))
                                             & (final["mean"] < final.forecast * 1.02)).all()),
    "lgbm covers Nov 2026 - Oct 2027; uc_B and airline_B to Dec 2027":
        span.loc["lgbm", "max"] == pd.Timestamp("2027-10-01") and (span.loc[["uc_B", "airline_B"], "max"] == T.FORECAST_END).all(),
    "no actual value exists for any forecast month": final.actual.isna().all(),
}
for k, v in checks.items():
    print(f"{'PASS' if v else 'FAIL'}  {k}")
assert all(checks.values())

# %% [markdown]
# **Growth implied by each model:** the next 12 months (Nov 2026 – Oct 2027, sum of the means) against the last 12 months of actual traffic (Nov 2025 – Oct 2026), in %.

# %%
last12 = mr.loc[T._months(ORIGIN, -11):ORIGIN, T.SERIES].sum()
nxt = allf[allf.date <= T._months(ORIGIN, 12)].groupby(["model", "series"])["mean"].sum().unstack("series")[T.SERIES]
growth = ((nxt / last12 - 1) * 100).loc[["uc_B", "airline_B", "lgbm", "combo", FINAL]]
growth.columns = [T.LABEL[c] for c in growth.columns]
display(growth.round(1))
print("Last 12 months, actual: " + ", ".join(
    f"{T.LABEL[s]} {last12[s] / (1e6 if s.startswith('pass') else 1e3):.1f}{' M' if s.startswith('pass') else 'k'}"
    for s in T.SERIES))

# %% [markdown]
# **The step at Nov 2027.** From Nov 2027 the combination has two members instead of three. The size of the step this causes is estimated at Oct 2027 (12 months ahead): the two-member combination there, relative to the three-member one, in %.

# %%
o12 = base[base.date == T._months(ORIGIN, 12)].pivot(index="series", columns="model", values="forecast")
step = (np.sqrt(o12.uc_B * o12.airline_B) / np.cbrt(o12.uc_B * o12.airline_B * o12.lgbm) - 1) * 100
display(step.rename(index=T.LABEL).round(1).to_frame("two members vs three, %"))

# %% [markdown]
# **Month by month:** the final model's median against the same month a year earlier (actual, or the forecast for Nov–Dec 2026), in %. Until Jun 2027 the comparison months are before Noida opened (15 Jun 2026), so domestic growth looks weak.

# %%
fm = wide["forecast"][T.SERIES]
prev = pd.concat([mr.loc[:ORIGIN, T.SERIES], fm]).reindex(fm.index - pd.DateOffset(years=1))
yoy = (fm / prev.to_numpy() - 1) * 100
yoy.index = yoy.index.strftime("%b %Y")
yoy.columns = [T.LABEL[c] for c in yoy.columns]
display(yoy.round(1))

# %%
fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4), sharex=True)
fin = final.set_index("date")
for i, metric in enumerate(T.METRICS):
    k = 1e3 if metric == "passengers" else 1
    for j, seg in enumerate(T.SEGMENTS):
        ax, s, col = axes[i, j], f"{metric}_{seg}", T.C[seg]
        hist = mr[s].loc["2024-01-01":ORIGIN]
        hist = hist / hist.index.days_in_month / k
        f = fin[fin.series == s]
        dd = f.index.days_in_month.to_numpy() * k
        ax.fill_between(f.index, f.lo95 / dd, f.hi95 / dd, color=col, alpha=0.12, lw=0)
        ax.fill_between(f.index, f.lo80 / dd, f.hi80 / dd, color=col, alpha=0.22, lw=0)
        ax.plot(f.index, f.forecast / dd, color=col, lw=2)
        ax.plot(hist.index, hist, color=T.INK, lw=1.4)
        ax.axvline(ORIGIN + pd.Timedelta(days=15), color=T.REF, lw=0.8, ls=":")
        if seg == "total":
            cap = T.PAX_CAPACITY / 365 / k if metric == "passengers" else T.MOV_CAPACITY_DAY
            ax.axhline(cap, color=T.INK2, lw=1, ls="--")
            ax.text(pd.Timestamp("2024-01-15"), cap, "capacity: 100 MPPA = 274k a day" if metric == "passengers"
                    else "capacity: about 2,000 a day", va="bottom", fontsize=8, color=T.INK2)
        unit = "thousands per day" if metric == "passengers" else "per day"
        ax.set_title(f"{T.LABEL[s]} ({unit})", fontsize=10)
        T.month_axis(ax, interval=6)
axes[0, 0].text(ORIGIN + pd.Timedelta(days=25), 0.04, "forecast", transform=axes[0, 0].get_xaxis_transform(),
                fontsize=8, color=T.INK2)
fig.suptitle(f"Final forecasts ({FINAL}) from Oct 2026 to Dec 2027, per day, 80% and 95% intervals; black = actual",
             x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout()
T.save(fig, "model_11_final_forecasts")
plt.show()

# %% [markdown]
# ## 2. Saved forecasts and the live test
# `data/processed/forecasts_monthly.csv` holds every model's forecasts (the members, the unreconciled combination and the final model) with the columns fixed in the plan, plus `median`: the point forecast is the median, and `mean` is the bias-adjusted mean for annual sums. `reconciled` is True for the final model.
#
# The **live test** is the final model's 84 forecasts, saved to `data/processed/live_test_forecasts.csv` with the date and time, and the file's SHA-256 hash in `live_test_manifest.json`. The function refuses to write the file once AAI data after Oct 2026 is in the dataset, and never overwrites an existing one. When AAI publishes a month, re-run `scripts/parse_aai.py`, then `scripts/score_live_test.py`. That script checks the hash first, then scores the published months.
#
# The file was written on the first run of this notebook (3 Dec 2026, 21:47). On a re-run the function only checks the hash, and the last line confirms that the re-run reproduces the frozen forecasts.

# %%
out = allf.rename(columns={"forecast": "median"})[["date", "series", "model", "median", "mean", "lo80", "hi80",
                                                    "lo95", "hi95"]].copy()
out["reconciled"] = out.model == FINAL
out.sort_values(["model", "series", "date"]).to_csv(T.FORECAST_FILE, index=False, date_format="%Y-%m-%d")
print(f"{len(out)} rows saved to data/processed/{T.FORECAST_FILE.name}")
man = T.save_live_test(final, FINAL)
print(json.dumps(man, indent=2))
live = pd.read_csv(T.LIVE_FILE, parse_dates=["date"]).merge(final[["date", "series", "forecast"]], on=["date", "series"])
print(f"Frozen file vs this run: {len(live)} forecasts, largest relative difference "
      f"{(live['median'] / live.forecast - 1).abs().max():.1e}")

# %% [markdown]
# ## 3. Where IGI stands today
# Capacity: **100 million passengers a year** after Phase 3A (273,973 a day) and **about 2,000 aircraft movements a day** (context research). Utilisation is shown for the year and for the busiest month, because the busiest month reaches capacity first.

# %%
CAP_PAX_DAY = T.PAX_CAPACITY / 365
obs = mr.loc[:ORIGIN, T.SERIES]
per_day = obs.div(obs.index.days_in_month, axis=0)
l12 = slice(T._months(ORIGIN, -11), ORIGIN)
fy25 = slice("2025-04-01", "2026-03-01")
pk_p, pk_m = per_day.passengers_total.loc[l12].idxmax(), per_day.aircraft_movements_total.loc[l12].idxmax()
pax12, mov12 = obs.passengers_total.loc[l12].sum(), obs.aircraft_movements_total.loc[l12].sum()
now = pd.DataFrame([
    ("Passengers, last 12 months (Nov 2025 - Oct 2026)", f"{pax12 / 1e6:.1f} M", pax12 / T.PAX_CAPACITY),
    ("Passengers, FY2025-26", f"{obs.passengers_total.loc[fy25].sum() / 1e6:.1f} M",
     obs.passengers_total.loc[fy25].sum() / T.PAX_CAPACITY),
    (f"Busiest month, passengers per day ({pk_p:%b %Y})", f"{per_day.passengers_total[pk_p]:,.0f}",
     per_day.passengers_total[pk_p] / CAP_PAX_DAY),
    ("Movements per day, last 12 months", f"{mov12 / 365:,.0f}", mov12 / 365 / T.MOV_CAPACITY_DAY),
    (f"Busiest month, movements per day ({pk_m:%b %Y})", f"{per_day.aircraft_movements_total[pk_m]:,.0f}",
     per_day.aircraft_movements_total[pk_m] / T.MOV_CAPACITY_DAY),
    ("Passengers per movement, last 12 months", f"{pax12 / mov12:.1f}", np.nan),
], columns=["measure", "value", "share of capacity %"]).set_index("measure")
now["share of capacity %"] = (now["share of capacity %"] * 100).round(0)
display(now)

# %% [markdown]
# ## 4. Scenario assumptions (fixed before the scenario results are computed)
# Beyond Dec 2027 month-level forecasts mean little, so the strategic horizon (FY2027-28 to FY2034-35, Indian fiscal years April–March) uses **scenarios**. Every scenario starts from the same point and differs only in its growth assumption.
#
# **Starting point.** The run-rate per day of the final model over the next 12 months (Nov 2026 – Oct 2027, means), for the four bottom-level series (domestic and international passengers and movements). That window is centred on 1 May 2027. A fiscal year's total = run-rate × days in the year × growth from 1 May 2027 to the middle of that year (1 October). Totals are domestic + international.
#
# **Growth estimates** (all data to Oct 2026, design B):
# * *Model trend:* the fixed slope of `uc_B`, the UC model without regressors. This is the growth the forecasting model itself projects; the 2025 shocks pull it down.
# * *Event-adjusted trend:* the same model with the event dummies (step 2): the 2025 shocks, the IndiGo disruption, the Pakistan airspace closure and the Noida opening are estimated as separate effects and do not count as trend.
# * *Damping:* φ of the damped-trend ETS model (post-COVID data). The per-series estimates are shown, but a single φ is used, the one from total passengers, because two of the four bottom-level estimates sit on the bounds of the allowed range (0.80 and 0.98) and so say little.

# %%
BOTTOM = [f"{m}_{s}" for m in T.METRICS for s in ("domestic", "international")]
g_model = {s: T.trend_growth(mr, s, events=False) for s in T.SERIES}
g_event = {s: T.trend_growth(mr, s, events=True) for s in T.SERIES}
phi = {s: T.ets_damping(mr, s) for s in T.SERIES}
PHI = phi["passengers_total"]


def eff(s, ev):
    b = g_event[s]["betas"].get(ev)
    return np.expm1(b) * 100 if b is not None else np.nan


inp = pd.DataFrame({
    "model trend %": [g_model[s]["g"] * 100 for s in T.SERIES],
    "model trend se": [g_model[s]["se"] * 100 for s in T.SERIES],
    "event-adjusted trend %": [g_event[s]["g"] * 100 for s in T.SERIES],
    "event-adjusted se": [g_event[s]["se"] * 100 for s in T.SERIES],
    "ETS phi (monthly)": [phi[s] for s in T.SERIES],
    "Noida step %": [eff(s, "ev_noida_open") for s in T.SERIES],
    "Pakistan airspace step %": [eff(s, "ev_pak_airspace") for s in T.SERIES],
    "fits converged": [g_model[s]["converged"] and g_event[s]["converged"] for s in T.SERIES],
}, index=[T.LABEL[s] for s in T.SERIES])
display(inp.round(3))
print(f"Damping used for every series: phi = {PHI:.3f} a month; growth halves every "
      f"{np.log(0.5) / np.log(PHI):.1f} months")

# %% [markdown]
# Some fits report that the optimiser did not converge. Each one is refitted from a Nelder–Mead starting point with up to 5,000 iterations. If the growth estimate barely moves, the flag only means the likelihood is flat near its maximum.

# %%
for s in T.SERIES:
    for label, g, ev in [("model trend", g_model, False), ("event-adjusted", g_event, True)]:
        if not g[s]["converged"]:
            r = T.trend_growth(mr, s, ev, refine=True)
            print(f"{T.LABEL[s]}, {label}: {g[s]['g'] * 100:.2f}% -> {r['g'] * 100:.2f}% after refitting "
                  f"(converged: {r['converged']})")

# %% [markdown]
# **The five scenarios** (growth of each bottom-level series):
#
# | Scenario | Growth assumption | Source |
# |---|---|---|
# | **Baseline** | Model trend: what the forecasting model extrapolates | `uc_B` slope |
# | **Recovery** | Event-adjusted trend: no new shocks | UC model with event dummies |
# | **Damped** | Model trend, fading by φ every month (growth halves about every 9 months and then stops) | ETS on post-COVID data |
# | **Noida diversion** | Recovery, but domestic growth × 2/3: as Noida adds flights, it takes a third of Delhi's domestic growth. The share is an **assumption**; no official figure exists | stated |
# | **Airspace normalises** | Recovery, plus the Pakistan airspace effect reversed from FY2027-28 (international passengers and movements) | event coefficients |
#
# **Peak month.** The busiest month's traffic per day = the year's average per day × the peak factor, the ratio of the busiest month to the average in the final model's forecast for the next 12 months. Historical peak factors are shown for comparison.
#
# **Movements, two ways** (plan, Section 8): *directly*, from the movement series' own growth, and *via passengers per movement*: scenario passengers ÷ passengers per movement, held at the run-rate value (the ratio has stopped rising since 2024–25).
#
# **Uncertainty.** In each of 4,000 paths the growth rates are drawn from N(estimate, se). One draw per path is shared by all series and, with the same random numbers, by all scenarios, so scenarios differ only in their assumptions. Each band covers the uncertainty of the growth rate only. New shocks (another airline failure, a pandemic) are not included, so the true uncertainty is wider than the bands.

# %%
SCEN = ["Baseline", "Recovery", "Damped", "Noida diversion", "Airspace normalises"]
SC_C = dict(zip(SCEN, ["#6a4ce2", "#f2a600", "#ec4647", "#008a17", "#257de0"]))
NOIDA_KEEP = 2 / 3            # Delhi keeps two thirds of its domestic growth
AIRSPACE_FROM = 2027          # FY2027-28
FYS = np.arange(2027, 2035)   # FY2027-28 ... FY2034-35
BASE_MID = pd.Timestamp("2027-05-01")


def spec(name):
    sp = {}
    for s in BOTTOM:
        src = g_model if name in ("Baseline", "Damped") else g_event
        p = dict(g=src[s]["g"], se=src[s]["se"])
        if name == "Damped":
            p["phi"] = PHI
        if name == "Noida diversion" and s.endswith("domestic"):
            p["g"], p["se"] = p["g"] * NOIDA_KEEP, p["se"] * NOIDA_KEEP
        if name == "Airspace normalises" and s.endswith("international"):
            p["step"], p["step_from"] = np.exp(-g_event[s]["betas"]["ev_pak_airspace"]), AIRSPACE_FROM
        sp[s] = p
    return sp


window = final[final.date <= T._months(ORIGIN, 12)].copy()
wdays = window.date.drop_duplicates().dt.days_in_month.sum()
rate = window.groupby("series")["mean"].sum() / wdays
window["per_day"] = window["mean"] / window.date.dt.days_in_month
PEAK = window.groupby("series").per_day.max() / rate
PPM = rate.passengers_total / rate.aircraft_movements_total
print(f"Run-rate window: {wdays} days. Peak factor: passengers {PEAK.passengers_total:.3f} "
      f"({window.loc[window.series == 'passengers_total'].set_index('date').per_day.idxmax():%b %Y}), "
      f"movements {PEAK.aircraft_movements_total:.3f}. Passengers per movement: {PPM:.1f}")
print("Airspace step: " + ", ".join(f"{T.LABEL[s]} +{(spec('Airspace normalises')[s]['step'] - 1) * 100:.1f}%"
                                    for s in BOTTOM if s.endswith("international")))


def fy_table(monthly):
    """Annual totals and busiest-month values per day, by fiscal year, from monthly totals."""
    d = monthly.loc[monthly.index >= "2016-04-01"]
    fy = T.fiscal_year(d.index)
    pdd = d.div(d.index.days_in_month, axis=0)
    days = pd.Series({y: T.fy_days(y) for y in np.unique(fy)})
    pax, mov = d.passengers_total.groupby(fy).sum(), d.aircraft_movements_total.groupby(fy).sum()
    return pd.DataFrame({"pax_annual_m": pax / 1e6, "pax_peak_day": pdd.passengers_total.groupby(fy).max(),
                         "mov_day": mov / days, "mov_peak_day": pdd.aircraft_movements_total.groupby(fy).max(),
                         "pax_peak_factor": pdd.passengers_total.groupby(fy).max() / (pax / days),
                         "mov_peak_factor": pdd.aircraft_movements_total.groupby(fy).max() / (mov / days),
                         "months": d.passengers_total.groupby(fy).size()})


# history to Oct 2026, then the final model's means: FY2026-27 = 7 actual + 5 forecast months
monthly_all = pd.concat([mr.loc[:ORIGIN, T.SERIES], wide["mean"].loc[:"2027-03-01", T.SERIES]])
hist_fy = fy_table(monthly_all).loc[2016:2026]
assert (hist_fy.months == 12).all()
show = hist_fy.drop(columns="months").copy()
show.index = [T.fy_label(y) + (" (estimate)" if y == 2026 else "") for y in show.index]
display(show.round({"pax_annual_m": 1, "pax_peak_day": 0, "mov_day": 0, "mov_peak_day": 0,
                    "pax_peak_factor": 3, "mov_peak_factor": 3}))

# %% [markdown]
# ## 5. Scenario results

# %%
days = np.array([T.fy_days(y) for y in FYS])
paths = {n: T.scenario_paths(rate[BOTTOM].to_dict(), spec(n), FYS, BASE_MID) for n in SCEN}


def measures(p):
    pax = p["passengers_domestic"] + p["passengers_international"]
    mov = p["aircraft_movements_domestic"] + p["aircraft_movements_international"]
    return {"pax_annual_m": pax / 1e6, "pax_peak_day": pax / days * PEAK.passengers_total,
            "mov_day": mov / days, "mov_peak_day": mov / days * PEAK.aircraft_movements_total,
            "mov_day_via_ppm": pax / PPM / days,
            "mov_peak_day_via_ppm": pax / PPM / days * PEAK.aircraft_movements_total}


M = {n: measures(p) for n, p in paths.items()}
CAPS = {"pax_annual_m": ("Annual passengers", T.PAX_CAPACITY / 1e6),
        "pax_peak_day": ("Busiest-month passengers per day", CAP_PAX_DAY),
        "mov_day": ("Movements per day, year average", T.MOV_CAPACITY_DAY),
        "mov_peak_day": ("Busiest-month movements per day", T.MOV_CAPACITY_DAY),
        "mov_day_via_ppm": ("Movements per day, year average, via passengers per movement", T.MOV_CAPACITY_DAY),
        "mov_peak_day_via_ppm": ("Busiest-month movements per day, via passengers per movement", T.MOV_CAPACITY_DAY)}


def med_range(v, fmt="{:.1f}"):
    lo, med, hi = np.quantile(v, [0.1, 0.5, 0.9], axis=0)
    return [f"{fmt.format(m)} ({fmt.format(a)}-{fmt.format(b)})" for m, a, b in zip(med, lo, hi)]


print("Annual passengers (millions): median (80% range)")
tab = pd.DataFrame({n: med_range(M[n]["pax_annual_m"]) for n in SCEN}, index=[T.fy_label(y) for y in FYS])
tab.loc[f"{T.fy_label(2026)} (estimate, all scenarios)"] = f"{hist_fy.pax_annual_m[2026]:.1f}"
display(tab.iloc[np.r_[-1, 0:len(FYS)]])

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
panels = [("pax_annual_m", 1, "Annual passengers (millions)"),
          ("pax_peak_day", 1e3, "Busiest-month passengers per day (thousands)"),
          ("mov_peak_day", 1, "Busiest-month aircraft movements per day")]
for ax, (name, k, title) in zip(axes, panels):
    h = hist_fy[name] / k
    ax.plot(h.index[h.index <= 2025], h[h.index <= 2025], color=T.INK, lw=1.6, label="Actual")
    ax.plot([2025, 2026], [h[2025], h[2026]], color=T.INK, lw=1.6, ls="--", label="FY2026-27 estimate")
    ax.plot(2026, h[2026], marker="o", mfc="white", mec=T.INK, ms=6, ls="none")
    for n in SCEN:
        v = M[n][name] / k
        if n == "Baseline":
            lo, hi = np.quantile(v, [0.1, 0.9], axis=0)
            ax.fill_between(FYS, lo, hi, color=SC_C[n], alpha=0.12, lw=0)
        ax.plot(np.r_[2026, FYS], np.r_[h[2026], np.median(v, axis=0)], color=SC_C[n], lw=2, label=n)
    cap = CAPS[name][1] / k
    for lv, ls in [(1.0, "-"), (0.9, "--"), (0.8, ":")]:
        ax.axhline(cap * lv, color=T.REF, lw=1, ls=ls, zorder=0)
        ax.text(2015.7, cap * lv, f"{lv:.0%}", va="bottom", fontsize=8, color=T.INK2)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(2015.5, 2034.5)
    ticks = range(2016, 2035, 3)
    ax.set_xticks(list(ticks))
    ax.set_xticklabels([f"FY{y % 100:02d}-{(y + 1) % 100:02d}" for y in ticks], fontsize=8)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=7, fontsize=9)
fig.suptitle("Capacity scenarios to FY2034-35: median paths; shaded = Baseline 80% range; "
             "grey lines = 80%, 90% and 100% of capacity", x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.88))
T.save(fig, "model_12_capacity_scenarios")
plt.show()

# %% [markdown]
# ### When is each capacity threshold crossed?
# For each scenario: the median fiscal year in which the threshold is first reached, and in brackets the 80% range across the 4,000 paths ("> FY2034-35" = not within the horizon). "Already" means the FY2026-27 estimate is above the threshold. The heading of each table gives utilisation in FY2025-26 and in the FY2026-27 estimate: the busiest month of FY2025-26 (Feb 2026) reached 91%, but after Noida opened the FY2026-27 estimate falls back below 90%, so that line has to be crossed again. The last column is the share of paths that reach 100% by FY2034-35.

# %%
pd.set_option("display.max_colwidth", 80)


def lab(y):
    return T.fy_label(y) if y < 9999 else "> FY2034-35"


def crossing_table(name):
    hcol, cap = name.replace("_via_ppm", ""), CAPS[name][1]
    rows = {}
    for n in SCEN:
        v, row = M[n][name], {}
        for lv in (0.8, 0.9, 1.0):
            if hist_fy.loc[2026, hcol] >= lv * cap:
                row[f"{lv:.0%}"] = "already (FY2026-27 est.)"
                continue
            c = np.nan_to_num(T.first_crossing(v, FYS, lv * cap), nan=9999)
            lo, med, hi = np.quantile(c, [0.1, 0.5, 0.9], method="inverted_cdf")
            row[f"{lv:.0%}"] = lab(med) if lo == hi else f"{lab(med)} ({lab(lo)} to {lab(hi)})"
        row["P(100% by FY2034-35)"] = f"{(v >= cap).any(axis=1).mean():.0%}"
        rows[n] = row
    return pd.DataFrame(rows).T


cross = {}
for name in ["pax_annual_m", "pax_peak_day", "mov_day", "mov_peak_day"]:
    cross[name] = crossing_table(name)
    cap = CAPS[name][1]
    print(f"\n{CAPS[name][0]} (capacity {cap:,.0f}{' M' if name == 'pax_annual_m' else ' a day'}); now: "
          f"FY2025-26 {hist_fy.loc[2025, name] / cap:.0%}, FY2026-27 estimate {hist_fy.loc[2026, name] / cap:.0%}")
    display(cross[name])

# %% [markdown]
# ### Movements: direct vs via passengers per movement
# The direct forecasts let passengers per movement keep changing (movements grow at their own rate); the second method holds it at the run-rate value.

# %%
rows = {}
for n in SCEN:
    pax, mov = paths[n]["passengers_domestic"] + paths[n]["passengers_international"], \
        paths[n]["aircraft_movements_domestic"] + paths[n]["aircraft_movements_international"]
    rows[n] = {"movements a day FY2034-35, direct": np.median(M[n]["mov_day"][:, -1]),
               "via passengers per movement": np.median(M[n]["mov_day_via_ppm"][:, -1]),
               "passengers per movement FY2034-35, direct": np.median(pax[:, -1] / mov[:, -1]),
               "busiest month reaches 2,000: direct": crossing_table("mov_peak_day").loc[n, "100%"],
               "via passengers per movement ": crossing_table("mov_peak_day_via_ppm").loc[n, "100%"]}
mv = pd.DataFrame(rows).T
print(f"Passengers per movement, run-rate: {PPM:.1f}")
display(mv.astype({c: float for c in mv.columns[:3]}).round({mv.columns[0]: 0, mv.columns[1]: 0, mv.columns[2]: 1}))

# %%
CAP_OF = {"passengers_total": T.PAX_CAPACITY, "passengers_total_peak_month_per_day": CAP_PAX_DAY,
          **{s: T.MOV_CAPACITY_DAY for s in ("aircraft_movements_total_per_day",
                                              "aircraft_movements_total_peak_month_per_day",
                                              "aircraft_movements_total_per_day_via_ppm")}}


def out_series(n):
    p, m = paths[n], M[n]
    d = {s: p[s] for s in BOTTOM}
    d["passengers_total"] = m["pax_annual_m"] * 1e6
    d["aircraft_movements_total"] = p["aircraft_movements_domestic"] + p["aircraft_movements_international"]
    d["passengers_total_peak_month_per_day"] = m["pax_peak_day"]
    d["aircraft_movements_total_per_day"] = m["mov_day"]
    d["aircraft_movements_total_peak_month_per_day"] = m["mov_peak_day"]
    d["aircraft_movements_total_per_day_via_ppm"] = m["mov_day_via_ppm"]
    return d


est_tot = monthly_all.loc["2026-04-01":"2027-03-01"].sum()
est = {**{s: est_tot[s] for s in BOTTOM + ["passengers_total", "aircraft_movements_total"]},
       "passengers_total_peak_month_per_day": hist_fy.pax_peak_day[2026],
       "aircraft_movements_total_per_day": hist_fy.mov_day[2026],
       "aircraft_movements_total_peak_month_per_day": hist_fy.mov_peak_day[2026],
       "aircraft_movements_total_per_day_via_ppm": hist_fy.mov_day[2026]}
rows = [dict(fy=T.fy_label(2026), scenario="FY2026-27 estimate (actual Apr-Oct 2026 + forecast)", series=s, value=v,
             lo80=np.nan, hi80=np.nan) for s, v in est.items()]
for n in SCEN:
    for s, v in out_series(n).items():
        lo, med, hi = np.quantile(v, [0.1, 0.5, 0.9], axis=0)
        rows += [dict(fy=T.fy_label(y), scenario=n, series=s, value=med[i], lo80=lo[i], hi80=hi[i])
                 for i, y in enumerate(FYS)]
sc = pd.DataFrame(rows)
sc["utilisation_pct"] = sc.value / sc.series.map(CAP_OF) * 100
sc.to_csv(T.SCENARIO_FILE, index=False)
print(f"{len(sc)} rows saved to data/processed/{T.SCENARIO_FILE.name}")
display(sc[sc.series == "passengers_total"].pivot(index="fy", columns="scenario", values="utilisation_pct").round(0))

# %% [markdown]
# ## 6. Results
#
# ### Monthly forecasts, Nov 2026 – Dec 2027 (`combo_ols`, data through Oct 2026)
# * **Traffic is about flat for the next 12 months.** Total passengers are −0.4% against the last 12 months (80.6M) and movements +0.5%. Underneath, domestic passengers fall 2.6% and international passengers rise 5.5%.
#   * The domestic fall is the Noida effect. Until Jun 2027, each month is compared with a month before Noida opened (−2% to −10% year on year).
#   * From Jul 2027, when both years include Noida, domestic growth returns (+3% to +6%).
# * **The members agree on the direction.** Their total-passenger forecasts for the next 12 months range from −2.0% (`lgbm`) to +0.3% (`uc_B`). When `lgbm` drops out (Nov–Dec 2027), the forecast shifts by 0.6% or less.
# * **All seven checks pass.** Domestic + international = total holds exactly for the median and for the mean. The mean is at most 2% above the median.
# * **The live test is frozen**, on 3 Dec 2026 at 21:47, before AAI's Nov 2026 release: 84 forecasts, SHA-256 `92ecef74…77408e5`. Re-running the notebook leaves the file alone and reproduces it exactly.
#
# ### Capacity today
# * **Passengers:** 80.6M in the last 12 months, **81%** of 100M. The busiest month (Feb 2026) ran at **91%** (248,585 a day).
# * **Movements:** 1,342 a day, **67%** of 2,000. The busiest month ran at 1,416 (71%).
# * **Noida has eased the peak, for now.**
#   * The FY2026-27 estimate is 79.4M passengers (79%), and its busiest month (Feb 2027) drops to 86%.
#   * The busiest month is back above 90% in FY2028-29 in every growth scenario, or FY2027-28 if the airspace reopens.
#
# ### Scenarios to FY2034-35 (medians; 80% range in brackets)
# | Scenario | Passenger growth a year (domestic / international) | Passengers FY2034-35, M | Busiest month reaches capacity | 100M a year reached | Paths reaching 100M by FY2034-35 |
# |---|---|---|---|---|---|
# | Baseline | 4.4% / 4.3% | 110 (77–157) | FY2031-32 | FY2032-33 | 63% |
# | Recovery | 6.3% / 5.6% | 123 (92–167) | FY2030-31 | FY2031-32 | 81% |
# | Damped | Baseline, halving every 9 months | 84 (80–88) | not by FY2034-35 | not by FY2034-35 | 0% |
# | Noida diversion | 4.2% / 5.6% | 111 (89–141) | FY2030-31 | FY2032-33 | 72% |
# | Airspace normalises | 6.3% / 5.6%, international +10.6% from FY2027-28 | 127 (94–172) | FY2029-30 | FY2030-31 | 84% |
#
# 1. **The terminal fills before the runway.**
#    * In the four growth scenarios, the busiest month reaches the 100 MPPA rate between FY2029-30 and FY2031-32 (medians). That is one to two years before the annual total reaches 100M (FY2030-31 to FY2032-33).
#    * At the fast end of the ranges (10th percentile), the busiest month is full in FY2029-30, or in FY2028-29 if the airspace reopens.
# 2. **The runway has more room.** Movements reach 80% of 2,000 a day (year average) in FY2031-32 to FY2033-34, and reach 2,000 by FY2034-35 in only 15–34% of paths.
# 3. **Unless aircraft stop getting bigger.** The direct movement forecasts let passengers per movement keep rising, from 163 to 179–188 by FY2034-35. Held at 163, movements are 10–16% higher. In Recovery and Airspace, the busiest month would then reach 2,000 a day in FY2033-34. The truth probably lies between the two methods.
# 4. **The growth assumption decides the answer.** In the Damped scenario, growth fades the way it did after the post-COVID recovery. Traffic then levels off near 84M a year; the busiest month still reaches 90% (FY2030-31), but capacity is not reached.
# 5. **The ranges are wide, and still too narrow.**
#    * Ten years of shock-hit data pin the trend growth down only to about ±2–4 points a year (one standard error). That gives Baseline FY2034-35 an 80% range of 77–157M.
#    * New shocks are not included in the ranges.
#
# **Caveats**
# * **The peak factor.** The busiest-month results use a peak factor of 1.076 (busiest month ÷ year average, from the forecast). That is at the low end of the years without COVID or a large shock (FY2016-17 to FY2018-19, FY2023-24, FY2024-25: 1.035–1.105, median 1.088). With 1.088, the busiest month would cross each line about 2–3 months earlier.
# * **Capacity figures and assumptions.** 100 MPPA and 2,000 a day are approximate public figures (context research). The Noida share (one third of domestic growth) is an assumption, and the airspace scenario assumes reopening by Apr 2027.
# * **Non-converged fits.** Three event-adjusted fits report non-convergence. Refitting from a Nelder–Mead start changes the bottom-level growth estimates by 0.01 points at most, so the flag reflects a flat likelihood. Total passengers moves from 6.22% to 6.35%, but that estimate is not used: totals are built from the domestic and international series.
#
# **Next:** step 5 (COVID counterfactual) is the last modelling step. From now on, each new AAI month can be scored with `scripts/score_live_test.py`.
