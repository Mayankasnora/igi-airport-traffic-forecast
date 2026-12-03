# %% [markdown]
# # IGI Airport, Delhi: Exploratory Data Analysis
#
# **Project:** Forecasting air traffic demand at Indira Gandhi International Airport. A hybrid statistical and ML framework for capacity planning after COVID-19.
#
# This notebook covers **Objective 2 (exploratory statistical analysis)** and lays the groundwork for Objective 3 (COVID impact) and the modelling choices in Objective 4.
#
# | Section | Question it answers |
# |---|---|
# | 1. Data overview & quality | Is the data complete, consistent and final? |
# | 2. Is this a time series? | Formal proof that the data is time-ordered, regular and serially dependent (not i.i.d.) |
# | 3. Trend & growth | How fast has IGI grown, and how has the traffic mix changed? |
# | 4. Seasonality | Which months are peaks/troughs, and did the pattern change after COVID? |
# | 5. STL decomposition | How strong are trend and seasonality in each series? |
# | 6. Stationarity & autocorrelation | What differencing do SARIMA models need, and what orders are plausible? |
# | 7. Structural breaks | Is COVID a statistically detectable break, and are there others? |
# | 8. COVID impact & recovery | How deep was the fall, and when did each segment recover? |
# | 9. Cross-series relationships | Do domestic, international and freight move together? (motivates VAR / hierarchical models) |
# | 10. Exogenous drivers | Do Diwali, Eid, fog, rain and fuel prices explain deviations? |
# | 11. Outliers & events | Which months are anomalous outside COVID? |
# | 12. Model-ready dataset | Save the features the modelling notebooks will use |
# | 13. Key findings | Summary and modelling implications |
#
# **Data:** `data/processed/igi_monthly.csv` (AAI Traffic News, Jan 2016 to Oct 2026) and `data/processed/exog_monthly.csv`. See `data/README.md` for sources.

# %%
import contextlib
import io
import warnings

warnings.filterwarnings("ignore")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ruptures as rpt
import seaborn as sns
import statsmodels.api as sm
from IPython.display import display
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import breaks_cusumolsresid
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, grangercausalitytests, kpss, pacf, zivot_andrews

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA, FIG = ROOT / "data" / "processed", ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA / "igi_monthly.csv", index_col=0, parse_dates=True).asfreq("MS")
ex = pd.read_csv(DATA / "exog_monthly.csv", index_col=0, parse_dates=True).asfreq("MS")
long = pd.read_csv(DATA / "igi_monthly_long.csv", parse_dates=["date"])
hol = pd.read_csv(ROOT / "data" / "raw" / "india_holidays_2016_2027.csv", parse_dates=["date"])

# Analysis windows
PRE = slice("2016-01-01", "2020-02-01")    # before COVID
COVID = slice("2020-03-01", "2022-03-01")  # lockdowns + suspension of scheduled international flights
POST = slice("2022-04-01", None)           # scheduled international flights resumed 27 Mar 2022
in_covid = (df.index >= "2020-03-01") & (df.index <= "2022-03-01")

METRICS = {"passengers": ("Passengers", 1e6, "million"),
           "aircraft_movements": ("Aircraft movements", 1e3, "thousand"),
           "freight_tonnes": ("Freight", 1e3, "thousand tonnes")}
SEGS = ["domestic", "international", "total"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Chart style: fixed colour per segment, recessive axes, one y-axis per chart
C = {"domestic": "#257de0", "international": "#f47230", "total": "#00b894"}
INK, INK2, GRID, SHADE, REF = "#191919", "#666666", "#e8e8e8", "#f0f0f0", "#9c9c9c"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#c73536", "#ec4647", "#f6b9b9", "#efefef", "#9dc8f7", "#257de0", "#1757ac"])
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "lines.linewidth": 2, "legend.frameon": False,
})


def shade_covid(ax, label=False):
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2022-03-01"), color=SHADE, lw=0, zorder=0)
    if label:
        ax.text(pd.Timestamp("2020-04-15"), 0.97, "COVID period", transform=ax.get_xaxis_transform(),
                color=INK2, fontsize=9, va="top")


def end_label(ax, s, text):
    s = s.dropna()
    ax.annotate(text, (s.index[-1], s.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")


def ratio_to_trend(s):
    ma = s.rolling(12).mean()
    cma = (ma.shift(-5) + ma.shift(-6)) / 2   # centred 2x12 moving average
    return s / cma


def X_ts(idx):
    t = (idx.year - 2016) * 12 + idx.month - 1
    X = pd.get_dummies(pd.Series(idx.month, index=idx), prefix="m", drop_first=True).astype(float)
    X.insert(0, "t", np.asarray(t, dtype=float))
    return sm.add_constant(X)


# Average per day removes the calendar effect (Feb has 28-29 days, other months 30-31)
daily = df.div(df.index.days_in_month, axis=0)
logd = np.log(daily.clip(lower=1))
print(f"{len(df)} months: {df.index.min():%b %Y} to {df.index.max():%b %Y}")
print(f"Pre-COVID: {len(df.loc[PRE])} months | COVID: {len(df.loc[COVID])} | Post-COVID: {len(df.loc[POST])}")

# %% [markdown]
# ## 1. Data overview & quality

# %%
desc = df.describe().T[["mean", "min", "max"]]
desc["min_month"] = df.idxmin().dt.strftime("%b %Y")
desc["max_month"] = df.idxmax().dt.strftime("%b %Y")
desc[f"latest ({df.index[-1]:%b %Y})"] = df.iloc[-1]
display(desc.round(0))

# %%
add_gap = {m: ((df[f"{m}_domestic"] + df[f"{m}_international"] - df[f"{m}_total"]).abs()
               / df[f"{m}_total"]).max() * 100 for m in METRICS}
metar_cov = ex.loc[df.index, "metar_obs"] / (df.index.days_in_month * 48)
print("Missing values:", int(df.isna().sum().sum()), "| zero values:", int((df == 0).sum().sum()))
print("Worst |domestic + international - total| / total, %:", {k: round(v, 3) for k, v in add_gap.items()})
print(f"METAR (fog) observation coverage: median {metar_cov.median():.0%}, "
      f"min {metar_cov.min():.0%} ({metar_cov.idxmin():%b %Y})")

# %% [markdown]
# ### 1.1 Provisional vs revised figures
# Each AAI release reports the current month (**provisional**) and the same month a year earlier (**revised**). How large are the revisions? This tells us how much to trust the latest 12 months. COVID months are excluded because their tiny bases inflate percentage revisions.

# %%
rv = long.dropna(subset=["provisional", "revised"]).copy()
rv = rv[(rv.date < "2020-03-01") | (rv.date > "2022-03-01")]
rv["rev_pct"] = (rv.revised / rv.provisional - 1) * 100
rev_tbl = rv.groupby(["metric", "segment"]).rev_pct.agg(
    mean_pct="mean", mean_abs_pct=lambda s: s.abs().mean(),
    pct_months_over_1pct=lambda s: (s.abs() > 1).mean() * 100,
    max_abs_pct=lambda s: s.abs().max(), months="size")
display(rev_tbl.round(2))
print("Largest revisions:")
display(rv.reindex(rv.rev_pct.abs().sort_values(ascending=False).index)
        .head(8)[["date", "metric", "segment", "provisional", "revised", "rev_pct"]].round(2))
prov = long.loc[long.source.eq("provisional") & long.metric.eq("passengers"), "date"]
print(f"Passenger figures still provisional: {prov.min():%b %Y} to {prov.max():%b %Y} ({prov.nunique()} months)")

# %% [markdown]
# ### 1.2 External validation against operator-reported figures
# The AAI-derived dataset is compared with figures published independently by the airport operator (DIAL/GMR) and a rating agency. Sources:
# [GMR Apr 2025](https://www.moneyworks4me.com/company/news/index/id/744296) ·
# [GMR Q2 FY26 via Infralive](https://infralive.com/web/delhi-airport-operator-reports-7-5-decline-in-q2-traffic-heres-why/) ·
# [India Ratings on DIAL](https://www.indiaratings.co.in/pressrelease/c76moo09rdotof6pb75fmxwq/delhiinternationalairport) ·
# [DIAL H1 FY27 via Daily Pioneer](https://dailypioneer.com/delhi/delhi-airport-records-highest-ever-h1-passenger-traffic-at-385-million) ·
# [Business Today, CY2025](https://www.businesstoday.in/india/story/delhi-igi-airport-handled-78-million-passengers-in-2025-beats-seoul-paris-and-los-angeles-550229-2026-08-20)

# %%
P = df.passengers_total


def fy_sum(y):
    return P.loc[f"{y}-04-01":f"{y + 1}-03-01"].sum() / 1e6


q2, q2_prev = P.loc["2025-07-01":"2025-09-01"].sum(), P.loc["2024-07-01":"2024-09-01"].sum()
h1, h1_prev = P.loc["2026-04-01":"2026-09-01"].sum(), P.loc["2025-04-01":"2025-09-01"].sum()
ext = pd.DataFrame([
    ("Apr 2025 total passengers", "GMR monthly release", 6_674_293, P.loc["2025-04-01"]),
    ("Q2 FY26 (Jul-Sep 2025) passengers, M", "GMR (Infralive)", 17.6, q2 / 1e6),
    ("Q2 FY26 change vs Q2 FY25, %", "GMR (Infralive)", -7.5, (q2 / q2_prev - 1) * 100),
    ("FY2024-25 passengers, M", "India Ratings", 79.2, fy_sum(2024)),
    ("FY2025-26 passengers, M", "India Ratings", 78.7, fy_sum(2025)),
    ("H1 FY27 (Apr-Sep 2026) passengers, M", "DIAL (Daily Pioneer)", 38.5, h1 / 1e6),
    ("H1 FY27 change vs H1 FY26, %", "DIAL (Daily Pioneer)", 5.0, (h1 / h1_prev - 1) * 100),
    ("CY2025 passengers, M", "Business Today", 78.0, P.loc["2025"].sum() / 1e6),
    ("Oct 2026 domestic change YoY, %", "DIAL management (India Ratings)", -1.7,
     (df.passengers_domestic.loc["2026-10-01"] / df.passengers_domestic.loc["2025-10-01"] - 1) * 100),
], columns=["metric", "reported by", "reported", "our AAI data"])
ext["difference %"] = (ext["our AAI data"] / ext["reported"] - 1) * 100
ext.loc[ext.metric.str.contains("%"), "difference %"] = ext["our AAI data"] - ext["reported"]  # points, not %
display(ext.round(2))
print("Largest absolute gap:", f"{ext['difference %'].abs().max():.2f}",
      "(% for levels, percentage points for growth rates; reported figures are rounded)")

# %% [markdown]
# ## 2. Is this really time-series data? (formal proof)
#
# A dataset is a **time series** when two conditions hold:
#
# 1. **Structure:** every observation is tied to a point in time, at **regular, ordered intervals**, with one value per period.
# 2. **Temporal dependence:** the **order carries information**. Values depend on their own past (autocorrelation, trend, seasonality), so the observations are **not independent and identically distributed (i.i.d.)**.
#
# If condition 2 failed, the months could be shuffled without losing anything, and ordinary cross-sectional methods would be enough. Time-series models are justified only if it holds.
#
# Every test below is run on all 9 series, separately for the **pre-COVID (Jan 2016–Feb 2020)** and **post-COVID (Apr 2022–Oct 2026)** windows. Both windows are contiguous and exclude the COVID shock, so the conclusion **does not rely on the COVID collapse**. Including it would only strengthen the dependence.
#
# | # | Test | H0 (null hypothesis) | Rejecting H0 shows |
# |---|---|---|---|
# | A | Index checks | none (direct checks) | regular monthly index, sorted, no gaps or duplicates |
# | B | **Ljung–Box Q**, 12 lags | no autocorrelation up to lag 12 | values depend on their own past |
# | C | **Wald–Wolfowitz runs test** | the sequence of values above/below the median is random | the order is not random |
# | D | **Permutation test** of lag-1 autocorrelation, 10,000 shuffles | the observed order is just one random ordering | the real ordering is special |
# | E | **Seasonal Mann–Kendall** trend test (Hirsch et al., 1982) | no monotonic trend (compared within each calendar month) | a systematic trend over time |
# | F | **Kruskal–Wallis** test on detrended values grouped by month | all calendar months have the same distribution | a recurring seasonal pattern |
# | G | **Breusch–Godfrey** test (6 lags) on a trend + month-dummy regression | regression errors are serially uncorrelated | dependence remains even after trend and season, so ordinary regression is not enough |
# | H | **Forecast test:** i.i.d. forecast (running mean) vs naive forecasts that use the order | none (accuracy comparison) | the past predicts the future |

# %%
# A. Structural checks on the time index
gaps = (df.index[1:].year - df.index[:-1].year) * 12 + (df.index[1:].month - df.index[:-1].month)
checks = pd.Series({
    "observations per series": len(df),
    "first month / last month": f"{df.index[0]:%b %Y} / {df.index[-1]:%b %Y}",
    "index sorted in time order": bool(df.index.is_monotonic_increasing),
    "duplicate timestamps": int(df.index.duplicated().sum()),
    "inferred frequency": pd.infer_freq(df.index),
    "every step is exactly 1 month": bool((gaps == 1).all()),
    "calendar months missing between first and last": len(pd.date_range(df.index[0], df.index[-1], freq="MS").difference(df.index)),
    "series observed at every timestamp": int(df.notna().all(axis=1).sum()),
}, name="result")
display(checks.to_frame())

# %%
from statsmodels.sandbox.stats.runs import runstest_1samp
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson

rng = np.random.default_rng(42)
N_PERM = 10_000


def lag1(x):
    """Lag-1 autocorrelation; x is 1-D or 2-D (one series per row)."""
    x = np.atleast_2d(x)
    x = x - x.mean(axis=1, keepdims=True)
    return (x[:, 1:] * x[:, :-1]).sum(axis=1) / (x ** 2).sum(axis=1)


def perm_test(x):
    r = lag1(x)[0]
    shuffled = rng.permuted(np.tile(x, (N_PERM, 1)), axis=1)
    null = lag1(shuffled)
    return r, (np.sum(null >= r) + 1) / (N_PERM + 1), null


def seasonal_mann_kendall(s):
    S = V = 0.0
    for m_ in range(1, 13):
        x = s[s.index.month == m_].values
        k = len(x)
        if k < 2:
            continue
        S += sum(np.sign(x[j] - x[i]) for i in range(k) for j in range(i + 1, k))
        V += k * (k - 1) * (2 * k + 5) / 18
    z = (S - np.sign(S)) / np.sqrt(V)
    return z, 2 * stats.norm.sf(abs(z))


rows, perm_null = [], {}
for col in df:
    for wname, w in [("pre-COVID", PRE), ("post-COVID", POST)]:
        s = logd.loc[w, col]
        lb_p = acorr_ljungbox(s, lags=[12], return_df=True)["lb_pvalue"].iloc[0]
        _, runs_p = runstest_1samp(s.values, cutoff="median", correction=True)
        r1, perm_p, null = perm_test(s.values)
        perm_null[(col, wname)] = null
        mk_z, mk_p = seasonal_mann_kendall(s)
        det = np.log(ratio_to_trend(daily.loc[w, col])).dropna()
        kw_p = stats.kruskal(*[g.values for _, g in det.groupby(det.index.month)]).pvalue
        reg = sm.OLS(s, X_ts(s.index)).fit()
        bg_p = acorr_breusch_godfrey(reg, nlags=6)[1]
        rows.append({"series": col, "window": wname, "n": len(s),
                     "B Ljung-Box p": lb_p, "C runs p": runs_p, "D lag-1 r": r1, "D permutation p": perm_p,
                     "E trend z": mk_z, "E trend p": mk_p, "F seasonality p": kw_p,
                     "G Breusch-Godfrey p": bg_p, "G Durbin-Watson": durbin_watson(reg.resid)})
ts_proof = pd.DataFrame(rows).set_index(["series", "window"])
pcols = ["B Ljung-Box p", "C runs p", "D permutation p", "E trend p", "F seasonality p", "G Breusch-Godfrey p"]
display(ts_proof.style.format("{:.3g}", subset=pcols).format("{:.2f}", subset=["D lag-1 r", "E trend z", "G Durbin-Watson"])
        .map(lambda v: "background-color: #dcecfc" if v < 0.05 else "", subset=pcols))
rej = (ts_proof[pcols] < 0.05)
print(f"H0 rejected at 5% in {int(rej.values.sum())} of {rej.size} tests "
      f"({rej.values.mean():.0%}). Shaded cells = H0 rejected.")
print("Rejection rate by test:")
display((rej.mean() * 100).round(0).rename("% of series-windows rejecting H0").to_frame().T)

# %% [markdown]
# **Visual proof.** In the real order, each month's value sits close to the previous month's (left panel). Shuffle the months and that relationship disappears (middle). Across 10,000 shuffles, no random ordering produces a lag-1 autocorrelation anywhere near the real one (right).

# %%
s = logd.loc[POST, "passengers_total"]
shuf = rng.permutation(s.values)
r_act, r_shuf = lag1(s.values)[0], lag1(shuf)[0]
null = perm_null[("passengers_total", "post-COVID")]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
axes[0].scatter(s.values[:-1], s.values[1:], s=45, color=C["total"], edgecolor="white", linewidth=1.5)
axes[0].set_title(f"Actual order: this month vs last month\nr = {r_act:.2f}")
axes[1].scatter(shuf[:-1], shuf[1:], s=45, color=REF, edgecolor="white", linewidth=1.5)
axes[1].set_title(f"Same values, shuffled order\nr = {r_shuf:.2f}")
for a in axes[:2]:
    a.set_xlabel("log passengers per day, month t-1")
    a.set_ylabel("month t")
    a.grid(True, axis="both")
axes[2].hist(null, bins=50, color=REF, edgecolor="white", linewidth=0.5)
axes[2].axvline(r_act, color=C["total"], lw=2.5)
axes[2].annotate(f"actual r = {r_act:.2f}", (r_act, axes[2].get_ylim()[1] * 0.9), xytext=(-8, 0),
                 textcoords="offset points", ha="right", fontsize=9, color=INK)
axes[2].set_title("Lag-1 autocorrelation in 10,000 random orderings")
axes[2].set_xlabel("lag-1 autocorrelation")
fig.suptitle("Total passengers, post-COVID window: order matters", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "eda_00_time_series_proof")
plt.show()

# %% [markdown]
# **H. Forecast test.** Over the last 24 months (Nov 2024–Oct 2026), each month is predicted one step ahead in three ways:
# * an **i.i.d. forecast**: the mean of all earlier post-COVID months, which is the best forecast if order carried no information;
# * a **naive** forecast: last month's value;
# * a **seasonal naive** forecast: the same month last year.
#
# Errors are absolute differences in log per-day values ×100, which is roughly % error.

# %%
test_idx = logd.loc["2024-11-01":"2026-10-01"].index
rows = []
for col in ["passengers_total", "passengers_domestic", "passengers_international", "aircraft_movements_total", "freight_tonnes_total"]:
    s_ = logd[col]
    iid = np.array([s_.loc["2022-04-01": d - pd.DateOffset(months=1)].mean() for d in test_idx])
    naive = s_.shift(1).loc[test_idx].values
    snaive = s_.shift(12).loc[test_idx].values
    act = s_.loc[test_idx].values
    mae = lambda f: np.mean(np.abs(act - f)) * 100
    rows.append({"series": col, "i.i.d. (running mean) MAE %": mae(iid), "naive MAE %": mae(naive),
                 "seasonal naive MAE %": mae(snaive),
                 "error reduction from using order": 1 - min(mae(naive), mae(snaive)) / mae(iid)})
fc = pd.DataFrame(rows).set_index("series")
display(fc.style.format("{:.1f}", subset=fc.columns[:3]).format("{:.0%}", subset=[fc.columns[3]]))

# %% [markdown]
# ### Verdict: the data is a time series
#
# **Condition 1 (structure): satisfied.** 130 observations per series at a regular monthly frequency (`MS`), sorted in time, with no duplicates, no missing months and every series observed at every timestamp.
#
# **Condition 2 (temporal dependence): satisfied.** H0 is rejected in **100 of 108 tests (93%)**, and every exception is explainable:
#
# | Property | Evidence | Result |
# |---|---|---|
# | Serial dependence | Ljung–Box, runs, permutation and Breusch–Godfrey reject H0 in **18/18** series-windows each. Lag-1 autocorrelation is 0.67–0.89; no random shuffle reached it (permutation p = 0.0001, the smallest possible with 10,000 shuffles) | **Proven** |
# | Trend | Seasonal Mann–Kendall rejects in **17/18**. The exception is pre-COVID international freight (p = 0.055, borderline) | **Proven** |
# | Seasonality | Kruskal–Wallis rejects in **11/18**: every passenger series except pre-COVID domestic, and all movements post-COVID. Freight seasonality is weak, consistent with Section 5 | **Proven for passengers**; weak for freight |
# | Dependence beyond trend and season | Breusch–Godfrey rejects in 18/18; Durbin–Watson 0.20–1.27 (well below 2) | Ordinary regression is not enough; **time-series models are required** |
# | Predictive value of order | Using last month or the same month last year cuts one-step error by **34–73%** compared with the i.i.d. forecast | **Order carries information** |
#
# Because every test was run inside COVID-free windows, this conclusion does not depend on the 2020–22 shock.

# %% [markdown]
# ## 3. Trend & growth

# %%
cy = df.loc[:"2025-12-01"].resample("YE").sum()
cy.index = cy.index.year
annual = pd.DataFrame({
    "Passengers (M)": cy.passengers_total / 1e6,
    "Domestic (M)": cy.passengers_domestic / 1e6,
    "International (M)": cy.passengers_international / 1e6,
    "Intl share %": cy.passengers_international / cy.passengers_total * 100,
    "Movements (k)": cy.aircraft_movements_total / 1e3,
    "Freight (k t)": cy.freight_tonnes_total / 1e3,
})
annual["Passenger YoY %"] = annual["Passengers (M)"].pct_change() * 100
print("Calendar-year totals")
display(annual.round(1))

fy_key = np.where(df.index.month >= 4, df.index.year, df.index.year - 1)
fyg = df.groupby(fy_key)
fy = fyg.sum()[fyg.size() == 12]
fy.index = [f"FY{y}-{str(y + 1)[-2:]}" for y in fy.index]
fy_tbl = pd.DataFrame({"Passengers (M)": fy.passengers_total / 1e6,
                       "Movements (k)": fy.aircraft_movements_total / 1e3,
                       "Freight (k t)": fy.freight_tonnes_total / 1e3})
fy_tbl["Passenger YoY %"] = fy_tbl["Passengers (M)"].pct_change() * 100
print("Indian fiscal-year totals (April to March, as AAI reports them)")
display(fy_tbl.round(1))


def cagr(a, b, years):
    return ((b / a) ** (1 / years) - 1) * 100


cagr_tbl = pd.DataFrame({
    "CAGR 2016-2019 %": cagr(cy.loc[2016], cy.loc[2019], 3),
    "CAGR 2019-2025 %": cagr(cy.loc[2019], cy.loc[2025], 6),
    "CAGR 2023-2025 %": cagr(cy.loc[2023], cy.loc[2025], 2),
})
display(cagr_tbl.round(1))

# %%
roll = df.rolling(12).sum()
fig, ax = plt.subplots(figsize=(11, 4.5))
shade_covid(ax, label=True)
for seg in SEGS:
    s = roll[f"passengers_{seg}"] / 1e6
    ax.plot(s.index, s, color=C[seg], label=seg.title())
    end_label(ax, s, f"{seg.title()} {s.iloc[-1]:.1f}M")
ax.set_title("Passengers, rolling 12-month total (millions)")
ax.set_xlim(right=df.index[-1] + pd.DateOffset(months=13))
ax.legend(loc="lower right", ncols=3)
save(fig, "eda_01_rolling12_passengers")
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
share = roll.passengers_international / roll.passengers_total * 100
axes[0].plot(share.index, share, color=C["international"])
end_label(axes[0], share, f"{share.iloc[-1]:.1f}%")
axes[0].set_title("International share of passengers, %\n(rolling 12 months)")
for seg in ["domestic", "international"]:
    ppm = roll[f"passengers_{seg}"] / roll[f"aircraft_movements_{seg}"]
    axes[1].plot(ppm.index, ppm, color=C[seg], label=seg.title())
    end_label(axes[1], ppm, f"{ppm.iloc[-1]:.0f}")
axes[1].set_title("Passengers per aircraft movement\n(rolling 12 months; proxy for aircraft size x load factor)")
axes[1].legend(loc="upper left")
for a in axes:
    shade_covid(a)
    a.set_xlim(right=df.index[-1] + pd.DateOffset(months=14))
fig.tight_layout()
save(fig, "eda_02_mix_and_pax_per_movement")
plt.show()
print("Passengers per movement, 2019 vs latest 12 months:")
for seg in ["domestic", "international"]:
    p19 = cy.loc[2019, f"passengers_{seg}"] / cy.loc[2019, f"aircraft_movements_{seg}"]
    pl = roll[f"passengers_{seg}"].iloc[-1] / roll[f"aircraft_movements_{seg}"].iloc[-1]
    print(f"  {seg:<14} {p19:6.1f} -> {pl:6.1f}")

# %% [markdown]
# ## 4. Seasonality
# Seasonal indices use the **ratio to a centred 2x12 moving average** on per-day values. They are computed separately for the pre-COVID and post-COVID windows, so COVID months never enter a moving average. An index of 110 means the month runs 10% above its trend.

# %%
def seasonal_index(s):
    r = ratio_to_trend(s).dropna()
    idx = r.groupby(r.index.month).mean()
    return idx / idx.mean() * 100


si = {}
for seg in ["domestic", "international", "total"]:
    for wname, w in [("pre", PRE), ("post", POST)]:
        si[(seg, wname)] = seasonal_index(daily.loc[w, f"passengers_{seg}"])
si = pd.DataFrame(si)
si.index = MONTHS
display(si.round(1))
for seg in ["domestic", "international"]:
    s = si[(seg, "post")]
    print(f"{seg:<14} post-COVID peak {s.idxmax()} ({s.max():.0f}), trough {s.idxmin()} ({s.min():.0f}), "
          f"peak-to-trough {s.max() - s.min():.0f} points")

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for a, seg in zip(axes, ["domestic", "international"]):
    a.axhline(100, color=REF, lw=1)
    a.plot(MONTHS, si[(seg, "pre")], color=REF, ls="--", label="Pre-COVID (2016-19)")
    a.plot(MONTHS, si[(seg, "post")], color=C[seg], marker="o", ms=5, label="Post-COVID (2022-26)")
    a.set_title(f"{seg.title()} passengers: seasonal index (100 = trend)")
    a.legend(loc="lower left")
fig.tight_layout()
save(fig, "eda_03_seasonal_index")
plt.show()

# %%
hm = pd.DataFrame({"v": daily.passengers_total / 1e3, "yoy": df.passengers_total.pct_change(12) * 100})
hm["year"], hm["month"] = hm.index.year, hm.index.month
fig, axes = plt.subplots(2, 1, figsize=(12, 10))
pv = hm.pivot(index="year", columns="month", values="v")
pv.columns = MONTHS
sns.heatmap(pv, ax=axes[0], cmap=SEQ, annot=True, fmt=".0f", annot_kws={"size": 8},
            linewidths=2, linecolor="white", cbar_kws={"label": "thousand passengers per day"})
axes[0].set_title("Average daily passengers (thousands), year x month")
py = hm.pivot(index="year", columns="month", values="yoy")
py.columns = MONTHS
py_lab = py.map(lambda v: "" if pd.isna(v) else (f"{v:.0f}" if abs(v) < 100 else (">99" if v > 0 else "<-99")))
sns.heatmap(py, ax=axes[1], cmap=DIV, center=0, vmin=-40, vmax=40, annot=py_lab, fmt="",
            annot_kws={"size": 8}, linewidths=2, linecolor="white", cbar_kws={"label": "% vs same month last year (clipped at ±40)"})
axes[1].set_title("Year-on-year growth in monthly passengers, %")
for a in axes:
    a.set_xlabel("")
    a.set_ylabel("")
    a.grid(False)
fig.tight_layout()
save(fig, "eda_04_heatmaps")
plt.show()

# %%
rt = pd.concat([pd.DataFrame({seg: ratio_to_trend(daily.loc[w, f"passengers_{seg}"]) for seg in ["domestic", "international"]})
                for w in (PRE, POST)]).dropna()
m = (rt * 100).assign(month=rt.index.month).melt(id_vars="month", var_name="segment", value_name="index")
m["month"] = pd.Categorical([MONTHS[i - 1] for i in m.month], MONTHS, ordered=True)
fig, ax = plt.subplots(figsize=(12, 4.2))
ax.axhline(100, color=REF, lw=1)
sns.boxplot(data=m, x="month", y="index", hue="segment", hue_order=["domestic", "international"],
            palette=C, ax=ax, width=0.6, linewidth=1, fliersize=3)
ax.set_title("Spread of each month's ratio to trend across years (non-COVID years)")
ax.set_xlabel("")
ax.set_ylabel("index (100 = trend)")
ax.legend(title=None, loc="lower left")
save(fig, "eda_05_seasonal_spread")
plt.show()
spread = (rt * 100).groupby(rt.index.month).std()
spread.index = MONTHS
print("Std. dev. of the seasonal ratio by month (higher = less regular month):")
display(spread.round(1).T)

# %% [markdown]
# ## 5. STL decomposition
# STL (robust, period 12) on log per-day total passengers, run **separately for the pre- and post-COVID windows**. A single full-sample STL is *not* used. Even with robust weights, the April–May 2020/2021 collapse leaks into the April/May seasonal factors, which then put false spikes into the seasonally adjusted series every May.
#
# For later sections that need a seasonally adjusted full series (break tests), log seasonal factors are estimated from the non-COVID windows only. Pre-COVID factors are applied before Mar 2020 and post-COVID factors from Mar 2020 on.

# %%
fig, axes = plt.subplots(4, 2, figsize=(12, 9), sharex="col")
for j, (wname, w) in enumerate([("Pre-COVID, Jan 2016 to Feb 2020", PRE), ("Post-COVID, Apr 2022 to Oct 2026", POST)]):
    r = STL(logd.loc[w, "passengers_total"], period=12, robust=True).fit()
    for i, (title, s) in enumerate([("Observed (log per day)", r.observed), ("Trend", r.trend),
                                     ("Seasonal", r.seasonal), ("Remainder", r.resid)]):
        a = axes[i, j]
        if title == "Remainder":
            a.axhline(0, color=REF, lw=1)
            a.vlines(s.index, 0, s, color=C["total"], lw=2)
        else:
            a.plot(s.index, s, color=C["total"])
        a.set_title(f"{wname}: {title}" if i == 0 else title, fontsize=10)
fig.suptitle("STL decomposition of total passengers, by window", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "eda_06_stl_total")
plt.show()


def seasonally_adjust(col):
    """log per-day series minus log seasonal factors estimated only from non-COVID windows."""
    f = {}
    for name, w in (("pre", PRE), ("post", POST)):
        r = np.log(ratio_to_trend(daily.loc[w, col])).dropna()
        m_ = r.groupby(r.index.month).mean()
        f[name] = m_ - m_.mean()
    s = logd[col].copy()
    pre_mask = s.index < "2020-03-01"
    s[pre_mask] -= f["pre"].loc[s.index.month[pre_mask]].values
    s[~pre_mask] -= f["post"].loc[s.index.month[~pre_mask]].values
    return s

# %% [markdown]
# **Strength of trend and seasonality** (Hyndman & Athanasopoulos, *FPP3* §4.3):
# $F_T = \max(0, 1 - \frac{Var(R)}{Var(T+R)})$, $F_S = \max(0, 1 - \frac{Var(R)}{Var(S+R)})$. Both range from 0 to 1. A rule of thumb from `nsdiffs` is that **$F_S > 0.64$ calls for a seasonal difference**.

# %%
def stl_strength(s):
    r = STL(s, period=12, robust=True).fit()
    vr = np.var(r.resid)
    return max(0, 1 - vr / np.var(r.trend + r.resid)), max(0, 1 - vr / np.var(r.seasonal + r.resid))


rows = []
for col in df:
    for wname, w in [("pre-COVID", PRE), ("post-COVID", POST)]:
        ft, fs = stl_strength(logd.loc[w, col])
        rows.append({"series": col, "window": wname, "trend F_T": ft, "seasonal F_S": fs})
strength = pd.DataFrame(rows).pivot(index="series", columns="window")
display(strength.round(2))

# %% [markdown]
# ## 6. Stationarity & autocorrelation
# ADF (H0: unit root) and KPSS (H0: stationary) on log per-day values, for each window separately. A series is called **stationary** only when both agree (ADF p < 0.05 **and** KPSS p > 0.05). KPSS p-values are interpolated from a table and capped at 0.01 and 0.10.

# %%
def adf_p(x):
    return adfuller(x, autolag="AIC")[1]


def kpss_p(x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # p-value outside lookup table -> capped at 0.01 / 0.10
        return kpss(x, regression="c", nlags="auto")[1]


TRANS = {"log level": lambda s: s, "Δ1": lambda s: s.diff(), "Δ12": lambda s: s.diff(12),
         "Δ1Δ12": lambda s: s.diff(12).diff()}
KEY = ["passengers_domestic", "passengers_international", "passengers_total",
       "aircraft_movements_total", "freight_tonnes_total"]
rows = []
for col in KEY:
    for wname, w in [("pre", PRE), ("post", POST)]:
        for tname, f in TRANS.items():
            x = f(logd.loc[w, col]).dropna()
            a, k = adf_p(x), kpss_p(x)
            verdict = "stationary" if (a < 0.05 and k > 0.05) else ("unit root" if (a >= 0.05 and k <= 0.05) else "mixed")
            rows.append({"series": col, "transform": tname, "window": wname, "n": len(x),
                         "ADF p": a, "KPSS p": k, "verdict": verdict})
st = pd.DataFrame(rows)
st_wide = st.pivot_table(index=["series", "transform"], columns="window", values=["ADF p", "KPSS p"], sort=False)
st_wide[("verdict", "pre")] = st[st.window == "pre"].set_index(["series", "transform"]).verdict
st_wide[("verdict", "post")] = st[st.window == "post"].set_index(["series", "transform"]).verdict
display(st_wide.round(3))

# %% [markdown]
# **Zivot–Andrews test** on the full 2016–2026 series: a unit-root test that allows one structural break at an unknown date (trend and intercept). Standard ADF on the full sample would be misleading because of the COVID collapse.

# %%
za_rows = []
for col in ["passengers_domestic", "passengers_international", "passengers_total"]:
    s = seasonally_adjust(col)
    stat, p, cv, lag, bp = zivot_andrews(s, regression="ct", autolag="AIC")
    za_rows.append({"series": col, "ZA stat": stat, "p-value": p, "5% crit": cv["5%"], "estimated break": f"{s.index[bp]:%b %Y}"})
display(pd.DataFrame(za_rows).round(3))

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 6.5))
for i, (wname, w) in enumerate([("Pre-COVID", PRE), ("Post-COVID", POST)]):
    x = logd.loc[w, "passengers_total"].diff(12).diff().dropna()
    plot_acf(x, lags=18, ax=axes[i, 0], color=C["total"], vlines_kwargs={"colors": C["total"]}, auto_ylims=True)
    plot_pacf(x, lags=18, ax=axes[i, 1], method="ywm", color=C["total"], vlines_kwargs={"colors": C["total"]}, auto_ylims=True)
    axes[i, 0].set_title(f"ACF: Δ1Δ12 log total passengers, {wname} (n={len(x)})")
    axes[i, 1].set_title(f"PACF: Δ1Δ12 log total passengers, {wname} (n={len(x)})")
fig.tight_layout()
save(fig, "eda_07_acf_pacf")
plt.show()

rows = []
for col in ["passengers_domestic", "passengers_international", "passengers_total"]:
    for wname, w in [("pre", PRE), ("post", POST)]:
        for tname, f in [("Δ12", lambda s: s.diff(12)), ("Δ1Δ12", lambda s: s.diff(12).diff())]:
            x = f(logd.loc[w, col]).dropna()
            band = 1.96 / np.sqrt(len(x))
            a, p = acf(x, nlags=18)[1:], pacf(x, nlags=18, method="ywm")[1:]
            rows.append({"series": col, "window": wname, "transform": tname,
                         "significant ACF lags": [i + 1 for i, v in enumerate(a) if abs(v) > band],
                         "significant PACF lags": [i + 1 for i, v in enumerate(p) if abs(v) > band]})
display(pd.DataFrame(rows))

# %% [markdown]
# ## 7. Structural breaks
# Three complementary tests on log per-day total passengers:
# 1. **Chow test** at a known date, using the model `log y = a + b·t + month dummies`.
# 2. **Bai–Perron-style multiple-break search**: dynamic programming over all segmentations of the seasonally adjusted series into piecewise-linear trends, with the number of breaks chosen by BIC.
# 3. **OLS-CUSUM** test within each window: is the pre-COVID period a stable baseline for the counterfactual?

# %%
def ols(y):
    return sm.OLS(y, X_ts(y.index)).fit()


def chow(y, split):
    y1, y2 = y[y.index < split], y[y.index >= split]
    k = X_ts(y.index).shape[1]
    s_p, s_1, s_2 = ols(y).ssr, ols(y1).ssr, ols(y2).ssr
    dfd = len(y) - 2 * k
    F = ((s_p - s_1 - s_2) / k) / ((s_1 + s_2) / dfd)
    return F, stats.f.sf(F, k, dfd)


rows = []
for col in ["passengers_domestic", "passengers_international", "passengers_total"]:
    y = logd[col]
    F1, p1 = chow(y, "2020-03-01")
    F2, p2 = chow(y[~in_covid], "2022-04-01")
    rows.append({"series": col, "F (break at Mar 2020)": round(F1, 2), "p (Mar 2020)": f"{p1:.1e}",
                 "F (pre vs post, COVID removed)": round(F2, 2), "p (pre vs post)": f"{p2:.1e}"})
display(pd.DataFrame(rows))

# %%
sa = seasonally_adjust("passengers_total")
yv = sa.values
n = len(yv)
tt = np.arange(n, dtype=float)
signal = np.column_stack([yv, np.ones(n), tt])
algo = rpt.Dynp(model="linear", min_size=6, jump=1).fit(signal)
bp_rows = []
for k in range(0, 7):
    bk = [n] if k == 0 else algo.predict(n_bkps=k)
    ssr_k = algo.cost.sum_of_costs(bk)
    bic = n * np.log(ssr_k / n) + (2 * (k + 1) + k) * np.log(n)
    bp_rows.append({"breaks": k, "SSR": ssr_k, "BIC": bic, "break dates": [f"{sa.index[b]:%b %Y}" for b in bk[:-1]]})
bp = pd.DataFrame(bp_rows)
display(bp.round(3))
k_best = int(bp.loc[bp.BIC.idxmin(), "breaks"])
best = [n] if k_best == 0 else algo.predict(n_bkps=k_best)
print(f"BIC selects {k_best} breaks; new regimes start: {[f'{sa.index[b]:%b %Y}' for b in best[:-1]]}")

fig, ax = plt.subplots(figsize=(11, 4.3))
shade_covid(ax)
ax.plot(sa.index, np.exp(sa) / 1e3, color=C["total"], lw=1.5, label="Seasonally adjusted")
start = 0
for j, end in enumerate(best):
    seg_t = tt[start:end]
    coef = np.polyfit(seg_t, yv[start:end], 1)
    ax.plot(sa.index[start:end], np.exp(np.polyval(coef, seg_t)) / 1e3, color=INK, lw=1.5, ls="--",
            label="Piecewise-linear fit" if j == 0 else None)
    if end < n:
        ax.axvline(sa.index[end], color=REF, lw=1)
    start = end
ax.set_title("Seasonally adjusted total passengers per day (thousands) with estimated breaks")
ax.legend(loc="lower left")
save(fig, "eda_08_breaks")
plt.show()

# %%
rows = []
for col in ["passengers_domestic", "passengers_international", "passengers_total"]:
    for wname, w in [("pre", PRE), ("post", POST)]:
        r = ols(logd.loc[w, col])
        stat, p, _ = breaks_cusumolsresid(r.resid.values, ddof=int(r.df_model) + 1)
        rows.append({"series": col, "window": wname, "CUSUM stat": stat, "p-value": p})
display(pd.DataFrame(rows).round(3))

# %% [markdown]
# ## 8. COVID impact & recovery
# **Recovery index** = this month's traffic as a % of the same month in 2019. Note that 2019 is a slightly depressed base for domestic traffic, because Jet Airways stopped flying in April 2019.

# %%
base = df.loc["2019-01-01":"2019-12-01"].copy()
base.index = base.index.month
after = df.loc["2020-01-01":]
rec = after / base.loc[after.index.month].values * 100

rows = []
for col in df:
    s = rec[col]
    r3 = s.rolling(3).mean()
    hit = r3[(r3.index >= "2020-06-01") & (r3 >= 100)]
    rows.append({"series": col, "trough %": s.min(), "trough month": f"{s.idxmin():%b %Y}",
                 "first month 3-mo avg >= 100%": f"{hit.index[0]:%b %Y}" if len(hit) else "not yet",
                 "latest 12 mo avg %": s.iloc[-12:].mean()})
rec_tbl = pd.DataFrame(rows).set_index("series")
display(rec_tbl.round(1))

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for a, (m, (label, _, _)) in zip(axes, METRICS.items()):
    a.axhline(100, color=REF, lw=1)
    for seg in ["domestic", "international"]:
        s = rec[f"{m}_{seg}"]
        a.plot(s.index, s, color=C[seg], label=seg.title())
    a.set_title(f"{label}: % of same month 2019")
    a.set_ylim(0, 160)
axes[0].legend(loc="lower right")
fig.tight_layout()
save(fig, "eda_09_recovery_index")
plt.show()

# %% [markdown]
# ### 8.1 Back-of-envelope counterfactual (preview of Objective 3)
# Naive "no-COVID" path: the same month of 2019, grown at the **2016–2019 compound annual growth rate**. This is only a rough benchmark. The formal counterfactual (SARIMA/ETS trained on pre-COVID data, with prediction intervals) belongs in the modelling notebook.

# %%
g = (cy.loc[2019] / cy.loc[2016]) ** (1 / 3) - 1
yrs = (after.index.year - 2019).values[:, None]
cf = pd.DataFrame(base.loc[after.index.month].values * (1 + g.values) ** yrs, index=after.index, columns=df.columns)
lost = (cf - after).loc[COVID].sum()
last12 = after.index[-12:]
gap = after.loc[last12].sum() / cf.loc[last12].sum() * 100
print(f"Pre-COVID CAGR used: total pax {g.passengers_total:.1%}, domestic {g.passengers_domestic:.1%}, "
      f"international {g.passengers_international:.1%}")
print(f"Passengers 'lost' Mar 2020-Mar 2022 vs naive path: total {lost.passengers_total / 1e6:.1f}M "
      f"(domestic {lost.passengers_domestic / 1e6:.1f}M, international {lost.passengers_international / 1e6:.1f}M)")
print(f"Latest 12 months as % of naive no-COVID path: total {gap.passengers_total:.0f}%, "
      f"domestic {gap.passengers_domestic:.0f}%, international {gap.passengers_international:.0f}%")

fig, ax = plt.subplots(figsize=(11, 4.3))
shade_covid(ax, label=True)
act = df.passengers_total / 1e6
ax.plot(act.index, act, color=C["total"], label="Actual")
ax.plot(cf.index, cf.passengers_total / 1e6, color=INK2, ls="--", lw=1.6, label="Naive no-COVID path (2019 x 2016-19 CAGR)")
ax.fill_between(cf.index, act.loc[cf.index], cf.passengers_total / 1e6, color=REF, alpha=0.25, lw=0)
ax.set_title("Total monthly passengers (millions): actual vs naive no-COVID path")
ax.legend(loc="upper left")
save(fig, "eda_10_naive_counterfactual")
plt.show()

# %% [markdown]
# ## 9. Cross-series relationships
# Levels share a common trend, so their correlation would be spurious. The comparison uses **year-on-year log growth (Δ12 log)**, excluding growth rates whose base month falls in the COVID window.

# %%
g12 = logd.diff(12)
valid = ((g12.index >= "2017-01-01") & (g12.index <= "2020-02-01")) | (g12.index >= "2023-04-01")
cols6 = [f"{m}_{s}" for m in METRICS for s in ["domestic", "international"]]
short = {c: c.replace("passengers", "Pax").replace("aircraft_movements", "ATM").replace("freight_tonnes", "Freight")
         .replace("_domestic", " dom").replace("_international", " intl") for c in cols6}
corr = g12.loc[valid, cols6].rename(columns=short).corr()
fig, ax = plt.subplots(figsize=(6.5, 5.2))
sns.heatmap(corr, cmap=DIV, center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", linewidths=2, linecolor="white", ax=ax,
            cbar_kws={"label": "Pearson r"})
ax.set_title("Correlation of YoY growth rates (non-COVID months)")
ax.grid(False)
save(fig, "eda_11_growth_correlation")
plt.show()

# %%
pairs = [("passengers_domestic", "passengers_international"), ("passengers_international", "passengers_domestic"),
         ("freight_tonnes_international", "passengers_international"), ("passengers_international", "freight_tonnes_international"),
         ("aircraft_movements_domestic", "passengers_domestic")]
rows = []
for wname, w in [("pre (Jan 2017-Feb 2020)", slice("2017-01-01", "2020-02-01")), ("post (Apr 2023-Oct 2026)", slice("2023-04-01", None))]:
    for y, x in pairs:
        d = g12.loc[w, [y, x]].dropna()
        with contextlib.redirect_stdout(io.StringIO()):
            res = grangercausalitytests(d, maxlag=3)
        pv_ = {lag: res[lag][0]["ssr_ftest"][1] for lag in (1, 2, 3)}
        rows.append({"window": wname, "test": f"{short.get(x, x)} -> {short.get(y, y)}", "n": len(d),
                     "p lag1": pv_[1], "p lag2": pv_[2], "p lag3": pv_[3]})
print("Granger causality on YoY log growth (H0: x does not help predict y)")
display(pd.DataFrame(rows).round(3))

# %% [markdown]
# ## 10. Exogenous drivers
# ### 10.1 Diwali
# Diwali moves between mid-October and mid-November. If it shifts travel, the November/October ratio should differ between "Diwali in October" and "Diwali in November" years.

# %%
diw_dates = hol.loc[hol.holiday.str.contains("Diwali"), "date"]
diw = pd.Series(diw_dates.values, index=diw_dates.dt.year)
rows = []
for y in range(2016, 2026):
    if y in (2020, 2021):
        continue
    o, nv = daily.loc[f"{y}-10-01"], daily.loc[f"{y}-11-01"]
    rows.append({"year": y, "Diwali": f"{diw[y]:%d %b}", "Diwali month": "Oct" if diw[y].month == 10 else "Nov",
                 "dom Nov/Oct %": (nv.passengers_domestic / o.passengers_domestic - 1) * 100,
                 "intl Nov/Oct %": (nv.passengers_international / o.passengers_international - 1) * 100})
dtab = pd.DataFrame(rows)
display(dtab.round(1))
display(dtab.groupby("Diwali month")[["dom Nov/Oct %", "intl Nov/Oct %"]].mean().round(1))

# %% [markdown]
# ### 10.2 Regression of STL remainders on calendar and weather anomalies
# The STL seasonal component already absorbs the **average** October/November or December/January pattern. So the remainder is regressed on each driver's **anomaly**: its value minus that calendar month's average. The coefficient reads as "% change in traffic for one more unit than usual".
#
# * `diwali_month`: Diwali falls in the month (the table above suggests the Diwali month itself is quieter)
# * `diwali_pre10` / `diwali_post10`: days of the 10-day window before or after Diwali that fall in the month
# * `eid_month`: Eid-ul-Fitr falls in the month (moves about 11 days earlier each year; relevant for Gulf traffic)
# * `fog_hours_100`: hours with visibility < 1000 m at VIDP, per 100 hours, adjusted for METAR coverage
# * `heavy_rain_days`: days with > 20 mm of rain
#
# **Remainder settings.** STL is run separately within the pre- and post-COVID windows, **non-robust with a 13-month trend window**. With the default 23-month window and robust fitting, the trend is too stiff for 50–55-month windows with fast growth. The remainder then keeps multi-month runs (mean lag-1 autocorrelation 0.49), which inflates outlier counts. With a 13-month window the remainder is close to white noise (lag-1 autocorrelation 0.13, SD about 1.7%). Regressions use HAC (Newey–West) standard errors.
#
# These are **exploratory** tests with about 105 months. Treat the results as candidate regressors for model selection, not final effects.

# %%
idx_all = pd.date_range("2016-01-01", "2027-12-01", freq="MS")


def window_days(dates, start, end):
    out = pd.Series(0, index=idx_all, dtype=float)
    for d in dates:
        for day in pd.date_range(d + pd.Timedelta(days=start), d + pd.Timedelta(days=end)):
            key = day.to_period("M").to_timestamp()
            if key in out.index:
                out[key] += 1
    return out


feat = pd.DataFrame({"diwali_pre10": window_days(diw_dates, -10, -1),
                     "diwali_post10": window_days(diw_dates, 1, 10)}, index=idx_all)
fog_adj = ex.fog_hours_lt1000m / (ex.metar_obs * 0.5) * (ex.index.days_in_month * 24)
drivers = pd.DataFrame({"diwali_month": ex.diwali_month, "diwali_pre10": feat.diwali_pre10,
                        "diwali_post10": feat.diwali_post10, "eid_month": ex.eid_month,
                        "fog_hours_100": fog_adj / 100, "heavy_rain_days": ex.heavy_rain_days}).loc[df.index]


def remainder(col):
    return pd.concat([STL(logd.loc[w, col], period=12, trend=13, robust=False).fit().resid for w in (PRE, POST)])


reg_rows = []
for col in ["passengers_domestic", "passengers_international", "aircraft_movements_domestic", "aircraft_movements_international"]:
    d = pd.concat([remainder(col).rename("y") * 100, drivers], axis=1, join="inner").dropna()
    Xa = d.drop(columns="y")
    Xa = Xa - Xa.groupby(Xa.index.month).transform("mean")
    fit = sm.OLS(d.y, sm.add_constant(Xa)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    for v in Xa.columns:
        reg_rows.append({"series": col, "driver": v, "coef (%)": fit.params[v], "p-value": fit.pvalues[v]})
    reg_rows.append({"series": col, "driver": "R² / n", "coef (%)": fit.rsquared, "p-value": len(d)})
reg = pd.DataFrame(reg_rows).pivot(index="driver", columns="series", values=["coef (%)", "p-value"])
display(reg.round(3))

# %% [markdown]
# ### 10.3 Fog in December–January

# %%
rem_atm = remainder("aircraft_movements_domestic") * 100
fog_m = fog_adj.loc[rem_atm.index]
win = rem_atm.index.month.isin([12, 1])
rho, p_rho = stats.spearmanr(fog_m[win], rem_atm[win])
fig, ax = plt.subplots(figsize=(6.5, 4.3))
ax.axhline(0, color=REF, lw=1)
ax.scatter(fog_m[win], rem_atm[win], s=60, color=C["domestic"], edgecolor="white", linewidth=2, zorder=3)
for d_, xv, yv_ in zip(fog_m[win].index, fog_m[win], rem_atm[win]):
    if abs(yv_) > 2 or xv > 300:
        ax.annotate(f"{d_:%b %y}", (xv, yv_), xytext=(5, 3), textcoords="offset points", fontsize=8, color=INK2)
ax.set_xlabel("fog hours (visibility < 1000 m)")
ax.set_ylabel("STL remainder, %")
ax.set_title(f"Domestic aircraft movements vs fog, Dec & Jan\nSpearman ρ = {rho:.2f} (p = {p_rho:.3f}, n = {win.sum()})")
save(fig, "eda_12_fog_vs_movements")
plt.show()

# %% [markdown]
# ### 10.4 Fuel prices and the exchange rate
# Higher jet fuel costs feed into airfares with a lag. The table shows the correlation between YoY growth in passengers and YoY change in jet fuel price in rupees, at lags of 0 to 6 months (non-COVID months only).

# %%
fuel = np.log(ex.jet_fuel_inr_gal).diff(12)
rows = []
for col in ["passengers_domestic", "passengers_international"]:
    for lag in range(0, 7):
        d = pd.concat([g12[col], fuel.shift(lag).reindex(g12.index)], axis=1).loc[valid].dropna()
        r, p = stats.pearsonr(d.iloc[:, 0], d.iloc[:, 1])
        rows.append({"series": col, "lag (months)": lag, "r": r, "p": p, "n": len(d)})
display(pd.DataFrame(rows).pivot(index="lag (months)", columns="series", values=["r", "p"]).round(3))

# %% [markdown]
# ## 11. Outliers & events
# Robust z-score of the STL remainder (median / MAD; same STL settings as 10.2), with STL run within the pre- and post-COVID windows. COVID months are excluded by construction. Flag threshold: **|z| > 3.5** (the usual cut-off for MAD-based z-scores).

# %%
rem_all = pd.DataFrame({c: remainder(c) for c in df})
med = rem_all.median()
mad = (rem_all - med).abs().median() * 1.4826
z = (rem_all - med) / mad
flags = z.stack()
flags = flags[flags.abs() > 3.5].rename("z").reset_index()
flags.columns = ["date", "series", "z"]
flags["deviation %"] = [(np.exp(rem_all.loc[d, s]) - 1) * 100 for d, s in zip(flags.date, flags.series)]
flags["date"] = flags.date.dt.strftime("%b %Y")
display(flags.round(1))

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
for a, seg in zip(axes, ["domestic", "international"]):
    s = rem_all[f"passengers_{seg}"] * 100
    zz = z[f"passengers_{seg}"]
    a.axhline(0, color=REF, lw=1)
    shade_covid(a)
    a.vlines(s.index, 0, s, color=C[seg], lw=2)
    big = zz.abs() > 3.5
    a.scatter(s.index[big], s[big], s=40, color=INK, zorder=3, label="|z| > 3.5")
    for d_ in s.index[big]:
        a.annotate(f"{d_:%b %y}", (d_, s[d_]), xytext=(4, 4 if s[d_] > 0 else -10), textcoords="offset points", fontsize=8, color=INK2)
    a.set_title(f"{seg.title()} passengers: STL remainder, % (COVID window excluded)")
    a.legend(loc="lower left")
fig.tight_layout()
save(fig, "eda_13_outliers")
plt.show()

# %% [markdown]
# ### 11.1 Verified event calendar
# Each anomaly was checked against news and operator sources. The verified events are stored in `data/raw/events_calendar.csv` (built by `scripts/build_events.py`, with two sources per event). Events are modelled in one of three ways:
# * **step**: a permanent change (dummy is 1 from the start onwards);
# * **pulse**: a temporary shock (dummy = share of the month affected);
# * **context only**: capacity changes, kept for capacity planning, not as a regressor.

# %%
events = pd.read_csv(ROOT / "data" / "raw" / "events_calendar.csv", dtype=str, keep_default_na=False)
display(events[["event_id", "event", "start_date", "end_date", "segments", "model_treatment", "confidence"]])

ev_plot = events[events.start_date >= "2023-01-01"].reset_index(drop=True)
yoy = df[["passengers_domestic", "passengers_international"]].pct_change(12) * 100
win = slice("2023-04-01", None)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1.6]})
a1.axhline(0, color=REF, lw=1)
for seg in ["domestic", "international"]:
    s = yoy.loc[win, f"passengers_{seg}"]
    a1.plot(s.index, s, color=C[seg], label=seg.title())
a1.set_title("Year-on-year passenger growth, % (Apr 2023 to Oct 2026)")
a1.legend(loc="upper right")
last = df.index[-1] + pd.offsets.MonthEnd(0)
for i, e in ev_plot.iterrows():
    start = pd.Timestamp(e.start_date)
    end = pd.Timestamp(e.end_date) if e.end_date else last
    modelled = e.model_treatment != "context_only"
    a2.plot([start, max(end, start + pd.Timedelta(days=12))], [-i, -i], lw=7, solid_capstyle="butt",
            color=INK2 if modelled else "#c9c9c9")
    a2.text(start, -i + 0.28, e.event_id.replace("_", " ") + ("" if modelled else " (context)"), fontsize=8, va="bottom", color=INK)
a2.set_yticks([])
a2.set_ylim(-len(ev_plot) + 0.3, 1)
a2.grid(False)
a2.spines["left"].set_visible(False)
a2.set_title("Verified events (dark = modelled as a dummy, light = capacity/context only)")
fig.tight_layout()
save(fig, "eda_14_event_timeline")
plt.show()

# %% [markdown]
# ### 11.2 Capacity headroom
# Published capacity figures (none is an official hourly declared capacity):
# * **~100 MPPA** passengers per year after Phase 3A, with the expanded T1 at 40 MPPA ([GMR](https://www.gmrgroup.in/media/prime-minister-shri-narendra-modi-inaugurates-delhi-airport39s--expanded-integrated-terminal-1.aspx), [AECOM](https://aecom.com/projects/delhi-indira-gandhi-international-airport-phase-3a-development)).
# * **4 runways** since 14 Jul 2023. Officials cited ~1,400–1,500 movements/day rising toward **~2,000/day** ([PIB](https://pib.gov.in/PressReleasePage.aspx?PRID=1939538), [Construction World](https://www.constructionworld.in/transport-infrastructure/aviation-and-airport-infra/delhi-airport-s-new-runway-boosts-daily-flights-to-2-000/42545)).

# %%
CAP_PAX, CAP_MOV_DAY = 100e6, 2000
last12 = df.iloc[-12:]
mov_day = df.aircraft_movements_total / df.index.days_in_month
pk = mov_day.loc["2023-07-01":].idxmax()
cap = pd.DataFrame({
    "measure": ["Passengers, last 12 months", "Movements per day, last 12 months", "Movements per day, busiest month since 4th runway"],
    "actual": [last12.passengers_total.sum(), last12.aircraft_movements_total.sum() / last12.index.days_in_month.to_numpy().sum(), mov_day[pk]],
    "capacity": [CAP_PAX, CAP_MOV_DAY, CAP_MOV_DAY],
})
cap["utilisation %"] = cap.actual / cap.capacity * 100
display(cap.round(1))
print(f"Busiest month since the 4th runway opened: {pk:%b %Y}")

# %% [markdown]
# ## 12. Model-ready dataset
# Saves the targets, per-day versions, exogenous features, engineered calendar features and the verified event dummies (`ev_*`) to `data/processed/igi_model_ready.csv`. Rows run to Dec 2027 so calendar regressors are available over the forecast horizon. Weather and fuel values are left blank for future months.

# %%
idx = pd.date_range(df.index.min(), "2027-12-01", freq="MS")
mr = pd.DataFrame(index=idx)
mr.index.name = "date"
import sys

sys.path.insert(0, str(ROOT / "scripts"))
from build_events import event_dummies  # noqa: E402

mr = mr.join(df).join(daily.add_suffix("_per_day")).join(ex).join(feat).join(event_dummies(events, idx))
mr["fog_hours_adj"] = fog_adj
mr["days_in_month"] = idx.days_in_month
mr["month"] = idx.month
mr["t"] = np.arange(len(idx))
mr["regime"] = np.select([idx < "2020-03-01", idx <= "2022-03-01"], ["pre_covid", "covid"], "post_covid")
prov_dates = set(long.loc[long.source.eq("provisional") & long.metric.eq("passengers"), "date"])
mr["is_provisional"] = [int(d in prov_dates) for d in idx]
mr.to_csv(DATA / "igi_model_ready.csv")
print(mr.shape, "->", DATA / "igi_model_ready.csv")
print(list(mr.columns))

# %% [markdown]
# ## 13. Key findings & modelling implications
#
# ### The data is a time series (Section 2)
# * Regular monthly index with no gaps or duplicates, and strong serial dependence in every series. Ljung–Box, runs, permutation and Breusch–Godfrey reject independence in 18/18 series-windows. Overall, 100 of 108 tests reject H0, all inside COVID-free windows.
# * Using the time order cuts one-step forecast error by 34–73% compared with treating the months as independent.
#
# ### Data quality
# * 130 complete months (Jan 2016 to Oct 2026). No gaps, no zeros, and domestic + international = total exactly for all three metrics.
# * **AAI barely revises its figures.** Passenger and domestic movement figures were never revised. Freight was revised materially in one month (Jan 2024 international, +9.9%). The 12 provisional months (Nov 2025 to Oct 2026) can be used as they are.
# * **The dataset matches figures published independently by the operator and a rating agency** (Section 1.2): Apr 2025 to the passenger, Q2 FY26 (17.6M, −7.5%), FY25 and FY26 (79.2M / 78.7M), H1 FY27 (38.5M, +5%) and the Oct 2026 domestic change (−1.7%) all agree within rounding.
#
# ### Growth: fast, then broken, then stalling
# * Total passengers grew **7.2% a year from 2016 to 2019** (55.6M to 68.5M). Then **2.2% a year from 2019 to 2025** (78.1M in 2025). 2019 itself fell 2% when Jet Airways stopped flying in April 2019.
# * **Growth has stalled.** CY2025 was +0.4% and FY2025-26 was −0.7% (78.7M). The rolling 12-month total is 80.6M (Oct 2026), and the post-COVID STL trend is visibly flattening. Forecasts need a **damped trend** or regressors that explain the slowdown.
# * International is outgrowing domestic since 2023 (8.2% vs 2.5% a year). The international share is back to 27–28% (27.1% over the last 12 months; it fell to 14% in 2021).
# * **Passengers grow faster than flights.** Passengers per movement rose from 147 to 159 (domestic) and from 166 to 180 (international) between 2019 and the last 12 months, while movements grew only 0.6% a year from 2019 to 2025. The international ratio peaked at about 189 in early 2025 and has been falling since. For capacity planning, terminal demand (passengers) and runway demand (movements) must be forecast separately.
# * International freight is the strongest series: +10.9% a year from 2023 to 2025, and 133% of its 2019 level over the last 12 months.
#
# ### Why growth stalled in 2025–26 (Section 11.1)
# The stall is explained by a cluster of supply shocks, not by weaker demand or by a full airport:
# * **Pakistan airspace closure** (from 24 Apr 2025, still in force): longer routes to Europe and North America, with Air India hit hardest.
# * **Operation Sindoor** (7–15 May 2025): up to 32 northern and western airports closed, so Delhi routes to them were cancelled.
# * **AI171 crash** (12 Jun 2025): Air India cut widebody international flights by 15% until mid-July.
# * **Runway 10/28 closure** for a CAT-III upgrade (15 Jun–25 Oct 2025): about 114 daily flights (7.5%) cancelled. GMR attributes the Q2 FY26 fall of −7.5% to this and the airspace situation.
# * **Terminal 2 closed** for renovation (15 Apr–25 Oct 2025), with flights moved to T1.
# * **IndiGo crew-rules (FDTL) meltdown** (early Dec 2025): Delhi was hit hardest.
#
# ICRA called FY26 the slowest year since COVID nationally, so part of the slowdown is industry-wide. Traffic recovered once the runway and T2 reopened: **H1 FY27 was +5%**. The new risk is **Noida International Airport** (commercial flights from 15 Jun 2026, domestic only), which India Ratings flags as a possible drag. Oct 2026 domestic was −1.7%, which management attributes to airline route rationalisation.
#
# ### Capacity (Section 11.2)
# * **Passengers:** declared capacity is about **100 MPPA** since the Phase 3A expansion (T1 alone is 40 MPPA). The last 12 months (80.6M) is about **81% utilisation**.
# * **Runways:** 4 runways since 14 Jul 2023. Officials cited about 1,400–1,500 movements a day rising toward 2,000. Actual traffic averaged 1,342 movements a day over the last 12 months (peak month 1,416/day, Feb 2026). No official hourly declared capacity was found; one figure reported is 45 arrivals per hour (31–32 with runway 10/28 closed).
# * The 2025 stall came from runway, terminal and airspace disruptions, not from IGI reaching its terminal capacity.
#
# ### Seasonality changed after COVID
# * Peaks: **Nov to Feb** (Feb is the post-COVID peak for both segments, index about 109). Troughs: **Jul to Sep** (monsoon, index about 93).
# * The **domestic seasonal pattern is much stronger after COVID**. Its amplitude went from about 6 to about 16 index points, and seasonal strength F_S went from 0.39 to 0.63 (total: 0.50 to 0.72). The post-COVID STL also shows the July trough deepening year on year. International seasonality is stable and strong (F_S 0.86 pre, 0.72 post).
# * **Implication:** a model trained on 2016–2026 with one fixed seasonal pattern mixes two regimes. Train on post-COVID data, or let seasonality evolve (ETS, Prophet, SARIMA with D = 1 adapts locally).
#
# ### Stationarity and model orders
# * Every log series is non-stationary in levels. **Δ1Δ12 is stationary for every series in both windows** (ADF p < 0.001, KPSS p ≥ 0.10), so **d = 1, D = 1**.
# * After Δ12 the PACF has a single spike at lag 1 (AR(1)-like). After Δ1Δ12 the ACF and PACF show almost no significant lags. That points to low-order models: SARIMA(0,1,1)(0,1,1)₁₂ (the "airline" model) and SARIMA(1,0,0)(0,1,1)₁₂ with drift as baselines. Auto-ARIMA can search p, q ≤ 2 and P, Q ≤ 1.
# * Zivot–Andrews rejects a unit root once one break is allowed (p ≤ 0.004, break at Feb/Mar 2020). The series is better described as trending around a broken trend, which supports **COVID intervention dummies**.
#
# ### Structural breaks
# * Chow tests: a break at Mar 2020 is significant for all passenger series (p < 0.001).
# * With the COVID months removed, the **post-COVID regime is still statistically different from the pre-COVID one** (Chow F = 6.6 for total, p < 0.001). IGI did not simply resume its old path.
# * The Bai–Perron-style search (BIC) finds 4 breaks, **all inside the COVID window**: Apr 2020 (collapse), Oct 2020 (reopening), May 2021 (second wave) and Nov 2021 (recovery). From Nov 2021 to Oct 2026 is a single trend regime.
# * OLS-CUSUM shows mild instability in pre-COVID international traffic (p = 0.03; total p = 0.07), mostly from the 2019 slump. The COVID counterfactual should test how sensitive it is to that period (e.g. a Jet Airways dummy from Apr 2019, or a training end of Mar 2019).
#
# ### COVID impact and recovery
# * The trough was Apr 2020: domestic passengers fell to **1,110** for the whole month (0.0% of Apr 2019), international to 1.4%.
# * Back to 2019 levels (3-month average): **domestic passengers May 2022, total Feb 2023, international Jun 2023**. International movements took until Apr 2024. International freight barely paused (trough 15%, above 2019 by Jun 2021).
# * The naive no-COVID path implies about **95M passengers lost** (Mar 2020 to Mar 2022), with traffic still at **73% of that path** over the last 12 months. This is an **upper bound**, because 2016–18 growth was unusually fast. The formal model-based counterfactual will be lower.
#
# ### Cross-series relationships
# * YoY growth in passengers and movements is tightly linked within each segment (r = 0.81 domestic, 0.88 international). Domestic and international passengers correlate moderately (0.57). Domestic freight is unrelated to everything else.
# * Granger tests find **no consistent lead-lag** between segments (the only p < 0.05 is international passengers to international freight pre-COVID, at lag 1). A VAR may add little over univariate models, but hierarchical reconciliation is still worth doing to keep domestic + international = total.
#
# ### Exogenous drivers (monthly resolution)
# * **Diwali:** Nov/Oct domestic traffic is +8.3% when Diwali falls in October but −0.5% when it falls in November. The Diwali month itself is quieter and the following month busier. The effect is weak in the remainder regression (−1.9%, p = 0.60), and only 2 in-sample years had a November Diwali. Keep `diwali_month` as a candidate regressor; **Nov 2026 (Diwali on 8 Nov) is a natural out-of-sample test**.
# * **Fog:** in Dec–Jan, more fog hours mean fewer domestic flights than expected (Spearman ρ = −0.54, p = 0.02, n = 17). The effect on passengers is weaker (ρ = −0.40, p = 0.11). The size is small, about −0.3% per 100 fog hours. Fog matters for daily operations (the stretch goal) more than for monthly totals.
# * **Eid, heavy rain, fuel prices:** no reliable effect. Heavy rain shows a small positive coefficient on domestic traffic, but it is counter-intuitive and does not survive a multiple-testing correction across 24 tests. International growth correlates negatively with fuel price changes (r = −0.32), but that is confounded by the 2023 recovery coinciding with falling fuel prices.
# * Together these drivers explain only **3–8% of the remainder variance**. Trend, seasonality and regime dummies carry almost all the signal, so the feature set should stay small.
#
# ### Outliers outside COVID (|robust z| > 3.5)
# | Month | Series | Deviation | Verified cause | Treatment |
# |---|---|---|---|---|
# | Apr 2018 | Domestic and total passengers | +5.6% / +4.8% | No IGI-specific event. National domestic traffic was +26% YoY that month (DGCA) during the 2018 low-fare boom | Leave in; market-wide surge |
# | Jun 2023 | Domestic movements | −3.6% | Go First suspended operations on 3 May 2023 (Delhi was a main base) | `ev_go_first` pulse |
# | Apr 2025 | International passengers | +4.6% | No event found. Most likely a smoothing artefact: the STL trend is pulled down by the May–Oct 2025 disruptions, so April looks high relative to it | Leave in; check again once the trend is re-estimated |
# | May 2025 | Domestic and total passengers | −5.7% / −4.7% | Operation Sindoor: up to 32 airports closed 7–15 May 2025 | `ev_op_sindoor` pulse |
# | Aug 2025 | Domestic and total movements | −5.5% / −4.0% | Runway 10/28 closed for a CAT-III upgrade, 15 Jun–25 Oct 2025 (~114 daily flights cancelled) | `ev_runway_1028` pulse |
#
# ### Modelling implications (Objective 4)
# 1. **Model log passengers per day.** This removes the Feb/30/31-day effect and stabilises variance. Convert back to monthly totals with `days_in_month`.
# 2. **Training window:** compare (a) post-COVID only (Apr 2022 onwards, 55 months) with (b) the full sample plus `covid_*` dummies and a regime-specific seasonal term. Given the seasonality shift, expect (a) or a heavily weighted (b) to win.
# 3. **SARIMA:** d = 1, D = 1, low orders. **ETS:** damped trend. **Prophet:** custom holidays (Diwali month), changepoints at the breaks found here.
# 4. **Event dummies** (all models that take regressors): `ev_go_first`, `ev_op_sindoor`, `ev_ai_widebody_cuts`, `ev_runway_1028`, `ev_indigo_fdtl` (pulses) and `ev_pak_airspace`, `ev_noida_open` (steps). `ev_jet_airways` is 1 for the whole post-COVID period, so use it only in the pre-COVID counterfactual. **ML (XGBoost/LightGBM):** lags 1–3 and 12, month, regime, `diwali_month` and the event dummies. Only about 55 post-COVID rows, so use strong regularisation and **rolling-origin CV only**.
# 5. **No deep learning (LSTM etc.):** outside the course scope, and with this little data it would be unlikely to beat the statistical models.
# 6. **Counterfactual (Objective 3):** train on Jan 2016–Feb 2020, check sensitivity to the 2019 slump, and report prediction intervals rather than the naive 95M.
# 7. **Capacity planning:** forecast passengers *and* movements against **100 MPPA** and the cited **~2,000 movements/day**. Utilisation is about 81% (passengers) and 67% (movements, 1,342/day). The growth stall and the rising passengers-per-flight ratio make the date capacity is reached sensitive to the trend, so use scenarios: (a) post-stall recovery trend, (b) damped trend, (c) Noida diverting part of domestic growth.
#
# **Saved outputs:** figures in `reports/figures/eda_*.png`, and the model-ready dataset in `data/processed/igi_model_ready.csv`.
