"""Shared utilities for the IGI modelling notebooks (02-07). See reports/modelling_plan.md.

Conventions
-----------
* Modelled quantity: y = log(value per day). Model functions forecast y; `to_level` converts back
  (median forecast = exp(y) x days in month).
* Model function signature: f(y_train, h, X_train=None, X_future=None) -> DataFrame with the
  h future months as rows and columns COLS (forecast, lo80, hi80, lo95, hi95), all on the log scale.
* Designs: "A" = post-COVID only (Apr 2022 on); "B" = full sample with COVID months set to NaN;
  "C" = full sample unchanged (COVID handled by dummies).
* Evaluation: rolling origin, expanding window, origins Mar 2024 - Sep 2025, forecasts never past
  Oct 2025. The holdout (Nov 2025 - Oct 2026) is scored only by `holdout_forecasts`, once, in the
  evaluation notebook.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tools.sm_exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
CV_FILE = DATA / "cv_results.csv"
EVENTS_FILE = ROOT / "data" / "raw" / "events_calendar.csv"

COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2022-03-01"))
FREIGHT_COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2020-08-01"))   # total freight < 80% of same month 2019
POST_START = pd.Timestamp("2022-04-01")
SELECT_END = pd.Timestamp("2025-10-01")          # last month any CV forecast may target
HOLDOUT = (pd.Timestamp("2025-11-01"), pd.Timestamp("2026-10-01"))
DATA_END = HOLDOUT[1]
CV_ORIGINS = pd.date_range("2024-03-01", "2025-09-01", freq="MS")
H_MAX = 12
SEGMENTS = ["domestic", "international", "total"]
SERIES = [f"{m}_{s}" for m in ("passengers", "aircraft_movements") for s in SEGMENTS]
FREIGHT = [f"freight_tonnes_{s}" for s in SEGMENTS]
COLS = ["forecast", "lo80", "hi80", "lo95", "hi95"]
Z80, Z95 = stats.norm.ppf(0.90), stats.norm.ppf(0.975)

# Regressors whose future values are unknown at the forecast origin (ex-ante: monthly climatology)
WEATHER = {"fog_hours_adj", "fog_hours_lt1000m", "dense_fog_hours_lt200m", "dense_fog_days", "precip_mm",
           "heavy_rain_days", "tmean", "tmin", "tmax", "rh_mean", "min_visibility_m"}


# ---------------------------------------------------------------- data
def load() -> pd.DataFrame:
    """Model-ready monthly data (Jan 2016 - Dec 2027; targets end Oct 2026)."""
    return pd.read_csv(DATA / "igi_model_ready.csv", index_col=0, parse_dates=True).asfreq("MS")


def log_per_day(mr: pd.DataFrame, col: str, design: str = "A") -> pd.Series:
    """Target series y = log(value / days in month) for a training design."""
    s = mr[col].loc[:DATA_END]
    y = np.log(s / s.index.days_in_month).rename(col)
    if design == "A":
        return y.loc[POST_START:]
    if design == "B":
        y = y.copy()
        y.loc[COVID[0]:COVID[1]] = np.nan
        return y
    if design == "C":
        return y
    if design == "F":                      # freight: only its own, shorter COVID disruption is missing
        y = y.copy()
        y.loc[FREIGHT_COVID[0]:FREIGHT_COVID[1]] = np.nan
        return y
    raise ValueError(f"unknown design {design!r}")


def to_level(values, dates) -> np.ndarray:
    """Log-per-day values -> monthly totals (median scale)."""
    days = pd.DatetimeIndex(dates).days_in_month.to_numpy()
    v = np.exp(np.asarray(values, dtype=float))
    return v * (days[:, None] if v.ndim == 2 else days)


# ---------------------------------------------------------------- regressors
CALENDAR = ["diwali_pre10", "diwali_post10"]   # domestic and total series only (EDA: a domestic effect)


def _events() -> pd.DataFrame:
    ev = pd.read_csv(EVENTS_FILE, dtype=str, keep_default_na=False)
    return ev[ev.dummy_column != ""]


def event_kinds() -> dict:
    """Dummy column -> 'step' or 'pulse', from the verified event calendar."""
    ev = _events()
    return dict(zip(ev.dummy_column, ev.model_treatment))


def event_ends() -> dict:
    """Dummy column -> end date (NaT for open-ended events)."""
    ev = _events()
    return dict(zip(ev.dummy_column, pd.to_datetime(ev.end_date.replace("", None))))


def series_events(series: str) -> list:
    """Event dummies that apply to a series, from the `segments` column of the event calendar.
    Domestic series get domestic events, international series international ones, totals get all."""
    seg = series.rsplit("_", 1)[1]
    ev = _events()
    return [c for c, s in zip(ev.dummy_column, ev.segments) if seg == "total" or seg in s.split(";")]


def regressor_set(mr: pd.DataFrame, series: str, events: bool = True, calendar: bool = True,
                  extra=()) -> pd.DataFrame | None:
    """Pre-specified regressors for one series: its events, Diwali windows (not for international
    series) and any extra columns. Returns None if empty."""
    cols = (series_events(series) if events else []) + \
           (CALENDAR if calendar and not series.endswith("international") else []) + list(extra)
    return mr[cols] if cols else None


def split_regressors(X: pd.DataFrame, y_train: pd.Series, future_idx, mode: str = "ex_ante"):
    """Training and future regressor frames for one forecast origin.

    * Columns constant over the observed training months are dropped (cannot be estimated).
    * ex_post: future values are the actual values.
    * ex_ante (only information available at the origin):
      - a pulse event still running at the origin is left out of the model; the stochastic level
        absorbs it until it has ended (its size and end date are not known yet);
      - a pulse event that has ended -> 0 in the future;
      - step events -> 1 if already started, else 0;
      - weather -> training-period monthly mean; calendar columns (Diwali etc.) are known in advance.
    """
    Xtr = X.loc[y_train.index]
    obs = y_train.notna().to_numpy()
    keep = [c for c in Xtr if Xtr.loc[obs, c].nunique() > 1]
    if mode == "ex_ante":
        kinds, ends = event_kinds(), event_ends()
        month_end = y_train.index[-1] + pd.offsets.MonthEnd(0)
        keep = [c for c in keep if not (kinds.get(c) == "pulse" and ends[c] > month_end)]
    Xtr, Xf = Xtr[keep].astype(float), X.loc[future_idx, keep].astype(float).copy()
    if mode == "ex_post":
        return Xtr, Xf
    if mode != "ex_ante":
        raise ValueError(f"unknown mode {mode!r}")
    kinds = event_kinds()
    for c in keep:
        kind = kinds.get(c)
        if kind == "pulse":
            Xf[c] = 0.0
        elif kind == "step":
            Xf[c] = 1.0 if Xtr[c].iloc[-1] > 0 else 0.0
        elif c in WEATHER:
            clim = Xtr.loc[obs, c].groupby(Xtr.index[obs].month).mean()
            Xf[c] = clim.reindex(pd.DatetimeIndex(future_idx).month).to_numpy()
    return Xtr, Xf


# ---------------------------------------------------------------- rolling-origin harness
def future_index(origin, h_max: int, last) -> pd.DatetimeIndex:
    end = min(pd.Timestamp(origin) + pd.DateOffset(months=h_max), pd.Timestamp(last))
    return pd.date_range(pd.Timestamp(origin) + pd.DateOffset(months=1), end, freq="MS")


def rolling_forecasts(model_fn, y: pd.Series, origins=CV_ORIGINS, h_max: int = H_MAX, last=SELECT_END,
                      X: pd.DataFrame | None = None, modes=("ex_ante",)) -> pd.DataFrame:
    """Expanding-window forecasts on the log scale: one block of up to h_max months per origin and mode.

    A model function with attribute `multi = True` is fitted once per origin and receives a dict
    {mode: X_future}; it returns {mode: forecasts}. Without regressors all modes are identical."""
    if isinstance(modes, str):
        modes = (modes,)
    out = []
    for o in origins:
        idx = future_index(o, h_max, last)
        if len(idx) == 0:
            continue
        y_tr = y.loc[:o]
        if X is None:
            fc = model_fn(y_tr, len(idx), None, None)
            fcs = {m: fc for m in modes}
        else:
            # modes can keep different columns (ex-ante leaves out ongoing pulses): fit once per column set
            split = {m: split_regressors(X, y_tr, idx, m) for m in modes}
            groups = {}
            for m, (Xtr, _) in split.items():
                groups.setdefault(tuple(Xtr.columns), []).append(m)
            fcs = {}
            for cols, ms in groups.items():
                Xtr = split[ms[0]][0]
                if not cols:
                    fc = model_fn(y_tr, len(idx), None, None)
                    fcs.update({m: fc for m in ms})
                elif getattr(model_fn, "multi", False):
                    fcs.update(model_fn(y_tr, len(idx), Xtr, {m: split[m][1] for m in ms}))
                else:
                    fcs.update({m: model_fn(y_tr, len(idx), Xtr, split[m][1]) for m in ms})
        for m in modes:
            block = pd.DataFrame(np.asarray(fcs[m][COLS], dtype=float), index=idx, columns=COLS)
            block.insert(0, "origin", pd.Timestamp(o))
            block.insert(1, "horizon", np.arange(1, len(idx) + 1))
            block.insert(2, "mode", m)
            if "note" in fcs[m]:          # optional model information, e.g. the chosen SARIMA order
                block["note"] = np.asarray(fcs[m]["note"])
            out.append(block)
    return pd.concat(out).rename_axis("date").reset_index()


def _resolve_X(X, series):
    if X is None or isinstance(X, pd.DataFrame):
        return X
    if callable(X):
        return X(series)
    return X.get(series)


def _cv_task(name, fn, design, col, mr, origins, h_max, last, X, modes):
    y = log_per_day(mr, col, design)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f = rolling_forecasts(fn, y, origins, h_max, last, X, modes)
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    row = dict(model=name, series=col, fits=f.origin.nunique(),
               seconds=round(time.perf_counter() - t0, 1), convergence_warnings=n_conv)
    f[COLS] = to_level(f[COLS], f.date)
    f["actual"] = mr[col].reindex(f.date).to_numpy()
    f["series"], f["model"], f["design"] = col, name, design
    return f, row


def run_cv(models: dict, mr: pd.DataFrame, series=SERIES, origins=CV_ORIGINS, h_max: int = H_MAX,
           last=SELECT_END, X=None, modes=("ex_ante",), n_jobs: int = 1):
    """models = {name: (model_fn, design)}. X: None, one DataFrame, {series: DataFrame} or a function
    series -> DataFrame. Returns (forecasts in levels, run log). n_jobs > 1 runs (model, series)
    pairs in parallel processes."""
    tasks = [(name, fn, design, col, _resolve_X(X, col)) for name, (fn, design) in models.items() for col in series]
    if n_jobs == 1:
        res = [_cv_task(n, f, d, c, mr, origins, h_max, last, x, modes) for n, f, d, c, x in tasks]
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=n_jobs, max_nbytes=None)(delayed(_cv_task)(n, f, d, c, mr, origins, h_max, last, x, modes)
                                      for n, f, d, c, x in tasks)
    return pd.concat([r[0] for r in res], ignore_index=True), pd.DataFrame([r[1] for r in res])


def holdout_forecasts(models: dict, mr: pd.DataFrame, series=SERIES, X=None, modes=("ex_ante",), n_jobs=1):
    """Single origin Oct 2025, forecasts Nov 2025 - Oct 2026. Call ONCE, after all choices are frozen."""
    return run_cv(models, mr, series, origins=[SELECT_END], h_max=12, last=DATA_END, X=X, modes=modes,
                  n_jobs=n_jobs)


def leakage_test(model_fn, y: pd.Series, origin, X: pd.DataFrame | None = None, mode: str = "ex_ante") -> bool:
    """True if forecasts made at `origin` do not change when everything after it is corrupted.

    Corrupts the target and, for ex-ante, the regressors that are not known in advance
    (events and weather)."""
    last = y.index[-1]
    y_bad = y.copy()
    y_bad.loc[y_bad.index > origin] += 5.0
    X_bad = None
    if X is not None:
        X_bad = X.copy()
        unknown = [c for c in X if c in event_kinds() or c in WEATHER]
        X_bad.loc[X_bad.index > origin, unknown] += 1.0
    a = rolling_forecasts(model_fn, y, [origin], H_MAX, last, X, (mode,))
    b = rolling_forecasts(model_fn, y_bad, [origin], H_MAX, last, X_bad, (mode,))
    return bool(np.allclose(a[COLS].to_numpy(), b[COLS].to_numpy(), equal_nan=True))


# ---------------------------------------------------------------- metrics
def naive_scales(mr: pd.DataFrame, series: str, origin) -> tuple[float, float]:
    """Seasonal-naive MAE and RMS error of monthly totals over the training window,
    using only post-COVID month pairs (both months from Apr 2022 on, up to the origin)."""
    v = mr[series].loc[POST_START:origin]
    d = (v - v.shift(12)).dropna()
    return float(d.abs().mean()), float(np.sqrt((d ** 2).mean()))


def score(cv: pd.DataFrame, mr: pd.DataFrame) -> pd.DataFrame:
    """Row-level errors: scaled absolute (MASE), scaled squared (RMSSE), APE, coverage, Winkler."""
    cv = cv.copy()
    keys = cv[["series", "origin"]].drop_duplicates()
    sc = {(s, o): naive_scales(mr, s, o) for s, o in keys.itertuples(index=False)}
    pairs = list(zip(cv.series, cv.origin))
    cv["mae_scale"] = [sc[p][0] for p in pairs]
    cv["rms_scale"] = [sc[p][1] for p in pairs]
    e = cv.actual - cv.forecast
    cv["ase"] = e.abs() / cv.mae_scale
    cv["sse"] = (e / cv.rms_scale) ** 2
    cv["ape"] = e.abs() / cv.actual * 100
    cv["in80"] = cv.actual.between(cv.lo80, cv.hi80).astype(float)
    cv["in95"] = cv.actual.between(cv.lo95, cv.hi95).astype(float)
    a = 0.05
    wk = (cv.hi95 - cv.lo95) + 2 / a * ((cv.lo95 - cv.actual).clip(lower=0) + (cv.actual - cv.hi95).clip(lower=0))
    cv["winkler95"] = wk / cv.mae_scale
    return cv


def leaderboard(scored: pd.DataFrame, by=("model",)) -> pd.DataFrame:
    """Average over origins within each (series, horizon), then equally over horizons and series,
    so every horizon counts the same even though long horizons have fewer origins."""
    by = list(by)
    per = scored.groupby(by + ["series", "horizon"]).agg(
        MASE=("ase", "mean"), sse=("sse", "mean"), MAPE=("ape", "mean"),
        cover80=("in80", "mean"), cover95=("in95", "mean"), winkler95=("winkler95", "mean"))
    per["RMSSE"] = np.sqrt(per.pop("sse"))
    lb = per.groupby(by).mean()[["MASE", "RMSSE", "MAPE", "cover80", "cover95", "winkler95"]]
    lb[["cover80", "cover95"]] *= 100
    return lb.rename(columns={"MAPE": "MAPE %", "cover80": "80% PI cover %", "cover95": "95% PI cover %"}) \
             .sort_values("MASE")


def dm_test(e1, e2, h: int = 1, power: int = 1) -> tuple[float, float]:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction.

    e1, e2: forecast errors of two models on the same targets (time-ordered), h: forecast horizon.
    power 1 = absolute loss, 2 = squared loss. Returns (statistic, two-sided p).
    Negative statistic = model 1 more accurate."""
    d = np.abs(np.asarray(e1, float)) ** power - np.abs(np.asarray(e2, float)) ** power
    return dm_from_diff(d, h)


def dm_from_diff(d, h: int = 1) -> tuple[float, float]:
    """DM-HLN test on a time-ordered loss differential d (loss of model 1 minus loss of model 2)."""
    d = np.asarray(d, float)
    n = len(d)
    dbar = d.mean()
    if n < 3:
        return float("nan"), float("nan")
    gam = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(min(h, n - 1))]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    if var <= 0:
        var = gam[0] / n
    if var == 0:
        return 0.0, 1.0
    hln = np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-9))
    stat = hln * dbar / np.sqrt(var)
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def compare_models(scored: pd.DataFrame, m1: str, m2: str, horizons=(1, 3, 6, 12)) -> pd.DataFrame:
    """Pairwise DM-HLN test per horizon. The loss is MASE-scaled absolute error averaged over the
    series at each origin, giving one time-ordered loss differential per horizon."""
    rows = []
    for h in horizons:
        s = scored[scored.horizon == h]
        a = s[s.model == m1].groupby("origin").ase.mean()
        b = s[s.model == m2].groupby("origin").ase.mean()
        d = (a - b).dropna().sort_index()
        stat, p = dm_from_diff(d.to_numpy(), h)
        rows.append(dict(horizon=h, origins=len(d), **{f"MASE {m1}": a.mean(), f"MASE {m2}": b.mean()},
                         DM=stat, p=p, better=(m1 if stat < 0 else m2) if p < 0.05 else "no significant difference"))
    return pd.DataFrame(rows).set_index("horizon")


def save_cv(cv: pd.DataFrame, path=None) -> pd.DataFrame:
    """Upsert into data/processed/cv_results.csv (or `path`), keyed by (model, mode)."""
    path = Path(path) if path else CV_FILE
    cols = ["origin", "horizon", "date", "series", "model", "design", "mode", "actual"] + COLS
    new = cv[cols]
    if path.exists():
        old = pd.read_csv(path, parse_dates=["origin", "date"])
        done = set(zip(new.model, new["mode"]))
        old = old[[k not in done for k in zip(old.model, old["mode"])]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


# ---------------------------------------------------------------- baseline models
def _pack(mean, se) -> pd.DataFrame:
    mean, se = np.asarray(mean, float), np.asarray(se, float)
    return pd.DataFrame({"forecast": mean, "lo80": mean - Z80 * se, "hi80": mean + Z80 * se,
                         "lo95": mean - Z95 * se, "hi95": mean + Z95 * se})


def seasonal_naive(y, h, X_train=None, X_future=None):
    """Same month last year (per day). Interval sd = RMS of in-sample seasonal differences x sqrt(years ahead)."""
    T = y.index[-1]
    dates = pd.date_range(T + pd.DateOffset(months=1), periods=h, freq="MS")
    k = np.ceil(np.arange(1, h + 1) / 12).astype(int)
    src = [d - pd.DateOffset(months=12 * kk) for d, kk in zip(dates, k)]
    diffs = (y - y.shift(12)).dropna()
    sigma = np.sqrt((diffs ** 2).mean())
    return _pack(y.reindex(src).to_numpy(), sigma * np.sqrt(k))


def ets(damped: bool = True, init: str = "estimated"):
    """ETS(A, Ad, A) on y (design A only: needs a gap-free series).
    init="estimated" fits the 14 initial states (level, trend, 12 seasonals) by maximum likelihood along
    with the 4 smoothing/damping parameters (18 in total). "heuristic" sets the initial states from the
    first two years and estimates only the 4 parameters, which overfits less on short samples."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    def fn(y, h, X_train=None, X_future=None):
        res = ETSModel(y, error="add", trend="add", damped_trend=damped, seasonal="add", seasonal_periods=12,
                       initialization_method=init).fit(disp=False, maxiter=2000)
        pred = res.get_prediction(start=len(y), end=len(y) + h - 1)
        f80, f95 = pred.summary_frame(alpha=0.20), pred.summary_frame(alpha=0.05)
        return pd.DataFrame({"forecast": f80["mean"].to_numpy(), "lo80": f80.pi_lower.to_numpy(),
                             "hi80": f80.pi_upper.to_numpy(), "lo95": f95.pi_lower.to_numpy(),
                             "hi95": f95.pi_upper.to_numpy()})
    return fn


def sarimax(order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), trend=None):
    """SARIMA(X) on y; exogenous regressors used when given. Handles NaN (design B)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    def fn(y, h, X_train=None, X_future=None):
        res = SARIMAX(y, exog=X_train, order=order, seasonal_order=seasonal_order, trend=trend).fit(disp=False)
        return _per_mode(X_future, lambda xf: _pack(*_fc(res.get_forecast(h, exog=xf))))
    fn.multi = True
    return fn


def _fc(f):
    return f.predicted_mean, f.se_mean


def _per_mode(X_future, one):
    """Apply a forecast function to one future regressor frame or to a dict of them (one per mode)."""
    if isinstance(X_future, dict):
        return {m: one(x) for m, x in X_future.items()}
    return one(X_future)


UC_TRENDS = {"llt": "local linear trend", "lldt": "local linear deterministic trend"}


def uc_model(y, X=None, trend: str = "llt", harmonics: int = 6):
    """Unobserved-components model: trend + stochastic trigonometric seasonal + regression.
    trend "llt" = stochastic level and slope; "lldt" = stochastic level, fixed slope.
    The irregular term is included by both trend strings. NaN months (design B) are skipped
    by the Kalman filter."""
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    exog = X if (X is not None and X.shape[1]) else None
    return UnobservedComponents(y, level=UC_TRENDS[trend], exog=exog,
                                freq_seasonal=[{"period": 12, "harmonics": harmonics}],
                                stochastic_freq_seasonal=[True])


def uc(trend: str = "llt", harmonics: int = 6):
    """Main component model (see uc_model), as a CV model function."""
    def fn(y, h, X_train=None, X_future=None):
        res = uc_model(y, X_train, trend, harmonics).fit(disp=False, maxiter=1000)
        has_x = X_train is not None and X_train.shape[1] > 0
        return _per_mode(X_future, lambda xf: _pack(*_fc(res.get_forecast(h, exog=xf if has_x else None))))
    fn.multi = True
    return fn


def prophet(fourier: int = 5, changepoint_prior: float = 0.05, samples: int = 1000, seed: int = 0):
    """Prophet on y: piecewise-linear trend, yearly Fourier seasonality, regressors added linearly.
    Intervals are quantiles of Prophet's predictive samples (trend-change and noise uncertainty)."""
    def fn(y, h, X_train=None, X_future=None):
        import logging

        from prophet import Prophet
        for name in ("cmdstanpy", "prophet"):
            logging.getLogger(name).setLevel(logging.ERROR)
        df = pd.DataFrame({"ds": y.index, "y": y.to_numpy()})
        cols = list(X_train.columns) if X_train is not None else []
        for c in cols:
            df[c] = X_train[c].to_numpy()
        m = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False,
                    changepoint_prior_scale=changepoint_prior, uncertainty_samples=samples)
        m.add_seasonality(name="yearly", period=365.25, fourier_order=fourier)
        for c in cols:
            m.add_regressor(c)
        np.random.seed(seed)
        m.fit(df.dropna(subset=["y"]))
        dates = pd.date_range(y.index[-1] + pd.DateOffset(months=1), periods=h, freq="MS")

        def one(xf):
            fut = pd.DataFrame({"ds": dates})
            for c in cols:
                fut[c] = xf[c].to_numpy()
            np.random.seed(seed)
            point = m.predict(fut).yhat.to_numpy()
            s = m.predictive_samples(fut)["yhat"]
            q = np.quantile(s, [0.10, 0.90, 0.025, 0.975], axis=1)
            return pd.DataFrame({"forecast": point, "lo80": q[0], "hi80": q[1], "lo95": q[2], "hi95": q[3]})
        return _per_mode(X_future, one)
    fn.multi = True
    return fn


# ---------------------------------------------------------------- step 3: challengers
def _months(d, k) -> pd.Timestamp:
    """Date d moved by k months (k may be negative)."""
    return pd.Timestamp(d) + pd.DateOffset(months=int(k))


def _parallel(fn, args, n_jobs: int = 1):
    if n_jobs == 1:
        return [fn(*a) for a in args]
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs, max_nbytes=None)(delayed(fn)(*a) for a in args)


def finish_cv(f: pd.DataFrame, mr: pd.DataFrame, name: str, design: str, mode: str = "ex_ante") -> pd.DataFrame:
    """Forecasts from a multi-series model (columns origin, horizon, date, series and COLS on the log scale)
    -> the same format as run_cv (monthly totals, actual, model, design, mode)."""
    f = f.copy()
    f[COLS] = to_level(f[COLS], f.date)
    f["actual"] = [mr.at[d, s] for d, s in zip(f.date, f.series)]
    f["model"], f["design"] = name, design
    if "mode" not in f:
        f["mode"] = mode
    cols = ["date", "origin", "horizon", "mode"] + COLS + ["actual", "series", "model", "design"]
    return f[cols + [c for c in f.columns if c not in cols]].reset_index(drop=True)


def leakage_test_panel(cv_fn, mr: pd.DataFrame, origin) -> bool:
    """leakage_test for multi-series models: cv_fn(mr, [origin]) must give the same forecasts when every
    target value after the origin is corrupted (multiplied by e^5)."""
    origin = pd.Timestamp(origin)
    bad = mr.copy()
    targets = [c for c in SERIES + FREIGHT if c in bad]
    bad.loc[bad.index > origin, targets] *= np.exp(5)
    a = cv_fn(mr, [origin]).sort_values(["series", "date"])
    b = cv_fn(bad, [origin]).sort_values(["series", "date"])
    return bool(len(a) > 0 and np.allclose(a[COLS].to_numpy(), b[COLS].to_numpy(), equal_nan=True))


# --- SARIMA with automatic order selection
def auto_sarima(max_p: int = 2, max_q: int = 2, max_P: int = 1, max_Q: int = 1):
    """SARIMA(p,1,q)(P,1,Q)12 on y with the orders chosen at every origin by AICc (a grid search, as
    auto-ARIMA does). AICc counts only the months that enter the likelihood: observed months minus the
    13 lost to differencing. The chosen order is returned in a `note` column."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    def fn(y, h, X_train=None, X_future=None):
        n = int(y.notna().sum()) - 13
        best = None
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                for P in range(max_P + 1):
                    for Q in range(max_Q + 1):
                        try:
                            res = SARIMAX(y, order=(p, 1, q), seasonal_order=(P, 1, Q, 12)).fit(disp=False)
                        except (np.linalg.LinAlgError, ValueError):
                            continue
                        k = len(res.params)
                        aicc = -2 * res.llf + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1)
                        if np.isfinite(aicc) and (best is None or aicc < best[0]):
                            best = (aicc, (p, q, P, Q), res)
        _, (p, q, P, Q), res = best
        out = _pack(*_fc(res.get_forecast(h)))
        out["note"] = f"({p},1,{q})({P},1,{Q})"
        return out
    return fn


# --- VAR on monthly changes, domestic and international together
def _var_design(D: pd.DataFrame, p: int):
    """VAR(p) regressors for the monthly changes D: constant, post-COVID intercept shift, 11 month dummies
    and p lags of every series. Rows with a missing value (months next to the COVID gap) are dropped."""
    m = D.index.month
    det = pd.DataFrame({"const": 1.0, "post_covid": (D.index >= POST_START).astype(float),
                        **{f"month_{k}": (m == k).astype(float) for k in range(2, 13)}}, index=D.index)
    X = pd.concat([det] + [D.shift(i).add_suffix(f".L{i}") for i in range(1, p + 1)], axis=1)
    ok = X.notna().all(axis=1) & D.notna().all(axis=1)
    return X[ok], D[ok]


def var_fit(Y: pd.DataFrame, p: int) -> dict:
    """VAR(p) on the monthly changes of the columns of Y (log per day), estimated by OLS equation by
    equation (the VAR estimator when every equation has the same regressors)."""
    X, D = _var_design(Y.diff(), p)
    B = np.linalg.lstsq(X.to_numpy(), D.to_numpy(), rcond=None)[0]
    resid = D.to_numpy() - X.to_numpy() @ B
    return dict(p=p, B=B, X=X, D=D, resid=resid, Sigma=resid.T @ resid / (len(X) - X.shape[1]))


def var_select(Y: pd.DataFrame, max_lag: int = 3) -> int:
    """Lag order by AIC; every candidate is fitted on the same rows (those usable with max_lag lags)."""
    D = Y.diff()
    common = _var_design(D, max_lag)[0].index
    aic = {}
    for p in range(1, max_lag + 1):
        X, Dp = _var_design(D, p)
        X, Dp = X.loc[common].to_numpy(), Dp.loc[common].to_numpy()
        r = Dp - X @ np.linalg.lstsq(X, Dp, rcond=None)[0]
        n = len(X)
        aic[p] = np.log(np.linalg.det(r.T @ r / n)) + 2 * X.shape[1] * Dp.shape[1] / n
    return min(aic, key=aic.get)


def var_granger(Y: pd.DataFrame, p: int, cause: str, effect: str) -> tuple[float, float]:
    """Granger causality F-test inside the VAR: do the lags of `cause` improve the equation of `effect`?"""
    fit = var_fit(Y, p)
    X, y = fit["X"], fit["D"][effect].to_numpy()

    def ssr(M):
        r = y - M @ np.linalg.lstsq(M, y, rcond=None)[0]
        return r @ r
    su = ssr(X.to_numpy())
    sr = ssr(X.drop(columns=[f"{cause}.L{i}" for i in range(1, p + 1)]).to_numpy())
    df2 = len(X) - X.shape[1]
    F = ((sr - su) / p) / (su / df2)
    return float(F), float(stats.f.sf(F, p, df2))


def var_forecast(Y: pd.DataFrame, h: int, p: int, n_sim: int = 2000, seed: int = 0) -> dict:
    """h-month forecasts of log per day for each column of Y and for their sum (the total).
    Point forecast: the VAR mean path (the median on the log scale). The total's point forecast is the
    sum of the segment medians in levels, so domestic + international = total exactly.
    Intervals: quantiles of n_sim simulated paths with Gaussian shocks (covariance of the residuals)."""
    fit = var_fit(Y, p)
    B, S = fit["B"], fit["Sigma"]
    K = Y.shape[1]
    lags = Y.diff().iloc[-p:].to_numpy()                       # last p changes, oldest first
    if np.isnan(lags).any():
        raise ValueError("origin too close to the COVID gap for this lag order")
    dates = pd.date_range(_months(Y.index[-1], 1), periods=h, freq="MS")
    rng = np.random.default_rng(seed)
    N = n_sim + 1                                               # path 0 has no shocks: the point forecast
    shocks = np.concatenate([np.zeros((1, h, K)), rng.multivariate_normal(np.zeros(K), S, size=(n_sim, h))])
    hist, steps = np.repeat(lags[None], N, axis=0), []
    for j, d in enumerate(dates):
        det = np.array([1.0, 1.0] + [float(d.month == k) for k in range(2, 13)])
        x = np.concatenate([np.tile(det, (N, 1))] + [hist[:, -i, :] for i in range(1, p + 1)], axis=1)
        dn = x @ B + shocks[:, j]
        steps.append(dn)
        hist = np.concatenate([hist[:, 1:], dn[:, None]], axis=1)
    paths = Y.iloc[-1].to_numpy() + np.cumsum(np.stack(steps, axis=1), axis=1)     # (N, h, K)
    total_name = Y.columns[0].rsplit("_", 1)[0] + "_total"
    series = {c: (paths[0, :, i], paths[1:, :, i]) for i, c in enumerate(Y.columns)}
    series[total_name] = (np.log(np.exp(paths[0]).sum(axis=1)), np.log(np.exp(paths[1:]).sum(axis=2)))
    out = {}
    for c, (point, sims) in series.items():
        q = np.quantile(sims, [0.10, 0.90, 0.025, 0.975], axis=0)
        out[c] = pd.DataFrame({"forecast": point, "lo80": q[0], "hi80": q[1], "lo95": q[2], "hi95": q[3]},
                              index=dates)
    return out


def var_cv(mr: pd.DataFrame, origins=CV_ORIGINS, h_max: int = H_MAX, last=SELECT_END, max_lag: int = 3,
           n_sim: int = 2000, seed: int = 0, name: str = "var") -> pd.DataFrame:
    """Rolling-origin forecasts from one VAR per metric (passengers, movements): domestic and international
    jointly, the total as their sum. Data: all months except those touching the COVID gap (design B)."""
    out = []
    for metric in ("passengers", "aircraft_movements"):
        Yf = pd.concat([log_per_day(mr, f"{metric}_{s}", "B") for s in ("domestic", "international")], axis=1)
        for o in origins:
            idx = future_index(o, h_max, last)
            if len(idx) == 0:
                continue
            Y = Yf.loc[:o]
            p = var_select(Y, max_lag)
            for s, f in var_forecast(Y, len(idx), p, n_sim, seed).items():
                f = f.rename_axis("date").reset_index()
                f.insert(0, "origin", pd.Timestamp(o))
                f.insert(1, "horizon", np.arange(1, len(idx) + 1))
                f["series"], f["note"] = s, f"p={p}"
                out.append(f)
    return finish_cv(pd.concat(out, ignore_index=True), mr, name, "B")


# --- LightGBM, one global model per horizon (direct strategy)
# Fixed in advance (not tuned on the CV, which has only 19 origins): shallow trees, at least 10 rows
# per leaf, a small learning rate and a fixed number of rounds. L1 loss = median forecast, robust to shocks.
GBM_PARAMS = dict(objective="l1", n_estimators=200, learning_rate=0.05, num_leaves=4, max_depth=2,
                  min_child_samples=10, reg_lambda=1.0, min_data_per_group=10, max_cat_to_onehot=8,
                  deterministic=True, n_jobs=1, random_state=0, verbose=-1)
HYBRID_PARAMS = {**GBM_PARAMS, "n_estimators": 100, "min_child_samples": 20}    # errors are mostly noise
# Earlier forecasts used as examples of forecast errors. LightGBM intervals: pre-COVID pseudo-origins and
# post-COVID origins from Apr 2023. Hybrid training rows: post-COVID origins from Apr 2023 only.
# The first year after reopening is left out: traffic was still recovering from COVID, so those errors
# say little about later years.
ERROR_ORIGINS_PRE = pd.date_range("2018-01-01", "2020-01-01", freq="MS")
ERROR_POST_START = pd.Timestamp("2023-04-01")


def error_origins(until) -> pd.DatetimeIndex:
    """Origins whose forecast errors can be learned from, before `until`."""
    post = pd.date_range(ERROR_POST_START, until, freq="MS")
    return ERROR_ORIGINS_PRE.append(post[post < pd.Timestamp(until)])


def gbm_features(y: pd.Series, h: int, mr: pd.DataFrame) -> pd.DataFrame:
    """Features at each month t for predicting the change y(t+h) - y(t), from y up to the origin only
    (calendar values are known in advance)."""
    t = y.index
    d1 = y.diff()

    def cal(c, k):
        return mr[c].reindex(t.shift(k, freq="MS")).to_numpy()
    F = pd.DataFrame({
        "d1": d1, "d2": d1.shift(1), "d3": d1.shift(2),                 # last three monthly changes
        "yoy": y - y.shift(12),                                         # growth over the last 12 months
        "last_year_change": y.shift(12 - h) - y.shift(12),              # same months, one year earlier
        "two_years_ago_change": y.shift(24 - h) - y.shift(24),          # same months, two years earlier
        "target_month": t.shift(h, freq="MS").month,
        "post_covid": (t >= POST_START).astype(int),
    }, index=t)
    for c in CALENDAR:   # change in Diwali days between origin and target month, minus the same a year earlier
        F[c.replace("10", "_shift")] = (cal(c, h) - cal(c, 0)) - (cal(c, h - 12) - cal(c, -12))
    return F


def _gbm_origin(o, Y: dict, mr: pd.DataFrame, params: dict):
    from lightgbm import LGBMRegressor
    preds, imps = [], []
    for h in range(1, H_MAX + 1):
        tr, te = [], []
        for s, yfull in Y.items():
            y = yfull.loc[:o]                                           # nothing after the origin
            F = gbm_features(y, h, mr).assign(series=s, target=y.shift(-h) - y, y_origin=y)
            ok = F.target.notna() & F[["d1", "d2", "d3"]].notna().all(axis=1)
            tr.append(F[ok])
            te.append(F.loc[[o]])
        tr, te = pd.concat(tr), pd.concat(te)
        for d in (tr, te):
            d["series"] = pd.Categorical(d.series, categories=list(Y))
        feats = [c for c in tr.columns if c not in ("target", "y_origin")]
        m = LGBMRegressor(**params).fit(tr[feats], tr.target)
        preds.append(pd.DataFrame({"origin": pd.Timestamp(o), "horizon": h, "date": _months(o, h),
                                   "series": te.series.astype(str).to_numpy(),
                                   "forecast": te.y_origin.to_numpy() + m.predict(te[feats])}))
        imps.append(dict(origin=pd.Timestamp(o), horizon=h, rows=len(tr),
                         **dict(zip(feats, m.booster_.feature_importance("gain")))))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(imps)


def empirical_intervals(fc: pd.DataFrame, Y: dict, origins, h_max: int, last, min_errors: int = 30):
    """Prediction intervals from the model's own earlier errors. For an origin o and horizon h, the 80% and
    95% half-widths are quantiles of the absolute log errors of all earlier h-month forecasts whose
    target month is already observed at o (pooled over the 6 series)."""
    act = pd.concat(Y, names=["series", "date"])
    fc = fc.assign(err=act.reindex(pd.MultiIndex.from_arrays([fc.series, fc.date])).to_numpy()
                   - fc.forecast.to_numpy())
    out = []
    for o in pd.DatetimeIndex(origins):
        cur = fc[(fc.origin == o) & fc.date.isin(future_index(o, h_max, last))].copy()
        for h in sorted(cur.horizon.unique()):
            e = fc.loc[(fc.horizon == h) & (fc.date <= o) & (fc.origin < o), "err"].abs().dropna()
            if len(e) < min_errors:
                raise ValueError(f"only {len(e)} earlier errors for origin {o:%b %Y}, h={h}")
            q80, q95 = np.quantile(e, [0.80, 0.95])
            r = cur.horizon == h
            cur.loc[r, "lo80"], cur.loc[r, "hi80"] = cur.loc[r, "forecast"] - q80, cur.loc[r, "forecast"] + q80
            cur.loc[r, "lo95"], cur.loc[r, "hi95"] = cur.loc[r, "forecast"] - q95, cur.loc[r, "forecast"] + q95
        out.append(cur)
    return pd.concat(out, ignore_index=True).drop(columns="err")


def gbm_cv(mr: pd.DataFrame, origins=CV_ORIGINS, h_max: int = H_MAX, last=SELECT_END, params=None,
           n_jobs: int = 1, details: bool = False, name: str = "lgbm", series=SERIES):
    """Global LightGBM, direct strategy: for each origin, one model per horizon h = 1-12, trained on all the
    series together (series as a categorical feature; by default the six passenger and movement series) to
    predict the log change y(t+h) - y(t).
    Training rows: every month t of every series (pre-COVID and post-COVID) whose target and last three
    changes are observed, i.e. rows touching the COVID gap are dropped. The forecast origins needed for the
    empirical intervals are run as well. details=True also returns the gain importance per origin and h."""
    params = {**GBM_PARAMS, **(params or {})}
    origins = pd.DatetimeIndex(origins)
    Y = {s: log_per_day(mr, s, "B") for s in series}
    run = error_origins(origins.max()).union(origins)
    res = _parallel(_gbm_origin, [(o, Y, mr, params) for o in run], n_jobs)
    fc = pd.concat([r[0] for r in res], ignore_index=True)
    out = finish_cv(empirical_intervals(fc, Y, origins, h_max, last), mr, name, "B")
    if details:
        imp = pd.concat([r[1] for r in res], ignore_index=True)
        return out, imp[imp.origin.isin(origins)].reset_index(drop=True)
    return out


# --- Hybrid: uc_B + LightGBM on its errors
HYBRID_FEATURES = ["series", "target_month", "base_change", "err_same_h", "err_1", "d1", "yoy", "last_year_change"]
HYBRID_MIN_ROWS = 60      # at least 10 earlier origins x 6 series before a correction is applied


def _base_task(s, y, origins):
    f = rolling_forecasts(uc("lldt"), y, origins, H_MAX, DATA_END)
    f["series"] = s
    return f


def hybrid_cv(mr: pd.DataFrame, origins=CV_ORIGINS, h_max: int = H_MAX, last=SELECT_END, params=None,
              n_jobs: int = 1, details: bool = False, name: str = "hybrid_uc_lgbm"):
    """uc_B forecast + a LightGBM correction (direct, one model per horizon, pooled over the six series).

    1. uc_B is run at every origin from Jul 2022, giving out-of-sample errors r = y(o+h) - forecast(o+h | o)
       on the log scale.
    2. For a forecast origin o and horizon h, LightGBM learns r from earlier errors of origins from
       Apr 2023 (ERROR_POST_START) whose target month is observed at o. Features at the earlier origin:
       series, target month, uc_B's forecast change, its latest known errors (same horizon and one month
       ahead), the last monthly change, growth over 12 months and last year's change over the same months.
       Pre-COVID errors are not used: uc_B fitted on 2-3 years of data made different (larger) errors,
       and at long horizons they all come from 2019, the Jet Airways collapse.
    3. Hybrid = uc_B + predicted error; the uc_B intervals are shifted by the same amount. With fewer than
       HYBRID_MIN_ROWS earlier errors for a horizon, no correction is applied (hybrid = uc_B)."""
    from lightgbm import LGBMRegressor
    params = {**HYBRID_PARAMS, **(params or {})}
    origins = pd.DatetimeIndex(origins)
    base_origins = pd.date_range("2022-07-01", origins.max(), freq="MS")
    Y = {s: log_per_day(mr, s, "B") for s in SERIES}
    b = pd.concat(_parallel(_base_task, [(s, Y[s], base_origins) for s in SERIES], n_jobs), ignore_index=True)

    act = pd.concat(Y, names=["series", "date"])
    s_, o_, h_, d_ = b.series.to_numpy(), pd.DatetimeIndex(b.origin), b.horizon.to_numpy(), pd.DatetimeIndex(b.date)

    def look(dates):
        return act.reindex(pd.MultiIndex.from_arrays([s_, pd.DatetimeIndex(dates)])).to_numpy()

    def back(k):
        return pd.DatetimeIndex([_months(x, -kk) for x, kk in zip(o_, np.broadcast_to(k, len(o_)))])
    key = b.set_index(["series", "origin", "date"]).forecast

    def past_error(k):          # error of the forecast made k months before the origin, for the origin month
        prev = key.reindex(pd.MultiIndex.from_arrays([s_, back(k), o_])).to_numpy()
        return b.y_origin.to_numpy() - prev
    b["y_origin"] = look(o_)
    b["resid"] = look(d_) - b.forecast.to_numpy()
    b["base_change"] = b.forecast - b.y_origin
    b["err_same_h"] = past_error(h_)
    b["err_1"] = past_error(1)
    b["d1"] = b.y_origin - look(back(1))
    b["yoy"] = b.y_origin - look(back(12))
    b["last_year_change"] = look([_months(x, -12) for x in d_]) - look(back(12))
    b["target_month"] = d_.month
    b["series"] = pd.Categorical(b.series, categories=SERIES)
    learn = b.origin >= ERROR_POST_START

    out, imps = [], []
    for o in origins:
        cur = b[(b.origin == o) & b.date.isin(future_index(o, h_max, last))].copy()
        cur["correction"] = 0.0
        for h in sorted(cur.horizon.unique()):
            tr = b[learn & (b.horizon == h) & (b.origin < o) & (b.date <= o) & b.resid.notna()]
            if len(tr) < HYBRID_MIN_ROWS:
                imps.append(dict(origin=o, horizon=h, rows=len(tr), applied=False))
                continue
            m = LGBMRegressor(**params).fit(tr[HYBRID_FEATURES], tr.resid)
            r = cur.horizon == h
            cur.loc[r, "correction"] = m.predict(cur.loc[r, HYBRID_FEATURES])
            imps.append(dict(origin=o, horizon=h, rows=len(tr), applied=True,
                             **dict(zip(HYBRID_FEATURES, m.booster_.feature_importance("gain")))))
        cur[COLS] = cur[COLS].to_numpy() + cur[["correction"]].to_numpy()
        out.append(cur)
    out = pd.concat(out, ignore_index=True)
    out["series"] = out.series.astype(str)
    # correction is on the log scale: the uc_B forecast in levels is forecast * exp(-correction)
    res = finish_cv(out[["origin", "horizon", "date", "series"] + COLS + ["correction"]], mr, name, "B")
    if details:
        return res, pd.DataFrame(imps)
    return res


# ---------------------------------------------------------------- step 4: combination and reconciliation
HOLDOUT_FILE = DATA / "holdout_results.csv"
SELECTION_FILE = DATA / "model_selection.json"
METRICS = ("passengers", "aircraft_movements")
NODES = ("total", "domestic", "international")              # order of every hierarchy vector below
S_MAT = np.array([[1, 1], [1, 0], [0, 1]], float)          # total = domestic + international
RECON_METHODS = ("bu", "ols", "wls", "mint")


def combine(fc: pd.DataFrame, members, name: str = "combo", min_members: int | None = None) -> pd.DataFrame:
    """Equal-weight combination in log space: the geometric mean of the members' monthly totals, for the
    point forecast and for each interval bound (averaging quantiles). By default every member must cover
    every forecast; with min_members, rows covered by fewer members average the ones available."""
    k = ["origin", "horizon", "date", "series", "mode"]
    sub = fc[fc.model.isin(members)]
    if (sub.groupby(k).model.nunique() < (min_members or len(members))).any():
        raise ValueError("the members do not cover the same forecasts")
    tmp = sub[k + ["actual"]].copy()
    tmp[COLS] = np.log(sub[COLS].to_numpy())
    out = tmp.groupby(k).agg({**{c: "mean" for c in COLS}, "actual": "first"}).reset_index()
    out[COLS] = np.exp(out[COLS])
    out["model"], out["design"] = name, "combo"
    return out


def innovations(mr: pd.DataFrame, series: str, origin, start="2022-10-01"):
    """uc_B's in-sample one-step-ahead errors (Kalman-filter innovations) from `start` to the origin, as
    (log errors, errors in monthly totals). The first six months after the COVID gap are skipped: the filter
    is still re-learning the level there, so its errors are not typical."""
    y = log_per_day(mr, series, "B").loc[:origin]
    res = uc_model(y, None, "lldt").fit(disp=False, maxiter=1000)
    e = pd.Series(res.filter_results.forecasts_error[0], index=y.index).loc[start:]
    level = (np.exp(y) * y.index.days_in_month).loc[start:]
    return e, level * (1 - np.exp(-e))


def shrink_cov(E) -> tuple[np.ndarray, float]:
    """Covariance of the columns of E (n x k) shrunk towards its diagonal with the Schäfer-Strimmer
    intensity, as in MinT-shrink (Wickramasuriya, Athanasopoulos and Hyndman, 2019)."""
    E = np.asarray(E, float)
    n = len(E)
    cov = E.T @ E / n
    sd = np.sqrt(np.diag(cov))
    xs = E / sd
    corr = cov / np.outer(sd, sd)
    v = (xs ** 2).T @ (xs ** 2) / (n * (n - 1)) - (xs.T @ xs) ** 2 / (n ** 2 * (n - 1))
    np.fill_diagonal(v, 0.0)
    d = (corr - np.eye(len(cov))) ** 2
    lam = float(np.clip(v.sum() / d.sum(), 0, 1))
    return lam * np.diag(np.diag(cov)) + (1 - lam) * cov, lam


def recon_matrix(method: str, W=None) -> np.ndarray:
    """G such that reconciled = S G base (vectors ordered total, domestic, international).
    bu: bottom-up; ols: W = I; wls: W = number of bottom series under each node (structural scaling);
    mint: W = shrunk covariance of one-step errors."""
    if method == "bu":
        return np.array([[0, 1, 0], [0, 0, 1]], float)
    W = {"ols": np.eye(3), "wls": np.diag(S_MAT.sum(axis=1)), "mint": W}[method]
    Wi = np.linalg.inv(W)
    return np.linalg.solve(S_MAT.T @ Wi @ S_MAT, S_MAT.T @ Wi)


def reconcile(fc: pd.DataFrame, mr: pd.DataFrame, methods=RECON_METHODS, n_sim: int = 4000, seed: int = 0,
              details: bool = False, metrics=METRICS):
    """Reconcile one model's forecasts of the six series (monthly totals) so that domestic + international
    = total, separately for passengers and movements, at every origin.

    Point forecast: S G x the base forecasts. Intervals: n_sim joint draws of the three base forecasts
    (log-normal margins matching each interval level; correlation of uc_B's one-step errors), each draw
    reconciled, then quantiles. W for MinT is estimated at each origin from data up to that origin."""
    out, info = [], []
    rng = np.random.default_rng(seed)
    for (o, mode), g in fc.groupby(["origin", "mode"]):
        for metric in metrics:
            names = [f"{metric}_{n}" for n in NODES]
            inn = [innovations(mr, s, o) for s in names]
            E_log = np.column_stack([i[0].to_numpy() for i in inn])
            E_lvl = np.column_stack([i[1].to_numpy() for i in inn])
            ok = ~np.isnan(E_log).any(axis=1)
            R = np.corrcoef(E_log[ok].T)
            W, lam = shrink_cov(E_lvl[ok])
            info.append(dict(origin=o, metric=metric, months=int(ok.sum()), shrinkage=lam,
                             corr_dom_intl=R[1, 2]))
            Z = rng.multivariate_normal(np.zeros(3), R, size=n_sim)
            for h, gh in g[g.series.isin(names)].groupby("horizon"):
                gh = gh.set_index("series").loc[names]
                for method in methods:
                    P = S_MAT @ recon_matrix(method, W)
                    rec = pd.DataFrame({"forecast": P @ gh.forecast.to_numpy()}, index=names)
                    for lv, lo, hi in [(80, "lo80", "hi80"), (95, "lo95", "hi95")]:
                        a, b = np.log(gh[lo].to_numpy()), np.log(gh[hi].to_numpy())
                        z = stats.norm.ppf(0.5 + lv / 200)
                        draws = np.exp((a + b) / 2 + Z * (b - a) / (2 * z)) @ P.T
                        q = (1 - lv / 100) / 2
                        rec[lo], rec[hi] = np.quantile(draws, [q, 1 - q], axis=0)
                    rec = rec.rename_axis("series").reset_index()
                    rec["origin"], rec["horizon"], rec["mode"] = o, h, mode
                    rec["date"], rec["actual"] = gh.date.iloc[0], gh.actual.to_numpy()
                    rec["model"] = f"{gh.model.iloc[0]}_{method}"
                    rec["design"] = gh.design.iloc[0]
                    out.append(rec)
    res = pd.concat(out, ignore_index=True)
    return (res, pd.DataFrame(info)) if details else res


# ---------------------------------------------------------------- step 5: COVID counterfactual
CF_FILE = DATA / "counterfactual.csv"
CF_SUMMARY_FILE = DATA / "counterfactual_summary.csv"
CF_TRAIN_END = pd.Timestamp("2020-02-01")       # last pre-COVID month
CF_GAP = (pd.Timestamp("2023-11-01"), DATA_END)  # last three full years, all series back above 2019 levels
CF_KINDS = {"airline": "SARIMA (0,1,1)(0,1,1)12", "uc": "UC: random-walk level, fixed slope, trigonometric seasonal",
            "ets": "ETS(A,A,A)", "ets_damped": "ETS(A,Ad,A)"}


def cf_simulate(kind: str, y: pd.Series, h: int, X=None, X_future=None, offset=None, offset_future=None,
                n_sim: int = 1000, seed: int = 0):
    """Fit one counterfactual model to y (log passengers per day, pre-COVID) and simulate n_sim sample paths
    of the h months after it. Returns (paths: n_sim x h array on the log scale, info dict).

    kind: see CF_KINDS. X / X_future: regressors (SARIMA and UC only), e.g. the Jet Airways step.
    offset / offset_future: a known effect removed before fitting and added back to the paths (used to give
    the ETS models, which take no regressors, the Jet Airways effect estimated by another model).
    ETS uses heuristic initial states (first two years), which overfits less on 4 years of data than
    estimating all 14 initial states. Paths carry the model's shock uncertainty, not parameter uncertainty."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    yy = y - offset.loc[y.index] if offset is not None else y
    if kind == "airline":
        res = SARIMAX(yy, exog=X, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
        sim = res.simulate(h, anchor="end", repetitions=n_sim, exog=X_future, rng=np.random.default_rng(seed))
    elif kind == "uc":
        res = uc_model(yy, X, "lldt").fit(disp=False, maxiter=1000)
        sim = res.simulate(h, anchor="end", repetitions=n_sim, exog=X_future if X is not None else None,
                           rng=np.random.default_rng(seed))
    elif kind in ("ets", "ets_damped"):
        res = ETSModel(yy, error="add", trend="add", damped_trend=kind == "ets_damped", seasonal="add",
                       seasonal_periods=12, initialization_method="heuristic").fit(disp=False, maxiter=2000)
        sim = res.simulate(h, anchor="end", repetitions=n_sim, rng=np.random.default_rng(seed))
    else:
        raise ValueError(f"unknown kind {kind!r}")
    paths = np.asarray(sim, float).reshape(h, n_sim).T
    if offset_future is not None:
        paths = paths + np.asarray(offset_future, float)
    conv = res.mle_retvals.get("converged", True) if isinstance(getattr(res, "mle_retvals", None), dict) else True
    resid = pd.Series(np.asarray(res.resid, float), index=y.index)
    params = pd.Series(np.asarray(res.params, float), index=res.model.param_names)
    bse = pd.Series(np.asarray(res.bse, float), index=params.index) if kind in ("airline", "uc") else None
    return paths, dict(params=params, bse=bse, resid=resid, converged=bool(conv))


def cf_gap_trend(gap: pd.Series, X: pd.DataFrame | None = None, maxlags: int = 12) -> dict:
    """Trend of the log gap between actual traffic and the counterfactual (log actual - log counterfactual)
    over the gap window: OLS on a constant and time in years, optionally with event dummies, and
    Newey-West (HAC) standard errors. slope ~ 0: a one-off level loss (traffic grows at the old rate on a
    lower path); slope < 0: growth loss (it falls further behind); slope > 0: catching up.
    Returns the slope and level in %, with 95% CIs."""
    import statsmodels.api as sm
    t = (gap.index - gap.index[-1]).days / 365.25            # 0 at the last month: the constant = gap now
    Z = pd.DataFrame({"const": 1.0, "years": t}, index=gap.index)
    if X is not None:
        X = X.loc[gap.index]
        Z = pd.concat([Z, X.loc[:, X.nunique() > 1]], axis=1)
    res = sm.OLS(gap.to_numpy(), Z.astype(float)).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    ci = res.conf_int()
    pct = lambda v: float(np.expm1(v) * 100)                # noqa: E731
    return dict(slope=pct(res.params["years"]), slope_lo=pct(ci.loc["years", 0]), slope_hi=pct(ci.loc["years", 1]),
                p=float(res.pvalues["years"]), level=pct(res.params["const"]), level_lo=pct(ci.loc["const", 0]),
                level_hi=pct(ci.loc["const", 1]), events=[c for c in Z.columns if c.startswith("ev_")])


# ---------------------------------------------------------------- step 6: final forecasts and capacity
FORECAST_END = pd.Timestamp("2027-12-01")
FORECAST_FILE = DATA / "forecasts_monthly.csv"
LIVE_FILE = DATA / "live_test_forecasts.csv"
LIVE_MANIFEST = DATA / "live_test_manifest.json"
SCENARIO_FILE = DATA / "capacity_scenarios.csv"
# freight (stretch goal, notebook 08): its own files, so nothing from steps 1-6 is overwritten
FREIGHT_CV_FILE = DATA / "cv_results_freight.csv"
FREIGHT_HOLDOUT_FILE = DATA / "holdout_results_freight.csv"
FREIGHT_SELECTION_FILE = DATA / "model_selection_freight.json"
FREIGHT_FORECAST_FILE = DATA / "forecasts_freight_monthly.csv"
LIVE_FREIGHT_FILE = DATA / "live_test_freight.csv"
LIVE_FREIGHT_MANIFEST = DATA / "live_test_freight_manifest.json"
LIVE_FILES = [(LIVE_FILE, LIVE_MANIFEST), (LIVE_FREIGHT_FILE, LIVE_FREIGHT_MANIFEST)]
PAX_CAPACITY = 100e6           # passengers a year after Phase 3A (context research)
MOV_CAPACITY_DAY = 2000        # aircraft movements a day (the figure officials cite)


def fiscal_year(dates) -> np.ndarray:
    """Indian fiscal year (April-March), labelled by its starting year: Apr 2027 - Mar 2028 -> 2027."""
    d = pd.DatetimeIndex(dates)
    return np.where(d.month >= 4, d.year, d.year - 1)


def fy_label(y) -> str:
    y = int(y)
    return f"FY{y}-{(y + 1) % 100:02d}"


def fy_days(y) -> int:
    return (pd.Timestamp(f"{int(y) + 1}-04-01") - pd.Timestamp(f"{int(y)}-04-01")).days


def trend_growth(mr: pd.DataFrame, series: str, events: bool, refine: bool = False) -> dict:
    """Annual trend growth (and its standard error) from the UC model, fixed slope, design B, all data:
    without regressors (the trend as observed, shocks included), or with the event dummies (event-adjusted:
    the 2025 shocks, the IndiGo disruption and the Noida step are not counted as trend).
    Also returns the event coefficients (log scale). refine=True starts the optimiser from a Nelder-Mead
    solution (a robustness check for fits that report non-convergence)."""
    y = log_per_day(mr, series, "B")
    X = None
    if events:
        X = regressor_set(mr, series, calendar=False).loc[y.index]
        X = X.loc[:, X[y.notna()].nunique() > 1]
    mod = uc_model(y, X, "lldt")
    start = mod.fit(method="nm", maxiter=20000, disp=False).params if refine else None
    res = mod.fit(start_params=start, disp=False, maxiter=5000 if refine else 1000)
    slope, sd = res.smoothed_state[1, -1], np.sqrt(res.smoothed_state_cov[1, 1, -1])
    betas = {k[5:]: float(v) for k, v in res.params.items() if k.startswith("beta.")}
    return dict(g=float(np.expm1(12 * slope)), se=float(12 * sd * np.exp(12 * slope)), betas=betas,
                converged=bool(res.mle_retvals.get("converged", True)))


def ets_damping(mr: pd.DataFrame, series: str) -> float:
    """Monthly damping factor phi of ETS(A,Ad,A) fitted to post-COVID data (design A)."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    y = log_per_day(mr, series, "A")
    res = ETSModel(y, error="add", trend="add", damped_trend=True, seasonal="add",
                   seasonal_periods=12).fit(disp=False, maxiter=2000)
    return float(res.params[res.param_names.index("damping_trend")])


def scenario_paths(base: dict, spec: dict, fys, base_mid, n_sim: int = 4000, seed: int = 0) -> dict:
    """Annual totals of each bottom-level series under one scenario, as n_sim x len(fys) arrays.

    base: {series: run-rate per day, from the final model's forecast of the next 12 months};
    base_mid: middle of that 12-month window.
    spec: {series: dict(g=annual growth, se=its standard error, phi=monthly damping (1 = none),
           step=one-off level factor, step_from=first fiscal year of the step)}.
    A fiscal year's total = run-rate x days in the year x growth from base_mid to the middle of the year
    (1 October). With damping, monthly log growth starts at log(1+g)/12 and is multiplied by phi every
    month. Uncertainty: the growth rate is drawn from N(g, se), with one draw per path shared by all series
    (and, with the same seed, by all scenarios)."""
    z = np.random.default_rng(seed).standard_normal(n_sim)
    out = {}
    for s, b in base.items():
        p = spec[s]
        r0 = np.log1p(np.maximum(p["g"] + z * p["se"], -0.5)) / 12
        phi = p.get("phi", 1.0)
        cols = []
        for fy in fys:
            k = (pd.Timestamp(f"{int(fy)}-10-01") - pd.Timestamp(base_mid)).days / 30.4375
            cum = r0 * phi * (1 - phi ** k) / (1 - phi) if phi < 1 else r0 * k
            v = b * fy_days(fy) * np.exp(cum)
            if p.get("step_from") is not None and fy >= p["step_from"]:
                v = v * p["step"]
            cols.append(v)
        out[s] = np.column_stack(cols)
    return out


def first_crossing(values: np.ndarray, fys, threshold: float) -> np.ndarray:
    """First fiscal year in which each path reaches the threshold; NaN if it never does within fys."""
    hit = values >= threshold
    return np.where(hit.any(axis=1), np.asarray(fys, float)[hit.argmax(axis=1)], np.nan)


def add_mean(fc: pd.DataFrame, coherent=(), metrics=METRICS) -> pd.DataFrame:
    """Add the bias-adjusted mean of each monthly forecast, used when months are summed into annual totals.
    The point forecast is the median exp(mu); for a log-normal forecast the mean is exp(mu + sigma^2 / 2),
    with sigma taken from the width of the 80% interval on the log scale. For the reconciled models in
    `coherent`, the total's mean is the sum of the domestic and international means (expectations add)."""
    fc = fc.copy()
    sig = (np.log(fc.hi80) - np.log(fc.lo80)) / (2 * Z80)
    fc["mean"] = fc.forecast * np.exp(sig ** 2 / 2)
    for m in coherent:
        for metric in metrics:
            sel = {n: (fc.model == m) & (fc.series == f"{metric}_{n}") for n in NODES}
            bottom = fc[sel["domestic"]].set_index(["origin", "date"])["mean"] \
                + fc[sel["international"]].set_index(["origin", "date"])["mean"]
            tot = fc.loc[sel["total"], ["origin", "date"]]
            fc.loc[sel["total"], "mean"] = bottom.reindex(pd.MultiIndex.from_frame(tot)).to_numpy()
    return fc


def save_live_test(final: pd.DataFrame, model: str, data_through=DATA_END,
                   monthly_csv=DATA / "igi_monthly.csv", live_file=None, manifest=None) -> dict:
    """Write the live-test file (the final model's monthly forecasts, stamped with the date and time) and a
    manifest with its SHA-256 hash. An existing live-test file is never overwritten: it is the frozen record.
    Refuses to write a new one once any month after `data_through` has been published (too late).
    live_file / manifest default to the passenger and movement live test (LIVE_FILE, LIVE_MANIFEST)."""
    import hashlib
    import json
    live_path, man_path = Path(live_file or LIVE_FILE), Path(manifest or LIVE_MANIFEST)
    if live_path.exists():
        man = json.loads(man_path.read_text())
        ok = hashlib.sha256(live_path.read_bytes()).hexdigest() == man["sha256"]
        return {**man, "status": "already frozen, not overwritten", "hash_matches": ok}
    published = pd.read_csv(monthly_csv, index_col=0, parse_dates=True).index.max()
    if published > pd.Timestamp(data_through):
        raise RuntimeError(f"AAI data for {published:%b %Y} is already in {Path(monthly_csv).name}: "
                           "too late to freeze forecasts made with data through "
                           f"{pd.Timestamp(data_through):%b %Y}")
    df = final[["date", "series", "forecast", "mean", "lo80", "hi80", "lo95", "hi95"]] \
        .rename(columns={"forecast": "median"}).sort_values(["series", "date"])
    df.insert(0, "model", model)
    df["frozen_on"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    df["data_through"] = pd.Timestamp(data_through).strftime("%Y-%m")
    df.to_csv(live_path, index=False, date_format="%Y-%m-%d")
    man = {"file": live_path.name, "model": model, "frozen_on": df.frozen_on.iloc[0],
           "data_through": df.data_through.iloc[0], "rows": len(df),
           "first_month": str(df.date.min().date()), "last_month": str(df.date.max().date()),
           "point_forecast": "median", "sha256": hashlib.sha256(live_path.read_bytes()).hexdigest()}
    man_path.write_text(json.dumps(man, indent=2))
    return {**man, "status": "written"}


def score_live_test(monthly_csv=DATA / "igi_monthly.csv", live_file=None) -> pd.DataFrame:
    """Compare the frozen live-test forecasts with the AAI figures published after they were frozen.
    Run after adding new AAI releases and re-running scripts/parse_aai.py. Returns one row per month and
    series with an actual value: % error of the median, scaled error (MASE units, scale as in the CV)
    and coverage."""
    live = pd.read_csv(live_file or LIVE_FILE, parse_dates=["date"])
    act = pd.read_csv(monthly_csv, index_col=0, parse_dates=True).asfreq("MS")
    live["actual"] = [act[s].get(d, np.nan) for d, s in zip(live.date, live.series)]
    live = live.dropna(subset=["actual"]).copy()
    if live.empty:
        return live
    origin = pd.Timestamp(live.data_through.iloc[0] + "-01")
    scale = {s: naive_scales(act, s, origin)[0] for s in live.series.unique()}
    live["error_pct"] = (live["median"] / live.actual - 1) * 100
    live["scaled_abs_error"] = (live["median"] - live.actual).abs() / live.series.map(scale)
    live["in80"] = live.actual.between(live.lo80, live.hi80)
    live["in95"] = live.actual.between(live.lo95, live.hi95)
    return live


# ---------------------------------------------------------------- chart style (same as the EDA)
C = {"domestic": "#257de0", "international": "#f47230", "total": "#00b894"}
INK, INK2, GRID, SHADE, REF = "#191919", "#666666", "#e8e8e8", "#f0f0f0", "#9c9c9c"
# Fixed colour per model, kept across notebooks. Segment colours (above) are not reused for models.
MODEL_C = {"seasonal_naive": REF, "ets_damped": "#6a4ce2", "airline_A": "#008a17", "airline_B": "#ee7fac",
           "uc_B": "#ec4647", "uc_B_events": "#ec4647", "prophet_B": "#f2a600"}
LABEL = {"passengers_domestic": "Passengers, domestic", "passengers_international": "Passengers, international",
         "passengers_total": "Passengers, total", "aircraft_movements_domestic": "Movements, domestic",
         "aircraft_movements_international": "Movements, international",
         "aircraft_movements_total": "Movements, total", "freight_tonnes_domestic": "Freight, domestic",
         "freight_tonnes_international": "Freight, international", "freight_tonnes_total": "Freight, total"}


def set_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 130, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "lines.linewidth": 2, "legend.frameon": False,
    })


def end_labels(ax, items, x, min_gap: float):
    """Direct labels at the right end of lines. items = [(label, y)]; labels are nudged apart by min_gap."""
    items = sorted(items, key=lambda t: t[1])
    ys = [y for _, y in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    for (label, _), y in zip(items, ys):
        ax.annotate(label, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9,
                    color=INK, annotation_clip=False)


def month_axis(ax, interval: int = 3):
    """Readable monthly date ticks (e.g. 'Apr / 2025')."""
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=range(1, 13, interval)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))


def save(fig, name: str, retries: int = 5):
    """Save a figure as reports/figures/<name>.png. Writes a temporary file and swaps it in, retrying
    briefly: on Windows another process (file preview, antivirus) can hold a fresh PNG for a moment."""
    import os
    FIG.mkdir(parents=True, exist_ok=True)
    target, tmp = FIG / f"{name}.png", FIG / f".{name}.tmp.png"
    for attempt in range(retries):
        try:
            fig.savefig(tmp, bbox_inches="tight")
            os.replace(tmp, target)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(1 + attempt)
