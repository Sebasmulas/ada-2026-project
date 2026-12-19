"""Shared paths, ticker list and loaders used by every notebook."""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths
# Everything is relative to the repository root, so the code runs on any machine.
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
PRICES_DIR = DATA_RAW / "prices"
DATA_PROC = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

for _d in (PRICES_DIR, DATA_PROC, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- sample
START = "2005-01-01"        # download start (leaves room for the 22-day warm-up before 2007)
END = "2026-11-01"          # fixed end date, so a re-download gives the same sample
SAMPLE_START = "2007-01-01" # first day of the analysis sample
TRAIN_END = "2019-12-31"    # training: 2007-2019, test: 2020 onwards

# ---------------------------------------------------------------- design, fixed before any forecast (see README)
HORIZON = 5                 # forecast target: mean daily variance over t+1 ... t+5
ROLL_WINDOW = 1000          # rolling estimation window, in trading days
WICK_MAX = 0.25             # a bar is unusable if High/Low is more than 25% beyond both Open and Close (bad ticks)

# ---------------------------------------------------------------- tickers
# Yahoo Finance ticker -> (short name used in files, label for figures, group)
TICKERS = {
    "RHM.DE":    ("rheinmetall", "Rheinmetall",       "defence"),
    "LDO.MI":    ("leonardo",    "Leonardo",          "defence"),
    "BA.L":      ("bae",         "BAE Systems",       "defence"),
    "HO.PA":     ("thales",      "Thales",            "defence"),
    "SAAB-B.ST": ("saab",        "Saab",              "defence"),
    "AM.PA":     ("dassault",    "Dassault Aviation", "defence"),
    "^STOXX50E": ("stoxx50",     "EURO STOXX 50",     "market"),
}

# Implied volatility of the EURO STOXX 50 (VSTOXX): a control variable, not a forecast target.
# Yahoo has listed it under different symbols, so notebook 01 tries each and keeps the longest series.
VSTOXX_CANDIDATES = ["^V2TX", "V2TX.DE"]
VSTOXX_CSV = DATA_RAW / "vstoxx.csv"

GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
GPR_XLS = DATA_RAW / "data_gpr_daily_recent.xls"
GPR_CSV = DATA_RAW / "gpr_daily.csv"


def price_path(ticker: str) -> Path:
    """data/raw/prices/<short name>.csv"""
    return PRICES_DIR / f"{TICKERS[ticker][0]}.csv"


# ---------------------------------------------------------------- loaders
def load_prices(ticker: str) -> pd.DataFrame:
    """Read one price file saved by 01_get_data (columns Open, High, Low, Close, Volume)."""
    df = pd.read_csv(price_path(ticker), index_col="Date", parse_dates=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
    return df.sort_index()


def load_gpr() -> pd.DataFrame:
    """Daily GPR on a calendar-day index: columns gpr, acts, threats."""
    g = pd.read_csv(GPR_CSV, parse_dates=["date"]).set_index("date").sort_index()
    return g[["gpr", "acts", "threats"]]


def load_vstoxx() -> pd.Series:
    """Daily VSTOXX close (annualised implied volatility, in %)."""
    v = pd.read_csv(VSTOXX_CSV, index_col="Date", parse_dates=True)["Close"]
    v = pd.to_numeric(v, errors="coerce").dropna().sort_index()
    return v[v > 0]


# ---------------------------------------------------------------- volatility
def daily_variance(p: pd.DataFrame) -> pd.Series:
    """Range-based daily variance in %^2: overnight gap + Parkinson (1980) intraday range.

    var_t = ln(Open_t / Close_{t-1})^2  +  ln(High_t / Low_t)^2 / (4 ln 2)

    The overnight term is needed because the range only covers trading hours, while a
    close-to-close return also contains the gap from yesterday's close to today's open.
    """
    overnight = np.log(p["Open"] / p["Close"].shift(1)) ** 2
    parkinson = np.log(p["High"] / p["Low"]) ** 2 / (4 * np.log(2))
    return (1e4 * (overnight + parkinson)).dropna()


def har_components(v: pd.Series) -> pd.DataFrame:
    """HAR inputs from a daily variance series v (in %^2), all on the same scale.

    The series can be a range-based estimator (daily_variance) or squared returns r^2.

    rv_d   : v_t                            (today)
    rv_w   : mean of v over t-4 ... t       (past week)
    rv_m   : mean of v over t-21 ... t      (past month)
    rv_fwd : mean of v over t+1 ... t+5     (next week = the forecast target)
    """
    out = pd.DataFrame(index=v.index)
    out["rv_d"] = v
    out["rv_w"] = v.rolling(5).mean()
    out["rv_m"] = v.rolling(22).mean()
    # shift(-HORIZON) moves the mean of t+1..t+HORIZON back to row t
    out["rv_fwd"] = v.rolling(HORIZON).mean().shift(-HORIZON)
    return out


# ---------------------------------------------------------------- forecasting
def rolling_forecast(df: pd.DataFrame, target: str, cols: list, window, start: str, h: int = HORIZON) -> pd.DataFrame:
    """One-step-ahead (one forecast origin per trading day) OLS forecasts of ln RV over the next h days.

    df      : the rows of ONE ticker, in trading-day order (the panel of notebook 02)
    target  : column to forecast (ln of mean variance over t+1 ... t+h)
    cols    : regressors, all known at the close of day t
    window  : number of rows in the estimation window, or None for an expanding window
    start   : first forecast origin (date)

    The target of row s uses days s+1 ... s+h, so at origin t it is only known for s <= t-h.
    The last training row is therefore t-h (design: 'last training row is t-5').
    Returns the forecast of ln RV (fc_log) and the residual variance of the window (sigma2).
    """
    n = len(df)
    y = df[target].to_numpy()
    X = np.column_stack([np.ones(n), df[cols].to_numpy()])
    k = X.shape[1]
    rows = []
    for i in np.where(df.index >= pd.Timestamp(start))[0]:
        end = i - h + 1                                   # exclusive: last training row is i - h
        beg = end - window if window else 0
        if beg < 0 or end - beg < 250:
            continue
        Xt, yt = X[beg:end], y[beg:end]
        b = np.linalg.lstsq(Xt, yt, rcond=None)[0]
        res = yt - Xt @ b
        rows.append((df.index[i], X[i] @ b, res @ res / (len(yt) - k), df.index[end - 1]))
    return pd.DataFrame(rows, columns=["date", "fc_log", "sigma2", "last_train"]).set_index("date")


# ---------------------------------------------------------------- evaluation
def qlike(actual, fc):
    """QLIKE loss for variance forecasts (Patton 2011): a/f - ln(a/f) - 1. Zero if the forecast is exact."""
    x = np.asarray(actual) / np.asarray(fc)
    return x - np.log(x) - 1


def hac_t(x, lags: int = HORIZON - 1):
    """t-statistic of the mean of x, Newey-West variance with `lags` lags.

    Forecasts of the mean variance over 5 days overlap, so the loss series is autocorrelated up to lag 4.
    """
    import statsmodels.api as sm
    x = np.asarray(x, dtype=float)
    r = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(r.params[0] / r.bse[0])


def one_sided_p(t):
    """P-value of H0: mean <= 0 against H1: mean > 0, normal approximation."""
    from scipy.stats import norm
    return float(norm.sf(t))


def clark_west(actual_log, fc_base, fc_alt, lags: int = HORIZON - 1):
    """Clark-West (2007) t-statistic for a model (alt) that nests the benchmark (base).

    Works on the scale of the regression (ln RV). f_t = e_base^2 - e_alt^2 + (fc_base - fc_alt)^2.
    A large positive statistic means the larger model forecasts better.
    """
    y, b, a = (np.asarray(v, dtype=float) for v in (actual_log, fc_base, fc_alt))
    f = (y - b) ** 2 - (y - a) ** 2 + (b - a) ** 2
    return hac_t(f, lags)


# ---------------------------------------------------------------- neural network
REFIT_EVERY = 63            # the network is re-estimated every 63 trading days (about a quarter), not every day


def nn_rolling_forecast(df, target, cols, window, start, params, refit_every=REFIT_EVERY,
                        seeds=(0,), stop=None, h=HORIZON):
    """Rolling-window neural-network forecast of ln RV (same timing as `rolling_forecast`).

    A small MLP (sklearn) on standardised inputs; the forecast is the mean over `seeds` initialisations.
    The window ends at row t-h at the moment of each refit, so no future data is used. Between refits the
    same network is applied to new inputs. params = {"hidden": tuple, "alpha": L2 penalty}.
    """
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor

    y = df[target].to_numpy()
    X = df[cols].to_numpy()
    mask = df.index >= pd.Timestamp(start)
    if stop is not None:
        mask &= df.index <= pd.Timestamp(stop)
    rows, fitted = [], None
    for k, i in enumerate(np.where(mask)[0]):
        end = i - h + 1
        beg = end - window
        if beg < 0:
            continue
        if fitted is None or k % refit_every == 0:
            Xt, yt = X[beg:end], y[beg:end]
            mu, sd, ym = Xt.mean(0), Xt.std(0) + 1e-9, yt.mean()
            Z = (Xt - mu) / sd
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                nets = [MLPRegressor(hidden_layer_sizes=params["hidden"], alpha=params["alpha"],
                                     max_iter=300, random_state=s).fit(Z, yt - ym) for s in seeds]
            pred = np.mean([m.predict(Z) for m in nets], axis=0) + ym
            fitted = (nets, mu, sd, ym, float(np.mean((yt - pred) ** 2)))
        nets, mu, sd, ym, s2 = fitted
        z = ((X[i] - mu) / sd)[None]
        fc_log = float(np.mean([m.predict(z)[0] for m in nets]) + ym)
        rows.append((df.index[i], fc_log, s2, df.index[end - 1]))
    return pd.DataFrame(rows, columns=["date", "fc_log", "sigma2", "last_train"]).set_index("date")


# ---------------------------------------------------------------- extensions (README, Part 2)
def clean_prices(p: pd.DataFrame) -> pd.DataFrame:
    """Same two rules as notebook 02: drop rows without a close, drop non-trading days (zero volume, repeated close)."""
    p = p.dropna(subset=["Close"])
    stale = (p["Volume"].fillna(0) == 0) & (p["Close"] == p["Close"].shift(1))
    return p[~stale]


def drop_bad_ticks(p: pd.DataFrame) -> pd.DataFrame:
    """Drop bars whose High or Low lies more than WICK_MAX beyond both Open and Close (notebook 02)."""
    hi, lo = p[["Open", "Close"]].max(axis=1), p[["Open", "Close"]].min(axis=1)
    wick = np.maximum(np.log(p["High"] / hi), np.log(lo / p["Low"]))
    return p[~(wick > np.log(1 + WICK_MAX))]


def build_extension_frame(ticker: str, horizons=(5, 22)) -> pd.DataFrame:
    """Daily range-based variance rebuilt from the raw prices (same steps as notebook 02), HAR inputs and the
    targets for several horizons. The GPR variables are added by the caller. Rows are trading days of the ticker."""
    p = clean_prices(load_prices(ticker))
    p = p[(p[["Open", "High", "Low"]] > 0).all(axis=1) & (p["High"] >= p["Low"])]
    p = drop_bad_ticks(p)
    v = daily_variance(p)
    floor = v[v > 0].min()
    out = pd.DataFrame(index=v.index)
    out["rv_d"] = v
    out["rv_w"] = v.rolling(5).mean()
    out["rv_m"] = v.rolling(22).mean()
    for c in ("rv_d", "rv_w", "rv_m"):
        out["log_" + c] = np.log(out[c].clip(lower=floor))
    for h in horizons:
        fwd = v.rolling(h).mean().shift(-h)
        out[f"rv_fwd{h}"] = fwd
        out[f"log_rv_fwd{h}"] = np.log(fwd.clip(lower=floor))
    return out


def panel_rolling_forecast(dfs: dict, target: str, cols: list, window: int, start: str, h: int) -> pd.DataFrame:
    """Pooled forecast of several stocks: common slopes, stock-specific intercepts (within estimator).

    dfs: {ticker: DataFrame of that stock} (own trading days). At every date d from `start`, each stock contributes
    the `window` rows that end h rows before its last row on or before d (so only completed targets are used).
    Forecasts are made for the stocks that trade on d. The residual variance used for the level correction is the
    one of the stock itself, computed from the pooled fit on its window.
    """
    names = list(dfs)
    X = {s: dfs[s][cols].to_numpy() for s in names}
    y = {s: dfs[s][target].to_numpy() for s in names}
    idx = {s: dfs[s].index for s in names}
    k = len(cols)
    union = sorted(set().union(*[set(idx[s][idx[s] >= pd.Timestamp(start)]) for s in names]))
    rows = []
    for d in union:
        parts, info = {}, {}
        ok = True
        for s in names:
            pos = idx[s].searchsorted(d, side="right") - 1
            end = pos - h + 1
            beg = end - window
            if beg < 0:
                ok = False
                break
            Xt, yt = X[s][beg:end], y[s][beg:end]
            parts[s] = (Xt - Xt.mean(0), yt - yt.mean(), Xt.mean(0), yt.mean())
            info[s] = (pos, idx[s][pos] == d)
        if not ok:
            continue
        Z = np.vstack([parts[s][0] for s in names])
        yy = np.concatenate([parts[s][1] for s in names])
        b = np.linalg.lstsq(Z, yy, rcond=None)[0]
        for s in names:
            pos, trades = info[s]
            if not trades:
                continue
            zs, ys, mx, my = parts[s]
            res = ys - zs @ b
            s2 = float(res @ res / (len(ys) - k - 1))
            rows.append((d, s, my + (X[s][pos] - mx) @ b, s2))
    return pd.DataFrame(rows, columns=["date", "ticker", "fc_log", "sigma2"]).set_index("date")


# ---------------------------------------------------------------- figures
# paper_style and save_figure were written with Claude Code (Anthropic), December 2026,
# when asked to make the figures vector PDFs that match the font and width of the SIAM paper.
PAPER_WIDTH = 5.1   # inches: text width of the SIAM article class (370 pt)


def paper_style():
    """Matplotlib settings so that figures match the paper: serif font, 8 pt text, thin lines."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Latin Modern Roman", "CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "lines.linewidth": 0.9,
    })


def save_figure(fig, name: str):
    """Save a figure as vector PDF (used by the paper) and as PNG (for the README and notebooks)."""
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
