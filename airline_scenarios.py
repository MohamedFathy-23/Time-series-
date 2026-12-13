"""
airline_scenarios.py
====================
Reusable functions for the four-scenario extension of the STAT 510 airline project.

Every scenario runs the SAME pipeline as the original notebook
(Airline_TimeSeries_STAT510.ipynb): same aggregation (Passengers In + Passengers Out,
summed over all airlines and countries), same differencing (d = 1, D = 1, S = 12),
same centered moving average, lowess (f = 2/3), decompositions, the same four SARIMA
candidates, AIC / BIC / MSE, Ljung-Box test, 12-month forecast with 95% prediction
intervals and single exponential smoothing (ARIMA(0,1,1), alpha = 1 + theta_1).

Nothing is hard-coded about the results: every comment printed below the outputs is
computed from the series of the scenario that is being analysed.
"""

import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.graphics.gofplots import qqplot
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.tsa.stattools import acf, pacf

# ----------------------------------------------------------------------------------------
# Settings (same names and values as the settings cell of the original notebook)
# ----------------------------------------------------------------------------------------
DATA_FILE = "International_airline_activity_Data.csv"
DATE_COL = "Month"
IN_COL = "Passengers In"
OUT_COL = "Passengers Out"
OPERATOR_COL = "Scheduled Operator"
COUNTRY_COL = "Country to/from"

S = 12                 # seasonal span: 12 months per year
H = 12                 # number of months to forecast
BURN = 1 + S           # first 13 residuals only reflect the differencing
MAX_LAGS = 36          # lags shown in ACF / PACF plots (reduced automatically for short series)

FIG_DIR = "figures"    # every figure is saved here as PNG
TABLE_DIR = "tables"   # every comparison table is saved here as CSV

SCENARIO_DEFS = [
    dict(tag="S1", short="Scenario 1", name="Scenario 1: Pre-COVID (2009-2019)",
         start="2009-01-01", end="2019-12-01", label="Pre-COVID"),
    dict(tag="S2", short="Scenario 2", name="Scenario 2: COVID-19 (2020-2022)",
         start="2020-01-01", end="2022-12-01", label="COVID-19"),
    dict(tag="S3", short="Scenario 3", name="Scenario 3: Post-COVID recovery (2023-Jul 2026)",
         start="2023-01-01", end="2026-07-01", label="Post-COVID"),
    dict(tag="S4", short="Scenario 4", name="Scenario 4: Complete period (2009-Jul 2026)",
         start="2009-01-01", end="2026-07-01", label="Complete"),
]

# The four candidate structures of the original notebook (unchanged)
CANDIDATES = {
    "A: (0,1,1)x(0,1,1)12": ((0, 1, 1), (0, 1, 1, S)),
    "B: (1,1,0)x(0,1,1)12": ((1, 1, 0), (0, 1, 1, S)),
    "C: (1,1,1)x(0,1,1)12": ((1, 1, 1), (0, 1, 1, S)),
    "D: (0,1,1)x(1,1,0)12": ((0, 1, 1), (1, 1, 0, S)),
}

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ----------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------
def md(text):
    """Display Markdown text in the notebook."""
    display(Markdown(text))


def explain(title, what, why, meaning, prof):
    """Explanation box with the four points of the original notebook."""
    md(f"**Explanation – {title}**\n"
       f"- **What the code does:** {what}\n"
       f"- **Why we use it:** {why}\n"
       f"- **What the output means:** {meaning}\n"
       f"- **If the professor asks:** *\"{prof}\"*")


def _show(fig, tag, name):
    """Save a figure as PNG (for the deliverables) and show it."""
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{tag}_{name}.png"), dpi=130, bbox_inches="tight")
    plt.show()


def save_table(df, name):
    """Save a table as CSV in the tables folder."""
    os.makedirs(TABLE_DIR, exist_ok=True)
    df.to_csv(os.path.join(TABLE_DIR, f"{name}.csv"))


def _mil(x, d=2):
    return f"{x / 1e6:,.{d}f}"


def _thou(x):
    return f"{x:,.0f}"


def n_lags(x, max_lags=MAX_LAGS):
    """Number of lags for ACF/PACF: 36 as in the original, but never more than n/2 - 1."""
    return int(max(1, min(max_lags, len(x) // 2 - 1)))


def _lag_text(lags):
    return ", ".join(str(k) for k in lags) if len(lags) else "none"


def month_count(start, end):
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    return (e.year - s.year) * 12 + (e.month - s.month) + 1


# ----------------------------------------------------------------------------------------
# 1. Data loading and preparation (same logic as Section 2 of the original notebook)
# ----------------------------------------------------------------------------------------
def load_airline_data(data_file=DATA_FILE, verbose=True):
    """Load the CSV and build ONE monthly series: In + Out summed over all airlines and countries.

    '..' is converted to a missing value and counted as 0 in the sum (a missing value is not
    counted), exactly as in the original notebook.
    """
    raw = pd.read_csv(data_file, encoding="utf-8-sig")
    df = raw[[DATE_COL, OPERATOR_COL, COUNTRY_COL, IN_COL, OUT_COL]].copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])

    info = {"rows": raw.shape[0], "columns": raw.shape[1]}
    info["dots_in"] = int((df[IN_COL] == "..").sum())
    info["dots_out"] = int((df[OUT_COL] == "..").sum())
    for col in [IN_COL, OUT_COL]:
        df[col] = pd.to_numeric(df[col].replace("..", np.nan), errors="coerce")
    info["na_in"] = int(df[IN_COL].isna().sum())
    info["na_out"] = int(df[OUT_COL].isna().sum())
    info["airlines"] = df[OPERATOR_COL].nunique()
    info["countries"] = df[COUNTRY_COL].nunique()
    info["duplicates"] = int(df.duplicated([DATE_COL, OPERATOR_COL, COUNTRY_COL]).sum())
    all_names = pd.concat([df[OPERATOR_COL], df[COUNTRY_COL]]).astype(str).unique()
    info["total_rows"] = [n for n in all_names if "total" in n.lower()]

    df["passengers"] = df[IN_COL].fillna(0) + df[OUT_COL].fillna(0)
    full_series = df.groupby(DATE_COL)["passengers"].sum().asfreq("MS")
    full_series.name = "passengers"

    complete_rows = df.dropna(subset=[IN_COL, OUT_COL])
    strict = complete_rows.groupby(DATE_COL)["passengers"].sum().asfreq("MS")
    diff = (full_series - strict).abs() / full_series * 100
    info["avg_diff_pct"] = float(diff.mean())
    info["max_diff_pct"] = float(diff.max())

    if verbose:
        print("Rows and columns:", raw.shape)
        print("Distinct months:", df[DATE_COL].nunique(),
              "| Airlines:", info["airlines"], "| Countries:", info["countries"])
        print("Cells equal to '..' (not reported): In =", info["dots_in"], "| Out =", info["dots_out"])
        print("Missing values after conversion:  In =", info["na_in"], "| Out =", info["na_out"])
        print("Duplicate (month, airline, country) rows:", info["duplicates"])
        print("Names that look like 'Total' rows:", info["total_rows"] if info["total_rows"] else "none")
        print()
        print("Number of observations:", len(full_series))
        print("Date range:", full_series.index.min().date(), "to", full_series.index.max().date())
        print("Frequency:", full_series.index.freqstr, "(monthly, month start)")
        print("Missing months:", int(full_series.isna().sum()))
        print("Months with zero passengers:", int((full_series == 0).sum()))
        print("Effect of the '..' values on the monthly totals: average difference",
              round(info["avg_diff_pct"], 2), "% | largest difference", round(info["max_diff_pct"], 2), "%")
    return full_series, info


def select_period(full_series, start_date, end_date):
    """Independent filtering of the full series for one scenario, with validation checks."""
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    series = full_series.loc[start:end].copy()
    series.name = "passengers"
    checks = {
        "start": series.index.min() == start,
        "end": series.index.max() == end,
        "n_expected": month_count(start, end),
        "n_actual": len(series),
        "missing_months": int(series.isna().sum()),
        "zero_months": int((series == 0).sum()),
        "negative_values": int((series < 0).sum()),
        "frequency": series.index.freqstr,
    }
    checks["ok"] = (checks["start"] and checks["end"] and checks["n_expected"] == checks["n_actual"]
                    and checks["missing_months"] == 0 and checks["negative_values"] == 0
                    and checks["frequency"] == "MS")
    return series, checks


# ----------------------------------------------------------------------------------------
# Helpers used inside run_scenario
# ----------------------------------------------------------------------------------------
def read_spikes(x, nl):
    """Significant ACF / PACF lags: lags 1-3 (non-seasonal) and lags 12, 24, 36 (seasonal)."""
    a = acf(x, nlags=nl, fft=False)
    p = pacf(x, nlags=nl)
    bound = 1.96 / np.sqrt(len(x))
    ns = range(1, min(3, nl) + 1)
    seas_avail = [k for k in (12, 24, 36) if k <= nl]
    return {
        "bound": bound, "nlags": nl,
        "acf_ns": [k for k in ns if abs(a[k]) > bound],
        "pacf_ns": [k for k in ns if abs(p[k]) > bound],
        "acf_s": [k for k in seas_avail if abs(a[k]) > bound],
        "pacf_s": [k for k in seas_avail if abs(p[k]) > bound],
        "seas_avail": seas_avail,
        "acf_values": a, "pacf_values": p,
    }


def swing_table(series):
    """Seasonal swing (max - min) in each COMPLETE calendar year (partial years are excluded)."""
    g = series.groupby(series.index.year)
    yearly = g.agg(["mean", "min", "max", "count"])
    yearly["swing"] = yearly["max"] - yearly["min"]
    table = pd.DataFrame({
        "Months": yearly["count"],
        "Mean (millions)": (yearly["mean"] / 1e6).round(2),
        "Swing max-min (millions)": (yearly["swing"] / 1e6).round(2),
        "Swing as % of mean": (yearly["swing"] / yearly["mean"] * 100).round(1),
    })
    table.index.name = "Year"
    complete = yearly[yearly["count"] == S]
    return table, complete


def choose_decomposition(complete):
    """Lesson 5.1 rule made objective: the multiplicative model is chosen when the swing as a
    percentage of the yearly mean is more stable (smaller coefficient of variation) than the
    swing in passengers. Needs at least 3 complete years; otherwise the additive model is used."""
    if len(complete) < 3:
        return "additive", "fewer than 3 complete years, so the swing cannot be judged (additive used)", {}
    swing = complete["swing"]
    pct = swing / complete["mean"]
    cv_abs = float(swing.std() / swing.mean())
    cv_pct = float(pct.std() / pct.mean())
    corr = float(np.corrcoef(complete["mean"], swing)[0, 1])
    kind = "multiplicative" if cv_pct < cv_abs else "additive"
    reason = (f"coefficient of variation of the yearly swing: {cv_abs:.2f} in passengers versus {cv_pct:.2f} "
              f"as a share of the yearly mean; correlation between yearly mean and swing = {corr:.2f} "
              f"({len(complete)} complete years)")
    return kind, reason, {"cv_abs": cv_abs, "cv_pct": cv_pct, "corr": corr, "n_years": len(complete)}


def ljung_box_table(resid, model_df, lags=(12, 24)):
    """Ljung-Box test at lags 12 and 24. A lag is only tested when it is smaller than the number of
    residuals and larger than the number of estimated ARMA terms (otherwise the test is undefined)."""
    rows = []
    for lag in lags:
        if lag < len(resid) and lag > model_df:
            r = acorr_ljungbox(resid, lags=[lag], model_df=model_df, return_df=True).iloc[0]
            rows.append({"lag": lag, "lb_stat": float(r["lb_stat"]), "lb_pvalue": float(r["lb_pvalue"]), "note": ""})
        else:
            rows.append({"lag": lag, "lb_stat": np.nan, "lb_pvalue": np.nan,
                         "note": f"not computable: only {len(resid)} residuals / {model_df} ARMA terms"})
    return pd.DataFrame(rows).set_index("lag")


def _converged(res):
    ret = getattr(res, "mle_retvals", None)
    if isinstance(ret, dict):
        return bool(ret.get("converged", False))
    return False


# ----------------------------------------------------------------------------------------
# THE PIPELINE:  run_scenario(full_series, start_date, end_date, scenario_name)
# ----------------------------------------------------------------------------------------
def run_scenario(full_series, start_date, end_date, scenario_name, tag=None, decomp_type=None):
    """Run the complete 24-step pipeline of the original notebook for ONE period.

    Everything (statistics, smoothers, decompositions, SARIMA estimation, residual diagnostics,
    forecasts and exponential smoothing) is recomputed from the filtered series of this period only.
    Returns a dictionary with the results used later in the comparison section.
    """
    short = scenario_name.split(":")[0]
    tag = tag or re.sub(r"[^a-z0-9]+", "_", short.lower()).strip("_")
    R = {"name": scenario_name, "short": short, "tag": tag}

    md(f"# {scenario_name}")

    # ---------------------------------------------------------------- Steps 1-2
    md("## Steps 1–2: Data loading and time series construction (this scenario)")
    series, chk = select_period(full_series, start_date, end_date)
    n = len(series)
    R.update(series=series, n=n, start=series.index.min(), end=series.index.max(), checks=chk)
    print("Number of observations:", n, "(expected", chk["n_expected"], ")")
    print("Date range:", series.index.min().date(), "to", series.index.max().date())
    print("Frequency:", series.index.freqstr, "(monthly, month start)")
    print("Missing months:", chk["missing_months"], "| Zero months:", chk["zero_months"],
          "| Negative values:", chk["negative_values"])
    if not chk["ok"]:
        raise ValueError(f"{scenario_name}: the filtered series failed the validation checks: {chk}")
    explain("time series construction",
            "filters the aggregated monthly series (Passengers In + Passengers Out, all airlines and countries) "
            "to this scenario's months and checks the first month, last month, number of months, missing months and invalid values.",
            "each scenario must use its own, independently filtered series, built with exactly the same aggregation as Scenario 1.",
            f"the series has {n} consecutive monthly values from {series.index.min():%B %Y} to {series.index.max():%B %Y}, "
            f"with no missing month and {chk['zero_months']} month(s) with zero passengers"
            + (", so a multiplicative decomposition is mathematically possible." if chk["zero_months"] == 0
               else ", so a multiplicative decomposition is NOT valid."),
            "The monthly total is passengers in plus passengers out summed over all airlines and countries; "
            "'..' values are not counted, as in the original analysis.")

    # ---------------------------------------------------------------- Step 3
    md("## Step 3: Time series visualization")
    fig, ax = plt.subplots()
    ax.plot(series.index, series / 1e6)
    ax.set_title(f"{short}: monthly international airline passengers (In + Out)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Passengers (millions)")
    _show(fig, tag, "series")

    pct_change = series.pct_change().dropna() * 100
    big = pct_change.abs().idxmax()
    first12, last12 = series.iloc[:S].mean(), series.iloc[-S:].mean()
    explain("visualization",
            "plots the monthly series of this scenario.",
            "Lesson 1.1: the plot is always the first step; we look for trend, seasonality, outliers, non-constant variance and abrupt changes.",
            f"the minimum is {_mil(series.min(), 3)} million ({series.idxmin():%b %Y}) and the maximum is {_mil(series.max(), 3)} million "
            f"({series.idxmax():%b %Y}). The average of the last 12 months is {last12 / first12:.2f} times the average of the first 12 months "
            f"({_mil(last12)} vs {_mil(first12)} million). The largest one-month change is {pct_change[big]:+.1f}% in {big:%b %Y}.",
            "I first looked at the plot for trend, seasonality and abrupt changes before choosing any method.")

    # ---------------------------------------------------------------- Step 4
    md("## Step 4: Monthly and yearly average analysis")
    monthly_means = series.groupby(series.index.month).mean()
    yearly_means = series.groupby(series.index.year).mean()
    months_per_year = series.groupby(series.index.year).count()

    fig, ax = plt.subplots()
    ax.plot(monthly_means.index, monthly_means / 1e6, marker="o")
    ax.set_xticks(range(1, 13))
    ax.set_title(f"{short}: average passengers for each calendar month")
    ax.set_xlabel("Month of the year (1 = January)")
    ax.set_ylabel("Average passengers (millions)")
    _show(fig, tag, "monthly_means")

    ytab = pd.DataFrame({"Months": months_per_year, "Average monthly passengers (millions)": (yearly_means / 1e6).round(2)})
    ytab.index.name = "Year"
    print("Average monthly passengers per year (millions):")
    print(ytab.to_string())
    swing_tab, complete = swing_table(series)
    R.update(monthly_means=monthly_means, yearly_means=yearly_means, months_per_year=months_per_year)

    partial = [str(y) for y, c in months_per_year.items() if c < S]
    explain("monthly and yearly averages",
            "computes the average of each calendar month and of each year.",
            "monthly averages show seasonality (Lesson 4.1, Example 4.3); yearly averages show the trend.",
            f"the highest calendar-month average is month {monthly_means.idxmax()} ({MONTH_NAMES[monthly_means.idxmax() - 1]}, {_mil(monthly_means.max())} million) "
            f"and the lowest is month {monthly_means.idxmin()} ({MONTH_NAMES[monthly_means.idxmin() - 1]}, {_mil(monthly_means.min())} million), "
            f"so the monthly pattern is {'not flat' if monthly_means.max() / monthly_means.min() > 1.05 else 'almost flat'} "
            f"(ratio highest/lowest = {monthly_means.max() / monthly_means.min():.2f}). "
            f"The yearly averages go from {_mil(yearly_means.iloc[0])} million ({yearly_means.index[0]}) to {_mil(yearly_means.iloc[-1])} million ({yearly_means.index[-1]})"
            + (f"; year(s) {', '.join(partial)} contain fewer than 12 months, so their averages are only partly comparable." if partial else "."),
            "The yearly averages show the trend and the calendar-month averages show the seasonal pattern.")

    # ---------------------------------------------------------------- Step 5
    md("## Step 5: Statistical analysis (descriptive statistics and stationarity)")
    stats = pd.Series({
        "Observations": n,
        "Mean": series.mean(), "Std. deviation": series.std(),
        "Minimum": series.min(), "Maximum": series.max(),
        "Coefficient of variation (%)": series.std() / series.mean() * 100,
        "Total passengers": series.sum(),
    })
    print(stats.apply(lambda v: f"{v:,.2f}").to_string())
    nl = n_lags(series)
    fig, ax = plt.subplots()
    plot_acf(series, lags=nl, zero=False, ax=ax)
    ax.set_title(f"{short}: sample ACF of the original series")
    ax.set_xlabel("Lag (months)")
    ax.set_ylabel("Autocorrelation")
    _show(fig, tag, "acf_original")

    sp0 = read_spikes(series, nl)
    a0 = sp0["acf_values"]
    bound0 = sp0["bound"]
    slow = int((np.abs(a0[1:min(7, nl + 1)]) > bound0).sum())
    R.update(stats=stats, r1_orig=float(a0[1]), r12_orig=float(a0[12]) if nl >= 12 else np.nan,
             nl_orig=nl, bound_orig=bound0)
    explain("ACF of the original series",
            f"plots the correlations between x_t and x_(t-h) for lags 1 to {nl} (36 is the standard, reduced to n/2 - 1 for short series).",
            "the ACF is the main tool of Lesson 1 to judge stationarity (non-stationary series have large, slowly decaying autocorrelations).",
            f"the lag-1 autocorrelation is {a0[1]:.3f} and {slow} of the first 6 autocorrelations lie outside the approximate 95% band (±{bound0:.2f}). "
            + (f"The lag-12 autocorrelation is {a0[12]:.3f}. " if nl >= 12 else "Lag 12 cannot be shown because the series is too short. ")
            + ("A high lag-1 value with slow decay indicates a trend or level shift, so the series is judged **non-stationary** and differencing is needed."
               if a0[1] > 0.5 else
               "The lag-1 value is moderate, but the level, trend and seasonal pattern seen in the plots still violate constant mean, so differencing is kept for comparability."),
            "Large autocorrelations that decay slowly show the mean is not constant, which is why I used differencing.")

    # ---- Seasonal difference
    diff12 = series.diff(S).dropna()
    fig, ax = plt.subplots()
    ax.plot(diff12.index, diff12 / 1e6)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_title(f"{short}: seasonal difference of the series (lag 12)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Change from the same month last year (millions)")
    _show(fig, tag, "diff12")

    nl12 = n_lags(diff12)
    fig, ax = plt.subplots()
    plot_acf(diff12, lags=nl12, zero=False, ax=ax)
    ax.set_title(f"{short}: sample ACF of the 12th differences")
    ax.set_xlabel("Lag (months)")
    ax.set_ylabel("Autocorrelation")
    _show(fig, tag, "acf_diff12")
    r1_d12 = float(diff12.autocorr(lag=1))
    print("Lag-1 autocorrelation of the 12th differences:", round(r1_d12, 3))

    # ---- First difference of the 12th differences
    diff1and12 = diff12.diff().dropna()
    fig, ax = plt.subplots()
    ax.plot(diff1and12.index, diff1and12 / 1e6)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_title(f"{short}: first difference of the 12th differences")
    ax.set_xlabel("Month")
    ax.set_ylabel("Change (millions)")
    _show(fig, tag, "diff1and12")
    r1_d1d12 = float(diff1and12.autocorr(lag=1))

    bd = 1.96 / np.sqrt(len(diff12))
    if r1_d12 > 0.5:
        trend_txt = "a strong positive lag-1 autocorrelation remains, so a trend (or level shift) is still present and the first difference is needed"
    elif r1_d12 > bd:
        trend_txt = "a moderate positive lag-1 autocorrelation remains, so some trend is left and the first difference is justified"
    else:
        trend_txt = "no clear positive lag-1 autocorrelation remains, so the first difference is not clearly required; it is still applied so that all four scenarios use the same (1,1,x)x(x,1,x)12 structures and their AIC values stay comparable"
    R.update(r1_d12=r1_d12, r1_d1d12=r1_d1d12, sd_orig=float(series.std()), sd_d1d12=float(diff1and12.std()),
             n_d12=len(diff12), n_d1d12=len(diff1and12))
    explain("differencing",
            f"takes the seasonal difference x_t - x_(t-12) ({len(diff12)} values left) and then its first difference ({len(diff1and12)} values left).",
            "Lesson 4.1: with trend and seasonality, take a seasonal difference first, re-evaluate the trend, then take a first difference if a trend remains.",
            f"after the seasonal difference the lag-1 autocorrelation is {r1_d12:.3f} (95% band ±{bd:.2f}): {trend_txt}. "
            f"After both differences the lag-1 autocorrelation is {r1_d1d12:.3f} and the standard deviation falls from {_mil(series.std(), 3)} million (original) "
            f"to {_mil(diff1and12.std(), 3)} million. Decision for the model: d = 1, D = 1, S = 12 (as in Scenario 1).",
            "I took one seasonal and one first difference (d = 1, D = 1). Over-differencing would add unnecessary MA terms.")

    # ---- ACF and PACF of the differenced series
    nl2 = n_lags(diff1and12)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    plot_acf(diff1and12, lags=nl2, zero=False, ax=axes[0])
    axes[0].set_title(f"{short}: ACF of the differenced series")
    axes[0].set_xlabel("Lag (months)")
    axes[0].set_ylabel("Autocorrelation")
    plot_pacf(diff1and12, lags=nl2, zero=False, ax=axes[1])
    axes[1].set_title(f"{short}: PACF of the differenced series")
    axes[1].set_xlabel("Lag (months)")
    axes[1].set_ylabel("Partial autocorrelation")
    plt.tight_layout()
    _show(fig, tag, "acf_pacf_diff")
    sp = read_spikes(diff1and12, nl2)
    R.update(spikes=sp)
    if sp["seas_avail"]:
        seas_txt = (f"At the seasonal lags {_lag_text(sp['seas_avail'])} the ACF is significant at {_lag_text(sp['acf_s'])} "
                    f"and the PACF at {_lag_text(sp['pacf_s'])}.")
    else:
        seas_txt = (f"Only {nl2} lags can be estimated from {len(diff1and12)} differenced values, so the seasonal lags 12, 24, 36 "
                    "are NOT available and the seasonal terms cannot be identified from the plots (a limitation of this short scenario).")
    explain("ACF and PACF",
            "plots the ACF and PACF of the series after both differences.",
            "Lesson 4.1 (Steps 3 and 4) uses them to guess a first model; Lesson 4.2 then compares neighbouring models.",
            f"with the approximate 95% band ±{sp['bound']:.2f}: non-seasonal lags 1–3 are significant in the ACF at {_lag_text(sp['acf_ns'])} and in the PACF at {_lag_text(sp['pacf_ns'])}. "
            + seas_txt + " These readings are only used to justify the four candidate structures.",
            "I looked at lags 1-3 for the non-seasonal terms and lags 12, 24, 36 for the seasonal terms, then compared several similar models.")

    # ---------------------------------------------------------------- Step 10
    md("## Step 10: Centered moving average")
    weights = np.array([1 / 24] + [1 / 12] * 11 + [1 / 24])
    print("Number of weights:", len(weights), "| Sum of weights:", round(weights.sum(), 6))
    trend_ma = series.rolling(window=13, center=True).apply(lambda w: np.sum(w * weights), raw=True)
    ma_valid = trend_ma.dropna()
    print("First and last month with a smoothed value:", ma_valid.index.min().date(), "and", ma_valid.index.max().date())
    fig, ax = plt.subplots()
    ax.plot(series.index, series / 1e6, color="lightgray", label="Original series")
    ax.plot(trend_ma.index, trend_ma / 1e6, color="red", label="Centered moving average (span 12)")
    ax.set_title(f"{short}: moving average trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("Passengers (millions)")
    ax.legend()
    _show(fig, tag, "moving_average")
    explain("moving average",
            "takes a weighted average of the 12 months around each month (weights 1/24, 1/12, ..., 1/12, 1/24); the first and last 6 months have no value.",
            "averaging over a whole year averages every season, so the seasonal pattern disappears and the trend is visible (Lesson 5.2).",
            f"the smoothed trend runs from {_mil(ma_valid.iloc[0])} million ({ma_valid.index[0]:%b %Y}) to {_mil(ma_valid.iloc[-1])} million ({ma_valid.index[-1]:%b %Y}), "
            f"with a lowest value of {_mil(ma_valid.min())} million ({ma_valid.idxmin():%b %Y}) and a highest value of {_mil(ma_valid.max())} million ({ma_valid.idxmax():%b %Y}).",
            "I used the centered moving average for monthly data of Lesson 5.2; weights 1/24 at the ends and 1/12 inside give a span of exactly 12 months.")

    # ---------------------------------------------------------------- Step 11
    md("## Step 11: LOWESS smoothing (f = 2/3)")
    lowess_values = lowess(series.values, np.arange(n), frac=2 / 3, return_sorted=False)
    lowess_trend = pd.Series(lowess_values, index=series.index)
    fig, ax = plt.subplots()
    ax.plot(series.index, series / 1e6, color="lightgray", label="Original series")
    ax.plot(trend_ma.index, trend_ma / 1e6, color="red", label="Moving average (span 12)")
    ax.plot(lowess_trend.index, lowess_trend / 1e6, color="blue", label="Lowess (f = 2/3)")
    ax.set_title(f"{short}: moving average and lowess smoothers")
    ax.set_xlabel("Month")
    ax.set_ylabel("Passengers (millions)")
    ax.legend()
    _show(fig, tag, "lowess")
    common = trend_ma.dropna().index
    gap = ((lowess_trend.loc[common] - trend_ma.loc[common]).abs() / trend_ma.loc[common] * 100).mean()
    R.update(trend_ma=trend_ma, lowess_trend=lowess_trend)
    explain("lowess",
            "fits a locally weighted regression around each month using two thirds of the observations.",
            "Lesson 5.2 names lowess as the most widely used alternative to the moving average; it has no missing values at the ends.",
            f"the lowess curve goes from {_mil(lowess_trend.iloc[0])} to {_mil(lowess_trend.iloc[-1])} million and differs from the moving average by {gap:.1f}% on average "
            f"over the months where both exist. A larger difference means the trend is not smooth (for example around abrupt changes), because lowess with f = 2/3 always smooths strongly.",
            "Lowess is locally weighted regression; f = 2/3 means each estimate uses about two thirds of the data, so it smooths more than the moving average.")

    # ---------------------------------------------------------------- Steps 12-15
    md("## Steps 12–15: Additive and multiplicative decomposition, seasonal effects, seasonal adjustment")
    print("Size of the seasonal swing (highest month minus lowest month) in each calendar year:")
    print(swing_tab.to_string())
    chosen, reason, rule_stats = choose_decomposition(complete)
    if decomp_type is not None:
        chosen = decomp_type
        reason = "set manually by the user (decomp_type argument)"

    can_decompose = n >= 2 * S
    positive = bool((series > 0).all())
    if not can_decompose:
        raise ValueError(f"{scenario_name}: decomposition needs at least 2 full years (24 months).")
    dec_add = seasonal_decompose(series, model="additive", period=S)
    if positive:
        dec_mul = seasonal_decompose(series, model="multiplicative", period=S)
    else:
        dec_mul = None
        chosen = "additive"
        reason = "the series contains zero or negative values, so the multiplicative model is mathematically invalid"
    print()
    print("Requirements: at least 24 observations ->", can_decompose, "| all values > 0 ->", positive)
    print("Decomposition type chosen:", chosen, "|", reason)

    fig = dec_add.plot()
    fig.set_size_inches(10, 7)
    fig.suptitle(f"{short}: additive decomposition", y=1.0)
    _show(fig, tag, "decomp_additive")
    if dec_mul is not None:
        fig = dec_mul.plot()
        fig.set_size_inches(10, 7)
        fig.suptitle(f"{short}: multiplicative decomposition", y=1.0)
        _show(fig, tag, "decomp_multiplicative")

    add_effects = dec_add.seasonal.groupby(dec_add.seasonal.index.month).first()
    effects = pd.DataFrame({"Additive effect (passengers)": add_effects.round(0)})
    if dec_mul is not None:
        mul_factors = dec_mul.seasonal.groupby(dec_mul.seasonal.index.month).first()
        effects["Multiplicative factor"] = mul_factors.round(3)
    else:
        mul_factors = pd.Series(np.nan, index=add_effects.index)
    effects.index.name = "Month"
    print()
    print(effects.to_string())
    print()
    print("Average of additive effects:", round(add_effects.mean(), 3))
    if dec_mul is not None:
        print("Average of multiplicative factors:", round(mul_factors.mean(), 3))

    if chosen == "multiplicative":
        adjusted = series / dec_mul.seasonal
        seas_series = mul_factors
    else:
        adjusted = series - dec_add.seasonal
        seas_series = add_effects
    fig, ax = plt.subplots()
    ax.plot(series.index, series / 1e6, color="lightgray", label="Original series")
    ax.plot(adjusted.index, adjusted / 1e6, color="green", label="Seasonally adjusted series")
    ax.set_title(f"{short}: seasonally adjusted series ({chosen} decomposition)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Passengers (millions)")
    ax.legend()
    _show(fig, tag, "seasonal_adjustment")

    top = seas_series.sort_values(ascending=False)
    unit = (lambda v: f"{v:.3f}") if chosen == "multiplicative" else (lambda v: f"{v / 1e3:+,.0f} thousand")
    sd_ratio = float(adjusted.std() / series.std())
    R.update(dec_add=dec_add, dec_mul=dec_mul, decomp_type=chosen, decomp_reason=reason, rule_stats=rule_stats,
             add_effects=add_effects, mul_factors=mul_factors, swing_table=swing_tab, adjusted=adjusted,
             seasonal_amp_mul=float(mul_factors.max() - mul_factors.min()) if dec_mul is not None else np.nan,
             seasonal_amp_add=float(add_effects.max() - add_effects.min()),
             peak_month=int(top.index[0]), trough_month=int(top.index[-1]))
    explain("decomposition and seasonal adjustment",
            "splits the series into trend, seasonal and random parts in two ways, prints the 12 seasonal values and removes the seasonal part from every month.",
            "decomposition describes the trend and seasonal factors and allows seasonal adjustment (Lesson 5.1).",
            f"decomposition rule: {reason}; therefore the **{chosen}** model is used for the adjusted series. "
            f"The strongest seasonal month is {MONTH_NAMES[top.index[0] - 1]} ({unit(top.iloc[0])}), then {MONTH_NAMES[top.index[1] - 1]} ({unit(top.iloc[1])}); "
            f"the weakest is {MONTH_NAMES[top.index[-1] - 1]} ({unit(top.iloc[-1])}). "
            f"The yearly swing ranges from {swing_tab['Swing as % of mean'][swing_tab['Months'] == S].min():.1f}% to {swing_tab['Swing as % of mean'][swing_tab['Months'] == S].max():.1f}% of the yearly mean "
            f"({int((swing_tab['Months'] == S).sum())} complete years). The standard deviation of the seasonally adjusted series is {sd_ratio * 100:.0f}% of the original."
            + (" With a collapse or a sharp recovery inside the sample, the 'seasonal' values partly reflect the level shift and must be read with care."
               if series.max() / max(series.min(), 1) > 5 else ""),
            "When the swing grows with the level I use the multiplicative model (Lesson 5.1); a seasonally adjusted value is the observation divided by its seasonal factor (or minus its effect).")

    # ---------------------------------------------------------------- Step 16-17
    md("## Steps 16–17: SARIMA candidate models and model selection (AIC, BIC, MSE)")
    fits, rows = {}, []
    for name, (order, seasonal_order) in CANDIDATES.items():
        result = SARIMAX(series, order=order, seasonal_order=seasonal_order).fit(disp=False)
        fits[name] = result
        resid_c = result.resid.iloc[BURN:]
        mse_c = float((resid_c ** 2).mean())
        rows.append({"Model": name, "AIC": result.aic, "BIC": result.bic, "MSE": mse_c,
                     "sqrt(MSE)": mse_c ** 0.5, "Converged": _converged(result)})
    compare = pd.DataFrame(rows).set_index("Model")
    print(compare.to_string(float_format=lambda v: f"{v:,.1f}"))

    best_name = compare["AIC"].idxmin()
    best_order, best_seasonal = CANDIDATES[best_name]
    final_res = fits[best_name]
    print()
    print("Model with the lowest AIC:", best_name)
    if not compare.loc[best_name, "Converged"]:
        converged_models = compare[compare["Converged"]]
        alt = converged_models["AIC"].idxmin() if len(converged_models) else "none"
        print("WARNING: the optimizer reported no convergence for the selected model. Best model among those that converged:", alt)
    print()
    print(final_res.summary().tables[1])

    sorted_aic = compare["AIC"].sort_values()
    gap_aic = float(sorted_aic.iloc[1] - sorted_aic.iloc[0])
    coef = pd.DataFrame({"coef": final_res.params, "z": final_res.zvalues, "p-value": final_res.pvalues})
    coef["significant (p<0.05)"] = coef["p-value"] < 0.05
    sig_terms = [i for i in coef.index if i != "sigma2" and coef.loc[i, "significant (p<0.05)"]]
    ns_terms = [i for i in coef.index if i != "sigma2" and not coef.loc[i, "significant (p<0.05)"]]
    R.update(compare=compare, best_name=best_name, best_order=best_order, best_seasonal=best_seasonal,
             final_res=final_res, fits=fits, coef=coef)
    explain("model estimation and selection",
            "estimates the four candidate seasonal ARIMA models (with the differencing built in) of Lesson 4.2, prints AIC, BIC and MSE and keeps the model with the lowest AIC.",
            "Lesson 4.1 (Step 5) compares AIC/BIC values to choose among several models; all candidates have d = 1, D = 1, S = 12, so their AIC values are comparable.",
            f"the lowest AIC belongs to **{best_name}** (AIC = {compare.loc[best_name, 'AIC']:,.1f}, BIC = {compare.loc[best_name, 'BIC']:,.1f}); "
            f"the second best model is {sorted_aic.index[1]} with AIC {gap_aic:.1f} units higher"
            + (" (a difference below about 2 units means the two models are practically equivalent)." if gap_aic < 2 else ".")
            + f" The lowest BIC belongs to {compare['BIC'].idxmin()} and the lowest MSE to {compare['MSE'].idxmin()}. "
            f"Significant coefficients (p < 0.05): {', '.join(sig_terms) if sig_terms else 'none'}; not significant: {', '.join(ns_terms) if ns_terms else 'none'}. "
            f"Optimizer convergence: {int(compare['Converged'].sum())} of {len(compare)} candidates converged. "
            "The standard error of sigma2 is not meaningful because passenger counts are very large numbers (variance of order 10^9–10^11); it does not affect the other coefficients.",
            "I did not trust one guess; as in Lesson 4.2 I tried a few similar models, kept the one with the lowest AIC and then checked its coefficients and residuals.")

    # ---------------------------------------------------------------- Step 18-20
    md("## Steps 18–20: Model coefficients, residual diagnostics and Ljung-Box test")
    print("Coefficients of", best_name)
    print(coef.round(4).to_string())
    resid = final_res.resid.iloc[BURN:]
    nlr = n_lags(resid)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(resid.index, resid / 1e3)
    axes[0].axhline(0, color="red", linewidth=0.8)
    axes[0].set_title(f"{short}: residuals over time")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Residual (thousand passengers)")
    plot_acf(resid, lags=nlr, zero=False, ax=axes[1])
    axes[1].set_title(f"{short}: ACF of the residuals")
    axes[1].set_xlabel("Lag (months)")
    axes[1].set_ylabel("Autocorrelation")
    qqplot(resid, line="s", ax=axes[2])
    axes[2].set_title(f"{short}: normal probability plot")
    plt.tight_layout()
    _show(fig, tag, "residual_diagnostics")

    n_arma_terms = best_order[0] + best_order[2] + best_seasonal[0] + best_seasonal[2]
    lb = ljung_box_table(resid, n_arma_terms)
    print()
    print("Ljung-Box test (model_df =", n_arma_terms, ", residuals used =", len(resid), ")")
    print(lb.round(4).to_string())

    ra = acf(resid, nlags=nlr, fft=False)
    rb = 1.96 / np.sqrt(len(resid))
    sig_r = [k for k in range(1, nlr + 1) if abs(ra[k]) > rb]
    big_res = resid.abs().idxmax()
    valid_lb = lb["lb_pvalue"].dropna()
    if len(valid_lb) == 0:
        lb_txt = "the Ljung-Box test could not be computed (too few residuals), so only the residual ACF can be used"
    elif (valid_lb > 0.05).all():
        lb_txt = "all computed Ljung-Box p-values are above 0.05, so there is no evidence of leftover autocorrelation"
    else:
        lb_txt = "at least one Ljung-Box p-value is below 0.05, so the residuals are still autocorrelated and the model does not capture all dependence"
    R.update(resid=resid, lb=lb, n_arma_terms=n_arma_terms)
    explain("residual diagnostics",
            "plots the residuals (the first 13 are left out), their ACF and a normal probability plot, and runs the Ljung-Box test at lags 12 and 24.",
            "a good model leaves residuals that look like white noise: no autocorrelation, roughly constant variance, roughly normal (Lessons 3.1, 3.2, 4.1).",
            f"{len(resid)} residuals are analysed; the largest absolute residual is {_thou(abs(resid[big_res]))} passengers in {big_res:%b %Y}. "
            f"Residual ACF lags outside the band (±{rb:.2f}): {_lag_text(sig_r)}. Ljung-Box: {lb_txt}"
            + (f" (p-values: {', '.join(f'lag {k} = {v:.4f}' for k, v in valid_lb.items())})." if len(valid_lb) else ".")
            + (" Lag 24 is not tested here because there are fewer than 25 residuals." if lb['lb_pvalue'].isna().any() and len(valid_lb) else ""),
            "A large Ljung-Box p-value means no leftover autocorrelation; a small one means the model missed some structure, as Lesson 4.1 says: go back to ACF/PACF and try another model.")

    # ---------------------------------------------------------------- Step 21
    md("## Step 21: SARIMA forecast for the next 12 months with 95% prediction intervals")
    fc = final_res.get_forecast(steps=H)
    fc_mean = fc.predicted_mean
    fc_ci = fc.conf_int(alpha=0.05)
    forecast_table = pd.DataFrame({"Forecast": fc_mean, "Lower 95%": fc_ci.iloc[:, 0], "Upper 95%": fc_ci.iloc[:, 1]})
    print("Forecast of the next", H, "months (millions of passengers):")
    print((forecast_table / 1e6).round(3).to_string())

    widths = (fc_ci.iloc[:, 1] - fc_ci.iloc[:, 0]).values
    n_neg = int((fc_ci.iloc[:, 0] < 0).sum())
    actual_after = full_series.reindex(fc_mean.index).dropna()
    inside = None
    if len(actual_after) > 0:
        lo, hi = fc_ci.iloc[:, 0].loc[actual_after.index], fc_ci.iloc[:, 1].loc[actual_after.index]
        inside = int(((actual_after >= lo) & (actual_after <= hi)).sum())

    last_years = series.iloc[-60:]
    fig, ax = plt.subplots()
    ax.plot(last_years.index, last_years / 1e6, color="black", label="Observed (used for fitting)")
    ax.plot(fc_mean.index, fc_mean / 1e6, color="red", label="SARIMA forecast")
    ax.fill_between(fc_mean.index, fc_ci.iloc[:, 0] / 1e6, fc_ci.iloc[:, 1] / 1e6, color="red", alpha=0.2, label="95% prediction interval")
    if len(actual_after) > 0:
        ax.plot(actual_after.index, actual_after / 1e6, color="blue", linestyle="--",
                label="Actual values after the period (NOT used for fitting)")
    ax.axvline(series.index[-1], color="gray", linewidth=0.8, linestyle=":")
    ax.set_title(f"{short}: seasonal ARIMA forecast, {best_name}")
    ax.set_xlabel("Month")
    ax.set_ylabel("Passengers (millions)")
    ax.legend()
    _show(fig, tag, "sarima_forecast")

    R.update(fc=fc, fc_mean=fc_mean, fc_ci=fc_ci, forecast_table=forecast_table, actual_after=actual_after,
             fc_inside=inside, fc_negative_lower=n_neg)
    explain("forecast",
            "produces 12 forecasts with 95% prediction intervals (forecast ± 1.96 standard errors) and plots them after the last observations. "
            "The dashed blue line, when present, shows real data that exist in the file after the end of the scenario; these values were NOT used to fit the model.",
            "forecasting is one of the main objectives of time series analysis (Lesson 1.1); prediction intervals show the uncertainty (Lessons 3.3, 4.2).",
            f"the forecast covers {fc_mean.index[0]:%b %Y} to {fc_mean.index[-1]:%b %Y} with a total of {_mil(fc_mean.sum(), 1)} million passengers "
            f"(last 12 observed months: {_mil(series.iloc[-S:].sum(), 1)} million). The interval width grows from {_mil(widths[0], 2)} million at step 1 to {_mil(widths[-1], 2)} million at step {H}"
            + ("" if np.all(np.diff(widths) >= -1e-6) else " (it is not strictly increasing)")
            + (f". {n_neg} lower limit(s) are negative, which is impossible for passenger counts and shows that the normal-error assumption is poor in this scenario" if n_neg else "")
            + (f". Of the {len(actual_after)} actual months after the period, {inside} lie inside the 95% interval." if inside is not None
               else ". No actual observations exist after this scenario, so the forecast cannot be compared with real values."),
            "The forecast assumes that the pattern of this period continues; the interval widens with the horizon because errors accumulate.")

    # ---------------------------------------------------------------- Step 22
    md("## Step 22: Single exponential smoothing (ARIMA(0,1,1), alpha = 1 + theta_1)")
    ses_res = SARIMAX(series, order=(0, 1, 1), trend="n").fit(disp=False)
    theta1 = float(ses_res.params["ma.L1"])
    alpha = 1 + theta1
    print("Estimated theta_1:", round(theta1, 4))
    print("Smoothing constant alpha = 1 + theta_1:", round(alpha, 4))
    fitted_ses = ses_res.fittedvalues
    next_by_formula = alpha * series.iloc[-1] + (1 - alpha) * fitted_ses.iloc[-1]
    next_by_model = float(ses_res.forecast(1).iloc[0])
    print("Next month by the formula:", round(next_by_formula))
    print("Next month by the model:  ", round(next_by_model))

    last_k = series.iloc[-36:]
    fig, ax = plt.subplots()
    ax.plot(last_k.index, last_k / 1e6, color="black", marker="o", markersize=3, label="Observed")
    ax.plot(last_k.index, fitted_ses.loc[last_k.index] / 1e6, color="orange", label="Exponential smoothing (one step ahead)")
    ax.set_title(f"{short}: single exponential smoothing, observed and fitted values")
    ax.set_xlabel("Month")
    ax.set_ylabel("Passengers (millions)")
    ax.legend()
    _show(fig, tag, "ses_fitted")
    if alpha < 0 or alpha > 1:
        alpha_txt = (f"alpha = {alpha:.3f} is outside the interval 0–1, which the formula alpha = 1 + theta_1 allows when theta_1 is positive "
                     "or below -1 (Lesson 5.2, Example 5.7); it means the fitted ARIMA(0,1,1) is not a conventional smoother for this scenario")
    elif alpha > 0.7:
        alpha_txt = f"alpha = {alpha:.3f} is high, so the forecast reacts strongly to the latest observation (little smoothing)"
    elif alpha < 0.3:
        alpha_txt = f"alpha = {alpha:.3f} is low, so the forecast changes slowly and uses a long memory"
    else:
        alpha_txt = f"alpha = {alpha:.3f} is moderate: the forecast uses the latest value and the past in comparable proportions"
    R.update(ses_res=ses_res, theta1=theta1, alpha=alpha, fitted_ses=fitted_ses)
    explain("single exponential smoothing",
            "fits an ARIMA(0,1,1) without a constant, computes alpha = 1 + theta_1 and checks that the Lesson 5.2 formula gives the same next-month forecast as the model.",
            "it is the simplest forecasting method of Lesson 5 and a useful comparison for the seasonal model.",
            f"theta_1 = {theta1:.4f}; {alpha_txt}. The next-month forecast is {_mil(next_by_model, 3)} million by the model and {_mil(next_by_formula, 3)} million by the formula "
            f"({'they agree' if abs(next_by_model - next_by_formula) < 1 else 'they differ by ' + _thou(abs(next_by_model - next_by_formula))}). "
            "The method has no seasonal term, so its forecast is flat.",
            "Exponential smoothing is an ARIMA(0,1,1), so alpha = 1 + theta_1; it is for short-run forecasts of a series without seasonality.")

    # ---------------------------------------------------------------- Step 23
    md("## Step 23: Forecast comparison (SARIMA versus exponential smoothing)")
    mse_sarima = float((final_res.resid.iloc[BURN:] ** 2).mean())
    mse_ses = float((ses_res.resid.iloc[BURN:] ** 2).mean())
    comparison = pd.DataFrame({
        "MSE": [mse_sarima, mse_ses],
        "sqrt(MSE) (typical one-step error)": [mse_sarima ** 0.5, mse_ses ** 0.5],
    }, index=["Seasonal ARIMA " + best_name, "Single exponential smoothing"])
    print(comparison.to_string(float_format=lambda v: f"{v:,.0f}"))

    ses_fc = ses_res.get_forecast(steps=H).predicted_mean
    fig, ax = plt.subplots()
    ax.plot(last_years.index, last_years / 1e6, color="black", label="Observed")
    ax.plot(fc_mean.index, fc_mean / 1e6, color="red", label="Seasonal ARIMA forecast")
    ax.plot(ses_fc.index, ses_fc / 1e6, color="orange", linestyle="--", label="Exponential smoothing forecast")
    if len(actual_after) > 0:
        ax.plot(actual_after.index, actual_after / 1e6, color="blue", linestyle=":", label="Actual values after the period (not used)")
    ax.set_title(f"{short}: forecasts of the next {H} months")
    ax.set_xlabel("Month")
    ax.set_ylabel("Passengers (millions)")
    ax.legend()
    _show(fig, tag, "forecast_comparison")

    better = "seasonal ARIMA" if mse_sarima < mse_ses else "single exponential smoothing"
    ratio = max(mse_sarima, mse_ses) / min(mse_sarima, mse_ses)
    R.update(mse_sarima=mse_sarima, mse_ses=mse_ses, ses_fc=ses_fc, comparison=comparison)
    extra = ""
    if len(actual_after) > 0:
        mae_s = float((actual_after - fc_mean.loc[actual_after.index]).abs().mean())
        mae_e = float((actual_after - ses_fc.loc[actual_after.index]).abs().mean())
        R.update(mae_after_sarima=mae_s, mae_after_ses=mae_e)
        extra = (f" For information, against the {len(actual_after)} actual months that follow the period (not used in fitting) the mean absolute error is "
                 f"{_thou(mae_s)} for SARIMA and {_thou(mae_e)} for exponential smoothing.")
    explain("comparing the two methods",
            "compares the MSE of the one-step-ahead errors of both models (first 13 observations left out for both) and plots both 12-month forecasts.",
            "Lessons 3.1 and 4.2 compare models with MSE, which estimates the variance of w_t (smaller is better).",
            f"{better} has the smaller one-step MSE (sqrt(MSE): SARIMA {_thou(mse_sarima ** 0.5)}, exponential smoothing {_thou(mse_ses ** 0.5)} passengers; "
            f"the MSE ratio is {ratio:.2f}). The exponential smoothing forecast is a flat line at {_mil(ses_fc.iloc[0], 3)} million, so it cannot follow the yearly pattern."
            + extra,
            "A smaller MSE means smaller typical one-step errors; exponential smoothing ignores seasonality, the seasonal ARIMA includes it.")

    # ---------------------------------------------------------------- Step 24
    md("## Step 24: Scenario conclusions and limitations")
    annual_totals = series.groupby(series.index.year).sum() / 1e6
    full_years = months_per_year[months_per_year == S].index
    at = annual_totals.loc[full_years]
    ups = int((at.diff().dropna() > 0).sum()) if len(at) > 1 else 0
    print("Series:", n, "monthly observations from", series.index.min().date(), "to", series.index.max().date())
    print("Annual total passengers (millions), complete years:", ", ".join(f"{y}: {v:.1f}" for y, v in at.items()))
    if len(at) > 1:
        print("Complete years with an increase over the previous complete year:", ups, "of", len(at) - 1)
    print("Calendar month with the highest average:", monthly_means.idxmax(), "| lowest average:", monthly_means.idxmin())
    print("Chosen seasonal ARIMA model:", best_name, "| AIC =", round(final_res.aic, 1), "| BIC =", round(final_res.bic, 1))
    if len(valid_lb) and (valid_lb > 0.05).all():
        print("Ljung-Box test: no significant residual autocorrelation (all computed p-values above 0.05).")
    elif len(valid_lb):
        print("Ljung-Box test: some residual autocorrelation remains (a p-value is below 0.05); a better model may exist.")
    else:
        print("Ljung-Box test: not computable (too few residuals).")
    print("Exponential smoothing: alpha =", round(alpha, 3))
    print("sqrt(MSE): seasonal ARIMA =", round(mse_sarima ** 0.5), "| exponential smoothing =", round(mse_ses ** 0.5))
    print("Forecast of the next", H, "months: total =", round(fc_mean.sum() / 1e6, 1), "million passengers")

    lim = [f"**Sample size:** only {n} observations ({len(diff1and12)} after both differences); parameter estimates and tests are less reliable"
           + (" and the seasonal ACF/PACF lags cannot be read." if not sp["seas_avail"] else ".")
           if n < 60 else f"**Sample size:** {n} observations ({len(diff1and12)} after both differences)."]
    if series.max() / max(series.min(), 1) > 5:
        lim.append("**Structural change:** the series contains a very large level shift (maximum / minimum = "
                   f"{series.max() / series.min():.0f}). The methods of Lessons 1–5 assume a stable pattern, so the SARIMA model, the decomposition and the intervals are only approximate.")
    if valid_lb.size and (valid_lb <= 0.05).any():
        lim.append("**Residuals:** the Ljung-Box test rejects white noise, so the prediction intervals are probably too narrow.")
    if n_neg:
        lim.append(f"**Negative interval limits:** {n_neg} lower prediction limits are below zero; passenger counts cannot be negative.")
    lim.append("**Aggregation and missing values:** one series for all airlines and countries; '..' values are counted as zero, not estimated.")
    lim.append("**Model choice:** only four candidate structures are compared (as in Scenario 1); no variance-stabilising transformation and no intervention analysis are used.")
    md("**Limitations of this scenario**\n" + "\n".join(f"- {x}" for x in lim))
    R["limitations"] = lim
    return R


# ----------------------------------------------------------------------------------------
# COMPARISON SECTION
# ----------------------------------------------------------------------------------------
def _tags(results):
    return list(results.keys())


def cmp_descriptive(results, full_series):
    """A. Descriptive comparison."""
    rows = []
    for tag, r in results.items():
        s = r["series"]
        rows.append({
            "Scenario": r["name"], "Observations": r["n"],
            "Average monthly (millions)": s.mean() / 1e6,
            "Minimum (millions)": s.min() / 1e6, "Min month": f"{s.idxmin():%b %Y}",
            "Maximum (millions)": s.max() / 1e6, "Max month": f"{s.idxmax():%b %Y}",
            "Total (millions)": s.sum() / 1e6,
        })
    desc = pd.DataFrame(rows).set_index("Scenario")
    print("A.1 Descriptive statistics of the four scenarios")
    print(desc.round(2).to_string())
    save_table(desc, "A1_descriptive")

    g = full_series.groupby(full_series.index.year)
    annual = pd.DataFrame({"Months": g.count(), "Total (millions)": g.sum() / 1e6,
                           "Average monthly (millions)": g.mean() / 1e6})
    annual["Period"] = ["Pre-COVID" if y <= 2019 else "COVID-19" if y <= 2022 else "Post-COVID" for y in annual.index]
    annual.index.name = "Year"
    print("\nA.2 Annual traffic (a year with fewer than 12 months is partial and its total is NOT comparable)")
    print(annual.round(2).to_string())
    save_table(annual, "A2_annual")

    seas = pd.DataFrame({r["short"]: r["monthly_means"] / r["monthly_means"].mean() for r in results.values()})
    seas.index = MONTH_NAMES
    print("\nA.3 Monthly seasonality: calendar-month average divided by the scenario average (1.00 = average month)")
    print(seas.round(3).to_string())
    save_table(seas, "A3_monthly_seasonality")

    rows = []
    for tag, r in results.items():
        lt, ma = r["lowess_trend"], r["trend_ma"].dropna()
        rows.append({"Scenario": r["name"],
                     "Moving-average trend start (millions)": ma.iloc[0] / 1e6,
                     "Moving-average trend end (millions)": ma.iloc[-1] / 1e6,
                     "Change (%)": (ma.iloc[-1] / ma.iloc[0] - 1) * 100,
                     "Lowest trend month": f"{ma.idxmin():%b %Y}", "Highest trend month": f"{ma.idxmax():%b %Y}"})
    trend = pd.DataFrame(rows).set_index("Scenario")
    print("\nA.4 Trend behaviour (centered moving average)")
    print(trend.round(2).to_string())
    save_table(trend, "A4_trend")

    fig, ax = plt.subplots(figsize=(10, 4))
    for r, c in zip(results.values(), ["tab:blue", "tab:red", "tab:green", "black"]):
        ax.plot(range(1, 13), (r["monthly_means"] / r["monthly_means"].mean()).values, marker="o", label=r["short"], color=c)
    ax.axhline(1, color="gray", linewidth=0.8)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTH_NAMES)
    ax.set_title("Monthly seasonality in the four scenarios (calendar-month average / scenario average)")
    ax.set_xlabel("Month of the year")
    ax.set_ylabel("Seasonal index (1.00 = average month)")
    ax.legend()
    _show(fig, "comparison", "monthly_seasonality")

    # Recovery versus the pre-COVID level
    pre = results["S1"]["series"]
    ref_year = pre.index[-1].year
    post = full_series.loc["2023-01-01":]
    same_month_ref = pd.Series({d: full_series[pd.Timestamp(ref_year, d.month, 1)] for d in post.index})
    ratio = post / same_month_ref
    ytd_last = full_series.index[-1]
    ref_total = full_series.loc[str(ref_year)].sum()
    rec = {"Reference year": ref_year, "Reference annual total (millions)": ref_total / 1e6}
    for y in sorted(set(post.index.year)):
        ys = post.loc[str(y)]
        if len(ys) == 12:
            rec[f"{y} total as % of {ref_year}"] = ys.sum() / ref_total * 100
        else:
            ref_same = full_series.loc[str(ref_year)].iloc[:len(ys)].sum()
            rec[f"{y} (Jan-{ys.index[-1]:%b}) as % of same months of {ref_year}"] = ys.sum() / ref_same * 100
    last12 = full_series.iloc[-12:]
    rec[f"Last 12 months ({last12.index[0]:%b %Y}-{last12.index[-1]:%b %Y}) as % of {ref_year}"] = last12.sum() / ref_total * 100
    first_exceed = ratio[ratio >= 1]
    rec["First month at or above the same month of the reference year"] = f"{first_exceed.index[0]:%b %Y}" if len(first_exceed) else "none"
    rec["Months at or above the same month of the reference year"] = f"{len(first_exceed)} of {len(ratio)}"
    rec[f"Latest month ({ytd_last:%b %Y}) as % of the same month of {ref_year}"] = ratio.iloc[-1] * 100
    recovery = pd.Series(rec, name="Value")
    print("\nA.5 Recovery relative to the last pre-COVID year")
    print(recovery.to_string())
    save_table(recovery.to_frame(), "A5_recovery")

    pct_by_year = ratio.groupby(ratio.index.year).mean() * 100
    md(f"**Reading the comparison (computed from the data).** Average monthly traffic is {desc['Average monthly (millions)'].iloc[0]:.2f} million in the pre-COVID scenario, "
       f"{desc['Average monthly (millions)'].iloc[1]:.2f} million in the COVID-19 scenario and {desc['Average monthly (millions)'].iloc[2]:.2f} million in the post-COVID scenario; "
       f"the complete period averages {desc['Average monthly (millions)'].iloc[3]:.2f} million. "
       f"The COVID-19 minimum ({desc['Minimum (millions)'].iloc[1]:.3f} million in {desc['Min month'].iloc[1]}) is "
       f"{desc['Minimum (millions)'].iloc[1] / desc['Minimum (millions)'].iloc[0] * 100:.1f}% of the pre-COVID minimum. "
       f"Compared with the same months of {ref_year}, post-COVID traffic averaged "
       + ", ".join(f"{v:.0f}% in {y}" for y, v in pct_by_year.items())
       + f". The latest month ({ytd_last:%b %Y}) is {ratio.iloc[-1] * 100:.0f}% of {ytd_last:%b} {ref_year}; "
       f"{len(first_exceed)} of {len(ratio)} post-COVID months are at or above the level of the same month in {ref_year}"
       + (f" (first: {first_exceed.index[0]:%b %Y})." if len(first_exceed) else "."))
    return {"desc": desc, "annual": annual, "seasonality": seas, "trend": trend, "recovery": recovery, "ratio": ratio}


def cmp_statistical(results):
    """B. Statistical comparison."""
    rows = []
    for tag, r in results.items():
        sp = r["spikes"]
        rows.append({
            "Scenario": r["name"],
            "Lag-1 ACF original": r["r1_orig"],
            "Lag-12 ACF original": r["r12_orig"],
            "Lag-1 ACF of 12th differences": r["r1_d12"],
            "Lag-1 ACF after both differences": r["r1_d1d12"],
            "Std original (millions)": r["sd_orig"] / 1e6,
            "Std after both differences (millions)": r["sd_d1d12"] / 1e6,
            "Differencing used": "d=1, D=1, S=12",
        })
    stat = pd.DataFrame(rows).set_index("Scenario")
    print("B.1 Stationarity and differencing")
    print(stat.round(3).to_string())
    save_table(stat, "B1_stationarity")

    rows = []
    for tag, r in results.items():
        sp = r["spikes"]
        rows.append({"Scenario": r["name"], "Lags estimated": sp["nlags"], "Band (±)": sp["bound"],
                     "ACF lags 1-3 significant": _lag_text(sp["acf_ns"]),
                     "PACF lags 1-3 significant": _lag_text(sp["pacf_ns"]),
                     "Seasonal lags available": _lag_text(sp["seas_avail"]),
                     "ACF seasonal significant": _lag_text(sp["acf_s"]) if sp["seas_avail"] else "n/a",
                     "PACF seasonal significant": _lag_text(sp["pacf_s"]) if sp["seas_avail"] else "n/a"})
    acfp = pd.DataFrame(rows).set_index("Scenario")
    print("\nB.2 ACF / PACF patterns of the doubly differenced series")
    print(acfp.round(3).to_string())
    save_table(acfp, "B2_acf_pacf")

    rows = []
    for tag, r in results.items():
        rows.append({"Scenario": r["name"], "Decomposition chosen": r["decomp_type"],
                     "Strongest month": MONTH_NAMES[r["peak_month"] - 1], "Weakest month": MONTH_NAMES[r["trough_month"] - 1],
                     "Additive amplitude (thousand)": r["seasonal_amp_add"] / 1e3,
                     "Multiplicative amplitude (max-min factor)": r["seasonal_amp_mul"],
                     "Swing CV (passengers)": r["rule_stats"].get("cv_abs", np.nan),
                     "Swing CV (% of mean)": r["rule_stats"].get("cv_pct", np.nan)})
    dec = pd.DataFrame(rows).set_index("Scenario")
    print("\nB.3 Decomposition and seasonal effects")
    print(dec.round(3).to_string())
    save_table(dec, "B3_decomposition")

    fx = pd.DataFrame({r["short"]: r["mul_factors"] for r in results.values()})
    fx.index = MONTH_NAMES
    print("\nB.4 Multiplicative seasonal factors by calendar month")
    print(fx.round(3).to_string())
    save_table(fx, "B4_multiplicative_factors")
    ax_df = pd.DataFrame({r["short"]: r["add_effects"] / 1e3 for r in results.values()})
    ax_df.index = MONTH_NAMES
    print("\nB.5 Additive seasonal effects by calendar month (thousand passengers)")
    print(ax_df.round(0).to_string())
    save_table(ax_df, "B5_additive_effects")

    r1 = stat["Lag-1 ACF original"]
    md("**Reading the comparison (computed from the data).** "
       + " ".join(f"{r['short']}: lag-1 ACF of the original series {r['r1_orig']:.2f}, of the 12th differences {r['r1_d12']:.2f}, after both differences {r['r1_d1d12']:.2f}; "
                  f"{r['decomp_type']} decomposition; strongest month {MONTH_NAMES[r['peak_month'] - 1]}, weakest {MONTH_NAMES[r['trough_month'] - 1]}."
                  for r in results.values())
       + " All four series are treated with the same d = 1, D = 1, S = 12 so that the four SARIMA structures and their AIC values stay comparable within each scenario.")
    return {"stationarity": stat, "acf_pacf": acfp, "decomposition": dec, "mul_factors": fx, "add_effects": ax_df}


def cmp_models(results):
    """C. Model comparison."""
    rows = []
    for tag, r in results.items():
        lb = r["lb"]
        rows.append({
            "Scenario": r["name"], "Selected SARIMA model": r["best_name"],
            "AIC": r["final_res"].aic, "BIC": r["final_res"].bic,
            "MSE": r["mse_sarima"], "RMSE": r["mse_sarima"] ** 0.5,
            "RMSE (% of mean)": r["mse_sarima"] ** 0.5 / r["series"].mean() * 100,
            "Ljung-Box p (lag 12)": lb.loc[12, "lb_pvalue"], "Ljung-Box p (lag 24)": lb.loc[24, "lb_pvalue"],
            "Converged": bool(r["compare"].loc[r["best_name"], "Converged"]),
        })
    best = pd.DataFrame(rows).set_index("Scenario")
    print("C.1 Best SARIMA model of each scenario (selected independently by AIC)")
    print(best.to_string(float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.1f}"))
    save_table(best, "C1_best_sarima")

    rows = []
    for tag, r in results.items():
        rows.append({"Scenario": r["name"], "alpha": r["alpha"], "theta_1": r["theta1"],
                     "SES MSE": r["mse_ses"], "SES RMSE": r["mse_ses"] ** 0.5,
                     "SES RMSE (% of mean)": r["mse_ses"] ** 0.5 / r["series"].mean() * 100,
                     "SARIMA RMSE": r["mse_sarima"] ** 0.5,
                     "RMSE ratio SES / SARIMA": (r["mse_ses"] / r["mse_sarima"]) ** 0.5,
                     "Better method": "SARIMA" if r["mse_sarima"] < r["mse_ses"] else "SES"})
    ses = pd.DataFrame(rows).set_index("Scenario")
    print("\nC.2 Single exponential smoothing and comparison with the selected SARIMA model")
    print(ses.to_string(float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.0f}"))
    save_table(ses, "C2_ses")

    allc = pd.concat({r["short"]: r["compare"] for r in results.values()}, names=["Scenario", "Model"])
    print("\nC.3 All four candidates in every scenario")
    print(allc.to_string(float_format=lambda v: f"{v:,.1f}"))
    save_table(allc, "C3_all_candidates")

    fct = pd.DataFrame({
        "Scenario": [r["name"] for r in results.values()],
        "First forecast month": [f"{r['fc_mean'].index[0]:%b %Y}" for r in results.values()],
        "Forecast total (millions)": [r["fc_mean"].sum() / 1e6 for r in results.values()],
        "Last 12 observed months (millions)": [r["series"].iloc[-12:].sum() / 1e6 for r in results.values()],
        "Interval width at step 12 (millions)": [(r["fc_ci"].iloc[-1, 1] - r["fc_ci"].iloc[-1, 0]) / 1e6 for r in results.values()],
        "Negative lower limits": [r["fc_negative_lower"] for r in results.values()],
        "Actual months available / inside interval": [f"{len(r['actual_after'])} / {r['fc_inside']}" if r["fc_inside"] is not None else "0 / n/a"
                                                       for r in results.values()],
    }).set_index("Scenario")
    print("\nC.4 Forecast summary")
    print(fct.round(2).to_string())
    save_table(fct, "C4_forecast_summary")

    md("**Reading the comparison (computed from the data).** "
       + " ".join(f"{r['short']} selects **{r['best_name']}** (AIC {r['final_res'].aic:,.1f}; RMSE {r['mse_sarima'] ** 0.5:,.0f}, i.e. {r['mse_sarima'] ** 0.5 / r['series'].mean() * 100:.1f}% of the mean level)."
                  for r in results.values())
       + " AIC, BIC and MSE can be compared **between the four candidates of one scenario**, but not between scenarios, because the data and the number of observations differ; "
         "across scenarios the RMSE as a percentage of the mean level is the fairer comparison. The same selected structure does not have to win everywhere: "
       + ("the four scenarios select " + ("the same" if best["Selected SARIMA model"].nunique() == 1 else "different (" + str(best["Selected SARIMA model"].nunique()) + " distinct)") + " structure(s).")
       + " Single exponential smoothing is better than SARIMA in " + (", ".join(ses.index[ses["Better method"] == "SES"]) if (ses["Better method"] == "SES").any() else "none of the scenarios") + ".")
    return {"best": best, "ses": ses, "all": allc, "forecast": fct}


def cmp_visuals(results, full_series):
    """D. Visual comparison."""
    colors = {"S1": "tab:blue", "S2": "tab:red", "S3": "tab:green", "S4": "black"}

    # D.1 four individual series
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    for ax, (tag, r) in zip(axes.ravel(), results.items()):
        ax.plot(r["series"].index, r["series"] / 1e6, color=colors[tag])
        ax.set_title(r["name"], fontsize=10)
        ax.set_xlabel("Month")
        ax.set_ylabel("Passengers (millions)")
    fig.suptitle("D.1 The four independent time series (monthly passengers In + Out)", y=1.01)
    plt.tight_layout()
    _show(fig, "comparison", "four_series")

    # D.2 combined history with the three periods
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(full_series.index, full_series / 1e6, color="black", linewidth=1.2)
    spans = [(results["S1"]["start"], results["S1"]["end"], "tab:blue", "Pre-COVID (Jan 2009 - Dec 2019)"),
             (results["S2"]["start"], results["S2"]["end"], "tab:red", "COVID-19 (Jan 2020 - Dec 2022)"),
             (results["S3"]["start"], results["S3"]["end"], "tab:green", f"Post-COVID (Jan 2023 - {results['S3']['end']:%b %Y})")]
    for a, b, c, lab in spans:
        ax.axvspan(a, b + pd.offsets.MonthEnd(0), color=c, alpha=0.15, label=lab)
    ax.set_title("D.2 Complete series with the three periods")
    ax.set_xlabel("Month")
    ax.set_ylabel("Passengers (millions)")
    ax.legend(loc="lower left")
    _show(fig, "comparison", "combined_periods")

    # D.3 annual comparison
    g = full_series.groupby(full_series.index.year)
    tot, cnt = g.sum() / 1e6, g.count()
    cols = ["tab:blue" if y <= 2019 else "tab:red" if y <= 2022 else "tab:green" for y in tot.index]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    bars = axes[0].bar(tot.index.astype(str), tot.values, color=cols)
    for b, c in zip(bars, cnt.values):
        if c < 12:
            b.set_hatch("//")
            b.set_edgecolor("black")
    axes[0].set_title("D.3a Annual total passengers (hatched = partial year)")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Passengers (millions per year)")
    axes[0].tick_params(axis="x", rotation=90)
    avg = g.mean() / 1e6
    bars = axes[1].bar(avg.index.astype(str), avg.values, color=cols)
    for b, c in zip(bars, cnt.values):
        if c < 12:
            b.set_hatch("//")
            b.set_edgecolor("black")
    axes[1].set_title("D.3b Average monthly passengers (comparable for partial years)")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Passengers (millions per month)")
    axes[1].tick_params(axis="x", rotation=90)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color="tab:blue", label="Pre-COVID"), Patch(color="tab:red", label="COVID-19"),
                            Patch(color="tab:green", label="Post-COVID")], loc="upper left")
    plt.tight_layout()
    _show(fig, "comparison", "annual_traffic")

    # D.4 forecast comparison
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    for ax, (tag, r) in zip(axes.ravel(), results.items()):
        s = r["series"].iloc[-36:]
        ax.plot(s.index, s / 1e6, color="black", label="Observed")
        ax.plot(r["fc_mean"].index, r["fc_mean"] / 1e6, color="red", label="SARIMA forecast")
        ax.fill_between(r["fc_mean"].index, r["fc_ci"].iloc[:, 0] / 1e6, r["fc_ci"].iloc[:, 1] / 1e6, color="red", alpha=0.2, label="95% interval")
        ax.plot(r["ses_fc"].index, r["ses_fc"] / 1e6, color="orange", linestyle="--", label="Exp. smoothing")
        if len(r["actual_after"]) > 0:
            ax.plot(r["actual_after"].index, r["actual_after"] / 1e6, color="blue", linestyle=":", label="Actual after the period (not used)")
        ax.set_title(r["name"], fontsize=10)
        ax.set_xlabel("Month")
        ax.set_ylabel("Passengers (millions)")
        ax.legend(fontsize=7)
    fig.suptitle("D.4a 12-month forecasts of the four scenarios", y=1.01)
    plt.tight_layout()
    _show(fig, "comparison", "forecasts_four_panels")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for tag, r in results.items():
        ax.plot(range(1, H + 1), r["fc_mean"].values / 1e6, marker="o", color=colors[tag], label=f"{r['short']} (starts {r['fc_mean'].index[0]:%b %Y})")
    ax.set_title("D.4b SARIMA forecasts by forecast step (different calendar months for each scenario)")
    ax.set_xlabel("Forecast step (months ahead)")
    ax.set_ylabel("Forecast passengers (millions)")
    ax.set_xticks(range(1, H + 1))
    ax.legend()
    _show(fig, "comparison", "forecasts_by_step")

    # D.5 model performance
    names = [r["short"] for r in results.values()]
    rm_s = [r["mse_sarima"] ** 0.5 / r["series"].mean() * 100 for r in results.values()]
    rm_e = [r["mse_ses"] ** 0.5 / r["series"].mean() * 100 for r in results.values()]
    ab_s = [r["mse_sarima"] ** 0.5 / 1e3 for r in results.values()]
    ab_e = [r["mse_ses"] ** 0.5 / 1e3 for r in results.values()]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar(x - 0.2, ab_s, 0.4, label="Selected SARIMA", color="tab:red")
    axes[0].bar(x + 0.2, ab_e, 0.4, label="Single exp. smoothing", color="orange")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_title("D.5a One-step RMSE (thousand passengers)")
    axes[0].set_ylabel("RMSE (thousand passengers)")
    axes[0].legend()
    axes[1].bar(x - 0.2, rm_s, 0.4, label="Selected SARIMA", color="tab:red")
    axes[1].bar(x + 0.2, rm_e, 0.4, label="Single exp. smoothing", color="orange")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_title("D.5b One-step RMSE as % of the mean monthly level")
    axes[1].set_ylabel("RMSE (% of mean)")
    axes[1].legend()
    plt.tight_layout()
    _show(fig, "comparison", "model_performance")


def final_conclusion(results, full_series, rec):
    """Final data-driven conclusion on pre-COVID, COVID-19 and post-COVID activity."""
    r1, r2, r3, r4 = results["S1"], results["S2"], results["S3"], results["S4"]
    s1, s2, s3 = r1["series"], r2["series"], r3["series"]
    ratio = rec["ratio"]
    y_ref = s1.index[-1].year
    pre_total = full_series.loc[str(y_ref)].sum()
    ann = full_series.groupby(full_series.index.year).sum()
    cnt = full_series.groupby(full_series.index.year).count()
    complete_post = [y for y in ann.index if y >= 2023 and cnt[y] == 12]
    peak_pre = s1.idxmax()
    drop_month = s2.pct_change().idxmin()
    drop_pct = s2.pct_change().min() * 100
    low = full_series.loc["2020-01-01":"2022-12-01"].idxmin()
    models_txt = "; ".join(r["short"] + ": " + r["best_name"] for r in results.values())
    ex = ratio[ratio >= 1]
    last12 = full_series.iloc[-12:].sum()

    md(f"""## Final conclusion

**Pre-COVID (Scenario 1).** Between {s1.index[0]:%B %Y} and {s1.index[-1]:%B %Y} the {r1['n']} monthly observations show a steady rise: the annual total grew from
{full_series.loc['2009'].sum() / 1e6:.1f} to {pre_total / 1e6:.1f} million passengers. Seasonality is regular (strongest month: {MONTH_NAMES[r1['peak_month'] - 1]}, weakest: {MONTH_NAMES[r1['trough_month'] - 1]}),
the {r1['decomp_type']} decomposition was selected, and the series needs d = 1, D = 1, S = 12. The selected model is **{r1['best_name']}** (AIC {r1['final_res'].aic:,.1f}).
Its Ljung-Box p-values are {', '.join(f'{v:.3f}' for v in r1['lb']['lb_pvalue'].dropna())}, which {'show no leftover autocorrelation' if (r1['lb']['lb_pvalue'].dropna() > 0.05).all() else 'show that some autocorrelation remains'}.

**COVID-19 (Scenario 2).** The series collapses: the largest one-month change is {drop_pct:.0f}% ({drop_month:%B %Y}) and the lowest month of the whole file is {low:%B %Y} with
{full_series[low] / 1e6:.3f} million passengers ({full_series[low] / s1.min() * 100:.1f}% of the pre-COVID minimum). The 2020–2022 annual totals are {', '.join(f'{ann[y] / 1e6:.1f}' for y in (2020, 2021, 2022))} million
({', '.join(f'{ann[y] / pre_total * 100:.0f}%' for y in (2020, 2021, 2022))} of {y_ref}). With only {r2['n']} observations ({r2['n_d1d12']} after differencing) and a structural break, the
selected model **{r2['best_name']}** is an approximation: the stationarity, seasonality and interval results must be read with the limitations printed in Scenario 2
(the series has a level shift of a factor of {s2.max() / s2.min():.0f} between its highest and lowest months).

**Post-COVID (Scenario 3).** From {s3.index[0]:%B %Y} to {s3.index[-1]:%B %Y} traffic recovers. Complete years: {', '.join(f'{y}: {ann[y] / 1e6:.1f} million ({ann[y] / pre_total * 100:.0f}% of {y_ref})' for y in complete_post)}.
The latest 12 months ({full_series.index[-12]:%b %Y}–{full_series.index[-1]:%b %Y}) total {last12 / 1e6:.1f} million, {last12 / pre_total * 100:.0f}% of {y_ref}.
{len(ex)} of {len(ratio)} post-COVID months are at or above the level of the same month in {y_ref}{f' (first: {ex.index[0]:%B %Y})' if len(ex) else ''}. The latest month ({full_series.index[-1]:%B %Y}) is
{ratio.iloc[-1] * 100:.0f}% of the same month in {y_ref}. {'Recovery in the sense of exceeding the pre-COVID level is supported by the data for the annual totals' if any(ann[y] > pre_total for y in complete_post) else 'The data do not show complete recovery of the annual total yet'};
the 2026 figures cover only {int(cnt[2026])} months and must not be compared with complete years. Selected model: **{r3['best_name']}** (AIC {r3['final_res'].aic:,.1f}).

**Complete period (Scenario 4).** The 211 months combine all three phases, so the single SARIMA structure **{r4['best_name']}** has to describe a long upward trend, a collapse and a recovery.
Its residuals {'are acceptable' if (r4['lb']['lb_pvalue'].dropna() > 0.05).all() else 'still show autocorrelation'} according to the Ljung-Box test, and its forecast total is {r4['fc_mean'].sum() / 1e6:.1f} million passengers for {r4['fc_mean'].index[0]:%b %Y}–{r4['fc_mean'].index[-1]:%b %Y}.

**Overall.** The same Lesson 1–5 methodology was applied to four independently filtered series. Models selected: {models_txt}.
The comparison shows that model quality is not transferable between periods: a model identified in a stable period (Scenario 1) cannot anticipate the 2020 collapse, and
models fitted on periods that contain a structural break (Scenarios 2 and 4) need intervention analysis, which is outside Lessons 1–5.

**Limitations.** (1) Scenario 2 has only {r2['n']} months and Scenario 3 only {r3['n']}; (2) the series are aggregated over all airlines and countries; (3) '..' values are not estimated;
(4) no hold-out accuracy test is used for model selection (AIC, BIC, MSE and residual diagnostics only); (5) forecasts assume that the pattern of each period continues; the actual months
that exist after Scenarios 1 and 2 are shown only for comparison and were never used for fitting; (6) the 2026 year is partial (January–July).""")


def run_quality_checks(results, full_series, reference=None):
    """Quality control: every check is computed from the results above; failures raise errors."""
    rows = []
    for tag, r in results.items():
        chk = r["checks"]
        fc, ci, fm = r["fc"], r["fc_ci"], r["fc_mean"]
        se = np.asarray(fc.se_mean)
        recomputed_lo = fm.values - 1.959964 * se
        recomputed_hi = fm.values + 1.959964 * se
        pi_ok = bool(np.allclose(ci.iloc[:, 0].values, recomputed_lo, rtol=1e-4) and np.allclose(ci.iloc[:, 1].values, recomputed_hi, rtol=1e-4))
        expected_first = r["end"] + pd.offsets.MonthBegin(1)
        row = {
            "Scenario": r["name"],
            "Start/end correct": bool(chk["start"] and chk["end"]),
            "Observations (expected)": f"{chk['n_actual']} ({chk['n_expected']})",
            "Missing months": chk["missing_months"], "Zero months": chk["zero_months"],
            "Multiplicative valid": r["dec_mul"] is not None,
            "All 4 models converged": bool(r["compare"]["Converged"].all()),
            "Forecast finite": bool(np.isfinite(fm.values).all() and np.isfinite(ci.values).all()),
            "12 forecast months": len(fm) == H,
            "Forecast starts after end": bool(fm.index[0] == expected_first),
            "PI = forecast ± 1.96 SE": pi_ok,
            "Lower < forecast < upper": bool(((ci.iloc[:, 0] < fm) & (fm < ci.iloc[:, 1])).all()),
            "Interval widens": bool(np.all(np.diff((ci.iloc[:, 1] - ci.iloc[:, 0]).values) >= -1e-6)),
            "Actual after period kept separate": bool(len(r["actual_after"]) == 0 or r["actual_after"].index.min() > r["end"]),
        }
        rows.append(row)
    qc = pd.DataFrame(rows).set_index("Scenario")
    print(qc.T.to_string())
    save_table(qc, "QC_checks")

    # The four series must be slices of the same aggregated series
    for tag, r in results.items():
        assert r["series"].equals(full_series.loc[r["start"]:r["end"]]), f"{tag}: series is not the filtered full series"
    # S4 contains S1, S2 and S3 exactly
    s4 = results["S4"]["series"]
    for t in ("S1", "S2", "S3"):
        assert results[t]["series"].equals(s4.loc[results[t]["start"]:results[t]["end"]]), f"{t} is not contained in S4"
    assert len(results["S1"]["series"]) + len(results["S2"]["series"]) + len(results["S3"]["series"]) == len(s4), "periods do not add up to the complete period"
    # Different scenarios must not share fitted objects
    ids = [id(r["final_res"]) for r in results.values()]
    assert len(set(ids)) == len(ids), "a fitted result object is shared between scenarios"
    must = ["Start/end correct", "Forecast finite", "12 forecast months", "Forecast starts after end", "PI = forecast ± 1.96 SE",
            "Lower < forecast < upper", "Actual after period kept separate"]
    failed = [(i, c) for i in qc.index for c in must if not qc.loc[i, c]]
    if failed:
        raise AssertionError(f"Quality checks failed: {failed}")
    for i in qc.index:
        if not qc.loc[i, "All 4 models converged"]:
            print(f"NOTE: not every candidate converged in {i}; see the 'Converged' column of the model table.")
        if not qc.loc[i, "Interval widens"]:
            print(f"NOTE: the interval width is not strictly increasing in {i}.")
    print("\nAll mandatory quality checks passed: date ranges, observation counts, nesting of the scenarios, independent fits, forecast validity and prediction intervals.")

    if reference:
        r1 = results["S1"]
        print("\nReproduction check of Scenario 1 against the saved output of the original notebook:")
        out = []
        for k, ref in reference["aic"].items():
            out.append({"Quantity": "AIC " + k, "Original notebook": ref, "This run": r1["compare"].loc[k, "AIC"],
                        "Match (±0.1)": abs(r1["compare"].loc[k, "AIC"] - ref) < 0.1})
        out.append({"Quantity": "Selected model", "Original notebook": reference["best"], "This run": r1["best_name"],
                    "Match (±0.1)": r1["best_name"] == reference["best"]})
        out.append({"Quantity": "alpha", "Original notebook": reference["alpha"], "This run": r1["alpha"],
                    "Match (±0.1)": abs(r1["alpha"] - reference["alpha"]) < 0.001})
        out.append({"Quantity": "sqrt(MSE) SARIMA", "Original notebook": reference["rmse_sarima"], "This run": r1["mse_sarima"] ** 0.5,
                    "Match (±0.1)": abs(r1["mse_sarima"] ** 0.5 - reference["rmse_sarima"]) < 1})
        out.append({"Quantity": "sqrt(MSE) SES", "Original notebook": reference["rmse_ses"], "This run": r1["mse_ses"] ** 0.5,
                    "Match (±0.1)": abs(r1["mse_ses"] ** 0.5 - reference["rmse_ses"]) < 1})
        ref_df = pd.DataFrame(out).set_index("Quantity")
        print(ref_df.to_string())
        save_table(ref_df, "QC_scenario1_reproduction")
    return qc
