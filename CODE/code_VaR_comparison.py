import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import seaborn as sns
import math
from dataclasses import dataclass
from typing import Dict
from scipy.stats import chi2  # for Kupiec/Christoffersen LR tests
import re
import os
import networkx as nx
import helper as h
import helperOutlierGlitch as hog
import helperStandardization as hstd
from CAViaRModel import CAViaRModel
from GarchEVTModel import GarchEVTModel
import TailGrangerTester as tgt
from networkx.algorithms.community import greedy_modularity_communities
from matplotlib.colors import Normalize

@dataclass
class VarResult:
    name: str
    var: pd.DataFrame      # VaR time series (per column)
    hits: pd.DataFrame     # 1 if tail event (exceedance), else 0
    coverage: pd.DataFrame # observed hit rate per series
    backtests: pd.DataFrame  # Kupiec/Independence/Conditional-Coverage p-values


def _align_like(df_like: pd.DataFrame, df_template: pd.DataFrame, dtype=None) -> pd.DataFrame:
    x = df_like.reindex(index=df_template.index, columns=df_template.columns)
    return x.astype(dtype) if dtype is not None else x


def _lr_uc(h: np.ndarray, alpha: float) -> float:
    T = len(h); x = int(h.sum())
    if x == 0 or x == T:
        return np.inf  # edge case → p≈0
    pi_hat = x / T
    L0 = (1 - alpha) ** (T - x) * (alpha ** x)
    L1 = (1 - pi_hat) ** (T - x) * (pi_hat ** x)
    return -2.0 * np.log(L0 / L1)


def _lr_ind(h: np.ndarray) -> float:
    # Counts of transitions in the hit (0/1) sequence
    h0, h1 = h[:-1], h[1:]
    n00 = np.sum((h0 == 0) & (h1 == 0))
    n01 = np.sum((h0 == 0) & (h1 == 1))
    n10 = np.sum((h0 == 1) & (h1 == 0))
    n11 = np.sum((h0 == 1) & (h1 == 1))
    if (n00 + n01) == 0 or (n10 + n11) == 0:
        return np.inf  # degenerate
    p01 = n01 / (n00 + n01)
    p11 = n11 / (n10 + n11)
    pi  = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    L0 = ((1 - pi) ** (n00 + n10)) * (pi ** (n01 + n11))
    L1 = ((1 - p01) ** n00) * (p01 ** n01) * ((1 - p11) ** n10) * (p11 ** n11)
    return -2.0 * np.log(L0 / L1)


def backtests_from_hits(hits_df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    rows = []
    for col in hits_df.columns:
        h = hits_df[col].dropna().astype(int).values
        if len(h) < 20:
            rows.append(dict(Series=col, coverage=np.nan, p_uc=np.nan, p_ind=np.nan, p_cc=np.nan))
            continue
        lr_uc = _lr_uc(h, alpha)
        lr_ind = _lr_ind(h)
        lr_cc = lr_uc + lr_ind
        rows.append(dict(
            Series=col,
            coverage=h.mean(),
            p_uc=1 - chi2.cdf(lr_uc, df=1),
            p_ind=1 - chi2.cdf(lr_ind, df=1),
            p_cc=1 - chi2.cdf(lr_cc,  df=2),
        ))
    return pd.DataFrame(rows).set_index("Series").sort_values(by=["p_cc", "p_uc"])


def historical_var(
    X: pd.DataFrame,
    alpha: float,
    tail: str = "left",
    window: int = 756,
    min_periods: int = 252
) -> VarResult:
    """
    Rolling Historical Simulation VaR:
    VaR_t = empirical quantile of past 'window' obs (shifted by 1 to avoid look-ahead).
    - tail='left'  → q=alpha  (losses/neg returns)
    - tail='right' → q=1-alpha (right tail)
    """
    assert tail in {"left", "right"}
    q = alpha if tail == "left" else 1 - alpha
    # Rolling quantile per series, then shift(1) to use only information available at t-1
    VaR = (
        X.rolling(window=window, min_periods=min_periods).quantile(q)
        .shift(1)
    )
    # Hits: realized exceeds VaR in the specified tail
    if tail == "left":
        Hits = (X <= VaR).astype("Int8")
    else:
        Hits = (X >= VaR).astype("Int8")

    cov = Hits.mean().to_frame("coverage")
    bt = backtests_from_hits(Hits, alpha)
    return VarResult(name="HS", var=VaR, hits=Hits, coverage=cov, backtests=bt)


def pairwise_hit_comparison(hits_a: pd.DataFrame, hits_b: pd.DataFrame, name_a: str, name_b: str) -> pd.DataFrame:
    A = hits_a.fillna(0).astype(int); B = hits_b.fillna(0).astype(int)
    both  = ((A == 1) & (B == 1)).sum(axis=0)
    union = ((A == 1) | (B == 1)).sum(axis=0).replace(0, np.nan)
    a_only = ((A == 1) & (B == 0)).sum(axis=0)
    b_only = ((A == 0) & (B == 1)).sum(axis=0)
    agree = (A == B).sum(axis=0) / A.shape[0]

    out = pd.DataFrame({
        "overlap": both,
        "union": union,
        "jaccard": both / union,
        f"{name_a}_only": a_only,
        f"{name_b}_only": b_only,
        "agreement_rate": agree
    })
    return out.sort_values(by="jaccard", ascending=False)


def plot_var_overlay(series: pd.Series, vars_dict: Dict[str, pd.Series], hits_dict: Dict[str, pd.Series], title: str):
    """Quick overlay plot for a single series name."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(series.index, series.values, lw=0.9, label="Realized")
    for name, v in vars_dict.items():
        ax.plot(v.index, v.values, lw=1.0, label=f"VaR {name}")
    # Mark exceedances for the first method (just to visualize)
    first_name = next(iter(hits_dict))
    hit_idx = hits_dict[first_name].astype(bool)
    ax.scatter(series.index[hit_idx], series.values[hit_idx], s=12, marker="x", label=f"Hits ({first_name})")
    ax.set_title(title); ax.legend(ncol=3, fontsize=8, frameon=False)
    ax.grid(True, alpha=0.3)
    return fig

plots_flag = True       # Set to False to skip showing plots
daily_returns = False   # If False -> 2-day returns 
                        # If True  -> daily returns
var_method = 'CAVIAR'  # 'GARCH-EVT' or 'CAVIAR'

# ------------------------- LOAD DATA -------------------------
# Load the data (market prices and par swap rates)
path_data = '/Users/matteotorba/Library/CloudStorage/OneDrive-PolitecnicodiMilano/0_THESIS/Market Data with UGRM Code.ts 1.xlsx'
df = pd.read_excel(path_data, sheet_name='TS', index_col=0, parse_dates=True)

# Quick data overview
print(df.info())
print(df.describe())
print(df.head())

# Determine global start and end dates of data
data_start_date = df.first_valid_index()
data_end_date = df.last_valid_index()
data_end_recent = df.apply(lambda col: col.last_valid_index())
print(f"Data start date (first non-NaN row): {data_start_date}")
print(f"Data end date (last non-NaN row across all series): {data_end_date}")
print(f"Most recent data point for each series:\n{data_end_recent}")

###############################################################################
# 1. DATA CLEANING AND PREPARATION
###############################################################################

# Index hygiene: sort index chronologically and drop duplicate dates
df = df.sort_index()
df = df[~df.index.duplicated(keep='first')]

# Select only data from 2018-01-01 onwards (focus on most recent 6+ years)
df = df.loc['2018-01-01':]

# Split into equity prices and rates (assumed first 36 columns are equities, rest are par swap rates)
equity_raw = df.iloc[:, :36].copy()
rates_raw  = df.iloc[:, 36:].copy()

# Convert all data to numeric, coerce bad strings to NaN
equity = equity_raw.apply(pd.to_numeric, errors='coerce').astype('float64')
rates  = rates_raw.apply(pd.to_numeric, errors='coerce').astype('float64')

# Unify rate series across benchmark transitions (e.g. EONIA -> €STR):
transitions = {
    "EUR1YONS": {
        "old": "EUR1YONS",          # Euro overnight old reference
        "new": "EUR1YONSTER=ICAP",  # Euro short-term rate new reference
        "date": "2019-10-03",       # switch to €STR from Oct 2019
        "offset": 0.00085           # 8.5 bps = 0.085% upward adjustment to align €STR with EONIA
    },
    "EUR2YONS": {
        "old": "EUR2YONS",          # Euro overnight old reference
        "new": "EUR2YONSTER=ICAP",  # Euro short-term rate new reference
        "date": "2019-10-03",       # switch to €STR from Oct 2019
        "offset": 0.00085           # 8.5 bps = 0.085% upward adjustment to align €STR with EONIA
    },
    "EUR5YONS": {
        "old": "EUR5YONS",          # Euro overnight old reference
        "new": "EUR5YONSTER=ICAP",  # Euro short-term rate new reference
        "date": "2019-10-03",       # switch to €STR from Oct 2019
        "offset": 0.00085           # 8.5 bps = 0.085% upward adjustment to align €STR with EONIA
    },
    "EUR10ONS": {
        "old": "EUR10ONS",          # Euro overnight old reference
        "new": "EUR10ONSTER=ICAP",  # Euro short-term rate new reference
        "date": "2019-10-03",       # switch to €STR from Oct 2019
        "offset": 0.00085           # 8.5 bps = 0.085% upward adjustment to align €STR with EONIA
    },
    "EUR30ONS": {
        "old": "EUR30ONS",          # Euro overnight old reference
        "new": "EUR30ONSTER=ICAP",  # Euro short-term rate new reference
        "date": "2019-10-03",       # switch to €STR from Oct 2019
        "offset": 0.00085           # 8.5 bps = 0.085% upward adjustment to align €STR with EONIA
    },
    # Additional mappings can be added for other currencies/tenors:
    # "USD_3M": {"old": "USD_LIBOR_3M", "new": "SOFR_TERM_3M", "date": "2023-07-01", "offset": 0.0026161},
    # "GBP_ON": {"old": "GBP_LIBOR_ON", "new": "SONIA", "date": "2022-01-01", "offset": -0.000024},
    # "GBP_3M": {"old": "GBP_LIBOR_3M", "new": "SONIA_3M", "date": "2022-01-01", "offset": 0.001193},
    # ...etc...
}
# Apply the unification
rates = h.unify_rate_series(rates, transitions)

# Identify any equity columns with non-numeric entries (now NaNs)
non_numeric_counts = equity.isna().sum()
print("Equity columns with coerced NaNs:\n", non_numeric_counts[non_numeric_counts > 0])

# Drop very sparse columns (<70% coverage)
min_obs_equity = int(0.70 * len(equity))
min_obs_rates  = int(0.70 * len(rates))
good_equity_cols = equity.columns[equity.notna().sum() >= min_obs_equity]
good_rates_cols  = rates.columns[rates.notna().sum() >= min_obs_rates]
if len(good_equity_cols) < equity.shape[1]:
    dropped_eq = sorted(list(set(equity.columns) - set(good_equity_cols)))
    print(f"Dropping sparse equity columns (coverage <70%): {dropped_eq}")
if len(good_rates_cols) < rates.shape[1]:
    dropped_rt = sorted(list(set(rates.columns) - set(good_rates_cols)))
    print(f"Dropping sparse rates columns (coverage <70%): {dropped_rt}")
equity = equity[good_equity_cols]
rates  = rates[good_rates_cols]

# Ensure no non-positive equity prices (log-returns undefined for <=0)
bad_price_mask = (equity <= 0)
if bad_price_mask.any().any():
    n_bad = int(bad_price_mask.sum().sum())
    print(f"Warning: found {n_bad} non-positive equity prices; setting them to NaN.")
    equity = equity.where(~bad_price_mask)

# Compute daily/2-day log-returns for equities, and changes in rates (in basis points)
if daily_returns == True:
    # Daily log-returns and daily rate changes
    returns = np.log(equity).diff()
    par_swap_delta_bp = rates.diff() * 1e4  # convert rate changes to basis points  
else:
    # 2-day log returns (overlapping)
    ret2_all = np.log(equity).diff(2)

    # choose non-overlapping rows:
    # offset = 0  -> keep rows 2,4,6,...  == pairs (0→1), (2→3), ...
    # offset = 1  -> keep rows 3,5,7,...  == pairs (1→2), (3→4), ...
    offset = 0
    returns = ret2_all.iloc[2+offset :: 2].dropna(how="all")

    # For rates (level changes in bp)
    d2_all = rates.diff(2) * 1e4
    par_swap_delta_bp = d2_all.iloc[2+offset :: 2].dropna(how="all")

# Drop any days with no data (all NaN after differencing)
returns = returns.dropna(how='all')
par_swap_delta_bp = par_swap_delta_bp.dropna(how='all')

# Confirm data types
assert returns.dtypes.eq('float64').all(), "Non-float64 dtype in returns"
assert par_swap_delta_bp.dtypes.eq('float64').all(), "Non-float64 dtype in par_swap_delta_bp"

# Inspect processed returns and rate changes
print(returns.info())
print(par_swap_delta_bp.info())
print("Returns summary:\n", returns.describe())
print("Par swap delta (bp) summary:\n", par_swap_delta_bp.describe())
print("Sample of equity prices:\n", equity.head())
print("Sample of rate levels:\n", rates.head())
print("Sample of log-returns:\n", returns.head())
print("Sample of rate changes (bp):\n", par_swap_delta_bp.head())

# Count NA values per column in returns and rates
print("NA count in returns:\n", returns.isna().sum())
print("NA count in par_swap_delta_bp:\n", par_swap_delta_bp.isna().sum())

# Plots of returns and rates
# ------------------------------ 1.1 RETURNS PLOTS ------------------------------
def plot_series_grid(df_in, title, max_cols=6, figsize=(15, 15), q=(0.01, 0.99)):
    """Plot each column of df_in in a grid of subplots."""
    n = df_in.shape[1]
    if n == 0:
        return None
    ncols = min(max_cols, n)
    nrows = math.ceil(n / ncols)
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    axs = np.array(axs).reshape(-1)
    for i, col in enumerate(df_in.columns):
        ax = axs[i]
        s = df_in[col].dropna()
        ax.plot(df_in.index, df_in[col], lw=0.8)
        ax.set_title(str(col), fontsize=9)
        if len(s) > 5:
            qlo, qhi = s.quantile([q[0], q[1]])
            if np.isfinite(qlo) and np.isfinite(qhi) and qhi > qlo:
                ax.set_ylim(qlo, qhi)
    for j in range(i+1, len(axs)):
        axs[j].axis('off')
    fig.suptitle(title, y=1.02, fontsize=12)
    fig.tight_layout()
    return fig

# Plot individual asset daily log-returns
plot_series_grid(returns, title='Daily Log Returns (per asset)', max_cols=6, figsize=(16, 14))

# Plot cumulative performance (exp(cumsum(logret)) = wealth index)
fig2, ax2 = plt.subplots(figsize=(12, 6))
wealth_index = np.exp(returns.cumsum())
wealth_index.plot(ax=ax2, lw=1.0)
ax2.set_title('Cumulative Wealth (starting at 1)')
ax2.set_xlabel('Date')
ax2.set_ylabel('Index Value')
ax2.legend(title='Assets', fontsize=8, ncol=3, frameon=False)

# Correlation heatmap of daily returns
corr_matrix = returns.corr()
fig3, ax3 = plt.subplots(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', ax=ax3)
ax3.set_title('Correlation Matrix of Asset Log Returns')

# ------------------------------ 1.2 PAR SWAP Δ (BP) PLOTS ------------------------------
# Plot each rate delta series
plot_series_grid(par_swap_delta_bp, title='Daily Par Swap Δ (bp) per series', max_cols=8, figsize=(18, 12))

# Plot cumulative change in par swap rates since start (in bp) - consider the first non-NaN date
first_valid_date = rates.first_valid_index()
if first_valid_date is not None:
    fig5, ax5 = plt.subplots(figsize=(12, 6))
    (rates - rates.loc[first_valid_date]).mul(1e4).plot(ax=ax5, lw=1.0)
    ax5.set_title('Par Swap Levels: Change Since Start (bp)')
    ax5.set_xlabel('Date')
    ax5.set_ylabel('Change (bp)')
ax5.legend(title='Par Swaps', fontsize=7, ncol=3, frameon=False)

# Correlation heatmap of rate changes
corr_matrix_swaps = par_swap_delta_bp.corr()
fig6, ax6 = plt.subplots(figsize=(12, 10))
sns.heatmap(corr_matrix_swaps, annot=False, cmap='coolwarm', ax=ax6)
ax6.set_title('Correlation Matrix of Par Swap Δ (bp)')


###############################################################################
# 2. OUTLIER FLAGGING AND OPTIONAL CLEANING
###############################################################################

flag_clean = False              # If True, apply cleaning to outliers (e.g., winsorize or nullify)
cleaning_method = 'winsorize'   # 'winsorize' or 'nullify'

# Flag outliers in returns
ret_flags = hog.flag_outliers(
    returns, series_type='returns',
    mad_z_thr=12.0, k_sigma_thr=10.0, sigma_window=60, hard_cap_abs=1.2
)
ret_report = hog.glitch_report(ret_flags, top_n=10)
# (Optionally visualize flagged points)
# if len(ret_report)>0: hog.plot_flagged_points(returns, ret_flags, ret_report.index[0], window=10)

# Clean returns if flag_clean True
if flag_clean and cleaning_method == 'winsorize':
    returns_clean = hog.apply_winsorization(returns, flags=ret_flags, lower_q=0.001, upper_q=0.999)
elif flag_clean and cleaning_method == 'nullify':
    returns_clean = hog.nullify_flagged(returns, ret_flags)
else:
    returns_clean = returns

# Flag outliers in rate deltas
swap_flags = hog.flag_outliers(
    par_swap_delta_bp, series_type='rates',
    mad_z_thr=12.0, k_sigma_thr=10.0, sigma_window=60, hard_cap_bp=300.0
)
swap_report = hog.glitch_report(swap_flags, top_n=10)
# (Optional visualization)
# if len(swap_report)>0: hog.plot_flagged_points(par_swap_delta_bp, swap_flags, swap_report.index[0], window=10)

# Clean rate deltas if flag_clean True
if flag_clean and cleaning_method == 'winsorize':
    par_swap_delta_bp_clean = hog.apply_winsorization(par_swap_delta_bp, flags=swap_flags, lower_q=0.001, upper_q=0.999)
elif flag_clean and cleaning_method == 'nullify':
    par_swap_delta_bp_clean = hog.nullify_flagged(par_swap_delta_bp, swap_flags)
else:
    par_swap_delta_bp_clean = par_swap_delta_bp

# From here, use returns_clean and par_swap_delta_bp_clean for further analysis
returns = returns_clean
par_swap_delta_bp = par_swap_delta_bp_clean

###############################################################################
# 3. (Optional) STANDARDIZATION 
###############################################################################
flag_standardize = False                # If True, apply standardization to returns and rate deltas
standardization_approach = 'classic'    # 'classic', 'robust', or 'rolling'

if flag_standardize and standardization_approach in {'classic','robust'}:
    returns, ret_params = hstd.standardize_df(returns, robust=(standardization_approach=='robust'), ddof=1)
    par_swap_delta_bp, rate_params = hstd.standardize_df(par_swap_delta_bp, robust=(standardization_approach=='robust'), ddof=1)
    print("Standardized returns sample:\n", returns.head())
elif flag_standardize and standardization_approach == 'rolling':
    returns = hstd.rolling_standardize_df(returns, window=252, min_periods=60)
    par_swap_delta_bp = hstd.rolling_standardize_df(par_swap_delta_bp, window=252, min_periods=60)
else:
    returns = returns
    par_swap_delta_bp = par_swap_delta_bp


###############################################################################
# 4. VALUE-AT-RISK MODELING - run ALL methods side-by-side
###############################################################################

ALPHA = 0.10  # tail probability (e.g., 10%)

# --- Configure your two advanced models, identical to your previous settings ---
caviar_eq = CAViaRModel(alpha=ALPHA, spec="AS", maxiter=5000, random_starts=5, seed=42,
                        enforce_as_signs=False, ewma_halflife=None, loss_weights=None,
                        calibrate_intercept=False, use_rolling=True, window=756, refit_interval="monthly")
caviar_rt = CAViaRModel(alpha=ALPHA, spec="AS", maxiter=5000, random_starts=5, seed=42,
                        enforce_as_signs=False, ewma_halflife=None, loss_weights=None,
                        calibrate_intercept=False, use_rolling=True, window=756, refit_interval="monthly")

gevt_eq = GarchEVTModel(alpha=ALPHA, use_rolling=True, window=756, refit_freq="M")
gevt_rt = GarchEVTModel(alpha=ALPHA, use_rolling=True, window=756, refit_freq="M")

# --- Compute VaR for all three approaches (Equities=left tail; Rates=right tail) ---
# CAViaR
_res_eq_cav = caviar_eq.compute_var(returns, tail="left",  use_rolling=True, window=756, refit_interval="monthly")
_res_rt_cav = caviar_rt.compute_var(par_swap_delta_bp, tail="right", use_rolling=True, window=756, refit_interval="monthly")
_res_rt_cav_neg = caviar_rt.compute_var(par_swap_delta_bp, tail="left", use_rolling=True, window=756, refit_interval="monthly")

# GARCH-EVT
_res_eq_gevt = gevt_eq.compute_var(returns, tail="left")
_res_rt_gevt = gevt_rt.compute_var(par_swap_delta_bp, tail="right")
_res_rt_gevt_neg = gevt_rt.compute_var(par_swap_delta_bp, tail="left")

# Historical Simulation (classical)
_res_eq_hs   = historical_var(returns, alpha=ALPHA, tail="left",  window=756, min_periods=252)
_res_rt_hs   = historical_var(par_swap_delta_bp, alpha=ALPHA, tail="right", window=756, min_periods=252)
_res_rt_hs_neg   = historical_var(par_swap_delta_bp, alpha=ALPHA, tail="left", window=756, min_periods=252)

# Plot/Save var report for CAViaR
for col in returns.columns:
    caviar_eq.plot_var_report(returns[col], _res_eq_cav.var[col], _res_eq_cav.hits[col], alpha=caviar_eq.alpha, title=f' Equities - {col}', tail='left', savepath=os.path.join('OUTPUT','VarReports_new',f'Equity_VaR_Report_{col}.png')
                             )
for col in par_swap_delta_bp.columns:
    caviar_rt.plot_var_report(par_swap_delta_bp[col], _res_rt_cav.var[col], _res_rt_cav.hits[col], alpha=caviar_rt.alpha, title=f' Rates - {col}', tail='right', savepath=os.path.join('OUTPUT','VarReports',f'Rate_VaR_Report_{col}.png')
                             )
for col in par_swap_delta_bp.columns:
    caviar_rt.plot_var_report(par_swap_delta_bp[col], _res_rt_cav_neg.var[col], _res_rt_cav_neg.hits[col], alpha=caviar_rt.alpha, title=f' Rates (Negative Tail) - {col}', tail='left', savepath=os.path.join('OUTPUT','VarReports',f'Rate_NegativeTail_VaR_Report_{col}.png')
                             )

# --- Wrap everything to the same structure (VarResult) for comparability ---
def _wrap(res_obj, name: str, X: pd.DataFrame) -> VarResult:
    V = res_obj.var if isinstance(res_obj.var, pd.DataFrame) else res_obj.var.to_frame()
    H = res_obj.hits if isinstance(res_obj.hits, pd.DataFrame) else res_obj.hits.to_frame()
    V = _align_like(V, X, dtype=float)
    H = _align_like(H, X, dtype="Int8")
    cov = H.mean().to_frame("coverage")
    bt  = backtests_from_hits(H, alpha=ALPHA)  # uniform backtests for all methods
    return VarResult(name=name, var=V, hits=H, coverage=cov, backtests=bt)

res_eq: Dict[str, VarResult] = {
    "CAVIAR": _wrap(_res_eq_cav, "CAVIAR", returns),
    "GARCH-EVT": _wrap(_res_eq_gevt, "GARCH-EVT", returns),
    "HS": _res_eq_hs,  # already VarResult
}
res_rt: Dict[str, VarResult] = {
    "CAVIAR": _wrap(_res_rt_cav, "CAVIAR", par_swap_delta_bp),
    "GARCH-EVT": _wrap(_res_rt_gevt, "GARCH-EVT", par_swap_delta_bp),
    "HS": _res_rt_hs,
}

res_rt_neg: Dict[str, VarResult] = {
    "CAVIAR": _wrap(_res_rt_cav_neg, "CAVIAR", par_swap_delta_bp),
    "GARCH-EVT": _wrap(_res_rt_gevt_neg, "GARCH-EVT", par_swap_delta_bp),
    "HS": _res_rt_hs_neg,
}

# Quick peek
print("=== VaR snapshots (equities) ===")
for k,v in res_eq.items(): print(k, v.var.tail(2))
print("=== VaR snapshots (rates) ===")
for k,v in res_rt.items(): print(k, v.var.tail(2))
print("=== VaR snapshots (rates - negative tail) ===")
for k,v in res_rt_neg.items(): print(k, v.var.tail(2))


###############################################################################
# 5. TAIL EVENTS ("HITS"), BACKTESTS & CROSS-MODEL COMPARISONS
###############################################################################

def summarize_backtests(all_res: Dict[str, VarResult], label: str):
    print(f"\n=== {label}: Backtests (sorted by p_cc) ===")
    for name, r in all_res.items():
        print(f"\n-- {name} --")
        print(r.backtests.head(10))
        fails = r.backtests[(r.backtests["p_ind"] < ALPHA) | (r.backtests["p_cc"] < ALPHA)]
        print(f"Series failing independence or conditional coverage at {ALPHA:.0%}: {fails.shape[0]}")
        if not fails.empty:
            print(fails[["coverage","p_uc","p_ind","p_cc"]].head(15))

summarize_backtests(res_eq, "Equities")
summarize_backtests(res_rt, "Rates")
summarize_backtests(res_rt_neg, "Rates (negative tail)")

# # -------- Pairwise hit overlap / disagreement (per series) --------
import matplotlib.pyplot as plt
from typing import Dict, Tuple

def compare_block(res_block: Dict[str, VarResult], label: str, cmap: str = "Blues"):
    """
    Compare VaR hit sequences across methods and plot heatmaps
    for Jaccard and Agreement matrices.

    Args:
        res_block: dict with entries {"CAVIAR", "GARCH-EVT", "HS"} each of type VarResult
        label: name of the dataset (e.g., "Equities", "Rates")
        cmap: matplotlib colormap name (default = "Blues")
    """
    # Extract results
    A, B, C = res_block["CAVIAR"], res_block["GARCH-EVT"], res_block["HS"]

    # Pairwise hit comparisons
    cmp_cav_gevt = pairwise_hit_comparison(A.hits, B.hits, "CAVIAR", "GARCH-EVT")
    cmp_cav_hs   = pairwise_hit_comparison(A.hits, C.hits, "CAVIAR", "HS")
    cmp_gevt_hs  = pairwise_hit_comparison(B.hits, C.hits, "GARCH-EVT", "HS")

    print(f"\n=== {label}: Pairwise hit overlap (top by Jaccard) ===")
    print("\nCAVIAR vs GARCH-EVT:\n", cmp_cav_gevt.head(10))
    print("\nCAVIAR vs HS:\n", cmp_cav_hs.head(10))
    print("\nGARCH-EVT vs HS:\n", cmp_gevt_hs.head(10))

    # Aggregate metrics across all series
    def agg(cmp_df) -> Tuple[float, float]:
        w = cmp_df[["overlap", "union"]].sum()
        j = (w["overlap"] / w["union"]) if w["union"] > 0 else np.nan
        a = cmp_df["agreement_rate"].mean()
        return float(j), float(a)

    pairs = {
        ("CAVIAR", "GARCH-EVT"): agg(cmp_cav_gevt),
        ("CAVIAR", "HS")       : agg(cmp_cav_hs),
        ("GARCH-EVT", "HS")    : agg(cmp_gevt_hs),
    }

    print(f"\n{label} - Overall Jaccard/Agreement:")
    for (m1, m2), (jv, av) in pairs.items():
        print(f"  {m1} vs {m2}: J={jv:.3f}, agreement={av:.3f}")

    # ---- Build symmetric matrices ----
    methods = ["CAVIAR", "GARCH-EVT", "HS"]
    m = len(methods)
    jaccard_mat   = np.ones((m, m))
    agreement_mat = np.ones((m, m))
    idx = {name: k for k, name in enumerate(methods)}

    for (m1, m2), (jv, av) in pairs.items():
        i, j = idx[m1], idx[m2]
        jaccard_mat[i, j] = jaccard_mat[j, i] = jv
        agreement_mat[i, j] = agreement_mat[j, i] = av

    # ---- Plot helper ----
    def plot_heatmap(matrix, title):
        fig, ax = plt.subplots()
        im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect='equal')

        # Labels
        ax.set_xticks(range(m)); ax.set_xticklabels(methods)
        ax.set_yticks(range(m)); ax.set_yticklabels(methods)
        ax.set_title(f"{label} - {title}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Value")

        # Annotate cells
        for i in range(m):
            for j in range(m):
                
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white")

        fig.tight_layout()
        plt.show()

    # ---- Plot both matrices ----
    plot_heatmap(jaccard_mat,   "Jaccard Index (Exceedance Overlap)")
    plot_heatmap(agreement_mat, "Agreement Rate (Hit Consistency)")

# Run comparison and plots
compare_block(res_eq, "Equities", cmap='Blues')
compare_block(res_rt, "Rates", cmap='Blues')
compare_block(res_rt_neg, "Rates (negative tail)", cmap='Blues')


# -------- Triple overlaps (dates flagged by ALL methods) --------
def triple_overlap_dates(res_block: Dict[str, VarResult]) -> pd.Series:
    Z = [r.hits.fillna(0).astype(int) for r in res_block.values()]
    Zall = (Z[0] & Z[1] & Z[2]).astype(bool)
    # Sum across columns → how many series triply flagged per date
    return Zall.sum(axis=1).sort_values(ascending=False)

print("\nTop 'systemic' tail days (equities) flagged by ALL three methods:")
print(triple_overlap_dates(res_eq).head(10))
print("\nTop 'systemic' tail days (rates) flagged by ALL three methods:")
print(triple_overlap_dates(res_rt).head(10))
print("\nTop 'systemic' tail days (rates - negative tail) flagged by ALL three methods:")
print(triple_overlap_dates(res_rt_neg).head(10))

# Compute the average coverage of each of the three methods for rates and equities
avg_coverage_eq = pd.concat([r.coverage for r in res_eq.values()], axis=1).mean(axis=0)
avg_coverage_rt = pd.concat([r.coverage for r in res_rt.values()], axis=1).mean(axis=0)
avg_coverage_rt_neg = pd.concat([r.coverage for r in res_rt_neg.values()], axis=1).mean(axis=0)
# Rename rows
methods = ["CAVIAR", "GARCH-EVT", "HS"]
avg_coverage_eq.index = [f"Equities - {name}" for name in methods]
avg_coverage_rt.index = [f"Rates - {name}" for name in methods]
avg_coverage_rt_neg.index = [f"Rates (negative tail) - {name}" for name in methods]
print("\nAverage coverage across methods (equities):")
print(avg_coverage_eq)
print("\nAverage coverage across methods (rates):")
print(avg_coverage_rt)
print("\nAverage coverage across methods (rates - negative tail):")
print(avg_coverage_rt_neg)

# # Create two matrices to represent the Jaccard and the agreement between the methods
# jaccard_matrix = pd.DataFrame(index=methods, columns=methods)
# agreement_matrix = pd.DataFrame(index=methods, columns=methods)

# for m1 in methods:
#     for m2 in methods:
#         if m1 == m2:
#             jaccard_matrix.loc[m1, m2] = 1.0
#             agreement_matrix.loc[m1, m2] = 1.0
#         else:
#             # Compute Jaccard index
#             intersection = (avg_coverage_eq[m1] > 0) & (avg_coverage_eq[m2] > 0)
#             union = (avg_coverage_eq[m1] > 0) | (avg_coverage_eq[m2] > 0)
#             jaccard_matrix.loc[m1, m2] = intersection.mean() / union.mean() if union.mean() > 0 else 0

#             # Compute agreement rate
#             agreement_matrix.loc[m1, m2] = (avg_coverage_eq[m1] > 0).mean() == (avg_coverage_eq[m2] > 0).mean()

# print("\nJaccard Matrix (Equities):")
# print(jaccard_matrix)
# print("\nAgreement Matrix (Equities):")
# print(agreement_matrix)

# -------- Optional: rolling coverage plots per method (equities & rates) --------
for name, r in res_eq.items():
    caviar_eq.plot_avg_rolling_hits(r.hits, window=252, min_periods=60, alpha=ALPHA, title=f'Equities - Rolling coverage ({name})')
for name, r in res_rt.items():
    caviar_rt.plot_avg_rolling_hits(r.hits, window=252, min_periods=60, alpha=ALPHA, title=f'Rates - Rolling coverage ({name})')
for name, r in res_rt_neg.items():
    caviar_rt.plot_avg_rolling_hits(r.hits, window=252, min_periods=60, alpha=ALPHA, title=f'Rates (negative tail) - Rolling coverage ({name})')

check = 1
# -------- Optional: overlay plot for a single series --------
# pick_one = returns.columns[0]
# fig = plot_var_overlay(
#     returns[pick_one],
#     {k: v.var[pick_one] for k,v in res_eq.items()},
#     {k: v.hits[pick_one] for k,v in res_eq.items()},
#     title=f"VaR overlay - {pick_one} (Equities)"
# )
# plt.show()

# Garch-EVT residuals calculation example
# Using equities GARCH-EVT result as example

# realised returns aligned to the VaR index/columns
y_aligned = returns.reindex_like(res_eq["GARCH-EVT"].var)

# raw residuals: realised value minus VaR forecast
residuals = (y_aligned - res_eq["GARCH-EVT"].var).dropna(how="all")

# If you prefer the “hit-residual” form used in VaR coverage tests:
hit_residuals = res_eq["GARCH-EVT"].hits.astype(float) - 0.1

# -------- Residual diagnostics tests --------
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import bds
from scipy.stats import jarque_bera

# take whatever residual series you computed earlier
resid = residuals.dropna().astype(float)

# Ljung–Box for serial correlation (H0: no autocorrelation)
for col in resid.columns:
    lb_stat, lb_pvalue = acorr_ljungbox(resid[col], lags=[10], return_df=False)
    print(f"Ljung–Box p-value (lag 10) for {col}: {lb_pvalue[0]:.4f}")
lb = acorr_ljungbox(resid, lags=20, return_df=True)

print("Ljung–Box p-values (lags 1–20):")
print(lb["lb_pvalue"])

# Engle’s ARCH LM for conditional heteroskedasticity (H0: iid)
arch_stat, arch_pvalue, _, _ = het_arch(resid, maxlag=10)
print(f"\nARCH LM p-value (lag 10): {arch_pvalue:.4f}")

# BDS test for independence / identical distribution (H0: i.i.d.)
bds_stat, bds_pvalue = bds(resid.values, max_dim=6)
print("\nBDS test p-values (embedding dimensions 2–6):")
print(pd.Series(bds_pvalue, index=np.arange(2, 7)))

# Jarque–Bera just as a quick check of normality (optional)
jb_stat, jb_pvalue, _, _ = jarque_bera(resid)
print(f"\nJarque–Bera p-value: {jb_pvalue:.4f}")
