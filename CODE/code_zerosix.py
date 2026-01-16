import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from tail_network import (
    TailNetworkBuilder,
    TailNetworkCentrality,
    TailNetworkVisualizer,
    TailNetworkEvolution,
)
import seaborn as sns
import math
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

# Find the 5 maximum and the minimum values of EUR10ONS rates in the last year
eur10yons_max = rates['EUR10ONS'][rates.index >= '2024-10-01'].nlargest(1)
eur10yons_min = rates['EUR10ONS'][rates.index >= '2024-10-01'].nsmallest(1)
# eur10yons_max = rates['EUR10ONS'].nlargest(5)
# eur10yons_min = rates['EUR10ONS'].nsmallest(5)
print("Top 5 maximum values of EUR10ONS rates:\n", eur10yons_max)
print("Top 5 minimum values of EUR10ONS rates:\n", eur10yons_min)

# Plot the EUR10ONS rates to visually inspect extreme values
fig, ax = plt.subplots(figsize=(12, 6))
rates['EUR10ONS'][rates.index >= '2024-10-01'].plot(ax=ax, lw=1.0)
ax.set_title('EUR10ONS Rates Over Time')
ax.set_xlabel('Date')
ax.set_ylabel('Rate Level')
for dt in eur10yons_max.index:
    ax.axvline(x=dt, color='red', linestyle='--', lw=0.8, label='Max Value' if dt == eur10yons_max.index[0] else "")
for dt in eur10yons_min.index:
    ax.axvline(x=dt, color='blue', linestyle='--', lw=0.8, label='Min Value' if dt == eur10yons_min.index[0] else "")
ax.legend()
if plots_flag:
    plt.show()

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
# 4. VALUE-AT-RISK MODELING
###############################################################################

# # # # For demo select only a few series (or use all)
# returns = returns.iloc[:, :6]            # first 3 equities
# par_swap_delta_bp = par_swap_delta_bp.iloc[:, :6]  # first 3 swaps

# Keep only the first return and the EYR10ONS rate for demonstration
# returns = returns.iloc[:, :1]
# par_swap_delta_bp = par_swap_delta_bp[['EUR10ONS']]

ALPHA = 0.1  # tail probability

# Choose method: 'GARCH-EVT' or 'CAVIAR'
method = str(var_method).strip().upper()

if method in {"GARCH-EVT", "GEVT"}:
    model_eq = GarchEVTModel(alpha=ALPHA, use_rolling=True, window=756, refit_freq="M")
    model_rt = GarchEVTModel(alpha=ALPHA, use_rolling=True, window=756, refit_freq="M")

    res_eq = model_eq.compute_var(returns, tail="left")
    res_rt = model_rt.compute_var(par_swap_delta_bp, tail="right")      # for positive tail analysis
    res_rt_neg = model_rt.compute_var(par_swap_delta_bp, tail="left")   # for negative tail analysis

elif method in {"CAVIAR", "CAV"}:
    model_eq = CAViaRModel(alpha=ALPHA, spec="AS", maxiter=5000, random_starts=5, seed=42,
                           enforce_as_signs=False, ewma_halflife=None, loss_weights=None,
                           calibrate_intercept=False, use_rolling=True, window=756, refit_interval="monthly")
    model_rt = CAViaRModel(alpha=ALPHA, spec="AS", maxiter=5000, random_starts=5, seed=42,
                           enforce_as_signs=False, ewma_halflife=None, loss_weights=None,
                           calibrate_intercept=False, use_rolling=True, window=756, refit_interval="monthly")

    res_eq = model_eq.compute_var(returns, tail="left", use_rolling=True, window=756, refit_interval="monthly")
    res_rt = model_rt.compute_var(par_swap_delta_bp, tail="right", use_rolling=True, window=756, refit_interval="monthly")      # for positive tail analysis
    res_rt_neg = model_rt.compute_var(par_swap_delta_bp, tail="left", use_rolling=True, window=756, refit_interval="monthly")   # for negative tail analysis

else:
    raise ValueError(f"Unknown var_method '{var_method}'. Use 'GARCH-EVT' or 'CAVIAR'.")

V_eq = res_eq.var if isinstance(res_eq.var, pd.DataFrame) else res_eq.var.to_frame()
Z_eq = res_eq.hits if isinstance(res_eq.hits, pd.DataFrame) else res_eq.hits.to_frame()
V_rt = res_rt.var if isinstance(res_rt.var, pd.DataFrame) else res_rt.var.to_frame()
Z_rt = res_rt.hits if isinstance(res_rt.hits, pd.DataFrame) else res_rt.hits.to_frame()
V_rt_neg = res_rt_neg.var if isinstance(res_rt_neg.var, pd.DataFrame) else res_rt_neg.var.to_frame()
Z_rt_neg = res_rt_neg.hits if isinstance(res_rt_neg.hits, pd.DataFrame) else res_rt_neg.hits.to_frame()

V_eq = V_eq.reindex(index=returns.index, columns=returns.columns).astype(float)
V_rt = V_rt.reindex(index=par_swap_delta_bp.index, columns=par_swap_delta_bp.columns).astype(float)
Z_eq = Z_eq.reindex(index=returns.index, columns=returns.columns).astype("Int8")
Z_rt = Z_rt.reindex(index=par_swap_delta_bp.index, columns=par_swap_delta_bp.columns).astype("Int8")
V_rt_neg = V_rt_neg.reindex(index=par_swap_delta_bp.index, columns=par_swap_delta_bp.columns).astype(float)
Z_rt_neg = Z_rt_neg.reindex(index=par_swap_delta_bp.index, columns=par_swap_delta_bp.columns).astype("Int8")

coverage_eq_df = res_eq.coverage.copy()
coverage_rt_df = res_rt.coverage.copy()
coverage_rt_neg_df = res_rt_neg.coverage.copy()

# Quick peek
print(V_eq.tail(3)); print(V_rt.tail(3)); print(V_rt_neg.tail(3))

# Identification of the worst tail events dates
severity = par_swap_delta_bp - V_rt
# Keep only last year
severity = severity[severity.index >= '2024-10-01']
worst_dates = severity['EUR10ONS'].sort_values(ascending=False).head(1)
print("\n=== Worst tail events dates (EUR10ONS) ===")
print(worst_dates)

# Identification of the worst tail events dates (negative tail)
severity_neg = -(par_swap_delta_bp - V_rt_neg)
# Keep only last year
severity_neg = severity_neg[severity_neg.index >= '2024-10-01']
worst_dates_neg = severity_neg['EUR10ONS'].sort_values(ascending=False).head(1)
print("\n=== Worst tail events dates (EUR10ONS) ===")
print(worst_dates_neg)
print("\nSeverity values at worst dates (negative tail):")
print(severity_neg.loc[worst_dates_neg.index])

# Plot the Series with VaR overlay and worst events highlighted for a given series
def plot_worst_events(s: pd.Series, v_upper: pd.Series, v_lower: pd.Series, h: pd.Series, *,
                        alpha: float, tail: str = 'left',
                        model_name: str = None,
                        title: str = None,
                        savepath: str = None):
    """Plot the series s with VaR v overlay and highlight worst exceedances h."""
    fig = plt.figure(figsize=(12, 5))
    gs = fig.add_gridspec(1, 1)
    ax = fig.add_subplot(gs[0, 0])
    s.plot(ax=ax, lw=1.0, label='Series')
    v_upper.plot(ax=ax, ls='--', lw=1.0, color='green', label=f'VaR Upper (α={alpha:.2f})')
    v_lower.plot(ax=ax, ls='--', lw=1.0, color='red', label=f'VaR Lower (α={alpha:.2f})')
    # Highlight worst exceedances
    worst_exceedances_dates = h.index
    ax.scatter(worst_exceedances_dates, s.loc[worst_exceedances_dates], s=40, marker='o',
                        edgecolors='r', facecolors='r', label='worst exceedances')

    ax.set_title(title or f"{model_name or 'VaR Model'} — {('left' if tail=='left' else 'right')}-tail α={alpha:.2%}")
    ax.set_ylabel('Level')
    # Put the legend outside the plot area
    ax.legend(frameon=False, ncol=1, fontsize=9, loc='upper left', bbox_to_anchor=(1.01, 1))

    # if savepath:
    #     plt.savefig(savepath, bbox_inches='tight')
    # plt.show()

# Unify worst dates and worst dates negative tail
all_worst_dates = pd.Index(sorted(set(worst_dates.index).union(set(worst_dates_neg.index))))
all_worst_idx = worst_dates.index.union(worst_dates_neg.index)
h_all = par_swap_delta_bp.loc[all_worst_idx, 'EUR10ONS'] 

# Plot for EUR10ONS
plot_worst_events(
    s=par_swap_delta_bp['EUR10ONS'][par_swap_delta_bp.index >= '2024-10-01'],
    v_upper=V_rt['EUR10ONS'][par_swap_delta_bp.index >= '2024-10-01'],
    v_lower=V_rt_neg['EUR10ONS'][par_swap_delta_bp.index >= '2024-10-01'],
    h=h_all,
    alpha=ALPHA,
    tail='right',
    model_name=var_method,
    title='Par Swap Δ (bp) with VaR and Worst Positive and Negative Exceedances - EUR10ONS',
    savepath=os.path.join('OUTPUT','VarReports','Example_VaR_Plot_EUR10ONS.png')
)
# plot_worst_events(
#     s=par_swap_delta_bp['EUR1YONS'],
#     v=V_rt_neg['EUR1YONS'],
#     h=worst_dates_neg,
#     alpha=ALPHA,
#     tail='left',
#     model_name=var_method,
#     title='Par Swap Δ (bp) with VaR and Worst Negative Exceedances - EUR1YONS',
#     savepath=os.path.join('OUTPUT','VarReports','Example_VaR_Plot_EUR1YONS_NegativeTail.png')
# )

###############################################################################
# 5. TAIL EVENTS ("HITS") & DIAGNOSTICS 
###############################################################################

# Backtesting via Kupiec and Christoffersen tests
backtests_eq_df = res_eq.backtests.copy()
backtests_rt_df = res_rt.backtests.copy()
backtests_rt_neg_df = res_rt_neg.backtests.copy()

backtests_eq_df.index.name = 'Series'
backtests_rt_df.index.name = 'Series'
backtests_rt_neg_df.index.name = 'Series'
backtests_eq_df = backtests_eq_df.sort_values(by=['p_cc', 'p_uc'])
backtests_rt_df = backtests_rt_df.sort_values(by=['p_cc', 'p_uc'])
backtests_rt_neg_df = backtests_rt_neg_df.sort_values(by=['p_cc', 'p_uc'])

print("\n=== Equities: worst 10 p-values (conditional coverage) ===")
print(backtests_eq_df.head(10))
print("\n=== Rates: worst 10 p-values (conditional coverage) ===")
print(backtests_rt_df.head(10))
print("\n=== Rates (negative tail): worst 10 p-values (conditional coverage) ===")
print(backtests_rt_neg_df.head(10))

# Identify series that fail independence or conditional coverage at alpha significance
alpha_test = ALPHA
eq_fail = backtests_eq_df[(backtests_eq_df["p_ind"] < alpha_test) | (backtests_eq_df["p_cc"] < alpha_test)]
rt_fail = backtests_rt_df[(backtests_rt_df["p_ind"] < alpha_test) | (backtests_rt_df["p_cc"] < alpha_test)]
rt_neg_fail = backtests_rt_neg_df[(backtests_rt_neg_df["p_ind"] < alpha_test) | (backtests_rt_neg_df["p_cc"] < alpha_test)]
print(f"\nEquity series failing independence or cond. coverage at {alpha_test:.0%}: {eq_fail.shape[0]}")
if not eq_fail.empty:
    print(eq_fail[["coverage","p_uc","p_ind","p_cc"]].head(15))
print(f"\nRate series failing independence or cond. coverage at {alpha_test:.0%}: {rt_fail.shape[0]}")
if not rt_fail.empty:
    print(rt_fail[["coverage","p_uc","p_ind","p_cc"]].head(15))
if not rt_neg_fail.empty:
    print(rt_neg_fail[["coverage","p_uc","p_ind","p_cc"]].head(15))

# # Plot/Save var report
for col in returns.columns:
    model_eq.plot_var_report(returns[col], res_eq.var[col], res_eq.hits[col], alpha=model_eq.alpha, title=f' Equities - {col}', tail='left', savepath=os.path.join('OUTPUT','VarReports_new',f'Equity_VaR_Report_{col}.png')
                             )
for col in par_swap_delta_bp.columns:
    model_rt.plot_var_report(par_swap_delta_bp[col], res_rt.var[col], res_rt.hits[col], alpha=model_rt.alpha, title=f' Rates - {col}', tail='right', savepath=os.path.join('OUTPUT','VarReports_new',f'Rate_VaR_Report_{col}.png')
                             )
for col in par_swap_delta_bp.columns:
    model_rt.plot_var_report(par_swap_delta_bp[col], res_rt_neg.var[col], res_rt_neg.hits[col], alpha=model_rt.alpha, title=f' Rates (Negative Tail) - {col}', tail='left', savepath=os.path.join('OUTPUT','VarReports_new',f'Rate_NegativeTail_VaR_Report_{col}.png')
                             )

# # Plot the rolling coverage
model_eq.plot_avg_rolling_hits(res_eq.hits, window=252, min_periods=60, alpha=model_eq.alpha, title=f'Rolling coverage of Equities', # show=plots_flag, savepath=os.path.join('..','OUTPUT','VarReports',f'Equity_Rolling_Coverage.png')
                               )
model_rt.plot_avg_rolling_hits(res_rt.hits, window=252, min_periods=60, alpha=model_rt.alpha, title=f'Rolling coverage of Rates', # show=plots_flag, savepath=os.path.join('..','OUTPUT','VarReports',f'Rate_Rolling_Coverage.png')
                               )
model_rt.plot_avg_rolling_hits(res_rt_neg.hits, window=252, min_periods=60, alpha=model_rt.alpha, title=f'Rolling coverage of Rates (Negative Tail)', # show=plots_flag, savepath=os.path.join('..','OUTPUT','VarReports',f'Rate_NegativeTail_Rolling_Coverage.png')
                               )

# Save hit results to CSV
res_eq.hits.to_csv("cache_eq_hits.csv")
res_rt.hits.to_csv("cache_rt_hits.csv")
res_rt_neg.hits.to_csv("cache_rt_neg_hits.csv")

# Align for downstream sections (Tail-Granger etc.)
common_idx = Z_eq.index.intersection(Z_rt.index)
Z_eq_aligned = Z_eq.loc[common_idx]
Z_rt_aligned = Z_rt.loc[common_idx]
Z_rt_neg_aligned = Z_rt_neg.loc[common_idx]

###############################################################################
# 6. TAIL-CAUSALITY NETWORK VIA TAIL-GRANGER TEST
###############################################################################

# Filter the indicator data from 2020-01-03 onward
Z_eq_tail = Z_eq_aligned.copy()
Z_rt_tail = Z_rt_aligned.copy()
Z_rt_neg_tail = Z_rt_neg_aligned.copy()

Z_eq_tail.index = pd.to_datetime(Z_eq_tail.index)
Z_rt_tail.index = pd.to_datetime(Z_rt_tail.index)
Z_rt_neg_tail.index = pd.to_datetime(Z_rt_neg_tail.index)

# Ensure the DataFrames are date-sorted and aligned on the same index
Z_eq_tail = Z_eq_tail.sort_index()
Z_rt_tail = Z_rt_tail.sort_index()
Z_rt_neg_tail = Z_rt_neg_tail.sort_index()
common_idx = Z_eq_tail.index.intersection(Z_rt_tail.index)
Z_eq_tail = Z_eq_tail.loc[common_idx]
Z_rt_tail = Z_rt_tail.loc[common_idx]
Z_rt_neg_tail = Z_rt_neg_tail.loc[common_idx]

# Focus on data from 2018-01-03 onward
Z_eq_tail = Z_eq_tail[Z_eq_tail.index >= pd.Timestamp('2018-01-03')]
Z_rt_tail = Z_rt_tail[Z_rt_tail.index >= pd.Timestamp('2018-01-03')]
Z_rt_neg_tail = Z_rt_neg_tail[Z_rt_neg_tail.index >= pd.Timestamp('2018-01-03')]

# Parameters for the test
M = 5                   # lag bandwidth (e.g. 5 days)
alpha_tg = 0.1          # significance level (10%)
USE_BOOTSTRAP = False   # set True to use bootstrap significance instead of normal approximation

# Initialize the TailGrangerTester
tester = tgt.TailGrangerTester(M=M, alpha=alpha_tg, use_bootstrap=USE_BOOTSTRAP, kernel='daniell', one_sided=True)

# Initialize adjacency matrices for links (bank->swap and swap->bank, also swap->bank negative tail)
banks = Z_eq_tail.columns
swaps = Z_rt_tail.columns
swaps_neg = Z_rt_neg_tail.columns

adj_matrix_bank_to_swap = pd.DataFrame(False, index=banks, columns=swaps)
adj_matrix_swap_to_bank = pd.DataFrame(False, index=swaps, columns=banks)
adj_matrix_bank_to_swap_neg = pd.DataFrame(False, index=banks, columns=swaps_neg)
adj_matrix_swap_to_bank_neg = pd.DataFrame(False, index=swaps_neg, columns=banks)


# Loop over all bank vs swap pairs
for bank in banks:
    for swap in swaps:
        X = Z_eq_tail[bank].values   # bank equity tail-event series
        Y = Z_rt_tail[swap].values   # swap rate tail-event series
        # Test bank -> swap
        res1 = tester.test(X, Y)
        if (not USE_BOOTSTRAP and res1["reject_H0"]) or (USE_BOOTSTRAP and res1["reject_H0"]):
            adj_matrix_bank_to_swap.loc[bank, swap] = True
        # Test swap -> bank
        res2 = tester.test(Y, X)
        if (not USE_BOOTSTRAP and res2["reject_H0"]) or (USE_BOOTSTRAP and res2["reject_H0"]):
            adj_matrix_swap_to_bank.loc[swap, bank] = True

    for swap_neg in swaps_neg:
        X = Z_eq_tail[bank].values                  # bank equity tail-event series
        Y_neg = Z_rt_neg_tail[swap_neg].values      # swap rate negative tail-event series
        # Test bank -> swap (negative tail)
        res1_neg = tester.test(X, Y_neg)
        if (not USE_BOOTSTRAP and res1_neg["reject_H0"]) or (USE_BOOTSTRAP and res1_neg["reject_H0"]):
            adj_matrix_bank_to_swap_neg.loc[bank, swap_neg] = True
        # Test swap -> bank (negative tail)
        res2_neg = tester.test(Y_neg, X)
        if (not USE_BOOTSTRAP and res2_neg["reject_H0"]) or (USE_BOOTSTRAP and res2_neg["reject_H0"]):
            adj_matrix_swap_to_bank_neg.loc[swap_neg, bank] = True





#  ------------------------------------------------------------------------------
# 6.1 Static tail network analysis (2018 onwards)
#  ------------------------------------------------------------------------------
# Build static tail networks
network_builder = TailNetworkBuilder(tester)
static_networks = network_builder.build_static(Z_eq_tail, Z_rt_tail, Z_rt_neg_tail)
visualizer = TailNetworkVisualizer()

# Count number of links
def _count_links(matrix: pd.DataFrame | None) -> int:
    return int(matrix.values.sum()) if matrix is not None and not matrix.empty else 0

print("Number of significant bank→swap links:", _count_links(static_networks.bank_to_swap))
print("Number of significant swap→bank links:", _count_links(static_networks.swap_to_bank))
print("Number of significant bank→swap (lower tail) links:", _count_links(static_networks.bank_to_swap_negative))
print("Number of significant swap→bank (lower tail) links:", _count_links(static_networks.swap_to_bank_negative))

# Plot static tail networks
G_pos_full = TailNetworkCentrality.build_graph(static_networks.bank_to_swap, static_networks.swap_to_bank)
fig_pos_net, fig_pos_strong, G_pos_strong = visualizer.plot_network(G_pos_full, "Tail-Causality Network (upper tail)")

if static_networks.bank_to_swap_negative is not None and not static_networks.bank_to_swap_negative.empty:
    G_neg_full = TailNetworkCentrality.build_graph(static_networks.bank_to_swap_negative, static_networks.swap_to_bank_negative)
    fig_neg_net, fig_neg_strong, G_neg_strong = visualizer.plot_network(G_neg_full, "Tail-Causality Network (lower tail)")
else:
    G_neg_full = nx.DiGraph()
    G_neg_strong = nx.DiGraph()

visualizer.plot_bank_panels(static_networks.bank_to_swap, static_networks.swap_to_bank, title_suffix="upper tail")
if static_networks.bank_to_swap_negative is not None and not static_networks.bank_to_swap_negative.empty:
    visualizer.plot_bank_panels(static_networks.bank_to_swap_negative, static_networks.swap_to_bank_negative, title_suffix="lower tail")

heatmap_inputs = {
    "Tail-Granger Significant Links: Bank ➜ Swap (Upper Tail)": (static_networks.bank_to_swap, "Blues"),
    "Tail-Granger Significant Links: Swap (Upper Tail) ➜ Bank": (static_networks.swap_to_bank, "Greens"),
}
if static_networks.bank_to_swap_negative is not None and not static_networks.bank_to_swap_negative.empty:
    heatmap_inputs.update({
        "Tail-Granger Significant Links: Bank ➜ Swap (Lower Tail)": (static_networks.bank_to_swap_negative, "Purples"),
        "Tail-Granger Significant Links: Swap (Lower Tail) ➜ Bank": (static_networks.swap_to_bank_negative, "Oranges"),
    })
visualizer.plot_heatmaps(heatmap_inputs)


# Compute centrality measures for full tail networks
# centrality_pos_df = TailNetworkCentrality.centrality_table(G_pos_full)
# centrality_neg_df = TailNetworkCentrality.centrality_table(G_neg_full) if G_neg_full.number_of_nodes() else pd.DataFrame()

# Positive rates tail
# Banks centralities unweighted
out_tbl_banks, G_unweighted, _ = TailNetworkCentrality.unified_bipartite_centrality(
                            A_b2s = static_networks.bank_to_swap,
                            A_s2b = static_networks.swap_to_bank,
                            focus = "banks",              # "banks" or "rates"
                            add_weights = False,
                            alpha = 0.10,
                            pagerank_alpha = 0.85,
                        )

# Rates centralities unweighted
out_tbl_rates, _, _ = TailNetworkCentrality.unified_bipartite_centrality(
                            A_b2s = static_networks.bank_to_swap,
                            A_s2b = static_networks.swap_to_bank,
                            focus = "rates",              
                            add_weights = False,
                            alpha = 0.10,
                            pagerank_alpha = 0.85,
                        )

# Banks centralities weighted
out_tbl_banks_weighted, G_weighted, weights_df = TailNetworkCentrality.unified_bipartite_centrality(
                            A_b2s = static_networks.bank_to_swap,
                            A_s2b = static_networks.swap_to_bank,
                            focus = "banks",              
                            add_weights = True,
                            # --- inputs to build rate->bank edge weights ---
                            par_swap_delta_bp = par_swap_delta_bp,
                            Z_rt_tail = Z_rt_tail,
                            beta_vol = 1.0,
                            gamma_mat = 0.5,
                            delta_tail = 1.0,
                            # --- inputs to build bank->rate edge weights ---
                            bank_returns = returns,
                            Z_eq_tail = Z_eq_tail,
                            theta_vol = 1.0,
                            phi_tail = 1.0,
                            psi_sev = 1.0,
                            # --- shared params ---
                            alpha = 0.10,
                            pagerank_alpha = 0.85,
                        )

# Rates centralities weighted
out_tbl_rates_weighted, _, _ = TailNetworkCentrality.unified_bipartite_centrality(
                            A_b2s = static_networks.bank_to_swap,
                            A_s2b = static_networks.swap_to_bank,
                            focus = "rates",              # "banks" or "rates"
                            add_weights = True,
                            # --- inputs to build rate->bank edge weights ---
                            par_swap_delta_bp = par_swap_delta_bp,
                            Z_rt_tail = Z_rt_tail,
                            beta_vol = 1.0,
                            gamma_mat = 0.5,
                            delta_tail = 1.0,
                            # --- inputs to build bank->rate edge weights ---
                            bank_returns = returns,
                            Z_eq_tail = Z_eq_tail,
                            theta_vol = 1.0,
                            phi_tail = 1.0,
                            psi_sev = 1.0,
                            # --- shared params ---
                            alpha = 0.10,
                            pagerank_alpha = 0.85,
                        )

# Print centrality tables
with pd.option_context('display.max_columns', None,
                       'display.width', None,
                       'display.max_colwidth', None,
                       'display.expand_frame_repr', True):
    print("\n==============================================================================")
    print("\nBanks centralities UNWEIGHTED - rates' upper tail")
    print(out_tbl_banks.round(4))
    print("\n==============================================================================")
    print("\nRates centralities UNWEIGHTED - rates' upper tail")
    print(out_tbl_rates.round(4))
    print
    print("\nBanks centralities WEIGHTED - rates' upper tail")
    print(out_tbl_banks_weighted.round(4))
    print("\n==============================================================================")
    print("\nRates centralities WEIGHTED - rates' upper tail")

    print(out_tbl_rates_weighted.round(4))

# Negative rates tail
# Banks centralities unweighted
out_tbl_banks_neg, G_unweighted_neg, _ = TailNetworkCentrality.unified_bipartite_centrality(
                            A_b2s = static_networks.bank_to_swap_negative,
                            A_s2b = static_networks.swap_to_bank_negative,
                            focus = "banks",              # "banks" or "rates"
                            add_weights = False,
                            alpha = 0.10,
                            pagerank_alpha = 0.85,
                        )
# Rates centralities unweighted
out_tbl_rates_neg, _, _ = TailNetworkCentrality.unified_bipartite_centrality(
                            A_b2s = static_networks.bank_to_swap_negative,  
                            A_s2b = static_networks.swap_to_bank_negative,
                            focus = "rates",
                            add_weights = False,
                            alpha = 0.10,
                            pagerank_alpha = 0.85,
                        )
# Banks centralities weighted
out_tbl_banks_weighted_neg, G_weighted_neg, weights_df_neg = TailNetworkCentrality.unified_bipartite_centrality(
                            A_b2s = static_networks.bank_to_swap_negative,
                            A_s2b = static_networks.swap_to_bank_negative,
                            focus = "banks",
                            add_weights = True,
                            # --- inputs to build rate->bank edge weights ---
                            par_swap_delta_bp = par_swap_delta_bp,
                            Z_rt_tail = Z_rt_neg_tail,
                            beta_vol = 1.0,
                            gamma_mat = 0.5,
                            delta_tail = 1.0,
                            # --- inputs to build bank->rate edge weights ---
                            bank_returns = returns,
                            Z_eq_tail = Z_eq_tail,
                            theta_vol = 1.0,
                            phi_tail = 1.0,
                            psi_sev = 1.0,
                            # --- shared params ---
                            alpha = 0.10,
                            pagerank_alpha = 0.85,
                        )
# Rates centralities weighted
out_tbl_rates_weighted_neg, G_weighted_rates_neg, weights_df_rates_neg = TailNetworkCentrality.unified_bipartite_centrality(
                            A_b2s = static_networks.bank_to_swap_negative,
                            A_s2b = static_networks.swap_to_bank_negative,
                            focus = "rates",
                            add_weights = True,
                            # --- inputs to build rate->bank edge weights ---
                            par_swap_delta_bp = par_swap_delta_bp,
                            Z_rt_tail = Z_rt_neg_tail,
                            beta_vol = 1.0,
                            gamma_mat = 0.5,
                            delta_tail = 1.0,
                            # --- inputs to build bank->rate edge weights ---
                            bank_returns = returns,
                            Z_eq_tail = Z_eq_tail,
                            theta_vol = 1.0,
                            phi_tail = 1.0,
                            psi_sev = 1.0,
                            # --- shared params ---
                            alpha = 0.10,
                            pagerank_alpha = 0.85,
                        )

# Print centrality tables
with pd.option_context('display.max_columns', None,
                       'display.width', None,
                       'display.max_colwidth', None,
                       'display.expand_frame_repr', True):
    print("\n==============================================================================")
    print("\nBanks centralities UNWEIGHTED - rates' lower tail")
    print(out_tbl_banks_neg.round(4))
    print("\n==============================================================================")
    print("\nRates centralities UNWEIGHTED - rates' lower tail")
    print(out_tbl_rates_neg.round(4))
    print("\nBanks centralities WEIGHTED - rates' lower tail")
    print(out_tbl_banks_weighted_neg.round(4))
    print("\n==============================================================================")
    print("\nRates centralities WEIGHTED - rates' lower tail")
    print(out_tbl_rates_weighted_neg.round(4))

# print("\n==============================================================================")
# print("\nCentrality (ALL NODES) - positive tail")
# print(centrality_pos_df.round(4))
# if not centrality_neg_df.empty:
#     print("\n==============================================================================")
#     print("\nCentrality (ALL NODES) - negative tail")
#     print(centrality_neg_df.round(4))

# banks_table_pos = (centrality_pos_df.query("type=='bank'")
#                    .sort_values(["in_degree"], ascending=[False]))
# rates_table_pos = (centrality_pos_df.query("type in ['swap','rate']")
#                    .sort_values(["out_degree"], ascending=[False]))
# print("\n==============================================================================")
# print("\nBanks (ranked by in-degree) - positive tail")
# print(banks_table_pos.round(4))
# print("\n==============================================================================")
# print("\nRates (ranked by out-degree) - positive tail")
# print(rates_table_pos.round(4))

# banks_table_neg = pd.DataFrame()
# rates_table_neg = pd.DataFrame()
# if not centrality_neg_df.empty:
#     banks_table_neg = (centrality_neg_df.query("type=='bank'")
#                        .sort_values(["in_degree"], ascending=[False]))
#     rates_table_neg = (centrality_neg_df.query("type in ['swap','rate']")
#                        .sort_values(["out_degree"], ascending=[False]))
#     print("\n==============================================================================")
#     print("\nBanks (ranked by in-degree) - negative tail")
#     print(banks_table_neg.round(4))
#     print("\n==============================================================================")
#     print("\nRates (ranked by out-degree) - negative tail")
#     print(rates_table_neg.round(4))

visualizer.plot_centrality_bars(out_tbl_banks, out_tbl_rates, title_suffix="(upper tail)")
if not out_tbl_banks_neg.empty or not out_tbl_rates_neg.empty:
    visualizer.plot_centrality_bars(out_tbl_banks_neg, out_tbl_rates_neg, title_suffix="(lower tail)")

bank_nodes_pos = [n for n, data in G_pos_full.nodes(data=True) if data.get('type') == 'bank']
visualizer.plot_bank_scatter(out_tbl_banks, bank_nodes_pos,
                             title="Banks: exposure to rate tails (degree vs authority) - upper tail")
if not out_tbl_banks_neg.empty:
    bank_nodes_neg = [n for n, data in G_neg_full.nodes(data=True) if data.get('type') == 'bank']
    visualizer.plot_bank_scatter(out_tbl_banks_neg, bank_nodes_neg,
                                 title="Banks: exposure to rate negative tails (degree vs authority) - lower tail")

visualizer.plot_bipartite(G_pos_full, out_tbl_banks, out_tbl_rates,
                          title="Tail-Granger bipartite network (upper tail)",
                          bank_nodes=bank_nodes_pos,
                          rate_nodes=[n for n, data in G_pos_full.nodes(data=True) if data.get('type') in ('swap','rate')])
if G_neg_full.number_of_nodes():
    bank_nodes_neg = [n for n, data in G_neg_full.nodes(data=True) if data.get('type') == 'bank']
    rate_nodes_neg = [n for n, data in G_neg_full.nodes(data=True) if data.get('type') in ('swap','rate')]
    visualizer.plot_bipartite(G_neg_full, out_tbl_banks_neg, out_tbl_rates_neg,
                              title="Tail-Granger bipartite network (lower tail)",
                              bank_nodes=bank_nodes_neg,
                              rate_nodes=rate_nodes_neg,
                              bank_cmap=plt.cm.Purples,
                              rate_cmap=plt.cm.Greens)

# # Hedging effectiveness via Tail Network Centrality
# bank_table_w, G_sb_w, rate_weights = TailNetworkCentrality.make_bank_centrality_table(
#     adj_matrix_swap_to_bank=static_networks.swap_to_bank,
#     par_swap_delta_bp=par_swap_delta_bp,
#     Z_rt_tail=Z_rt_tail,
#     alpha=alpha_tg,
#     beta_vol=1.0,
#     gamma_mat=0.5,
#     delta_tail=1.0,
# )
# print("\n==============================================================================")
# print("\nHedging effectiveness (weighted)")
# print(bank_table_w.round(4))
# print(rate_weights.sort_values("rate_weight", ascending=False).head(10))

# if static_networks.swap_to_bank_negative is not None and not static_networks.swap_to_bank_negative.empty:
#     bank_table_w_neg, _, rate_weights_neg = TailNetworkCentrality.make_bank_centrality_table(
#         adj_matrix_swap_to_bank=static_networks.swap_to_bank_negative,
#         par_swap_delta_bp=par_swap_delta_bp,
#         Z_rt_tail=Z_rt_neg_tail,
#         alpha=alpha_tg,
#         beta_vol=1.0,
#         gamma_mat=0.5,
#         delta_tail=1.0,
#     )
#     print("\n==============================================================================")
#     print("\nHedging effectiveness (negative tail)")
#     print(bank_table_w_neg.round(4))
#     print(rate_weights_neg.sort_values("rate_weight", ascending=False).head(10))

# # Rates shocks reception via Tail Network Centrality
# rate_table_w, G_bs_w, bank_weights = TailNetworkCentrality.make_rate_centrality_table(
#     adj_matrix_bank_to_swap=static_networks.bank_to_swap,
#     bank_returns=returns,
#     Z_eq_tail=Z_eq_tail,
#     alpha=alpha_tg,
#     theta_vol=1.0,
#     phi_tail=1.0,
#     psi_sev=1.0,
#     pagerank_alpha=0.85,
# )
# print("\n==============================================================================")
# print("\nRates Shocks Reception (weighted)")
# print(rate_table_w.round(4))
# print(bank_weights.sort_values("bank_weight", ascending=False).head(10))

# if static_networks.bank_to_swap_negative is not None and not static_networks.bank_to_swap_negative.empty:
#     rate_table_w_neg, _, bank_weights_neg = TailNetworkCentrality.make_rate_centrality_table(
#         adj_matrix_bank_to_swap=static_networks.bank_to_swap_negative,
#         bank_returns=returns,
#         Z_eq_tail=Z_eq_tail,
#         alpha=alpha_tg,
#         theta_vol=1.0,
#         phi_tail=1.0,
#         psi_sev=1.0,
#         pagerank_alpha=0.85,
#     )
#     print("\n==============================================================================")
#     print("\nRates Shocks Reception (weighted) - negative tail")
#     print(rate_table_w_neg.round(4))
#     print(bank_weights_neg.sort_values("bank_weight", ascending=False).head(10))



# 6.2 Dynamic tail network analysis (rolling windows) - Rates' Positive Tail
tester_rolling = tgt.TailGrangerTester(M=5, kernel='daniell', alpha=alpha_tg)
swap_bank_networks = tester_rolling.build_dynamic_adjacency(Z_rt_tail, Z_eq_tail, month_ends=None, window_years=3)
bank_swap_networks = tester_rolling.build_dynamic_adjacency(Z_eq_tail, Z_rt_tail, month_ends=None, window_years=3)
# Negative tail
swap_bank_networks_neg = tester_rolling.build_dynamic_adjacency(Z_rt_neg_tail, Z_eq_tail, month_ends=None, window_years=3)
bank_swap_networks_neg = tester_rolling.build_dynamic_adjacency(Z_eq_tail, Z_rt_neg_tail, month_ends=None, window_years=3)

evolution = TailNetworkEvolution()
edges_s2b = TailNetworkEvolution.edge_counts(swap_bank_networks)
edges_b2s = TailNetworkEvolution.edge_counts(bank_swap_networks)
evolution.plot_edge_counts(edges_s2b, edges_b2s, title_suffix=" (rates' upper tail)")
# Negative tail
edges_s2b_neg = TailNetworkEvolution.edge_counts(swap_bank_networks_neg)
edges_b2s_neg = TailNetworkEvolution.edge_counts(bank_swap_networks_neg)
evolution.plot_edge_counts(edges_s2b_neg, edges_b2s_neg, title_suffix=" (rates' lower tail)")

# Plot degree panels over time (from dynamic networks)
# swap->bank links
indegree_panel = TailNetworkEvolution.indegree_panel(swap_bank_networks)
outdegree_panel = TailNetworkEvolution.outdegree_panel(swap_bank_networks)
evolution.plot_degree_panel(indegree_panel,
                            title='Banks: indegree over time (swap → bank links) - rates\' upper tail',
                            ylabel='Incoming links', top_k=35)
evolution.plot_degree_panel(outdegree_panel,
                            title='Rates: outdegree over time (swap → bank links) - rates\' upper tail',
                            ylabel='Outgoing links', top_k=35)
# Negative tail
indegree_panel_neg = TailNetworkEvolution.indegree_panel(swap_bank_networks_neg)
outdegree_panel_neg = TailNetworkEvolution.outdegree_panel(swap_bank_networks_neg)
evolution.plot_degree_panel(indegree_panel_neg,
                            title='Banks: indegree over time (swap → bank links) - rates\' lower tail',
                            ylabel='Incoming links', top_k=35)
evolution.plot_degree_panel(outdegree_panel_neg,
                            title='Rates: outdegree over time (swap → bank links) - rates\' lower tail',
                            ylabel='Outgoing links', top_k=35)

# bank->swap links
indegree_panel_b2s = TailNetworkEvolution.indegree_panel(bank_swap_networks)
outdegree_panel_b2s = TailNetworkEvolution.outdegree_panel(bank_swap_networks)
evolution.plot_degree_panel(indegree_panel_b2s,
                            title='Rates: indegree over time (bank → swap links) - rates\' upper tail',
                            ylabel='Incoming links', top_k=35)
evolution.plot_degree_panel(outdegree_panel_b2s,
                            title='Banks: outdegree over time (bank → swap links) - rates\' upper tail',
                            ylabel='Outgoing links', top_k=35)
# Negative tail
indegree_panel_b2s_neg = TailNetworkEvolution.indegree_panel(bank_swap_networks_neg)
outdegree_panel_b2s_neg = TailNetworkEvolution.outdegree_panel(bank_swap_networks_neg)
evolution.plot_degree_panel(indegree_panel_b2s_neg,
                            title='Rates: indegree over time (bank → swap links) - rates\' lower tail',
                            ylabel='Incoming links', top_k=35)
evolution.plot_degree_panel(outdegree_panel_b2s_neg,
                            title='Banks: outdegree over time (bank → swap links) - rates\' lower tail',
                            ylabel='Outgoing links', top_k=35)

# Plot centrality metrics over time
centrality_series = TailNetworkEvolution.centrality_series(bank_swap_networks, swap_bank_networks)
in_degree_panel = TailNetworkEvolution.metric_panel(centrality_series, "betweenness")
authority_panel = TailNetworkEvolution.metric_panel(centrality_series, "pagerank")
rt_panel = TailNetworkEvolution.metric_panel(centrality_series, "hits_authority")
if not in_degree_panel.empty:
    evolution.plot_metric_panel(in_degree_panel,
                                title='Banks: betweenness over time - rates\' upper tail',
                                ylabel='Normalized Betweenness',
                                top_k=35)  # VERIFICA SE E' NORMALIZZATO
if not authority_panel.empty:
    evolution.plot_metric_panel(authority_panel,
                                title='Banks: pagerank over time - rates\' upper tail',
                                ylabel='Normalized Pagerank',
                                top_k=35)
if not rt_panel.empty:
    evolution.plot_metric_panel(rt_panel,
                                title='Rates: HITS over time - rates\' upper tail',
                                ylabel='Normalized HITS Authority',
                                top_k=35)
# Negative tail
centrality_series_neg = TailNetworkEvolution.centrality_series(bank_swap_networks_neg, swap_bank_networks_neg)
in_degree_panel_neg = TailNetworkEvolution.metric_panel(centrality_series_neg, "betweenness")
authority_panel_neg = TailNetworkEvolution.metric_panel(centrality_series_neg, "pagerank")
rt_panel_neg = TailNetworkEvolution.metric_panel(centrality_series_neg, "hits_authority")
if not in_degree_panel_neg.empty:
    evolution.plot_metric_panel(in_degree_panel_neg,
                                title='Banks: betweenness over time - rates\' lower tail',
                                ylabel='Normalized Betweenness',
                                top_k=35)  # VERIFICA SE E' NORMALIZZATO
if not authority_panel_neg.empty:
    evolution.plot_metric_panel(authority_panel_neg,
                                title='Banks: pagerank over time - rates\' lower tail',
                                ylabel='Normalized Pagerank',
                                top_k=35)
if not rt_panel_neg.empty:
    evolution.plot_metric_panel(rt_panel_neg,
                                title='Rates: HITS over time - rates\' lower tail',
                                ylabel='Normalized HITS Authority',
                                top_k=35)

# Snapshot of bipartite network at last date
if swap_bank_networks and bank_swap_networks:
    last_date = max(set(swap_bank_networks.keys()).intersection(bank_swap_networks.keys()))
    evolution.snapshot_bipartite(
        swap_bank_networks[last_date],
        bank_swap_networks[last_date],
        title=f"Bipartite snapshot @ {pd.Timestamp(last_date).date()}",
    )


# Compute the Hedging effectiveness over time and plot
# Hedging-ineffectiveness over time (swap->bank weighted by rate risk)
hedge_panels = []
for t, adj_s2b in swap_bank_networks.items():
    # print(f"Computing hedging inefficiency for time {t}...")
    tail_slice = Z_rt_tail.loc[:t].astype("Float64").fillna(0.0)
    # bank_table_t, _, _ = TailNetworkCentrality.unified_bipartite_centrality(
    #     A_b2s = pd.DataFrame(False, index=adj_s2b.columns, columns=adj_s2b.index),  # empty bank->swap
    #     A_s2b = adj_s2b,
    #     focus = "banks",
    #     add_weights = True,
    #     # --- inputs to build rate->bank edge weights ---
    #     par_swap_delta_bp = par_swap_delta_bp.loc[:t],  # same training window if needed
    #     Z_rt_tail = tail_slice,               # align tails to the window
    #     beta_vol = 1.0,
    #     gamma_mat = 0.5,
    #     delta_tail = 1.0,
    #     # --- inputs to build bank->rate edge weights ---
    #     bank_returns = returns.loc[:t],      # same training window if needed
    #     Z_eq_tail = pd.DataFrame(False, index=adj_s2b.columns, columns=adj_s2b.index),  # empty bank equity tails
    #     theta_vol = 1.0,
    #     phi_tail = 1.0,
    #     psi_sev = 1.0,
    #     # --- shared params ---
    #     alpha = alpha_tg,
    #     pagerank_alpha = 0.85,
    # )
    # Alternatively, use make_bank_centrality_table:
    bank_table_t, _, _ = TailNetworkCentrality.make_bank_centrality_table(
        adj_matrix_swap_to_bank=adj_s2b,
        par_swap_delta_bp=par_swap_delta_bp.loc[:t],  # same training window if needed
        Z_rt_tail=tail_slice,               # align tails to the window
        alpha=alpha_tg,
        beta_vol=1.0,
        gamma_mat=0.5,
        delta_tail=1.0,
    )
    series = bank_table_t["HedgingIneff"]
    series.name = pd.Timestamp(t)
    hedge_panels.append(series)

hedge_panel_df = pd.DataFrame(hedge_panels).sort_index().fillna(0.0)

if not hedge_panel_df.empty:
    evolution.plot_metric_panel(
        hedge_panel_df,
        title="Banks: hedging inefficiency (weighted) over time",
        ylabel="Hedging Ineffectiveness (weighted)",
        top_k=35,
    )

# Negative tail
hedge_panels_neg = []
for t, adj_s2b_neg in swap_bank_networks_neg.items():   
    # print(f"Computing hedging inefficiency for time {t} (negative tail)...")
    tail_slice_neg = Z_rt_neg.loc[:t].astype("Float64").fillna(0.0)
    bank_table_t_neg, _, _ = TailNetworkCentrality.make_bank_centrality_table(
        adj_matrix_swap_to_bank=adj_s2b_neg,
        par_swap_delta_bp=par_swap_delta_bp.loc[:t],  # same training window if needed
        Z_rt_tail=tail_slice_neg,               # align tails to the window
        alpha=alpha_tg,
        beta_vol=1.0,
        gamma_mat=0.5,
        delta_tail=1.0,
    )
    series_neg = bank_table_t_neg["HedgingIneff"]
    series_neg.name = pd.Timestamp(t)
    hedge_panels_neg.append(series_neg)

hedge_panel_df_neg = pd.DataFrame(hedge_panels_neg).sort_index().fillna(0.0)
if not hedge_panel_df_neg.empty:
    evolution.plot_metric_panel(
        hedge_panel_df_neg,
        title="Banks: hedging inefficiency (weighted) over time - rates' lower tail",
        ylabel="Hedging Ineffectiveness (weighted)",
        top_k=35,
    )

# Rate shocks reception over time (bank->swap weighted by bank risk)
reception_panels = []
for t, adj_b2s in bank_swap_networks.items():
    # print(f"Computing rate shocks reception for time {t}...")
    tail_slice = Z_eq_tail.loc[:t].astype("Float64").fillna(0.0)
    rate_table_t, _, _ = TailNetworkCentrality.make_rate_centrality_table(
        adj_matrix_bank_to_swap=adj_b2s,
        bank_returns=returns.loc[:t],  # same training window if needed
        Z_eq_tail=tail_slice,          # align tails to the window
        alpha=alpha_tg,
        theta_vol=1.0,
        phi_tail=1.0,
        psi_sev=1.0,
        pagerank_alpha=0.85,
    )
    series = rate_table_t["BankShockReception"]
    series.name = pd.Timestamp(t)
    reception_panels.append(series)

reception_panel_df = pd.DataFrame(reception_panels).sort_index().fillna(0.0)

if not reception_panel_df.empty:
    evolution.plot_metric_panel(
        reception_panel_df,
        title="Rates: banks shocks reception (weighted) over time - rates' upper tail",
        ylabel="Rates Reception (weighted)",
        top_k=35,
    )

# Negative tail
reception_panels_neg = []
for t, adj_b2s_neg in bank_swap_networks_neg.items():   
    # print(f"Computing rate shocks reception for time {t} (negative tail)...")
    tail_slice_neg = Z_eq_tail.loc[:t].astype("Float64").fillna(0.0)
    rate_table_t_neg, _, _ = TailNetworkCentrality.make_rate_centrality_table(
        adj_matrix_bank_to_swap=adj_b2s_neg,
        bank_returns=returns.loc[:t],  # same training window if needed
        Z_eq_tail=tail_slice_neg,          # align tails to the window
        alpha=alpha_tg,
        theta_vol=1.0,
        phi_tail=1.0,
        psi_sev=1.0,
        pagerank_alpha=0.85,
    )
    series_neg = rate_table_t_neg["BankShockReception"]
    series_neg.name = pd.Timestamp(t)
    reception_panels_neg.append(series_neg)

reception_panel_df_neg = pd.DataFrame(reception_panels_neg).sort_index().fillna(0.0)
if not reception_panel_df_neg.empty:
    evolution.plot_metric_panel(
        reception_panel_df_neg,
        title="Rates: banks shocks reception (weighted) over time - rates' lower tail",
        ylabel="Rates Reception (weighted)",
        top_k=35,
    )



# Group rate series by maturity and banks by region and plot
import re
# Maturity normalization map
maturity_map = {
    "3M": "3M",
    "1Y": "1Y",
    "5Y": "5Y",
    "10": "10Y",
    "30": "30Y",
}
# Capture the maturity immediately after the currency code (3 letters)
# e.g. USD3MONS -> '3M', GBP10ONS -> '10', CAD1YONS -> '1Y'
maturity_re = re.compile(r'^(?P<ccy>[A-Z]{3})(?P<mat>3M|1Y|5Y|10|30)')

def get_maturity(col: str):
    """Return normalized maturity label (3M/1Y/5Y/10Y/30Y) or None if no match."""
    m = maturity_re.match(col)
    if not m:
        return None
    raw = m.group('mat')
    return maturity_map.get(raw)

# Group rate series by maturity
groups = {lab: [] for lab in ["3M", "1Y", "5Y", "10Y", "30Y"]}
for col in reception_panel_df.columns:
    mat = get_maturity(col)
    if mat in groups:
        groups[mat].append(col)

# Plot the Reception per maturity group
for mat, cols in groups.items():
    if not cols:
        continue
    curr_series = reception_panel_df[cols]

    evolution.plot_metric_panel(
        curr_series,
        title=f"Rates with maturity {mat}: banks shocks reception (weighted) over time - rates' upper tail",
        ylabel="Rates Reception (weighted)",
        top_k=35,
        ylim=(0, 35),
    )
# Negative tail
for mat, cols in groups.items(): 
    if not cols:
        continue
    curr_series_neg = reception_panel_df_neg[cols]

    evolution.plot_metric_panel(
        curr_series_neg,
        title=f"Rates with maturity {mat}: banks shocks reception (weighted) over time - rates' lower tail",
        ylabel="Rates Reception (weighted)",
        top_k=35,
        ylim=(0, 35),
    )   

# Group rate series by currency and plot
currency_map = {
    "USD": [],
    "EUR": [],
    "GBP": [],
    "JPY": [],
    "CHF": [],
    "CAD": []
}

for col in reception_panel_df.columns:
    ccy = col[:3]  # First three letters
    if ccy in currency_map:
        currency_map[ccy].append(col)

# Plot the Reception per currency group
for ccy, cols in currency_map.items():
    if not cols:
        continue
    curr_series = reception_panel_df[cols]

    evolution.plot_metric_panel(
        curr_series,
        title=f"Rates in {ccy}: banks shocks reception (weighted) over time - rates' upper tail",
        ylabel="Rates Reception (weighted)",
        top_k=35,
        ylim=(0, 35),
    )
# Negative tail
for ccy, cols in currency_map.items(): 
    if not cols:
        continue
    curr_series_neg = reception_panel_df_neg[cols]

    evolution.plot_metric_panel(
        curr_series_neg,
        title=f"Rates in {ccy}: banks shocks reception (weighted) over time - rates' lower tail",
        ylabel="Rates Reception (weighted)",
        top_k=35,
        ylim=(0, 35),
    )

# List of banks in the reception panel
# BE0974290224
# CH0244767585
# DE000CBK1001
# DE0005140008
# ES0113900J37
# ES0113211835
# FR0000045072
# FR0000130809
# FR0000131104
# GB00B7T77214
# GB0004082847
# US4042804066
# GB0008706128
# US06738E2046
# IT0005239360
# IT0000072618
# FI4000297767
# US7591EP1005
# US14040H1059
# US38141G1040
# US46625H1005
# US0258161092
# US0605051046
# US0640581007
# US1729674242
# US3167731005
# US6174464486
# US6934751057
# US8574771031
# US89832Q1094
# US9029733048
# US9497461015
# JP3902900004
# JP3890350006
# JP3885780001
# CA7800871021

# Group Banks by region
region_map = {
    "US": [],
    "EU": [],
    "IT": [],
    "UK": [],
    "RW": []
}
for bank in hedge_panel_df.columns:
    if "US" in bank:
        region_map["US"].append(bank)
    elif "EU" in bank or "DE" in bank or "FR" in bank or "ES" in bank or "BE" in bank or "FI" in bank:
        region_map["EU"].append(bank)
    elif "IT" in bank:
        region_map["IT"].append(bank)
    elif "UK" in bank or "GB" in bank:
        region_map["UK"].append(bank)
    elif "CA" in bank or "CH" in bank or "SZ" in bank or "JP" in bank:
        region_map["RW"].append(bank)
    # elif "JP" in bank:
    #     region_map["JP"].append(bank)
    # elif "CH" in bank or "SZ" in bank:
    #     region_map["CH"].append(bank)

# Plot the Hedging per region group
for region, cols in region_map.items():
    if not cols:
        continue
    curr_series = hedge_panel_df[cols]

    if not curr_series.empty:
        # If there are more than 9 banks in the region, divide them in two plots
        if len(cols) > 9:
            mid = len(cols) // 2
            curr_series_1 = curr_series[cols[:mid]]
            curr_series_2 = curr_series[cols[mid:]]
            evolution.plot_metric_panel(
                curr_series_1,
                title=f"Banks: hedging inefficiency (weighted) over time for the {region} region - rates' upper tail (pt. 1)",
                ylabel="Hedging Ineffectiveness (weighted)",
                top_k=35,
                ylim=(0, 32)
            )
            evolution.plot_metric_panel(
                curr_series_2,
                title=f"Banks: hedging inefficiency (weighted) over time for the {region} region - rates' upper tail (pt. 2)",
                ylabel="Hedging Ineffectiveness (weighted)",
                top_k=35,
                ylim=(0, 32)
            )
        else:
            evolution.plot_metric_panel(
                curr_series,
                title=f"Banks: hedging inefficiency (weighted) over time for the {region} region - rates' upper tail",
                ylabel="Hedging Ineffectiveness (weighted)",
                top_k=35,
                ylim=(0, 32)
            )
# Negative tail
for region, cols in region_map.items(): 
    if not cols:
        continue
    curr_series_neg = hedge_panel_df_neg[cols]

    if not curr_series_neg.empty:
        # If there are more than 9 banks in the region, divide them in two plots
        if len(cols) > 9:
            mid = len(cols) // 2
            curr_series_neg_1 = curr_series_neg[cols[:mid]]
            curr_series_neg_2 = curr_series_neg[cols[mid:]]
            evolution.plot_metric_panel(
                curr_series_neg_1,
                title=f"Banks: hedging inefficiency (weighted) over time for the {region} region - rates' lower tail (pt. 1)",
                ylabel="Hedging Ineffectiveness (weighted)",
                top_k=35,
                ylim=(0, 32)
            )
            evolution.plot_metric_panel(
                curr_series_neg_2,
                title=f"Banks: hedging inefficiency (weighted) over time for the {region} region - rates' lower tail (pt. 2)",
                ylabel="Hedging Ineffectiveness (weighted)",
                top_k=35,
                ylim=(0, 32)
            )
        else:
            evolution.plot_metric_panel(
                curr_series_neg,
                title=f"Banks: hedging inefficiency (weighted) over time for the {region} region - rates' lower tail",
                ylabel="Hedging Ineffectiveness (weighted)",
                top_k=35,
                ylim=(0, 32)
            )



# Directional Sensitivity
# For Rates shocks reception
if not reception_panel_df.empty and not reception_panel_df_neg.empty:
    # Align indices and columns
    common_index = reception_panel_df.index.intersection(reception_panel_df_neg.index)
    common_columns = reception_panel_df.columns.intersection(reception_panel_df_neg.columns)
    reception_aligned = reception_panel_df.loc[common_index, common_columns]
    reception_neg_aligned = reception_panel_df_neg.loc[common_index, common_columns]

    ds_panel = (reception_aligned - reception_neg_aligned) / (reception_aligned + reception_neg_aligned)
    ds_avg = ds_panel.mean(axis=0).to_frame(name="DirectionalSensitivity")

    # Group by currency and plot
    for ccy, cols in currency_map.items():
        if not cols:
            continue
        curr_series = ds_panel[cols]

        evolution.plot_metric_panel(
            curr_series,
            title=f"Rates in {ccy}: Directional Sensitivity of banks shocks reception over time",
            ylabel="Directional Sensitivity",
            top_k=35,
            ylim=(-1.2, 1.2),
        )
    # Overall plot
    # evolution.plot_metric_panel(
    #     ds_panel,
    #     title="Rates: Directional Sensitivity of banks shocks reception over time",
    #     ylabel="Directional Sensitivity",
    #     top_k=35,
    #     ylim=(-1, 1),
    # )

    
# For hedging inefficiency
if not hedge_panel_df.empty and not hedge_panel_df_neg.empty:
    # Align indices and columns
    common_index = hedge_panel_df.index.intersection(hedge_panel_df_neg.index)
    common_columns = hedge_panel_df.columns.intersection(hedge_panel_df_neg.columns)
    hedge_aligned = hedge_panel_df.loc[common_index, common_columns]
    hedge_neg_aligned = hedge_panel_df_neg.loc[common_index, common_columns]

    ds_panel_hedge = (hedge_aligned - hedge_neg_aligned) / (hedge_aligned + hedge_neg_aligned)
    ds_avg_hedge = ds_panel_hedge.mean(axis=0).to_frame(name="DirectionalSensitivity")

    # Group by region and plot
    for region, cols in region_map.items():
        if not cols:
            continue
        curr_series = ds_panel_hedge[cols]

        # Plot a max of 9 banks per plot, else split in two
        if len(cols) > 9:
            mid = len(cols) // 2
            curr_series_1 = curr_series[cols[:mid]]
            curr_series_2 = curr_series[cols[mid:]]
            evolution.plot_metric_panel(
                curr_series_1,
                title=f"Banks in {region}: Directional Sensitivity of hedging inefficiency over time (pt. 1)",
                ylabel="Directional Sensitivity",
                top_k=35,
                ylim=(-1.2, 1.2),
            )
            evolution.plot_metric_panel(
                curr_series_2,
                title=f"Banks in {region}: Directional Sensitivity of hedging inefficiency over time (pt. 2)",
                ylabel="Directional Sensitivity",
                top_k=35,
                ylim=(-1.2, 1.2),
            )
        else:
            evolution.plot_metric_panel(
                curr_series,
                title=f"Banks in {region}: Directional Sensitivity of hedging inefficiency over time",
                ylabel="Directional Sensitivity",
                top_k=35,
                ylim=(-1.2, 1.2),
            )
            
    # Overall plot
    # evolution.plot_metric_panel(
    #     ds_panel_hedge,
    #     title="Banks: Directional Sensitivity of hedging inefficiency over time",
    #     ylabel="Directional Sensitivity",
    #     top_k=35,
    #     ylim=(-1, 1),
    # )


# Show the average over time   
pd.set_option("display.max_rows", None, "display.max_columns", None)
print("\n=== Directional Sensitivity Tables ===")
print("Rates shocks reception:")
print(ds_avg)
print("Hedging inefficiency:")
print(ds_avg_hedge)

if plots_flag:
    plt.show()
