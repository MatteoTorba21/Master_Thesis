# ====================== OUTLIER / GLITCH CHECK UTILITIES ======================

from typing import Dict, Tuple
import numpy as np
import pandas as pd

def robust_z_df(df: pd.DataFrame, c: float = 1.4826) -> pd.DataFrame:
    """
    Robust z-scores (per column) using MAD around the median.
    rz = (x - median) / (c * MAD), with c ~= 1.4826 for normal consistency.
    Returns a DataFrame of the same shape.
    """
    med = df.median(axis=0, skipna=True)
    mad = (df.sub(med)).abs().median(axis=0, skipna=True)
    denom = c * mad.replace(0, np.nan)
    rz = df.sub(med).div(denom)
    return rz


def rolling_sigma_z(df: pd.DataFrame, window: int = 60, min_periods: int = None) -> pd.DataFrame:
    """
    Rolling-std z-scores (per column): z_t = x_t / sigma_t.
    Useful to flag 'implausible' k-sigma events.
    """
    if min_periods is None:
        min_periods = max(10, window // 3)
    roll_std = df.rolling(window=window, min_periods=min_periods).std()
    z = df.div(roll_std.replace(0, np.nan))
    return z


def flag_outliers(
    df: pd.DataFrame,
    series_type: str,
    mad_z_thr: float = 12.0,
    k_sigma_thr: float = 10.0,
    sigma_window: int = 60,
    hard_cap_abs: float = None,
    hard_cap_bp: float = None
) -> pd.DataFrame:
    """
    Flag potential glitches/outliers with a conservative, multi-criterion approach.

    Parameters
    ----------
    df : DataFrame
        Data to check (e.g., returns or par_swap_delta_bp).
    series_type : {'returns','rates'}
        'returns' for log returns; 'rates' for swap deltas (in bp).
    mad_z_thr : float
        Robust z-score threshold (MAD-based).
    k_sigma_thr : float
        Rolling k-sigma threshold.
    sigma_window : int
        Window length for rolling std.
    hard_cap_abs : float or None
        Absolute hard cap for 'returns' in log-units (e.g., 1.0 ~ +170% / -63%).
        If None, skip the hard-cap check for returns.
    hard_cap_bp : float or None
        Absolute hard cap for 'rates' in basis points (e.g., 300 bp/day).
        If None, skip the hard-cap check for rates.

    Returns
    -------
    flags : DataFrame[bool]
        True where an observation is flagged by ANY rule.
    """
    assert series_type in {'returns', 'rates'}, "series_type must be 'returns' or 'rates'"

    # 1) MAD-based robust z
    rz = robust_z_df(df)
    mad_flag = rz.abs() > mad_z_thr

    # 2) Rolling k-sigma
    zsig = rolling_sigma_z(df, window=sigma_window)
    sigma_flag = zsig.abs() > k_sigma_thr

    # 3) Hard cap (domain-specific)
    if series_type == 'returns' and hard_cap_abs is not None:
        hard_flag = df.abs() > hard_cap_abs
    elif series_type == 'rates' and hard_cap_bp is not None:
        hard_flag = df.abs() > hard_cap_bp
    else:
        hard_flag = pd.DataFrame(False, index=df.index, columns=df.columns)

    # Combine
    flags = (mad_flag | sigma_flag | hard_flag).fillna(False)

    # Pack detail as attributes for optional inspection
    flags.attrs['mad_flag'] = mad_flag
    flags.attrs['sigma_flag'] = sigma_flag
    flags.attrs['hard_flag'] = hard_flag
    flags.attrs['rz'] = rz
    flags.attrs['zsig'] = zsig
    return flags


def glitch_report(flags: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Summary table: per column counts and percentages of flagged points.
    """
    n_total = flags.shape[0]
    counts = flags.sum(axis=0).astype(int)
    pct = (counts / n_total * 100).round(3)
    rep = pd.DataFrame({'n_flagged': counts, 'pct_flagged': pct})
    rep = rep.sort_values(['n_flagged', 'pct_flagged'], ascending=False)
    print("Top potentially problematic series:")
    print(rep.head(top_n))
    return rep


def apply_winsorization(
    df: pd.DataFrame,
    flags: pd.DataFrame = None,
    lower_q: float = 0.001,
    upper_q: float = 0.999
) -> pd.DataFrame:
    """
    Winsorize per column to [lower_q, upper_q] quantiles (computed on non-flagged data if flags provided).
    Conservative tails (0.1%) by default so genuine tails survive unless extreme.

    Returns a new DataFrame (does not modify in place).
    """
    df_w = df.copy()
    for col in df.columns:
        s = df[col]
        if flags is not None:
            s_q = s[~flags[col]]
        else:
            s_q = s
        if s_q.dropna().empty:
            continue
        lo = s_q.quantile(lower_q)
        hi = s_q.quantile(upper_q)
        df_w[col] = s.clip(lower=lo, upper=hi)
    return df_w


def nullify_flagged(df: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """
    Set flagged observations to NaN (non-destructive alternative to winsorization).
    """
    return df.where(~flags, np.nan)


def plot_flagged_points(df: pd.DataFrame, flags: pd.DataFrame, col: str, window: int = 10):
    """
    Quick visual check for one column: plot series with flagged points highlighted and +/-window days context.
    """
    import matplotlib.pyplot as plt
    s = df[col]
    f = flags[col]
    if not f.any():
        print(f"No flagged points in {col}.")
        return
    # Determine a focused x-range around the first flagged point
    t0 = f[f].index[0]
    i0 = s.index.get_loc(t0)
    i1 = max(0, i0 - window)
    i2 = min(len(s)-1, i0 + window)
    ss = s.iloc[i1:i2+1]
    ff = f.iloc[i1:i2+1]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ss.index, ss.values, lw=1.2)
    ax.scatter(ss.index[ff], ss.values[ff], s=30, marker='o', edgecolor='k', facecolor='none', label='Flagged')
    ax.set_title(f"{col}: flagged region around {t0.date()}")
    ax.legend(frameon=False)
    plt.show()