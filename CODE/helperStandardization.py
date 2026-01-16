# ======================= STANDARDIZATION UTILITIES ============================

from typing import Tuple, Dict
import numpy as np
import pandas as pd

def compute_standardization_params(
    df: pd.DataFrame,
    robust: bool = False,
    ddof: int = 1
) -> Dict[str, Tuple[float, float]]:
    """
    Compute per-column (location, scale) parameters.

    robust=False -> mean, sample std (ddof=1)
    robust=True  -> median, MAD*1.4826 (normal-consistent)

    Returns:
        params: {col: (loc, scale)}
    """
    params = {}
    if robust:
        loc = df.median(axis=0, skipna=True)
        mad = (df.sub(loc)).abs().median(axis=0, skipna=True)
        scale = 1.4826 * mad
    else:
        loc = df.mean(axis=0, skipna=True)
        scale = df.std(axis=0, skipna=True, ddof=ddof)

    for col in df.columns:
        s = float(scale.get(col, np.nan))
        # Guard against zero or NaN scale
        if not np.isfinite(s) or s == 0.0:
            s = np.nan
        params[col] = (float(loc.get(col, np.nan)), s)
    return params


def standardize_df(
    df: pd.DataFrame,
    params: Dict[str, Tuple[float, float]] = None,
    robust: bool = False,
    ddof: int = 1
) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, float]]]:
    """
    Z-score each column: (x - loc) / scale, using provided params or computed from df.

    Returns:
        df_std, params
    """
    if params is None:
        params = compute_standardization_params(df, robust=robust, ddof=ddof)
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    for col in df.columns:
        loc, scale = params[col]
        if np.isfinite(loc) and np.isfinite(scale) and scale != 0.0:
            out[col] = (df[col] - loc) / scale
        else:
            # If scale invalid, leave as NaN (safer than dividing by ~0)
            out[col] = np.nan
    return out, params


def inverse_standardize_df(
    df_std: pd.DataFrame,
    params: Dict[str, Tuple[float, float]]
) -> pd.DataFrame:
    """
    Inverse transform: x = df_std * scale + loc
    """
    out = pd.DataFrame(index=df_std.index, columns=df_std.columns, dtype=float)
    for col in df_std.columns:
        loc, scale = params[col]
        if np.isfinite(loc) and np.isfinite(scale) and scale != 0.0:
            out[col] = df_std[col] * scale + loc
        else:
            out[col] = np.nan
    return out


def rolling_standardize_df(
    df: pd.DataFrame,
    window: int = 252,
    min_periods: int = 60,
    center: bool = False
) -> pd.DataFrame:
    """
    Time-varying (rolling) z-score: (x - rolling_mean) / rolling_std.

    Use when you explicitly want dynamic scaling. For VaR modeling you usually
    don't need this (the VaR model handles time-varying volatility), but it's here if desired.
    """
    roll_mean = df.rolling(window=window, min_periods=min_periods, center=center).mean()
    roll_std  = df.rolling(window=window, min_periods=min_periods, center=center).std(ddof=1)
    z = (df - roll_mean).divide(roll_std.replace(0, np.nan))
    return z