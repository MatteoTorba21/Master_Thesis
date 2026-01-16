from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any
from scipy.stats import genpareto
from arch import arch_model
from VarModelComputation import VarModelComputation, VarComputationResult

class GarchEVTModel(VarModelComputation):
    """
    VaR via GARCH(1,1) + EVT (GPD on standardized residuals).
    - If use_rolling=False: fit once on the full series and return VaR_t = mu + sigma_t * q_resid(α)
    - If use_rolling=True : refit on rolling windows and produce OOS VaR with periodic refits.

    Parameters
    ----------
    alpha : float
        Tail probability (e.g., 0.05 for 5% VaR).
    use_rolling : bool
        If True, rolling re-estimation; else single fit on whole series.
    window : int or str (offset)
        Rolling window size if `use_rolling=True`. If int → number of obs; if offset like '3Y' → time span.
    refit_freq : str or int
        Frequency of refits when rolling. 'M' (monthly), 'W' (weekly), or an integer N (every N obs).
    thr_prob : float
        Left-tail threshold probability used to define EVT tail (default 0.10 → 10% quantile).
    """
    def __init__(self, alpha: float = 0.05, use_rolling: bool = False, window: int | str = 756,
                 refit_freq: str | int = 'M', thr_prob: float = 0.10):
        super().__init__(alpha=alpha)
        self.use_rolling = bool(use_rolling)
        self.window = window
        self.refit_freq = refit_freq
        self.thr_prob = float(thr_prob)

    # ----------------------------- public API -----------------------------
    def compute_var(self, series: pd.Series | pd.DataFrame, tail: str = 'left') -> VarComputationResult:
        """Compute VaR and diagnostics, returning a unified result container."""
        tail = tail.lower()

        if isinstance(series, pd.DataFrame):
            if series.shape[1] == 0:
                empty = pd.DataFrame(index=series.index, columns=series.columns, dtype=float)
                return self.package_result(series, empty, tail=tail, meta={'per_series': {}})

            per_meta: Dict[str, Any] = {}
            var_cols = []
            for col in series.columns:
                res_col = self._compute_series_result(series[col], tail)
                per_meta[col] = res_col.meta
                if isinstance(res_col.var, pd.Series):
                    var_cols.append(res_col.var.rename(col))
                else:
                    var_cols.append(res_col.var.iloc[:, 0].rename(col))

            var_df = pd.concat(var_cols, axis=1).reindex(series.index)
            var_df = var_df.reindex(columns=series.columns)
            meta_top = {'per_series': per_meta, 'use_rolling': self.use_rolling, 'tail': tail}
            result = self.package_result(series, var_df, tail=tail, meta=meta_top)
            return result

        return self._compute_series_result(series, tail)

    # ----------------------------- helpers -----------------------------
    def _compute_series_result(self, series: pd.Series, tail: str) -> VarComputationResult:
        s = pd.Series(series, copy=True).astype(float)
        name = s.name
        valid = s.dropna()
        if valid.empty:
            empty_var = pd.Series(index=s.index, dtype=float, name=name)
            return self.package_result(s, empty_var, tail=tail, meta={'status': 'no_data'})

        flip = (tail == 'right')
        y = -valid if flip else valid

        if self.use_rolling:
            var_core, meta = self._var_from_rolling(y)
        else:
            var_core, meta = self._var_from_full_sample(y)

        var_series = -var_core if flip else var_core
        var_series = var_series.reindex(s.index)
        var_series.name = name

        meta.update({'use_rolling': self.use_rolling, 'tail': tail})
        return self.package_result(s, var_series, tail=tail, meta=meta)

    def _var_from_full_sample(self, y: pd.Series) -> tuple[pd.Series, Dict[str, Any]]:
        model = self._fit_garch_evt(y)
        mu = model['mu']; omega = model['omega']; a1 = model['alpha1']; b1 = model['beta1']
        q_resid = model['resid_quantile']

        n = len(y)
        sigma = np.zeros(n, dtype=float)
        resid = np.zeros(n, dtype=float)

        denom = max(1e-6, 1.0 - a1 - b1)
        sigma[0] = float(np.sqrt(max(1e-12, omega / denom)))
        resid[0] = float(y.iloc[0] - mu)
        for t in range(1, n):
            resid[t] = float(y.iloc[t] - mu)
            sigma[t] = float(np.sqrt(omega + a1 * resid[t - 1] ** 2 + b1 * sigma[t - 1] ** 2 + 1e-12))

        var_values = mu + sigma * q_resid
        var_series = pd.Series(var_values, index=y.index, dtype=float, name=y.name)
        meta = {
            'mu': mu,
            'omega': omega,
            'alpha1': a1,
            'beta1': b1,
            'resid_quantile': q_resid,
        }
        return var_series, meta

    def _var_from_rolling(self, y: pd.Series) -> tuple[pd.Series, Dict[str, Any]]:
        dates = y.index
        n = len(dates)
        var_series = pd.Series(index=dates, dtype=float)

        offset = None
        if isinstance(self.window, int):
            init_size = min(int(self.window), n)
            start_idx = 0
            end_idx = init_size - 1
        else:
            offset = self._to_offset(self.window)
            start_idx = 0
            end_candidate = dates[0] + offset
            end_idx = dates.searchsorted(end_candidate, side='right') - 1
        end_idx = max(0, min(end_idx, n - 1))

        init_data = y.iloc[start_idx:end_idx + 1]
        model = self._fit_garch_evt(init_data)
        mu = model['mu']; omega = model['omega']; a1 = model['alpha1']; b1 = model['beta1']
        q_resid = model['resid_quantile']
        last_resid = model['last_resid']; last_sigma = model['last_sigma']

        m = len(init_data)
        sigma_hist = np.zeros(m, dtype=float)
        denom = max(1e-6, 1.0 - a1 - b1)
        sigma_hist[0] = float(np.sqrt(max(1e-12, omega / denom)))
        for t in range(1, m):
            r_tm1 = float(init_data.iloc[t - 1] - mu)
            sigma_hist[t] = float(np.sqrt(omega + a1 * (r_tm1 ** 2) + b1 * sigma_hist[t - 1] ** 2 + 1e-12))
        var_series.iloc[start_idx:end_idx + 1] = mu + sigma_hist * q_resid

        if isinstance(self.refit_freq, str):
            next_refit_date = dates[end_idx] + pd.tseries.frequencies.to_offset(self.refit_freq)
            next_refit_idx = None
        else:
            next_refit_idx = end_idx + int(self.refit_freq)
            next_refit_date = None

        fits = 1
        for t in range(end_idx + 1, n):
            current_date = dates[t]
            need_refit = False
            if isinstance(self.refit_freq, str):
                if (next_refit_date is not None) and (current_date >= next_refit_date):
                    need_refit = True
            else:
                if (next_refit_idx is not None) and (t >= next_refit_idx):
                    need_refit = True

            if need_refit:
                if isinstance(self.window, int):
                    start_idx = max(0, t - int(self.window))
                else:
                    start_period = current_date - offset
                    start_idx = dates.searchsorted(start_period, side='left')

                train_slice = y.iloc[start_idx:t]
                model = self._fit_garch_evt(train_slice)
                mu = model['mu']; omega = model['omega']; a1 = model['alpha1']; b1 = model['beta1']
                q_resid = model['resid_quantile']
                last_resid = model['last_resid']; last_sigma = model['last_sigma']
                fits += 1

                if isinstance(self.refit_freq, str):
                    next_refit_date = current_date + pd.tseries.frequencies.to_offset(self.refit_freq)
                else:
                    next_refit_idx = t + int(self.refit_freq)

            sigma_t = float(np.sqrt(omega + a1 * (last_resid ** 2) + b1 * (last_sigma ** 2) + 1e-12))
            var_series.iloc[t] = mu + sigma_t * q_resid
            last_resid = float(y.iloc[t] - mu)
            last_sigma = sigma_t

        meta = {
            'mu': mu,
            'omega': omega,
            'alpha1': a1,
            'beta1': b1,
            'resid_quantile': q_resid,
            'fits_performed': fits,
        }
        return var_series, meta

    @staticmethod
    def _to_offset(value: str) -> pd.DateOffset:
        up = value.upper()
        if up.endswith('Y'):
            return pd.DateOffset(years=int(up[:-1]))
        return pd.tseries.frequencies.to_offset(value)

    # ----------------------------- internals -----------------------------
    def _fit_garch_evt(self, y: pd.Series) -> Dict[str, Any]:
        """
        Fit GARCH(1,1) on y and EVT (GPD) on the left tail of standardized residuals.
        Returns:
          {
            'mu', 'omega', 'alpha1', 'beta1',
            'last_resid', 'last_sigma',
            'resid_quantile'   # left-tail quantile of residuals at level alpha
          }
        """
        # GARCH(1,1) with constant mean and normal innovations
        am = arch_model(y, p=1, q=1, o=0, mean='Constant', dist='normal')
        res = am.fit(disp='off')

        params = res.params
        mu = float(params.get('mu', 0.0))
        omega = float(params['omega'])
        alpha1 = float(params['alpha[1]'])
        beta1  = float(params['beta[1]'])

        cond_vol = res.conditional_volatility
        resid = res.resid  # y - mu (since mean='Constant')
        std_resid = (resid / cond_vol).dropna().values

        # EVT threshold on left tail: thr_prob quantile (negative)
        thr_prob = self.thr_prob
        threshold = np.quantile(std_resid, thr_prob)
        exceedances = -std_resid[std_resid < threshold]  # X = -(resid), positive magnitudes
        thresh_X = -threshold

        # GPD fit on exceedances
        if len(exceedances) < 5:
            # fallback: very few exceedances → approximate with mean excess
            xi = 0.0
            beta_scale = float(np.mean(exceedances)) if len(exceedances) > 0 else 0.0
        else:
            xi, loc, beta_scale = genpareto.fit(exceedances, floc=0.0)

        # Conditional tail prob beyond threshold for the α-quantile
        # p_tail = α / thr_prob  (see POT algebra)
        p_tail = max(1e-8, float(self.alpha / max(1e-8, thr_prob)))

        # Quantile of exceedance X at probability p_tail
        if abs(xi) > 1e-12:
            quantile_excess = (beta_scale / xi) * (p_tail ** (-xi) - 1.0)
        else:
            # xi → 0 limit
            quantile_excess = beta_scale * np.log(1.0 / p_tail)

        X_quantile = float(thresh_X + quantile_excess)  # positive
        resid_quantile = -X_quantile                      # back to residual domain (negative)

        last_resid = float(resid.iloc[-1])
        last_sigma = float(cond_vol.iloc[-1])

        return {
            'mu': mu,
            'omega': omega, 'alpha1': alpha1, 'beta1': beta1,
            'last_resid': last_resid, 'last_sigma': last_sigma,
            'resid_quantile': resid_quantile
        }
