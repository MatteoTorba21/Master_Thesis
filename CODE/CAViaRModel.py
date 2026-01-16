from __future__ import annotations
from attr import dataclass
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Tuple
from scipy.optimize import minimize
from scipy.stats import chi2
from VarModelComputation import VarModelComputation, VarComputationResult


@dataclass
class CAViaRResult:
    alpha: float
    spec: str
    beta: np.ndarray
    q: pd.Series           # conditional α-quantile series (same length as y)
    hits: pd.Series        # 1{ y_t < q_t }
    coverage: float        # mean(hits)
    backtests: Dict[str, Any]  # LR_uc, LR_ind, LR_cc, pvals
    nobs: int
    success: bool
    message: str

class CAViaRModel(VarModelComputation):
    """
    Engle & Manganelli (2004) CAViaR model implemented as a child of VarModelComputation.

    Inherits:
      - kupiec_test, christoffersen_test, compute_hits, plotting utilities, etc.

    Adds:
      - Full CAViaR fitting API (static fit and rolling/oos fit)
      - Internal recursion and objective as in your original CAViaREstimator
    """

    # ------------------------------ ctor ------------------------------
    def __init__(
        self,
        alpha: float = 0.05,
        spec: str = "AS",
        q0: Optional[float] = None,
        maxiter: int = 5000,
        random_starts: int = 3,
        seed: int = 42,
        enforce_as_signs: bool = False,
        ewma_halflife: Optional[int] = None,
        loss_weights: Optional[np.ndarray] = None,
        calibrate_intercept: bool = True,
        use_rolling: bool = True,
        window: int = 756,
        refit_interval: str | int = "monthly",
    ):
        super().__init__(alpha=alpha)
        self.spec = str(spec).upper()
        assert self.spec in {"SAV", "AS", "ADAPTIVE"}, "spec must be one of {'SAV','AS','ADAPTIVE'}"
        self.q0 = q0
        self.maxiter = int(maxiter)
        self.random_starts = max(1, int(random_starts))
        self.seed = int(seed)
        self.enforce_as_signs = bool(enforce_as_signs)
        self.ewma_halflife = ewma_halflife
        self.loss_weights = loss_weights
        self.calibrate_intercept = bool(calibrate_intercept)
        self.use_rolling = bool(use_rolling)
        self.window = window
        self.refit_interval = refit_interval

        # Fit cache (optional)
        self._beta_: Optional[np.ndarray] = None
        self._result_: Optional[CAViaRResult] = None

    # ------------------------ internal helpers ------------------------
    @staticmethod
    def _pinball_loss(u: np.ndarray, alpha: float) -> np.ndarray:
        """ρ_α(u) = (α - 1{u<0}) * u"""
        return (alpha - (u < 0.0).astype(float)) * u

    def _build_weights(self, T: int) -> np.ndarray:
        """Return per-time-step weights (EWMA or user-provided)."""
        if self.loss_weights is not None:
            w = np.asarray(self.loss_weights, dtype=float)
            return (w / np.nanmean(w))[:T]
        if self.ewma_halflife is None:
            return np.ones(T, dtype=float)
        lam = 0.5 ** (1.0 / float(self.ewma_halflife))
        w = lam ** np.arange(T - 1, -1, -1, dtype=float)  # newest gets largest weight
        return w / np.nanmean(w)

    def _q_from_beta(self, y: np.ndarray, beta: np.ndarray, alpha: float, q0: float) -> np.ndarray:
        """Quantile recursion per spec."""
        T = len(y)
        q = np.empty(T, dtype=float)
        q[0] = q0

        if self.spec == "SAV":
            b0, b1, b2 = beta
            for t in range(1, T):
                q[t] = b0 + b1 * q[t - 1] + b2 * np.abs(y[t - 1])

        elif self.spec == "AS":
            b0, b1, b2, b3 = beta
            for t in range(1, T):
                yp = y[t - 1] if y[t - 1] > 0.0 else 0.0
                yn = y[t - 1] if y[t - 1] < 0.0 else 0.0
                q[t] = b0 + b1 * q[t - 1] + b2 * yp + b3 * yn

        elif self.spec == "ADAPTIVE":
            b0, b1 = beta
            for t in range(1, T):
                ind = float(y[t - 1] < q[t - 1])
                q[t] = q[t - 1] + b0 + b1 * (alpha - ind)

        return q

    def _objective(self, beta: np.ndarray, y: np.ndarray, alpha: float, q0: float) -> float:
        """Nelder–Mead objective with pinball loss, EWMA weighting, and mild penalties."""
        # sanity on β1 to avoid explosive recursions
        if self.spec in {"SAV", "AS"}:
            b1 = float(beta[1])
            if (not np.isfinite(b1)) or (b1 <= -0.999) or (b1 >= 0.999):
                return 1e300

        # non-negativity for AS slopes if requested
        if self.spec == "AS" and self.enforce_as_signs:
            _, _, b2, b3 = beta
            if (b2 < 0.0) or (b3 < 0.0):
                return 1e300

        # build q, guard against numerical issues
        q = self._q_from_beta(y, beta, alpha, q0)
        if not np.all(np.isfinite(q)):
            return 1e300

        # robust scale
        s = np.nanmedian(np.abs(y))
        if not np.isfinite(s) or s <= 0:
            s = np.nanstd(y) or 1.0
        if np.max(np.abs(q)) > 1e6 * s:
            return 1e300

        # loss + weights
        u = y - q
        loss = self._pinball_loss(u, alpha)
        w = self._build_weights(len(y))
        loss = w * loss

        # mild penalties to stabilize fit
        pen_q = 1e-4 * np.mean((q / s) ** 2)
        pen_b = 1e-6 * np.sum(beta ** 2)

        return float(np.sum(loss) + len(y) * (pen_q + pen_b))

    def _calibrate_intercept(self, y: np.ndarray, beta: np.ndarray, alpha: float, q0: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Optional post-fit intercept shift so in-sample hit rate equals alpha (SAV/AS).
        """
        if self.spec not in {"SAV", "AS"} or not self.calibrate_intercept:
            q = self._q_from_beta(y, beta, alpha, q0)
            return beta, q

        q = self._q_from_beta(y, beta, alpha, q0)
        u = y - q
        # find c s.t. mean(1{u < -c}) = alpha  ->  c = -Q_u(alpha)
        c = -np.quantile(u, alpha)
        b0, b1 = float(beta[0]), float(beta[1])
        b0_adj = b0 + (1.0 - b1) * c
        beta_adj = beta.copy()
        beta_adj[0] = b0_adj
        q_adj = self._q_from_beta(y, beta_adj, alpha, q0)
        return beta_adj, q_adj

    # ------------------------------ API ------------------------------
    def fit(self, y: pd.Series) -> CAViaRResult:
        """
        Fit on a 1D Series y (returns or transformed series), return CAViaRResult.
        """
        s = pd.Series(y).astype(float).dropna()
        idx = s.index
        yv = s.values
        T = len(yv)
        if T < 100:
            raise ValueError("Need at least ~100 observations to fit a CAViaR model reliably.")

        # initial q0 as empirical α-quantile of a warm-up slice if not provided
        if self.q0 is None:
            warm = min(250, max(50, T // 5))
            q0 = float(np.quantile(yv[:warm], self.alpha))
        else:
            q0 = float(self.q0)

        # parameter dimension & starting values
        if self.spec == "SAV":
            p = 3
            beta0 = np.array([q0, 0.85, 0.10], dtype=float)
        elif self.spec == "AS":
            p = 4
            beta0 = np.array([q0, 0.85, 0.10, 0.10], dtype=float)
        else:  # ADAPTIVE
            p = 2
            beta0 = np.array([0.0, 0.10], dtype=float)

        # multi-start Nelder–Mead
        best = (np.inf, None)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.random_starts):
            bstart = beta0 + 0.1 * rng.standard_normal(p)
            res = minimize(
                fun=self._objective,
                x0=bstart,
                args=(yv, self.alpha, q0),
                method="Nelder-Mead",
                options=dict(maxiter=self.maxiter, xatol=1e-6, fatol=1e-6, disp=False),
            )
            if res.fun < best[0]:
                best = (res.fun, res)

        res = best[1]
        beta_hat = np.asarray(res.x, dtype=float)

        # build q, optionally intercept-calibrated
        if self.calibrate_intercept:
            beta_hat, q = self._calibrate_intercept(yv, beta_hat, self.alpha, q0)
        else:
            q = self._q_from_beta(yv, beta_hat, self.alpha, q0)

        q_series = pd.Series(q, index=idx, dtype=float, name='VaR')
        y_series = pd.Series(yv, index=idx, dtype=float, name='y')
        hits_series = self.compute_hits(y_series, q_series, tail=self.default_tail)
        hits_numeric = hits_series.astype('Float64')
        coverage = float(hits_numeric.mean(skipna=True))

        h_clean = hits_series.dropna().astype(int).values

        # backtests via base-class helpers
        LR_uc, p_uc = self.kupiec_test(h_clean, self.alpha)
        LR_ind, p_ind = self.christoffersen_test(h_clean)
        if np.isnan(LR_uc) or np.isnan(LR_ind):
            LR_cc, p_cc = np.nan, np.nan
        else:
            LR_cc = LR_uc + LR_ind
            p_cc = 1 - chi2.cdf(LR_cc, df=2)

        result = CAViaRResult(
            alpha=self.alpha,
            spec=self.spec,
            beta=beta_hat.copy(),
            q=q_series,
            hits=hits_series.astype("Int8"),
            coverage=coverage,
            backtests={
                "LR_uc": LR_uc, "p_uc": p_uc,
                "LR_ind": LR_ind, "p_ind": p_ind,
                "LR_cc": LR_cc, "p_cc": p_cc,
            },
            nobs=T,
            success=bool(res.success),
            message=str(res.message),
        )

        # cache
        self._beta_ = beta_hat.copy()
        self._result_ = result
        return result

    def fit_rolling(
        self,
        y: pd.Series,
        window: Optional[int] = None,
        refit_interval: str | int | None = None,
    ) -> CAViaRResult:
        """
        Rolling/out-of-sample CAViaR:
          - fit on first `window` observations
          - then refit either 'monthly' (first obs of each month) or every `int` steps
          - produce full q_t and hits_t; coverage/backtests reported on OOS (t >= window)
        """
        window = int(window if window is not None else self.window)
        refit_interval = refit_interval if refit_interval is not None else self.refit_interval

        s = pd.Series(y).astype(float).dropna()
        n = len(s)
        if n < window:
            raise ValueError("Data length is less than the rolling window size.")

        q_series = pd.Series(index=s.index, dtype=float)
        hits_series = pd.Series(index=s.index, dtype="Int8")

        # 1) initial fit on the first window
        init_data = s.iloc[:window]
        init_res = self.fit(init_data)
        # display the beta hat vector with 4 decimal figures
        print(f"\nBeta Hat: Beta_0 = {init_res.beta[0]:.4f}; Beta_1 = {init_res.beta[1]:.4f}; Beta_2 = {init_res.beta[2]:.4f}; Beta_3 = {init_res.beta[3]:.4f}\n\n")
        q_series.iloc[:window] = init_res.q.values
        hits_series.iloc[:window] = init_res.hits.values

        # track last_q and current params
        last_q = float(q_series.iloc[window - 1])
        current_params = np.asarray(init_res.beta, dtype=float)

        # 2) rolling forecasting
        for t in range(window, n):
            do_refit = False
            if isinstance(refit_interval, int):
                if (t - window) % int(refit_interval) == 0:
                    do_refit = True
            elif refit_interval == "monthly":
                if s.index[t].month != s.index[t - 1].month:
                    do_refit = True
            else:
                raise ValueError("refit_interval must be 'monthly' or an int.")

            if do_refit:
                # refit on last `window` obs
                start_idx = max(0, t - window)
                train_slice = s.iloc[start_idx:t]  # up to t-1 inclusive
                ref_res = self.fit(train_slice)
                # optional intercept calibration: already applied inside fit()
                current_params = np.asarray(ref_res.beta, dtype=float)
                # use new params to compute q_t
                if self.spec == "SAV":
                    q_t = current_params[0] + current_params[1] * q_series.iloc[t - 1] + current_params[2] * abs(s.iloc[t - 1])
                elif self.spec == "AS":
                    yp = s.iloc[t - 1] if s.iloc[t - 1] > 0.0 else 0.0
                    yn = s.iloc[t - 1] if s.iloc[t - 1] < 0.0 else 0.0
                    q_t = current_params[0] + current_params[1] * q_series.iloc[t - 1] + current_params[2] * yp + current_params[3] * yn
                else:  # ADAPTIVE
                    ind = 1.0 if s.iloc[t - 1] < q_series.iloc[t - 1] else 0.0
                    q_t = q_series.iloc[t - 1] + current_params[0] + current_params[1] * (self.alpha - ind)
            else:
                # one-step recursion with current_params
                if self.spec == "SAV":
                    q_t = current_params[0] + current_params[1] * last_q + current_params[2] * abs(s.iloc[t - 1])
                elif self.spec == "AS":
                    yp = s.iloc[t - 1] if s.iloc[t - 1] > 0.0 else 0.0
                    yn = s.iloc[t - 1] if s.iloc[t - 1] < 0.0 else 0.0
                    q_t = current_params[0] + current_params[1] * last_q + current_params[2] * yp + current_params[3] * yn
                else:  # ADAPTIVE
                    ind = 1.0 if s.iloc[t - 1] < last_q else 0.0
                    q_t = last_q + current_params[0] + current_params[1] * (self.alpha - ind)

            q_series.iloc[t] = q_t
            hits_series.iloc[t] = 1 if s.iloc[t] < q_t else 0
            last_q = q_t

        # 3) OOS backtests (from window onward)
        oos_hits_series = hits_series.iloc[window:].dropna().astype(int)
        oos_hits = oos_hits_series.values
        coverage = float(oos_hits_series.mean()) if len(oos_hits_series) else np.nan
        LR_uc, p_uc = self.kupiec_test(oos_hits, self.alpha)
        LR_ind, p_ind = self.christoffersen_test(oos_hits)
        if np.isnan(LR_uc) or np.isnan(LR_ind):
            LR_cc, p_cc = np.nan, np.nan
        else:
            LR_cc = LR_uc + LR_ind
            p_cc = 1 - chi2.cdf(LR_cc, df=2)

        result = CAViaRResult(
            alpha=self.alpha,
            spec=self.spec,
            beta=current_params.copy(),
            q=q_series.astype(float),
            hits=hits_series.astype("Int8"),
            coverage=coverage,
            backtests={
                "LR_uc": LR_uc, "p_uc": p_uc,
                "LR_ind": LR_ind, "p_ind": p_ind,
                "LR_cc": LR_cc, "p_cc": p_cc,
            },
            nobs=len(oos_hits),
            success=True,
            message=f"Rolling fit completed (window={window}, refit={refit_interval})",
        )

        self._beta_ = current_params.copy()
        self._result_ = result
        return result

    # ----------------------------- unified API -----------------------------
    def compute_var(
        self,
        series: pd.Series | pd.DataFrame,
        tail: str = 'left',
        *,
        use_rolling: Optional[bool] = None,
        window: Optional[int] = None,
        refit_interval: str | int | None = None,
    ) -> VarComputationResult:
        tail = tail.lower()
        use_roll = self.use_rolling if use_rolling is None else bool(use_rolling)
        window_val = window if window is not None else self.window
        refit_val = refit_interval if refit_interval is not None else self.refit_interval

        if isinstance(series, pd.DataFrame):
            if series.shape[1] == 0:
                empty = pd.DataFrame(index=series.index, columns=series.columns, dtype=float)
                meta = {
                    'per_series': {},
                    'use_rolling': use_roll,
                    'window': window_val if use_roll else None,
                    'refit_interval': refit_val if use_roll else None,
                    'tail': tail,
                    'spec': self.spec,
                }
                return self.package_result(series, empty, tail=tail, meta=meta)

            per_meta: Dict[str, Any] = {}
            var_cols = []
            for col in series.columns:
                print(f"Processing series '{col}'...")
                res_col = self._compute_series_result(series[col], tail, use_roll, window_val, refit_val)
                per_meta[col] = res_col.meta
                if isinstance(res_col.var, pd.Series):
                    var_cols.append(res_col.var.rename(col))
                else:
                    var_cols.append(res_col.var.iloc[:, 0].rename(col))

            var_df = pd.concat(var_cols, axis=1).reindex(series.index)
            var_df = var_df.reindex(columns=series.columns)
            meta = {
                'per_series': per_meta,
                'use_rolling': use_roll,
                'window': window_val if use_roll else None,
                'refit_interval': refit_val if use_roll else None,
                'tail': tail,
                'spec': self.spec,
            }
            return self.package_result(series, var_df, tail=tail, meta=meta)

        return self._compute_series_result(series, tail, use_roll, window_val, refit_val)

    def _compute_series_result(
        self,
        series: pd.Series,
        tail: str,
        use_roll: bool,
        window: Optional[int],
        refit_interval: str | int | None,
    ) -> VarComputationResult:
        s = pd.Series(series, copy=True).astype(float)
        name = s.name
        valid = s.dropna()
        if valid.empty:
            empty = pd.Series(index=s.index, dtype=float, name=name)
            meta = {
                'status': 'no_data',
                'spec': self.spec,
                'use_rolling': use_roll,
                'window': window if use_roll else None,
                'refit_interval': refit_interval if use_roll else None,
                'tail': tail,
            }
            return self.package_result(s, empty, tail=tail, meta=meta)

        flip = (tail == 'right')
        y_fit = -valid if flip else valid

        if use_roll:
            res = self.fit_rolling(y_fit, window=window, refit_interval=refit_interval)
        else:
            res = self.fit(y_fit)

        q_series = res.q.astype(float)
        var_series = -q_series if flip else q_series
        var_series = var_series.reindex(s.index)
        var_series.name = name
        var_series = var_series.astype(float)

        meta = {
            'spec': self.spec,
            'beta': res.beta.tolist(),
            'success': res.success,
            'message': res.message,
            'nobs': res.nobs,
            'coverage_model': res.coverage,
            'backtests_model': res.backtests,
            'use_rolling': use_roll,
            'window': window if use_roll else None,
            'refit_interval': refit_interval if use_roll else None,
            'tail': tail,
        }

        return self.package_result(s, var_series, tail=tail, meta=meta)
