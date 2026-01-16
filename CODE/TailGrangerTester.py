import numpy as np
import math
import pandas as pd
import scipy.stats as stats

class TailGrangerTester:
    """
    Hong, Liu & Wang (2009) tail Granger-causality test implemented as a class.
    Keeps the same defaults and output fields as the original function.
    """

    def __init__(self, M=5, kernel='truncated', use_bootstrap=False,
                 B=1000, alpha=0.05, one_sided=True, random_state=None):
        self.M = int(M)
        self.kernel = str(kernel).lower()
        self.use_bootstrap = bool(use_bootstrap)
        self.B = int(B)
        self.alpha = float(alpha)
        self.one_sided = bool(one_sided)
        self._rng = np.random.default_rng(random_state)

    def _weights(self, L: int):
        """
        Return an array of length L with *squared* kernel weights k(j/M)^2 for j=1..L.
        Supported kernels:
        - 'daniell': k^2 = [sin(pi*(j/M)) / (pi*(j/M))]^2
        - 'bartlett': k^2 = (1 - j/M)^2          # standard convention (0 at j=M)
        - 'truncated' (default): k^2 = 1
        """
        if L <= 0:
            return np.array([], dtype=float)

        if self.kernel == 'daniell':
            w = []
            for j in range(1, L+1):
                x = j / float(self.M) if self.M > 0 else 0.0
                if abs(x) < 1e-12:
                    val = 1.0
                else:
                    val = (math.sin(math.pi * x) / (math.pi * x)) ** 2  # already squared
                w.append(val)
            return np.array(w, dtype=float)

        elif self.kernel == 'bartlett':
            # use 1 - j/M; if you prefer 1 - j/(M+1), keep it here AND everywhere else
            return np.array([(1 - (j / float(self.M)))**2 for j in range(1, L+1)], dtype=float)

        # truncated / default
        return np.ones(L, dtype=float)  # already k^2
    

    def _C1T_D1T(self, T: int):
        """
        Hong, Liu & Wang (2009) finite-sample corrections:
        C_{1T}(M) = sum_{j=1}^{L} (1 - j/T) * k(j/M)^2
        D_{1T}(M) = 2 * sum_{j=1}^{L} (1 - j/T)*(1 - (j+1)/T) * [k(j/M)^2]^2
        where L = min(M, T-1).
        Closed forms for 'truncated' are used for speed; others use the sums.
        """
        L = min(self.M, T - 1)
        if L <= 0:
            return 0.0, 1.0  # harmless defaults

        if self.kernel == 'truncated':
            # exact closed forms with L = min(M, T-1)
            C = L * (1.0 - (L + 1.0) / (2.0 * T))
            D = 2.0 * L * (1.0 - (L + 2.0) / T + ((L + 1.0) * (L + 2.0)) / (3.0 * T * T))
            return float(C), float(D)

        js = np.arange(1, L + 1, dtype=float)
        w2 = self._weights(L)         # k^2(j/M)
        C = np.sum((1.0 - js / T) * w2)
        D = 2.0 * np.sum((1.0 - js / T) * (1.0 - (js + 1.0) / T) * (w2 ** 2))
        return float(C), float(D)

    def test(self, Z_source, Z_target):
        """
        Compute test for 'source -> target' tail causality.
        Returns a dict with keys:
          - Q_stat, Z_stat, lags_used
          - (if normal) crit_value, p_value, reject_H0
          - (if bootstrap) crit_value_boot OR crit_interval_boot, p_value_boot, reject_H0
        """
        X = np.asarray(Z_source, dtype=float)
        Y = np.asarray(Z_target, dtype=float)
        if X.shape[0] != Y.shape[0]:
            raise ValueError("Source and target series must have the same length")

        # Drop NaNs
        mask = ~(np.isnan(X) | np.isnan(Y))
        X = X[mask]; Y = Y[mask]
        T = X.shape[0]
        if T < 2:
            raise ValueError("Not enough data after aligning and dropping NaNs.")

        # mu_X = X.mean()
        # mu_Y = Y.mean()

        # # Cross-correlations at lags 1..M
        # rho_vals = []
        # for j in range(1, self.M + 1):
        #     if j >= T:
        #         break
        #     X_lag = X[:-j]
        #     Y_aligned = Y[j:]
        #     cov = np.mean((X_lag - mu_X) * (Y_aligned - mu_Y))
        #     var_X = np.mean((X_lag - mu_X) ** 2)
        #     var_Y = np.mean((Y_aligned - mu_Y) ** 2)
        #     if var_X < 1e-12 or var_Y < 1e-12:
        #         rho_j = 0.0
        #     else:
        #         rho_j = cov / math.sqrt(var_X * var_Y)
        #     rho_vals.append(rho_j)

        alpha_X = X.mean()
        alpha_Y = Y.mean()
        rho_vals = []
        for j in range(1, self.M + 1):
            if j >= T: break
            # T-denominator
            cov = np.sum((X[:-j] - alpha_X) * (Y[j:] - alpha_Y)) / T
            denom = math.sqrt(alpha_X*(1-alpha_X)) * math.sqrt(alpha_Y*(1-alpha_Y))
            rho_vals.append(0.0 if denom < 1e-12 else cov/denom)

        L = len(rho_vals)
        if L == 0:
            # No usable lags → no power; return neutral result
            return {
                "Q_stat": 0.0,
                "Z_stat": 0.0,
                "lags_used": 0,
                "crit_value": stats.norm.ppf(1 - self.alpha) if self.one_sided else stats.norm.ppf(1 - self.alpha/2),
                "p_value": 1.0,
                "reject_H0": False
            }
        
        # after building rho_vals
        L = min(self.M, T - 1)
        rho = np.array(rho_vals[:L], dtype=float)
        w2  = self._weights(L)  # k^2(j/M)

        Q_stat = T * float(np.sum(w2 * (rho ** 2)))
        C1T, D1T = self._C1T_D1T(T)
        Z_stat  = (Q_stat - C1T) / math.sqrt(D1T)

        result = {"Q_stat": Q_stat, "Z_stat": Z_stat, "lags_used": L}

        if not self.use_bootstrap:
            # Normal approximation
            if self.one_sided:
                crit = stats.norm.ppf(1 - self.alpha)
                p_val = 1 - stats.norm.cdf(Z_stat)
                result.update({"crit_value": crit, "p_value": p_val, "reject_H0": Z_stat > crit})
            else:
                crit = stats.norm.ppf(1 - self.alpha / 2)
                p_val_two = 2 * (1 - stats.norm.cdf(abs(Z_stat)))
                result.update({"crit_value": crit, "p_value": p_val_two, "reject_H0": abs(Z_stat) > crit})
            return result

        # Bootstrap (permute X to break cross-dependence)
        sim_stats = np.empty(self.B, dtype=float)
        for b in range(self.B):
            Xp = self._rng.permutation(X)
            alpha_Xp = Xp.mean()
            alpha_Y  = Y.mean()

            rho_sim = []
            for j in range(1, L+1):
                cov = np.sum((Xp[:-j] - alpha_Xp) * (Y[j:] - alpha_Y)) / T  # T-denominator
                denom = math.sqrt(alpha_Xp*(1-alpha_Xp)) * math.sqrt(alpha_Y*(1-alpha_Y))
                r = 0.0 if denom < 1e-12 else (cov / denom)
                rho_sim.append(r)

            Q_sim = T * float(np.sum(w2 * (np.asarray(rho_sim) ** 2)))
            sim_stats[b] = (Q_sim - C1T) / math.sqrt(D1T)

        if self.one_sided:
            crit = float(np.quantile(sim_stats, 1 - self.alpha))
            p_val = float(np.mean(sim_stats > Z_stat))
            result.update({"crit_value_boot": crit, "p_value_boot": p_val, "reject_H0": Z_stat > crit})
        else:
            lower = float(np.quantile(sim_stats, self.alpha / 2))
            upper = float(np.quantile(sim_stats, 1 - self.alpha / 2))
            p_val = float(np.mean(np.abs(sim_stats) > abs(Z_stat)))
            result.update({
                "crit_interval_boot": (lower, upper),
                "p_value_boot": p_val,
                "reject_H0": (Z_stat < lower) or (Z_stat > upper)
            })
        return result
    

    def build_dynamic_adjacency(self, Z_source_df, Z_target_df, month_ends=None, window_years=3, min_obs=None):
        """
        Build a sequence of time-dependent adjacency matrices with a rolling window.

        Parameters
        ----------
        Z_source_df : pd.DataFrame
            Hit series (0/1) for sources (e.g., banks). Index must be datetime-like on the 2-day grid;
            columns are source identifiers.
        Z_target_df : pd.DataFrame
            Hit series (0/1) for targets (e.g., rates). Same index type; columns are target identifiers.
        month_ends : sequence of pd.Timestamp or None
            Dates at which to (re)build the network (typically month-ends). If None, they are inferred
            from the union of indices of Z_source_df and Z_target_df via resample('M').last().
        window_years : int
            Length of the rolling window in years (default 3).
        min_obs : int or None
            Minimum number of aligned, non-NaN observations required to run the test for a pair within
            a window. Defaults to max(self.M + 1, 10).

        Returns
        -------
        dict[pd.Timestamp, pd.DataFrame]
            A dictionary mapping each month-end date to a boolean adjacency DataFrame with index=source
            columns, columns=target columns. Entry (i, j) is True if the test rejects H0 of no
            tail-Granger causality from source i to target j on that window.
        """
        if not isinstance(Z_source_df, pd.DataFrame) or not isinstance(Z_target_df, pd.DataFrame):
            raise TypeError("Z_source_df and Z_target_df must be pandas DataFrames")

        # Ensure DateTimeIndex
        if not isinstance(Z_source_df.index, pd.DatetimeIndex):
            try:
                Z_source_df = Z_source_df.copy()
                Z_source_df.index = pd.to_datetime(Z_source_df.index)
            except Exception as e:
                raise TypeError("Z_source_df index must be datetime-like") from e
        if not isinstance(Z_target_df.index, pd.DatetimeIndex):
            try:
                Z_target_df = Z_target_df.copy()
                Z_target_df.index = pd.to_datetime(Z_target_df.index)
            except Exception as e:
                raise TypeError("Z_target_df index must be datetime-like") from e

        # Align on the union of indices (outer), we will align pairwise within each window anyway.
        Zs = Z_source_df.sort_index()
        Zt = Z_target_df.sort_index()

        # Infer month_ends if not provided
        if month_ends is None:
            common_index = Zs.index.union(Zt.index)
            # Take last available timestamp of each calendar month present in the data
            month_ends = pd.Series(1, index=common_index).resample('M').last().index

        month_ends = pd.Index(pd.to_datetime(month_ends)).sort_values()

        # Default min observations
        if min_obs is None:
            min_obs = max(5*self.M, 50)

        results = {}
        source_cols = list(Zs.columns)
        target_cols = list(Zt.columns)

        for t_end in month_ends:
            t_start = t_end - pd.DateOffset(years=window_years)
            # Window the frames
            Zs_w = Zs.loc[(Zs.index > t_start) & (Zs.index <= t_end)]
            Zt_w = Zt.loc[(Zt.index > t_start) & (Zt.index <= t_end)]

            # Prepare adjacency DataFrame for this month-end
            adj = pd.DataFrame(False, index=source_cols, columns=target_cols, dtype=bool)

            # Loop one X (source) and one Y (target) per time (pairwise)
            for s in source_cols:
                X = Zs_w[s]
                for d in target_cols:
                    Y = Zt_w[d]
                    # Inner align and drop NaNs for the pair within the window
                    pair = pd.concat([X, Y], axis=1, join='inner').dropna()
                    if pair.shape[0] < min_obs:
                        continue  # not enough data for this pair in this window
                    # Reuse the implemented test on numpy arrays
                    res = self.test(pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy())
                    adj.at[s, d] = bool(res.get("reject_H0", False))

            results[pd.Timestamp(t_end)] = adj

        return results