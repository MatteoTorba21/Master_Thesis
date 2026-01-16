import numpy as np
import pandas as pd
import math
from scipy.stats import chi2
from typing import Tuple, Optional, Union, Any, Dict
from dataclasses import dataclass, field
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os
import re
import unicodedata


@dataclass
class VarComputationResult:
    """Container holding VaR outputs, hits and backtesting diagnostics."""

    var: pd.Series | pd.DataFrame
    hits: pd.Series | pd.DataFrame
    backtests: pd.DataFrame
    coverage: pd.DataFrame
    alpha: float
    tail: str
    meta: Dict[str, Any] = field(default_factory=dict)

    def ensure_dataframe(self) -> None:
        """Coerce hits into DataFrame form in-place when convenient downstream."""
        if isinstance(self.hits, pd.Series):
            name = self.hits.name or getattr(self.var, "name", "VaR")
            self.hits = self.hits.to_frame(name=name)


# ---------- Add/extend in your base class VarModelComputation ----------

class VarModelComputation:
    def __init__(self, alpha: float = 0.05, default_tail: str = "left"):
        self.alpha = float(alpha)
        self.default_tail = default_tail  # 'left' for equities; 'right' for rates

    # ---------------- Core helpers you already planned ----------------
    @staticmethod
    def kupiec_test(hits: np.ndarray, alpha: float) -> Tuple[float, float]:
        T = len(hits)
        N = int(np.sum(hits))
        if T == 0 or N == 0 or N == T:
            return np.nan, np.nan
        pi_hat = N / T
        logL_pi = N * np.log(pi_hat) + (T - N) * np.log(1 - pi_hat)
        logL_alpha = N * np.log(alpha) + (T - N) * np.log(1 - alpha)
        LR_uc = -2 * (logL_alpha - logL_pi)
        pval = 1 - chi2.cdf(LR_uc, df=1)
        return LR_uc, pval

    @staticmethod
    def christoffersen_test(hits: np.ndarray) -> Tuple[float, float]:
        h = hits.astype(int)
        N00 = N01 = N10 = N11 = 0
        for t in range(1, len(h)):
            i, j = h[t-1], h[t]
            if i == 0 and j == 0: N00 += 1
            if i == 0 and j == 1: N01 += 1
            if i == 1 and j == 0: N10 += 1
            if i == 1 and j == 1: N11 += 1
        N0, N1 = N00 + N01, N10 + N11
        if N0 == 0 or N1 == 0:
            return np.nan, np.nan
        p01 = N01 / N0
        p11 = N11 / N1
        p = (N01 + N11) / (N0 + N1)
        def _slog(x): return np.log(x) if 0 < x < 1 else -np.inf
        logL_un = (N00 * _slog(1 - p01) + N01 * _slog(p01) +
                   N10 * _slog(1 - p11) + N11 * _slog(p11))
        logL_re = ((N00 + N10) * _slog(1 - p) + (N01 + N11) * _slog(p))
        LR_ind = -2 * (logL_re - logL_un)
        pval = 1 - chi2.cdf(LR_ind, df=1)
        return LR_ind, pval

    def compute_hits(
        self,
        y: pd.Series | pd.DataFrame,
        var_series: pd.Series | pd.DataFrame,
        tail: Optional[str] = None,
        oos_start: Optional[pd.Timestamp] = None,
    ) -> pd.Series | pd.DataFrame:
        """Build exceedance indicators aligned with the supplied VaR."""
        tail = (tail or self.default_tail).lower()

        var_df = pd.DataFrame(var_series)
        y_df = pd.DataFrame(y)

        y_df = y_df.reindex(index=var_df.index)

        # Align columns by name, preserving ordering from var_df
        missing_cols = [c for c in var_df.columns if c not in y_df.columns]
        if missing_cols:
            y_df = y_df.reindex(columns=list(y_df.columns) + missing_cols)
        y_df = y_df[var_df.columns]

        comp = (y_df > var_df) if tail == "right" else (y_df < var_df)
        comp = comp.where(var_df.notna(), other=pd.NA).astype("boolean")

        if oos_start is not None:
            oos_start = pd.Timestamp(oos_start)
            comp.loc[comp.index < oos_start] = pd.NA

        hits = comp.astype("Int8")
        if isinstance(var_series, pd.Series) or (len(var_df.columns) == 1 and isinstance(y, pd.Series)):
            col_name = var_df.columns[0]
            return hits.iloc[:, 0].rename(col_name)
        return hits

    def package_result(
        self,
        y: pd.Series | pd.DataFrame,
        var_series: pd.Series | pd.DataFrame,
        *,
        tail: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        hits: Optional[pd.Series | pd.DataFrame] = None,
    ) -> VarComputationResult:
        tail = (tail or self.default_tail).lower()
        if hits is None:
            hits_obj = self.compute_hits(y, var_series, tail=tail)
        else:
            hits_obj = hits

        hits_df = pd.DataFrame(hits_obj)
        coverage = self.summarize_hits(hits_df, self.alpha)
        backtests = self.backtests_by_column(hits_df)

        if isinstance(var_series, pd.Series) and isinstance(hits_obj, pd.DataFrame):
            hits_obj = hits_obj.iloc[:, 0].rename(var_series.name)

        result = VarComputationResult(
            var=var_series,
            hits=hits_obj,
            backtests=backtests,
            coverage=coverage,
            alpha=self.alpha,
            tail=tail,
            meta=meta or {},
        )
        return result

    @staticmethod
    def summarize_hits(hits_df: pd.DataFrame, alpha: float) -> pd.DataFrame:
        T = hits_df.notna().sum(axis=0)
        N = hits_df.fillna(0).sum(axis=0)
        coverage = (N / T).astype(float)
        out = pd.DataFrame({"T": T, "N": N, "coverage": coverage})
        out["target_alpha"] = alpha
        out["coverage_diff"] = out["coverage"] - alpha
        return out

    def backtests_by_column(self, Z: pd.DataFrame, alpha: Optional[float] = None) -> pd.DataFrame:
        alpha = float(alpha if alpha is not None else self.alpha)
        rows = []
        for col in Z.columns:
            h = Z[col].dropna().astype(int).values
            if h.size == 0:
                continue
            LR_uc, p_uc = self.kupiec_test(h, alpha)
            LR_ind, p_ind = self.christoffersen_test(h)
            if np.isnan(LR_uc) or np.isnan(LR_ind):
                LR_cc, p_cc = np.nan, np.nan
            else:
                LR_cc = LR_uc + LR_ind
                p_cc = 1 - chi2.cdf(LR_cc, df=2)
            rows.append({
                "series": str(col),
                "coverage": h.mean() if h.size else np.nan,
                "LR_uc": LR_uc, "p_uc": p_uc,
                "LR_ind": LR_ind, "p_ind": p_ind,
                "LR_cc": LR_cc, "p_cc": p_cc
            })
        if not rows:
            return pd.DataFrame(columns=["coverage","LR_uc","p_uc","LR_ind","p_ind","LR_cc","p_cc"])
        return (pd.DataFrame(rows)
                .set_index("series")
                .sort_values(["p_cc","p_uc"], ascending=[True, True]))

    # ------------------------- Plotting methods -------------------------

    def plot_var_report(
        self,
        y: pd.Series,
        var: pd.Series,
        hits: Optional[pd.Series] = None,
        *,
        alpha: Optional[float] = None,
        roll: int = 252,
        title: Optional[str] = None,
        model_name: Optional[str] = None,
        tail: Optional[str] = None,
        savepath: Optional[str] = None,
        figsize: Tuple[float,float] = (20, 10),
        show: bool = False,
    ):
        """
        Single-page diagnostic (generic, not tied to CAViaR):
          (1) y_t vs VaR_t with exceedances
          (2) rolling exceedance rate vs target alpha + overall coverage
          (3) table with Kupiec/Christoffersen stats
        """
        # 0) alpha / tail defaults
        alpha = float(alpha if alpha is not None else self.alpha)
        tail = (tail or self.default_tail).lower()

        # 1) Align and build hits if not provided
        s = pd.Series(y, dtype=float).dropna()
        v = pd.Series(var, dtype=float).dropna()
        idx = s.index.intersection(v.index)
        s = s.loc[idx]
        v = v.loc[idx]
        if hits is None:
            Z = self.compute_hits(s, v, tail=tail)
        else:
            Z = pd.Series(hits, index=pd.Index(hits.index)).dropna()
            Z = Z.loc[idx].astype(int)
        h = pd.Series(Z, dtype=int)

        # 2) Rolling coverage
        minp = max(20, roll // 5)
        roll_cov = h.rolling(roll, min_periods=minp).mean()

        # 3) Backtests
        N = int(h.sum()); T = int(h.count()); cov = float(h.mean())
        LR_uc, p_uc = self.kupiec_test(h.values, alpha)
        LR_ind, p_ind = self.christoffersen_test(h.values)
        if np.isnan(LR_uc) or np.isnan(LR_ind):
            LR_cc, p_cc = np.nan, np.nan
        else:
            LR_cc = LR_uc + LR_ind
            p_cc = 1 - chi2.cdf(LR_cc, df=2)

        # 4) Figure
        fig = plt.figure(figsize=figsize, constrained_layout=False)
        gs = GridSpec(3, 1, height_ratios=[2.5, 1.6, 1.2], hspace=0.35, figure=fig)

        # (A) Time series
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(s.index, s.values, lw=0.9, label='y')
        ax1.plot(v.index, v.values, lw=1.2, ls='--', label=f'VaR (α={alpha:.2%})')
        ex_idx = s.index[h.values == 1]
        if len(ex_idx):
            ax1.scatter(ex_idx, s.loc[ex_idx].values, s=18, marker='o',
                        edgecolors='k', facecolors='none', label='exceedances')
        ttl = title or f"{model_name or 'VaR Model'} — {('left' if tail=='left' else 'right')}-tail α={alpha:.2%}"
        ax1.set_title(ttl)
        ax1.set_ylabel('Level')
        ax1.legend(frameon=False, ncol=3, fontsize=9)

        # (B) Rolling coverage
        ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
        ax2.plot(roll_cov.index, roll_cov.values, lw=1.1, label=f'Rolling hit rate ({roll}d)')
        ax2.axhline(alpha, lw=1.0, ls='--', label='Target α')
        ax2.axhline(cov, lw=0.8, ls=':', label=f'Overall {cov:.2%}')
        ax2.set_ylabel('Exceedance rate')
        ax2.legend(frameon=False, ncol=3, fontsize=9)

        # (C) Backtest table
        ax3 = fig.add_subplot(gs[2, 0])
        ax3.axis('off')
        lines = [
            f"Sample T = {T:,} | Exceedances N = {N:,} | Coverage = {cov:.2%}",
            f"Kupiec LR_uc = {LR_uc:.3f}  (p = {p_uc:.3f})",
            f"Christoffersen LR_ind = {LR_ind:.3f}  (p = {p_ind:.3f})",
            f"Conditional coverage LR_cc = {LR_cc:.3f}  (p = {p_cc:.3f})"
        ]
        ax3.text(0.01, 0.85, "Backtesting summary", fontsize=11, weight='bold')
        for i, L in enumerate(lines, start=0):
            ax3.text(0.02, 0.65 - 0.12 * i, L, fontsize=10)

        if savepath:
            os.makedirs(os.path.dirname(savepath), exist_ok=True)
            fig.savefig(savepath, bbox_inches='tight')
            plt.close(fig)
        elif show:
            plt.show()
        return fig
    
    def _safe_fname(name: str) -> str:
        """
        Make a string safe to use as a filename:
        - Normalize unicode to ASCII
        - Replace separators and invalid chars with '_'
        - Collapse repeats and trim dots/underscores
        """
        s = str(name)
        # Normalize to ASCII
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
        # Replace path separators
        s = s.replace(os.sep, "_")
        if os.path.altsep:
            s = s.replace(os.path.altsep, "_")
        # Remove anything not alnum, dot, dash, underscore
        s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
        # Collapse multiple underscores
        s = re.sub(r"_+", "_", s).strip("._")
        return s or "file"


    def save_var_reports(
        self,
        y_df: pd.DataFrame,
        var_df: pd.DataFrame,
        hits_df: Optional[pd.DataFrame] = None,
        *,
        alpha: Optional[float] = None,
        tail: Optional[str] = None,
        outdir: str = "reports",
        model_tag: str = "VaR",
        roll: int = 252
    ):
        """
        Batch one-pager per column (like your save_caviar_reports but generic).
        """
        alpha = float(alpha if alpha is not None else self.alpha)
        tail = (tail or self.default_tail).lower()
        os.makedirs(outdir, exist_ok=True)

        for col in var_df.columns:
            key = str(col)
            y = y_df[col].dropna()
            v = var_df[col].dropna()
            idx = y.index.intersection(v.index)
            if len(idx) == 0:
                continue
            y_al, v_al = y.loc[idx], v.loc[idx]
            h_al = None
            if hits_df is not None and key in hits_df.columßns:
                h_al = hits_df[key].dropna()
                h_al = h_al.loc[idx] if len(h_al.index.intersection(idx)) else None
            fname = self._safe_fname(f"{model_tag}_a{alpha:.3f}_{key}.pdf")
            self.plot_var_report(
                y=y_al, var=v_al, hits=h_al, alpha=alpha, roll=roll,
                model_name=model_tag, tail=tail,
                title=f"{key} — {model_tag} (α={alpha:.2%})",
                savepath=os.path.join(outdir, fname)
            )

    def plot_panel_small_multiples(
        self,
        y_df: pd.DataFrame,
        var_df: pd.DataFrame,
        hits_df: pd.DataFrame,
        *,
        alpha: Optional[float] = None,
        ncols: int = 3,
        width_per_ax: float = 4.0,
        height_per_ax: float = 2.4,
        sharex: bool = True,
        date_from=None,
        date_to=None,
        show_legend: bool = False,
        outpath: Optional[str] = None,
        show: bool = False,
        tag: str = "VaR"
    ):
        """
        Compact grid per column: plot y, VaR, exceedances, and annotate coverage & LR_cc p-value.
        (Adapted from your plot_caviar_small_multiples, but model-agnostic.)
        """
        cols = [c for c in var_df.columns if c in y_df.columns and c in hits_df.columns]
        if len(cols) == 0:
            raise ValueError("No overlap among y_df, var_df, hits_df columns.")

        n = len(cols)
        nrows = math.ceil(n / ncols)
        figsize = (ncols * width_per_ax, nrows * height_per_ax)

        fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, sharex=sharex)
        axs = np.array(axs).reshape(-1)

        for i, col in enumerate(cols):
            ax = axs[i]
            y = y_df[col].dropna()
            v = var_df[col].dropna()
            h = hits_df[col].dropna()
            idx = y.index.intersection(v.index).intersection(h.index)
            if date_from is not None:
                idx = idx[idx >= pd.Timestamp(date_from)]
            if date_to is not None:
                idx = idx[idx <= pd.Timestamp(date_to)]
            if len(idx) == 0:
                ax.axis('off')
                continue
            s, q, Z = y.loc[idx], v.loc[idx], h.loc[idx].astype(int)

            ax.plot(s.index, s.values, lw=0.8, label='y')
            ax.plot(q.index, q.values, lw=1.0, ls='--', label=f"VaR (α={float(alpha or self.alpha):.0%})")
            ex_idx = s.index[Z.values == 1]
            if len(ex_idx):
                ax.scatter(ex_idx, s.loc[ex_idx].values, s=10, marker='o',
                           facecolors='none', edgecolors='k')

            cov = float(Z.mean())
            # Compute LR_cc p from scratch here for annotation
            LR_uc, p_uc = self.kupiec_test(Z.values, float(alpha or self.alpha))
            LR_ind, p_ind = self.christoffersen_test(Z.values)
            if np.isnan(LR_uc) or np.isnan(LR_ind):
                p_cc = np.nan
            else:
                LR_cc = LR_uc + LR_ind
                p_cc = 1 - chi2.cdf(LR_cc, df=2)

            ax.text(0.01, 0.95, f"cov={cov:.2%}\nLR_cc p={p_cc:.3f}",
                    transform=ax.transAxes, va='top', ha='left', fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='0.7', lw=0.5))

            ax.set_title(str(col), fontsize=9)
            if i % ncols == 0:
                ax.set_ylabel("Level")
            if show_legend and i == 0:
                ax.legend(frameon=False, fontsize=8)

        # Hide any unused axes
        for j in range(i + 1, len(axs)):
            axs[j].axis('off')

        fig.suptitle(tag, y=0.995, fontsize=11)
        fig.tight_layout()
        if outpath:
            fig.savefig(outpath, bbox_inches='tight')
            plt.close(fig)
        elif show:
            plt.show()
        return fig

    def plot_avg_rolling_hits(
        self,
        hits_df: pd.DataFrame,
        *,
        window: int = 252,
        min_periods: Optional[int] = None,
        alpha: Optional[float] = None,
        title: Optional[str] = None,
        savepath: Optional[str] = None,
        show: bool = False,
        # Add two default cmap parameters for future use: tab20b and tab20c
        #
        cmap: Optional[Union[str, plt.Colormap]] = 'tab20b',
        cmap2: Optional[Union[str, plt.Colormap]] = 'tab20c'
    ):
        """
        Plot the *average* rolling hit rate across series:
          1) per-series rolling mean of hits
          2) average across columns (single summary curve)
        This is the calibration-style plot you asked for.
        """
        alpha = float(alpha if alpha is not None else self.alpha)
        min_periods = int(min_periods if min_periods is not None else max(60, window // 5))

        # Rolling mean per series, then cross-sectional average
        roll_per_series = (hits_df.astype(float)
                           .rolling(window=window, min_periods=min_periods)
                           .mean())
        # avg_roll = roll_per_series.mean(axis=1)
        # Remove NaN rows (no series had enough data)
        roll_per_series = roll_per_series.dropna(how='all')

        fig, ax = plt.subplots(figsize=(11.7, 6.5))
        for i, col in enumerate(roll_per_series.columns):
            if i < 20:
                color = plt.get_cmap(cmap)(i % 20)
            else:
                color = plt.get_cmap(cmap2)(i % 20)
            ax.plot(roll_per_series.index, roll_per_series[col], lw=1.2, label=str(col), color=color)
        # ax.plot(avg_roll.index, avg_roll.values, lw=1.2, label=f'Avg rolling hit rate ({window}d)')
        # ax.plot(roll_per_series.index, roll_per_series.values, lw=1.2, label=f'Avg rolling hit rate ({window}d)')
        ax.axhline(alpha, ls='--', lw=1.0, label='Target α')
        ax.set_title(title or f"Average rolling hit rate — window={window}, α={alpha:.2%}", fontsize=50)
        # Set legend with column names
        ax.set_ylabel("Rolling hit rate", fontsize=30)
        ax.set_xlabel("Date", fontsize=30)
        # # set legend in the best place
        # ax.legend(frameon=False, ncol=3, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.1))
        # Place legend outside on the right and split it into multiple columns if needed
        ax.legend(
            frameon=False,
            fontsize=15,
            loc='center left',
            bbox_to_anchor=(1.02, 0.5),   # (x offset = 1.02 → right side, y offset = 0.5 → vertically centered)
            ncol=math.ceil(len(roll_per_series.columns) / 10)  # max 10 entries per column
        )
        fig.subplots_adjust(right=0.80)  

        if savepath:
            os.makedirs(os.path.dirname(savepath), exist_ok=True)
            fig.savefig(savepath, bbox_inches='tight')
            plt.close(fig)
        elif show:
            plt.show()
        return fig
