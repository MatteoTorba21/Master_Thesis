import numpy as np
import pandas as pd
import networkx as nx
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Iterable
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.colors import ListedColormap
from networkx.algorithms.community import greedy_modularity_communities


@dataclass
class StaticTailNetworks:
    bank_to_swap: pd.DataFrame
    swap_to_bank: pd.DataFrame
    bank_to_swap_negative: Optional[pd.DataFrame] = None
    swap_to_bank_negative: Optional[pd.DataFrame] = None


class TailNetworkBuilder:
    """Utility for constructing static tail-causality adjacency matrices."""

    def __init__(self, tester):
        self.tester = tester

    def _build_matrix(self, source_hits: pd.DataFrame, target_hits: pd.DataFrame) -> pd.DataFrame:
        if source_hits is None or target_hits is None:
            return pd.DataFrame()
        common_index = source_hits.index.intersection(target_hits.index)
        src = source_hits.loc[common_index]
        tgt = target_hits.loc[common_index]
        matrix = pd.DataFrame(False, index=src.columns, columns=tgt.columns)
        for s in src.columns:
            X = src[s].values
            for t in tgt.columns:
                Y = tgt[t].values
                res = self.tester.test(X, Y)
                matrix.loc[s, t] = bool(res.get("reject_H0", False))
        return matrix.astype(bool)

    def build_static(
        self,
        eq_hits: pd.DataFrame,
        rate_hits: pd.DataFrame,
        rate_hits_negative: Optional[pd.DataFrame] = None,
    ) -> StaticTailNetworks:
        bank_to_swap = self._build_matrix(eq_hits, rate_hits)
        swap_to_bank = self._build_matrix(rate_hits, eq_hits)
        bank_to_swap_neg = None
        swap_to_bank_neg = None
        if rate_hits_negative is not None and not rate_hits_negative.empty:
            bank_to_swap_neg = self._build_matrix(eq_hits, rate_hits_negative)
            swap_to_bank_neg = self._build_matrix(rate_hits_negative, eq_hits)
        return StaticTailNetworks(
            bank_to_swap=bank_to_swap,
            swap_to_bank=swap_to_bank,
            bank_to_swap_negative=bank_to_swap_neg,
            swap_to_bank_negative=swap_to_bank_neg,
        )


class TailNetworkCentrality:
    """Centrality metrics and hedging effectiveness utilities."""

    @staticmethod
    def build_graph(
        adj_bank_to_swap: Optional[pd.DataFrame],
        adj_swap_to_bank: Optional[pd.DataFrame],
        *,
        edge_weight: float = 1.0,
    ) -> nx.DiGraph:
        G = nx.DiGraph()
        if adj_bank_to_swap is not None and not adj_bank_to_swap.empty:
            banks = list(adj_bank_to_swap.index)
            swaps = list(adj_bank_to_swap.columns)
        elif adj_swap_to_bank is not None and not adj_swap_to_bank.empty:
            banks = list(adj_swap_to_bank.columns)
            swaps = list(adj_swap_to_bank.index)
        else:
            return G
        G.add_nodes_from((b, {"type": "bank"}) for b in banks)
        G.add_nodes_from((s, {"type": "swap"}) for s in swaps)
        if adj_bank_to_swap is not None and not adj_bank_to_swap.empty:
            true_edges = adj_bank_to_swap.stack()
            G.add_edges_from(
                (b, s, {"edge_type": "bank_to_swap", "weight": edge_weight})
                for (b, s), flag in true_edges.items() if bool(flag)
            )
        if adj_swap_to_bank is not None and not adj_swap_to_bank.empty:
            true_edges = adj_swap_to_bank.stack()
            G.add_edges_from(
                (s, b, {"edge_type": "swap_to_bank", "weight": edge_weight})
                for (s, b), flag in true_edges.items() if bool(flag)
            )
        return G

    @staticmethod
    def centrality_table(graph: nx.DiGraph) -> pd.DataFrame:
        if graph.number_of_nodes() == 0:
            return pd.DataFrame(columns=[
                "type", "in_degree", "out_degree", "in_strength", "out_strength",
                "betweenness", "pagerank", "hits_hub", "hits_authority"# ,
                # "HII_bank", "RTI_rate"
            ])
        types = nx.get_node_attributes(graph, "type")
        in_deg = dict(graph.in_degree())
        out_deg = dict(graph.out_degree())
        nodes = list(graph.nodes())
        in_str = {n: 0.0 for n in nodes}
        out_str = {n: 0.0 for n in nodes}
        for u, v, data in graph.edges(data=True):
            w = float(data.get("weight", 1.0))
            out_str[u] += w
            in_str[v] += w
        betw = nx.betweenness_centrality(graph, normalized=True, weight=None) if graph.number_of_edges() else {n: 0.0 for n in nodes}
        pagerank = nx.pagerank(graph, alpha=0.85, weight="weight") if graph.number_of_edges() else {n: 0.0 for n in nodes}
        hubs, auth = nx.hits(graph, max_iter=200, tol=1e-8, normalized=True) if graph.number_of_edges() else ({n: 0.0 for n in nodes}, {n: 0.0 for n in nodes})
        # rate_nodes = [n for n, t in types.items() if t in ("swap", "rate")]
        # bank_nodes = [n for n, t in types.items() if t == "bank"]
        # total_hub = sum(hubs.get(r, 0.0) for r in rate_nodes) or 1.0
        # hub_norm = {r: hubs.get(r, 0.0) / total_hub for r in rate_nodes}
        # total_auth = sum(auth.get(b, 0.0) for b in bank_nodes) or 1.0
        # auth_norm = {b: auth.get(b, 0.0) / total_auth for b in bank_nodes}
        # hii = {}
        # rti = {}
        # for u, v, data in graph.edges(data=True):
        #     if types.get(u) in ("swap", "rate") and types.get(v) == "bank" and data.get("edge_type") == "swap_to_bank":
        #         hii[v] = hii.get(v, 0.0) + float(data.get("weight", 1.0)) * hub_norm.get(u, 0.0)
        #         rti[u] = rti.get(u, 0.0) + float(data.get("weight", 1.0)) * auth_norm.get(v, 0.0)
        # max_hii = max(hii.values()) if hii else 1.0
        # max_rti = max(rti.values()) if rti else 1.0
        # hii = {b: (val / max_hii if max_hii > 0 else 0.0) for b, val in hii.items()}
        # rti = {s: (val / max_rti if max_rti > 0 else 0.0) for s, val in rti.items()}
        df = pd.DataFrame({
            "type": pd.Series(types),
            "in_degree": pd.Series(in_deg, dtype=float),
            "out_degree": pd.Series(out_deg, dtype=float),
            "in_strength": pd.Series(in_str, dtype=float),
            "out_strength": pd.Series(out_str, dtype=float),
            "betweenness": pd.Series(betw, dtype=float),
            "pagerank": pd.Series(pagerank, dtype=float),
            "hits_hub": pd.Series(hubs, dtype=float),
            "hits_authority": pd.Series(auth, dtype=float),
            # "HII_bank": pd.Series(hii, dtype=float),
            # "RTI_rate": pd.Series(rti, dtype=float),
        })
        cols = ["type", "in_degree", "out_degree", "in_strength", "out_strength",
                "betweenness", "pagerank", "hits_hub", "hits_authority"# , "HII_bank", "RTI_rate"
                ]
        return df[cols].sort_index()

    @staticmethod
    def compute_rate_risk_weights(
        par_swap_delta_bp: pd.DataFrame,
        Z_rt_tail: pd.DataFrame,
        *,
        alpha: float = 0.10,
        beta_vol: float = 1.0,
        gamma_mat: float = 0.5,
        delta_tail: float = 1.0,
        normalize: str = "mean1",
    ) -> pd.DataFrame:
        idx = par_swap_delta_bp.index.intersection(Z_rt_tail.index)
        d_bp = par_swap_delta_bp.loc[idx]
        rows = []
        for rate in Z_rt_tail.columns:
            vol = float(d_bp[rate].dropna().std(ddof=1)) if rate in d_bp else np.nan
            tail_freq = float(Z_rt_tail[rate].dropna().mean())
            maturity = TailNetworkCentrality._parse_maturity(rate)
            currency = TailNetworkCentrality._parse_currency(rate)
            rows.append((rate, currency, maturity, vol, tail_freq))
        df = pd.DataFrame(rows, columns=["rate", "currency", "maturity_years", "vol_bp", "tail_freq"]).set_index("rate")
        eps = 1e-8
        mu_vol = np.nanmean(df["vol_bp"].values)
        df["w_vol"] = (df["vol_bp"] / max(mu_vol, eps)).clip(lower=eps)
        mu_mat = np.nanmean(df["maturity_years"].values)
        df["w_mat"] = (df["maturity_years"] / max(mu_mat, eps)).clip(lower=eps)
        df["w_tail"] = (df["tail_freq"].clip(lower=alpha) / alpha).clip(lower=eps)
        df["rate_weight_raw"] = (df["w_vol"] ** beta_vol) * (df["w_mat"] ** gamma_mat) * (df["w_tail"] ** delta_tail)
        if normalize == "mean1":
            df["rate_weight"] = df["rate_weight_raw"] / np.nanmean(df["rate_weight_raw"].values)
        elif normalize == "zscore":
            m = np.nanmean(df["rate_weight_raw"].values)
            s = np.nanstd(df["rate_weight_raw"].values, ddof=1)
            df["rate_weight"] = (df["rate_weight_raw"] - m) / (s if s > eps else 1.0)
        else:
            df["rate_weight"] = df["rate_weight_raw"]
        return df

    @staticmethod
    def make_bank_centrality_table(
        adj_matrix_swap_to_bank: pd.DataFrame,
        par_swap_delta_bp: pd.DataFrame,
        Z_rt_tail: pd.DataFrame,
        *,
        alpha: float = 0.10,
        beta_vol: float = 1.0,
        gamma_mat: float = 0.5,
        delta_tail: float = 1.0,
        pagerank_alpha: float = 0.85,
    ) -> Tuple[pd.DataFrame, nx.DiGraph, pd.DataFrame]:
        rate_weights = TailNetworkCentrality.compute_rate_risk_weights(
            par_swap_delta_bp=par_swap_delta_bp,
            Z_rt_tail=Z_rt_tail,
            alpha=alpha,
            beta_vol=beta_vol,
            gamma_mat=gamma_mat,
            delta_tail=delta_tail,
            normalize="mean1",
        )
        G = nx.DiGraph()
        for bank in adj_matrix_swap_to_bank.columns:
            G.add_node(bank, type="bank")
        for rate in adj_matrix_swap_to_bank.index:
            G.add_node(rate, type="swap", currency=rate_weights.loc[rate, "currency"] if rate in rate_weights.index else "UNK")
        for rate in adj_matrix_swap_to_bank.index:
            weight = float(rate_weights.loc[rate, "rate_weight"]) if rate in rate_weights.index else 1.0
            for bank, flag in adj_matrix_swap_to_bank.loc[rate].items():
                if bool(flag):
                    G.add_edge(rate, bank, weight=weight)
        indegree = adj_matrix_swap_to_bank.sum(axis=0).rename("in_degree")
        hedging = {}
        for bank in adj_matrix_swap_to_bank.columns:
            incoming = adj_matrix_swap_to_bank.index[adj_matrix_swap_to_bank[bank].astype(bool)]
            hedging[bank] = float(rate_weights.loc[incoming, "rate_weight"].sum()) if len(incoming) else 0.0
        hedging = pd.Series(hedging, name="HedgingIneff")
        hubs, auth = nx.hits(G, max_iter=200, tol=1e-8, normalized=True) if G.number_of_edges() else ({}, {})
        auth_series = pd.Series({bank: auth.get(bank, 0.0) for bank in adj_matrix_swap_to_bank.columns}, name="HITS_authority")
        pr = nx.pagerank(G, alpha=pagerank_alpha, weight="weight") if G.number_of_edges() else {}
        pr_series = pd.Series({bank: pr.get(bank, 0.0) for bank in adj_matrix_swap_to_bank.columns}, name="PageRank_w")
        bank_table = pd.concat([indegree, hedging, auth_series, pr_series], axis=1).fillna(0.0)
        def _z(col):
            s = col.std(ddof=1)
            return (col - col.mean()) / (s if s > 1e-12 else 1.0)
        bank_table["HedgingIneff_z"] = _z(bank_table["HedgingIneff"])
        bank_table["Authority_z"] = _z(bank_table["HITS_authority"])
        bank_table["PageRank_w_z"] = _z(bank_table["PageRank_w"])
        bank_table = bank_table.sort_values("HedgingIneff", ascending=False)
        return bank_table, G, rate_weights

    @staticmethod
    def _parse_currency(rate_name: str) -> str:
        import re
        match = re.match(r"^(USD|EUR|JPY|GBP|CHF|CAD)", str(rate_name).upper())
        return match.group(1) if match else "UNK"

    @staticmethod
    def _parse_maturity(rate_name: str) -> float:
        import re
        s = str(rate_name).upper()
        m_years = re.search(r"(\d+)\s*Y", s)
        if m_years:
            return float(m_years.group(1))
        m_ons = re.search(r"(\d+)\s*ON", s)
        if m_ons:
            return float(m_ons.group(1))
        m_months = re.search(r"(\d+)\s*M", s)
        if m_months:
            return float(m_months.group(1)) / 12.0
        if "MON" in s:
            return 0.25
        return 1.0
        
    @staticmethod
    def compute_bank_shock_weights(
        bank_returns: pd.DataFrame,
        Z_eq_tail: pd.DataFrame,
        *,
        alpha: float = 0.10,
        theta_vol: float = 1.0,     # exponent for bank return volatility
        phi_tail: float = 1.0,      # exponent for tail frequency
        psi_sev: float = 1.0,       # exponent for conditional tail severity
        normalize: str = "mean1",
    ) -> pd.DataFrame:
        """
        Build an 'economic' weight per bank measuring how strong its negative-return
        shocks are, combining: overall volatility, tail-event frequency, and the
        average magnitude of returns during tail events.
        """
        # Align on time
        idx = bank_returns.index.intersection(Z_eq_tail.index)
        r = bank_returns.loc[idx]
        Z = Z_eq_tail.loc[idx].astype(float)

        rows = []
        for bank in Z.columns:
            if bank not in r.columns:
                continue
            series = pd.to_numeric(r[bank], errors="coerce").dropna()
            z_hits = pd.to_numeric(Z[bank], errors="coerce").reindex(series.index).fillna(0.0)

            vol = float(series.std(ddof=1)) if len(series) else np.nan
            tail_freq = float(z_hits.mean()) if len(z_hits) else np.nan

            # Conditional tail severity (mean absolute drop on tail days; guard with eps)
            if z_hits.sum() > 0:
                sev = float(series[z_hits > 0].abs().mean())
            else:
                sev = np.nan

            rows.append((bank, vol, tail_freq, sev))

        df = pd.DataFrame(rows, columns=["bank", "vol", "tail_freq", "tail_sev"]).set_index("bank")

        # Robust positive scaling
        eps = 1e-8
        mu_vol = np.nanmean(df["vol"].values)
        mu_sev = np.nanmean(df["tail_sev"].values)

        df["w_vol"]  = (df["vol"]       / max(mu_vol, eps)).clip(lower=eps)
        # Clip tail frequency from below by alpha so “rare but present” tails are not zeroed
        df["w_tail"] = (df["tail_freq"].clip(lower=alpha) / alpha).clip(lower=eps)
        df["w_sev"]  = (df["tail_sev"]  / max(mu_sev, eps)).clip(lower=eps)

        df["bank_weight_raw"] = (df["w_vol"] ** theta_vol) * (df["w_tail"] ** phi_tail) * (df["w_sev"] ** psi_sev)

        if normalize == "mean1":
            df["bank_weight"] = df["bank_weight_raw"] / np.nanmean(df["bank_weight_raw"].values)
        elif normalize == "zscore":
            m = np.nanmean(df["bank_weight_raw"].values)
            s = np.nanstd(df["bank_weight_raw"].values, ddof=1)
            df["bank_weight"] = (df["bank_weight_raw"] - m) / (s if s > eps else 1.0)
        else:
            df["bank_weight"] = df["bank_weight_raw"]

        return df

    @staticmethod
    def make_rate_centrality_table(
        adj_matrix_bank_to_swap: pd.DataFrame,   # banks (rows) -> rates (cols), booleans
        bank_returns: pd.DataFrame,              # bank equity returns (aligned with Z_eq_tail)
        Z_eq_tail: pd.DataFrame,                 # bank negative-tail indicators (same shape/time as bank_returns)
        *,
        alpha: float = 0.10,
        theta_vol: float = 1.0,
        phi_tail: float = 1.0,
        psi_sev: float = 1.0,
        pagerank_alpha: float = 0.85,
    ) -> Tuple[pd.DataFrame, nx.DiGraph, pd.DataFrame]:
        """
        Rate-centric mirror of make_bank_centrality_table.
        - Builds a bank→rate graph with edge weights from 'bank shock weights'.
        - Computes a rate 'BankShockReception' (sum of incoming bank weights),
          HITS authority for rates, weighted PageRank for rates, and z-scores.

        Returns:
            rates_table (DataFrame, index=rates),
            G (DiGraph),
            bank_weights (DataFrame with 'bank_weight' per bank)
        """
        # Compute per-bank shock weights from banks' negative-return behavior
        bank_weights = TailNetworkCentrality.compute_bank_shock_weights(
            bank_returns=bank_returns,
            Z_eq_tail=Z_eq_tail,
            alpha=alpha,
            theta_vol=theta_vol,
            phi_tail=phi_tail,
            psi_sev=psi_sev,
            normalize="mean1",
        )

        # Build bank→rate weighted graph
        G = nx.DiGraph()
        banks = list(adj_matrix_bank_to_swap.index)
        rates = list(adj_matrix_bank_to_swap.columns)

        for b in banks:
            G.add_node(b, type="bank")
        for r in rates:
            G.add_node(r, type="swap")

        for bank in banks:
            w = float(bank_weights.loc[bank, "bank_weight"]) if bank in bank_weights.index else 1.0
            for rate, flag in adj_matrix_bank_to_swap.loc[bank].items():
                if bool(flag):
                    G.add_edge(bank, rate, weight=w, edge_type="bank_to_swap")

        # Rate metrics
        # In-degree = number of banks pointing to the rate
        indegree_rate = adj_matrix_bank_to_swap.sum(axis=0).rename("in_degree")

        # BankShockReception = sum of incoming bank weights for each rate
        reception = {}
        for rate in rates:
            incoming_banks = adj_matrix_bank_to_swap.index[adj_matrix_bank_to_swap[rate].astype(bool)]
            reception[rate] = float(bank_weights.loc[incoming_banks, "bank_weight"].sum()) if len(incoming_banks) else 0.0
        reception = pd.Series(reception, name="BankShockReception")

        # HITS (rates are authorities in a bank->rate graph)
        hubs, auth = nx.hits(G, max_iter=200, tol=1e-8, normalized=True) if G.number_of_edges() else ({}, {})
        auth_series = pd.Series({rate: auth.get(rate, 0.0) for rate in rates}, name="HITS_authority")

        # Weighted PageRank for rates
        pr = nx.pagerank(G, alpha=pagerank_alpha, weight="weight") if G.number_of_edges() else {}
        pr_series = pd.Series({rate: pr.get(rate, 0.0) for rate in rates}, name="PageRank_w")

        # Assemble rate table + z-scores
        rates_table = pd.concat([indegree_rate, reception, auth_series, pr_series], axis=1).fillna(0.0)

        def _z(col: pd.Series) -> pd.Series:
            s = col.std(ddof=1)
            return (col - col.mean()) / (s if s > 1e-12 else 1.0)

        rates_table["Reception_z"]   = _z(rates_table["BankShockReception"])
        rates_table["Authority_z"]   = _z(rates_table["HITS_authority"])
        rates_table["PageRank_w_z"]  = _z(rates_table["PageRank_w"])

        rates_table = rates_table.sort_values("BankShockReception", ascending=False)
        return rates_table, G, bank_weights
    

    @staticmethod
    def unified_bipartite_centrality(
        A_b2s: pd.DataFrame,               # banks (rows) -> rates (cols), booleans
        A_s2b: pd.DataFrame,               # rates (rows) -> banks (cols), booleans
        *,
        focus: str = "banks",              # "banks" or "rates"
        add_weights: bool = True,
        # --- inputs to build rate->bank edge weights ---
        par_swap_delta_bp: Optional[pd.DataFrame] = None,
        Z_rt_tail: Optional[pd.DataFrame] = None,
        beta_vol: float = 1.0,
        gamma_mat: float = 0.5,
        delta_tail: float = 1.0,
        # --- inputs to build bank->rate edge weights ---
        bank_returns: Optional[pd.DataFrame] = None,
        Z_eq_tail: Optional[pd.DataFrame] = None,
        theta_vol: float = 1.0,
        phi_tail: float = 1.0,
        psi_sev: float = 1.0,
        # --- shared params ---
        alpha: float = 0.10,
        pagerank_alpha: float = 0.85,
    ) -> Tuple[pd.DataFrame, nx.DiGraph, Optional[Dict[str, pd.DataFrame]]]:
        """
        Build a bipartite bank-rate network and compute a centrality table
        for the chosen node type (banks or rates), with optional economic weights.

        Returns:
            table (DataFrame): metrics for the focus nodes (banks or rates)
            G (nx.DiGraph):    full bipartite graph (both directions present)
            weights_info:      dict with {'rate_weights', 'bank_weights'} if add_weights=True, else None
        """
        focus = str(focus).lower()
        assert focus in {"banks", "rates"}, "focus must be 'banks' or 'rates'"

        # --- Prepare node sets ---
        banks = sorted(list(set(A_s2b.columns) | set(A_b2s.index)))
        rates = sorted(list(set(A_s2b.index)    | set(A_b2s.columns)))

        # --- Compute weights (both directions) if requested ---
        rate_weights_df: Optional[pd.DataFrame] = None
        bank_weights_df: Optional[pd.DataFrame] = None
        rate_weights_map: Dict[str, float] = {}
        bank_weights_map: Dict[str, float] = {}

        if add_weights:
            if par_swap_delta_bp is None or Z_rt_tail is None:
                raise ValueError("add_weights=True requires par_swap_delta_bp and Z_rt_tail.")
            rate_weights_df = TailNetworkCentrality.compute_rate_risk_weights(
                par_swap_delta_bp=par_swap_delta_bp,
                Z_rt_tail=Z_rt_tail,
                alpha=alpha,
                beta_vol=beta_vol,
                gamma_mat=gamma_mat,
                delta_tail=delta_tail,
                normalize="mean1",
            )
            rate_weights_map = rate_weights_df["rate_weight"].to_dict()

            if bank_returns is None or Z_eq_tail is None:
                raise ValueError("add_weights=True requires bank_returns and Z_eq_tail.")
            bank_weights_df = TailNetworkCentrality.compute_bank_shock_weights(
                bank_returns=bank_returns,
                Z_eq_tail=Z_eq_tail,
                alpha=alpha,
                theta_vol=theta_vol,
                phi_tail=phi_tail,
                psi_sev=psi_sev,
                normalize="mean1",
            )
            bank_weights_map = bank_weights_df["bank_weight"].to_dict()

        # --- Build full bipartite graph (both directions) ---
        G = nx.DiGraph()
        G.add_nodes_from((b, {"type": "bank"}) for b in banks)
        G.add_nodes_from((r, {"type": "swap"}) for r in rates)

        # swap -> bank edges (A_s2b) weighted by rate weights (if any)
        for r in A_s2b.index:
            for b, flag in A_s2b.loc[r].items():
                if bool(flag):
                    w = float(rate_weights_map.get(r, 1.0)) if add_weights else 1.0
                    G.add_edge(r, b, weight=w, edge_type="swap_to_bank")

        # bank -> swap edges (A_b2s) weighted by bank weights (if any)
        for b in A_b2s.index:
            for r, flag in A_b2s.loc[b].items():
                if bool(flag):
                    w = float(bank_weights_map.get(b, 1.0)) if add_weights else 1.0
                    G.add_edge(b, r, weight=w, edge_type="bank_to_swap")

        # --- Centralities computed on the full graph (so hubs & authorities are informative) ---
        nodes_focus = banks if focus == "banks" else rates

        # Degrees (unweighted)
        in_deg  = pd.Series(dict(G.in_degree()),  dtype=float).reindex(nodes_focus).fillna(0.0).rename("in_degree")
        out_deg = pd.Series(dict(G.out_degree()), dtype=float).reindex(nodes_focus).fillna(0.0).rename("out_degree")

        # Strengths (weighted sums of edge weights)
        in_str  = pd.Series(0.0, index=nodes_focus)
        out_str = pd.Series(0.0, index=nodes_focus)
        for u, v, data in G.edges(data=True):
            w = float(data.get("weight", 1.0))
            if v in in_str.index:   in_str.loc[v]  += w
            if u in out_str.index:  out_str.loc[u] += w
        in_str.name, out_str.name = "in_strength", "out_strength"

        # For the unweighted case, explicitly set strengths == degrees (per spec)
        if not add_weights:
            in_str  = in_deg.copy().rename("in_strength")
            out_str = out_deg.copy().rename("out_strength")

        # Betweenness 
        if not add_weights:
            # (unweighted – avoids treating higher weights as longer distances)
            betw = pd.Series(nx.betweenness_centrality(G, normalized=True, weight=None),
                             dtype=float).reindex(nodes_focus).fillna(0.0).rename("betweenness")
        else:
            # (weighted – higher weights imply stronger connections, hence shorter distances)
            betw = pd.Series(nx.betweenness_centrality(G, normalized=True, weight="weight"),
                             dtype=float).reindex(nodes_focus).fillna(0.0).rename("betweenness")

        # PageRank (weighted if add_weights, else unweighted)
        pr = nx.pagerank(G, alpha=pagerank_alpha, weight=("weight" if add_weights else None)) if G.number_of_edges() else {}
        pr = pd.Series(pr, dtype=float).reindex(nodes_focus).fillna(0.0).rename("PageRank")

        # HITS (networkx.hits uses the adjacency with weights implicitly)
        hubs, auth = (nx.hits(G, max_iter=200, tol=1e-8, normalized=True)
                      if G.number_of_edges() else ({}, {}))
        hubs_s = pd.Series(hubs, dtype=float).reindex(nodes_focus).fillna(0.0).rename("hits_hub")
        auth_s = pd.Series(auth, dtype=float).reindex(nodes_focus).fillna(0.0).rename("hits_authority")

        # Focus-specific weighted reception metric (only when add_weights=True)
        extra_cols = []
        if add_weights:
            if focus == "banks":
                # Hedging Inefficiency = sum of incoming rate weights on swap->bank edges
                hedging = {}
                for b in nodes_focus:
                    if b in A_s2b.columns:
                        incoming_rates = A_s2b.index[A_s2b[b].astype(bool)]
                        hedging[b] = float(sum(rate_weights_map.get(r, 0.0) for r in incoming_rates))
                    else:
                        hedging[b] = 0.0
                hedging = pd.Series(hedging, name="Hedging Inefficiency")
                extra_cols.append(hedging)
                rec_for_z = hedging.rename("Reception (z) base")
            else:  # focus == "rates"
                # Bank Shock Reception = sum of incoming bank weights on bank->swap edges
                reception = {}
                for r in nodes_focus:
                    if r in A_b2s.columns:
                        incoming_banks = A_b2s.index[A_b2s[r].astype(bool)]
                        reception[r] = float(sum(bank_weights_map.get(b, 0.0) for b in incoming_banks))
                    else:
                        reception[r] = 0.0
                reception = pd.Series(reception, name="Bank Shock Reception")
                extra_cols.append(reception)
                rec_for_z = reception.rename("Reception (z) base")

        # z-score helper
        def _z(s: pd.Series) -> pd.Series:
            s = s.astype(float)
            std = float(s.std(ddof=1)) if len(s) > 1 else 0.0
            if not np.isfinite(std) or std <= 1e-12:
                return pd.Series(0.0, index=s.index, name=s.name + "_z")
            return ((s - float(s.mean())) / std).rename(s.name + "_z")

        # Assemble table depending on add_weights flag
        if not add_weights:
            # Output unweighted case
            out_tbl = pd.concat(
                [
                    in_deg, out_deg,
                    in_str, out_str,
                    betw, pr, hubs_s, auth_s,
                ],
                axis=1
            ).fillna(0.0)

            # z-scores
            out_tbl["Authority (z)"] = _z(auth_s).values
            out_tbl["Hub (z)"]       = _z(hubs_s).values
            out_tbl["PageRankw (z)"] = _z(pr).values

            # Column order (unweighted)
            out_tbl = out_tbl[[
                "in_degree", "out_degree",
                "in_strength", "out_strength",
                "betweenness", "PageRank",
                "hits_hub", "hits_authority",
                "Authority (z)", "Hub (z)", "PageRankw (z)",
            ]]

            weights_info = None

        else:
            # Weighted case: include reception metric + strengths computed from weights
            base_cols = [in_deg, out_deg, in_str, out_str, betw, pr, hubs_s, auth_s]
            if extra_cols:
                base_cols = base_cols[:2] + extra_cols + base_cols[2:]  # insert Hedging/Reception after degrees
            out_tbl = pd.concat(base_cols, axis=1).fillna(0.0)

            # Hedging/Reception z-score (name as requested)
            if focus == "banks":
                out_tbl["Hedging (z)"] = _z(out_tbl["Hedging Inefficiency"]).values
            else:
                out_tbl["Reception (z)"] = _z(out_tbl["Bank Shock Reception"]).values

            # Other z-scores (as requested)
            out_tbl["Authority (z)"] = _z(auth_s).values
            out_tbl["Hub (z)"]       = _z(hubs_s).values
            out_tbl["PageRankw (z)"] = _z(pr).values

            # Column order (weighted)
            if focus == "banks":
                ordered = [
                    "in_degree", "out_degree",
                    "Hedging Inefficiency",
                    "in_strength", "out_strength",
                    "betweenness", "PageRank",
                    "hits_hub", "hits_authority",
                    "Hedging (z)", "Authority (z)", "Hub (z)", "PageRankw (z)",
                ]
            else:  # rates
                ordered = [
                    "in_degree", "out_degree",
                    "Bank Shock Reception",
                    "in_strength", "out_strength",
                    "betweenness", "PageRank",
                    "hits_hub", "hits_authority",
                    "Reception (z)", "Authority (z)", "Hub (z)", "PageRankw (z)",
                ]
            out_tbl = out_tbl[ordered]

            weights_info = {
                "rate_weights": rate_weights_df,
                "bank_weights": bank_weights_df,
            }

        # Final tidy-up: index name & sorting (by hedging/reception if present else in_degree)
        out_tbl.index.name = "bank" if focus == "banks" else "rate"
        if focus == "banks":
            sort_key = ("Hedging (z)" if add_weights else "in_degree")
        else:
            sort_key = ("Reception (z)" if add_weights else "in_degree")
        out_tbl = out_tbl.sort_values(sort_key, ascending=False)

        return out_tbl, G, weights_info


class TailNetworkVisualizer:
    """Plotting helpers for tail networks."""

    def plot_network(self, graph: nx.DiGraph, title: str, *, strong_pct: float = 85.0, max_labels: int = 25):
        if graph.number_of_edges() == 0:
            print(f"{title}: no links to plot")
            return None, None, None
        fig_main, ax_main = plt.subplots(figsize=(12, 10))
        pos_main = nx.spring_layout(graph)
        nx.draw(graph, pos_main, with_labels=True, ax=ax_main)
        labels = nx.get_edge_attributes(graph, "weight")
        if labels:
            nx.draw_networkx_edge_labels(graph, pos_main, edge_labels=labels, ax=ax_main)
        ax_main.set_title(title)
        fig_main.tight_layout()
        weights = np.array([abs(data.get("weight", 1.0)) for _, _, data in graph.edges(data=True)])
        if weights.size == 0:
            return fig_main, None, graph
        threshold = np.percentile(weights, strong_pct)
        strong_graph = nx.DiGraph([(u, v, d) for u, v, d in graph.edges(data=True) if abs(d.get("weight", 1.0)) >= threshold])
        if strong_graph.number_of_edges() == 0:
            return fig_main, None, strong_graph
        pos_strong = nx.kamada_kawai_layout(strong_graph, weight="weight")
        deg = nx.degree_centrality(strong_graph.to_undirected()) if strong_graph.number_of_nodes() else {}
        sizes = np.array([300 + 3000 * deg.get(node, 0.0) for node in strong_graph.nodes()]) if deg else np.array([])
        communities = list(greedy_modularity_communities(strong_graph.to_undirected())) if strong_graph.number_of_edges() else []
        comm_map = {node: idx for idx, comm in enumerate(communities) for node in comm} if communities else {node: 0 for node in strong_graph.nodes()}
        node_colors = [comm_map.get(node, 0) for node in strong_graph.nodes()]
        ew = np.array([strong_graph[u][v].get("weight", 1.0) for u, v in strong_graph.edges()])
        fig_strong, ax_strong = plt.subplots(figsize=(14, 10))
        if sizes.size == 0:
            sizes = np.full(len(strong_graph.nodes()), 600.0)
        nx.draw_networkx_nodes(strong_graph, pos_strong, node_size=sizes, node_color=node_colors,
                               cmap="tab10", alpha=0.9, linewidths=0.5, edgecolors="white", ax=ax_strong)
        if ew.size:
            width = 1 + 2 * np.abs(ew) / (np.max(np.abs(ew)) if np.max(np.abs(ew)) > 0 else 1)
            nx.draw_networkx_edges(strong_graph, pos_strong, edge_color=ew, edge_cmap=plt.cm.coolwarm,
                                   width=width, arrows=True, arrowstyle='-|>', min_target_margin=4,
                                   alpha=0.6, connectionstyle="arc3,rad=0.08", ax=ax_strong)
        else:
            nx.draw_networkx_edges(strong_graph, pos_strong, arrows=True, ax=ax_strong)
        label_nodes = sorted(deg.items(), key=lambda item: item[1], reverse=True)[:max_labels]
        nx.draw_networkx_labels(strong_graph, pos_strong, labels={node: node for node, _ in label_nodes},
                                font_size=8, font_weight="bold", ax=ax_strong)
        ax_strong.set_title(f"{title}")
        ax_strong.axis("off")
        fig_strong.tight_layout()
        return fig_main, fig_strong, strong_graph

    def plot_bank_panels(self, adj_b2s: pd.DataFrame, adj_s2b: pd.DataFrame, *, title_suffix: str, max_banks: int = 5):
        banks = list(adj_b2s.index) if adj_b2s is not None else []
        swaps = list(adj_b2s.columns) if adj_b2s is not None else []
        if not banks or not swaps:
            return None
        n = min(max_banks, len(banks))
        fig, axes = plt.subplots(nrows=n, ncols=2, figsize=(14, 4 * n))
        axes = np.atleast_2d(axes)
        for idx, bank in enumerate(banks[:n]):
            ax_out = axes[idx, 0]
            ax_in = axes[idx, 1]
            out_edges = [(bank, swap) for swap in swaps if adj_b2s.loc[bank, swap]]
            G_out = nx.DiGraph()
            G_out.add_node(bank, type='bank')
            G_out.add_nodes_from((swap, {'type': 'swap'}) for swap in swaps)
            G_out.add_edges_from(out_edges)
            nx.draw(G_out, nx.spring_layout(G_out), with_labels=True, ax=ax_out)
            ax_out.set_title(f"Outgoing Links from {bank} ({title_suffix})")
            in_edges = [(swap, bank) for swap in swaps if adj_s2b.loc[swap, bank]]
            G_in = nx.DiGraph()
            G_in.add_node(bank, type='bank')
            G_in.add_nodes_from((swap, {'type': 'swap'}) for swap in swaps)
            G_in.add_edges_from(in_edges)
            nx.draw(G_in, nx.spring_layout(G_in), with_labels=True, ax=ax_in)
            ax_in.set_title(f"Incoming Links to {bank} ({title_suffix})")
        fig.tight_layout()
        return fig

    def plot_heatmaps(self, matrices: Dict[str, Tuple[pd.DataFrame, str]]):
        figs = {}
        for title, (matrix, cmap) in matrices.items():
            if matrix is None or matrix.empty:
                continue
            fig = plt.figure(figsize=(10, 8))
            sns_ax = plt.gca()
            import seaborn as sns
            sns.heatmap(matrix.astype(int), cmap=cmap, cbar=False, ax=sns_ax)
            sns_ax.set_title(title)
            plt.tight_layout()
            figs[title] = fig
        return figs

    def plot_centrality_bars(self, banks_table: pd.DataFrame, rates_table: pd.DataFrame, *, title_suffix: str = ""):
        if banks_table.empty and rates_table.empty:
            return None
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        if not banks_table.empty:
            series = banks_table['hits_authority'].sort_values(ascending=False).head(15)
            series[::-1].plot(kind='barh', ax=axes[0], color='#4472C4')
            axes[0].set_title(f"Top banks by Authority {title_suffix}")
            axes[0].set_xlabel("Authority")
        if not rates_table.empty:
            series = rates_table['hits_hub'].sort_values(ascending=False).head(15)
            series[::-1].plot(kind='barh', ax=axes[1], color='#ED7D31')
            axes[1].set_title(f"Top rates by Hub {title_suffix}")
            axes[1].set_xlabel("Hub")
        plt.tight_layout()
        return fig

    def plot_bank_scatter(self, banks_table: pd.DataFrame, bank_nodes: Iterable[str], *, title: str):
        if banks_table.empty:
            return None
        x = banks_table.loc[bank_nodes, 'in_degree'].to_list()
        y = banks_table.loc[bank_nodes, 'hits_authority'].to_list()
        s = [300 + 4000 * val for val in banks_table.loc[bank_nodes, 'betweenness'].to_list()]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(x, y, s=s, alpha=0.6, edgecolor='white')
        top_nodes = sorted(zip(bank_nodes, x, y), key=lambda t: t[2], reverse=True)[:12]
        for name, xi, yi in top_nodes:
            ax.annotate(name, (xi, yi), fontsize=8)
        ax.set_xlabel("Bank in-degree (swap→bank links)")
        ax.set_ylabel("Authority (HITS)")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        plt.tight_layout()
        return fig

    def plot_bipartite(
        self,
        graph: nx.DiGraph,
        banks_table: pd.DataFrame,
        rates_table: pd.DataFrame,
        *,
        title: str,
        bank_nodes: Iterable[str],
        rate_nodes: Iterable[str],
        bank_cmap=plt.cm.Blues,
        rate_cmap=plt.cm.Oranges,
    ):
        if graph.number_of_nodes() == 0:
            print("Bipartite plot skipped: empty graph")
            return None
        bank_nodes = list(bank_nodes)
        rate_nodes = list(rate_nodes)
        if not bank_nodes or not rate_nodes:
            print("Bipartite plot skipped: missing nodes")
            return None
        bet_dict = nx.betweenness_centrality(graph, normalized=True, weight=None) if graph.number_of_edges() else {}
        betweenness = TailNetworkVisualizer._scale(bet_dict, bank_nodes, rate_nodes)
        bank_vals = {n: banks_table.loc[n, 'hits_authority'] for n in bank_nodes if n in banks_table.index}
        rate_vals = {n: rates_table.loc[n, 'hits_hub'] for n in rate_nodes if n in rates_table.index}
        bnorm = Normalize(vmin=min(bank_vals.values() or [0]), vmax=max(bank_vals.values() or [1]))
        rnorm = Normalize(vmin=min(rate_vals.values() or [0]), vmax=max(rate_vals.values() or [1]))
        pos = {}
        y_bank = np.linspace(0, 1, len(bank_nodes), endpoint=True)
        y_rate = np.linspace(0, 1, len(rate_nodes), endpoint=True)
        for i, node in enumerate(sorted(bank_nodes)):
            pos[node] = (0.0, y_bank[i])
        for i, node in enumerate(sorted(rate_nodes)):
            pos[node] = (1.0, y_rate[i])
        w = np.array([graph[u][v].get('weight', 1.0) for u, v in graph.edges()])
        if w.size:
            w_scaled = 0.8 + 2.7 * (w - w.min()) / (w.max() - w.min() + 1e-12)
        else:
            w_scaled = []
        wmap = {edge: float(width) for edge, width in zip(graph.edges(), w_scaled)}
        fig, ax = plt.subplots(figsize=(12, 9))
        nx.draw_networkx_nodes(
            graph, pos, nodelist=bank_nodes, node_shape='s',
            node_color=[bnorm(bank_vals.get(n, 0.0)) for n in bank_nodes],
            cmap=bank_cmap, node_size=[betweenness.get(n, 400) for n in bank_nodes],
            linewidths=0.7, edgecolors='white', alpha=0.95, ax=ax
        )
        nx.draw_networkx_nodes(
            graph, pos, nodelist=rate_nodes, node_shape='o',
            node_color=[rnorm(rate_vals.get(n, 0.0)) for n in rate_nodes],
            cmap=rate_cmap, node_size=[betweenness.get(n, 400) for n in rate_nodes],
            linewidths=0.7, edgecolors='white', alpha=0.95, ax=ax
        )
        edges_s2b = [(u, v) for u, v, data in graph.edges(data=True) if data.get('edge_type') == 'swap_to_bank']
        edges_b2s = [(u, v) for u, v, data in graph.edges(data=True) if data.get('edge_type') == 'bank_to_swap']
        nx.draw_networkx_edges(
            graph, pos, edgelist=edges_s2b, edge_color='#2ca02c',
            width=[wmap.get(e, 1.0) for e in edges_s2b], arrows=True,
            arrowstyle='-|>', min_target_margin=8, alpha=0.55,
            connectionstyle="arc3,rad=0.06", ax=ax
        )
        nx.draw_networkx_edges(
            graph, pos, edgelist=edges_b2s, edge_color='#1f77b4',
            width=[wmap.get(e, 1.0) for e in edges_b2s], arrows=True,
            arrowstyle='-|>', min_target_margin=8, alpha=0.35,
            connectionstyle="arc3,rad=0.06", ax=ax
        )
        deg = dict(graph.degree())
        top_nodes = [n for n, _ in sorted(deg.items(), key=lambda t: t[1], reverse=True)[:25]]
        nx.draw_networkx_labels(graph, pos, labels={n: n for n in top_nodes}, font_size=8, font_weight='bold', ax=ax)
        cbar_b = fig.colorbar(ScalarMappable(norm=bnorm, cmap=bank_cmap), ax=ax, fraction=0.025, pad=0.01)
        cbar_b.set_label('Bank Authority (HITS)', rotation=90)
        cbar_r = fig.colorbar(ScalarMappable(norm=rnorm, cmap=rate_cmap), ax=ax, fraction=0.025, pad=0.09)
        cbar_r.set_label('Rate Hub (HITS)', rotation=90)
        legend_lines = [
            Line2D([0], [0], color='#2ca02c', lw=2.5, label='swap → bank'),
            Line2D([0], [0], color='#1f77b4', lw=2.5, label='bank → swap'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', markersize=10, label='bank'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=10, label='rate'),
        ]
        ax.legend(handles=legend_lines, loc='upper center', ncol=2, frameon=False)
        ax.set_title(title)
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    def plot_bipartite_bis(
        self,
        graph: nx.DiGraph,
        banks_table: pd.DataFrame,
        rates_table: pd.DataFrame,
        *,
        title: str,
        bank_nodes: Iterable[str],
        rate_nodes: Iterable[str],
        bank_cmap=plt.cm.Blues,
        rate_cmap=plt.cm.Oranges,
    ):
        if graph.number_of_nodes() == 0:
            print("Bipartite plot skipped: empty graph")
            return None

        bank_nodes = list(bank_nodes)
        rate_nodes = list(rate_nodes)
        if not bank_nodes or not rate_nodes:
            print("Bipartite plot skipped: missing nodes")
            return None

        # --- compute betweenness for node sizes (unweighted, same as before) ---
        bet_dict = nx.betweenness_centrality(graph, normalized=True, weight=None) if graph.number_of_edges() else {}
        betweenness = TailNetworkVisualizer._scale(bet_dict, bank_nodes, rate_nodes)

        # --- get HITS for coloring: banks -> HUB, rates -> AUTHORITY ---
        # try to read from provided tables; otherwise compute once from the graph
        def _pick_col(df: pd.DataFrame, names: list[str]) -> Optional[pd.Series]:
            for n in names:
                if n in df.columns:
                    return df[n]
            return None

        bank_hub_series = _pick_col(banks_table, ["hits_hub", "HITS_hub", "hub"])
        rate_auth_series = _pick_col(rates_table, ["hits_authority", "HITS_authority", "authority"])

        if bank_hub_series is None or rate_auth_series is None:
            hubs, auth = (nx.hits(graph, max_iter=200, tol=1e-8, normalized=True)
                        if graph.number_of_edges() else ({}, {}))
            if bank_hub_series is None:
                bank_hub_series = pd.Series(hubs, name="hits_hub")
            if rate_auth_series is None:
                rate_auth_series = pd.Series(auth, name="hits_authority")

        bank_vals = {n: float(bank_hub_series.get(n, 0.0)) for n in bank_nodes}
        rate_vals = {n: float(rate_auth_series.get(n, 0.0)) for n in rate_nodes}

        # color normalization (avoid zero-range issues)
        bmin, bmax = (min(bank_vals.values() or [0.0]), max(bank_vals.values() or [1.0]))
        rmin, rmax = (min(rate_vals.values() or [0.0]), max(rate_vals.values() or [1.0]))
        if bmax <= bmin: bmax = bmin + 1.0
        if rmax <= rmin: rmax = rmin + 1.0
        bnorm = Normalize(vmin=bmin, vmax=bmax)
        rnorm = Normalize(vmin=rmin, vmax=rmax)

        # --- bipartite positions ---
        pos = {}
        y_bank = np.linspace(0, 1, len(bank_nodes), endpoint=True)
        y_rate = np.linspace(0, 1, len(rate_nodes), endpoint=True)
        for i, node in enumerate(sorted(bank_nodes)):
            pos[node] = (0.0, y_bank[i])
        for i, node in enumerate(sorted(rate_nodes)):
            pos[node] = (1.0, y_rate[i])

        # --- edge widths by weight (if any) ---
        w = np.array([graph[u][v].get('weight', 1.0) for u, v in graph.edges()])
        if w.size:
            w_scaled = 0.8 + 2.7 * (w - w.min()) / (w.max() - w.min() + 1e-12)
        else:
            w_scaled = []
        wmap = {edge: float(width) for edge, width in zip(graph.edges(), w_scaled)}

        # --- draw ---
        fig, ax = plt.subplots(figsize=(12, 9))
        nx.draw_networkx_nodes(
            graph, pos, nodelist=bank_nodes, node_shape='s',
            node_color=[bnorm(bank_vals.get(n, 0.0)) for n in bank_nodes],
            cmap=bank_cmap, node_size=[betweenness.get(n, 400) for n in bank_nodes],
            linewidths=0.7, edgecolors='white', alpha=0.95, ax=ax
        )
        nx.draw_networkx_nodes(
            graph, pos, nodelist=rate_nodes, node_shape='o',
            node_color=[rnorm(rate_vals.get(n, 0.0)) for n in rate_nodes],
            cmap=rate_cmap, node_size=[betweenness.get(n, 400) for n in rate_nodes],
            linewidths=0.7, edgecolors='white', alpha=0.95, ax=ax
        )

        edges_s2b = [(u, v) for u, v, data in graph.edges(data=True) if data.get('edge_type') == 'swap_to_bank']
        edges_b2s = [(u, v) for u, v, data in graph.edges(data=True) if data.get('edge_type') == 'bank_to_swap']
        nx.draw_networkx_edges(
            graph, pos, edgelist=edges_s2b, edge_color='#2ca02c',
            width=[wmap.get(e, 1.0) for e in edges_s2b], arrows=True,
            arrowstyle='-|>', min_target_margin=8, alpha=0.55,
            connectionstyle="arc3,rad=0.06", ax=ax
        )
        nx.draw_networkx_edges(
            graph, pos, edgelist=edges_b2s, edge_color='#1f77b4',
            width=[wmap.get(e, 1.0) for e in edges_b2s], arrows=True,
            arrowstyle='-|>', min_target_margin=8, alpha=0.35,
            connectionstyle="arc3,rad=0.06", ax=ax
        )

        deg = dict(graph.degree())
        top_nodes = [n for n, _ in sorted(deg.items(), key=lambda t: t[1], reverse=True)[:25]]
        nx.draw_networkx_labels(graph, pos, labels={n: n for n in top_nodes}, font_size=8, font_weight='bold', ax=ax)

        # colorbars reflect the new semantics
        cbar_b = fig.colorbar(ScalarMappable(norm=bnorm, cmap=bank_cmap), ax=ax, fraction=0.025, pad=0.01)
        cbar_b.set_label('Bank Hub (HITS)', rotation=90)
        cbar_r = fig.colorbar(ScalarMappable(norm=rnorm, cmap=rate_cmap), ax=ax, fraction=0.025, pad=0.09)
        cbar_r.set_label('Rate Authority (HITS)', rotation=90)

        legend_lines = [
            Line2D([0], [0], color='#2ca02c', lw=2.5, label='swap → bank'),
            Line2D([0], [0], color='#1f77b4', lw=2.5, label='bank → swap'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', markersize=10, label='bank'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=10, label='rate'),
        ]
        ax.legend(handles=legend_lines, loc='upper center', ncol=2, frameon=False)
        ax.set_title(title)
        ax.set_axis_off()
        fig.tight_layout()
        return fig


    @staticmethod
    def _scale(values: Dict[str, float], bank_nodes: Iterable[str], rate_nodes: Iterable[str], lo=300, hi=3000):
        nodes = list(bank_nodes) + list(rate_nodes)
        if not values:
            return {n: lo for n in nodes}
        arr = np.array([values.get(n, 0.0) for n in nodes])
        if arr.max() <= np.finfo(float).eps:
            return {n: lo for n in nodes}
        norm = (arr - arr.min()) / (arr.max() - arr.min() + 1e-12)
        return {n: lo + (hi - lo) * norm[i] for i, n in enumerate(nodes)}
    
    


class TailNetworkEvolution:
    """Helpers for dynamic tail-network series."""

    @staticmethod
    def edge_counts(networks: Dict[pd.Timestamp, pd.DataFrame]) -> pd.Series:
        return pd.Series({pd.Timestamp(t): int(adj.values.sum()) for t, adj in networks.items()}).sort_index()

    @staticmethod
    def indegree_panel(networks: Dict[pd.Timestamp, pd.DataFrame]) -> pd.DataFrame:
        frames = []
        for t, adj in networks.items():
            series = adj.sum(axis=0)
            series.name = pd.Timestamp(t)
            frames.append(series)
        if not frames:
            return pd.DataFrame()
        return pd.DataFrame(frames).sort_index().fillna(0.0)

    @staticmethod
    def outdegree_panel(networks: Dict[pd.Timestamp, pd.DataFrame]) -> pd.DataFrame:
        frames = []
        for t, adj in networks.items():
            series = adj.sum(axis=1)
            series.name = pd.Timestamp(t)
            frames.append(series)
        if not frames:
            return pd.DataFrame()
        return pd.DataFrame(frames).sort_index().fillna(0.0)

    @staticmethod
    def centrality_series(
        bank_to_swap_series: Dict[pd.Timestamp, pd.DataFrame],
        swap_to_bank_series: Dict[pd.Timestamp, pd.DataFrame],
    ) -> Dict[pd.Timestamp, pd.DataFrame]:
        times = sorted(set(bank_to_swap_series.keys()).intersection(swap_to_bank_series.keys()))
        out = {}
        for t in times:
            G = TailNetworkCentrality.build_graph(bank_to_swap_series[t], swap_to_bank_series[t])
            out[pd.Timestamp(t)] = TailNetworkCentrality.centrality_table(G)
        return out

    @staticmethod
    def metric_panel(centrality_dict: Dict[pd.Timestamp, pd.DataFrame], column: str) -> pd.DataFrame:
        frames = []
        for t, df in centrality_dict.items():
            if column in df.columns:
                series = df[column]
                series.name = pd.Timestamp(t)
                frames.append(series)
        if not frames:
            return pd.DataFrame()
        return pd.DataFrame(frames).sort_index()

    def plot_edge_counts(self, edges_s2b: pd.Series, edges_b2s: pd.Series, title_suffix: str = ""):
        fig, ax = plt.subplots(figsize=(11, 5))
        if not edges_s2b.empty:
            edges_s2b.plot(ax=ax, lw=1.5, label='swap → bank')
        if not edges_b2s.empty:
            edges_b2s.plot(ax=ax, lw=1.5, label='bank → swap')
        ax.set_title(f'Tail-network edge counts over time {title_suffix}')
        ax.set_xlabel('Date')
        ax.set_ylabel('Number of links')
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
        plt.tight_layout()
        return fig
    
    def make_pastel20_from_tab20(t: float = 0.55, name: str = "pastel20"):
        """
        Build a 20-color pastel colormap by lightening tab20.
        t in (0,1]: 1.0 = original tab20, lower = lighter.
        """
        base = plt.get_cmap("tab20")
        # grab exactly 20 discrete RGB triplets
        if hasattr(base, "colors"):
            base_colors = np.array(base.colors[:20])[:, :3]
        else:  # fallback if mpl version differs
            base_colors = base(np.linspace(0, 1, 20))[:, :3]
        white = np.ones_like(base_colors)
        pastel = (1 - t) * white + t * base_colors
        pastel = np.clip(pastel, 0, 1)
        return ListedColormap(pastel, name=name)

    def plot_degree_panel(self, panel: pd.DataFrame, *, title: str, ylabel: str, top_k: int = 10, ylim: tuple | None = None, cmap_name: str = "tab20"):
        if panel.empty:
            return None
        # Select top_k nodes by average degree
        top = panel.mean().sort_values(ascending=False).head(min(top_k, panel.shape[1])).index.tolist()

        fig, ax = plt.subplots(figsize=(11, 5))

        # Ensure one unique color per series
        n = len(top)

        if n > 20:
            cmap = plt.get_cmap("hsv")
            colors = [cmap((i + 0.5)/n) for i in range(n)]  # evenly spaced hues
        else:
            cmap_name = "tab20"  # categorical palette up to 20
            try:
                cmap = plt.colormaps.get_cmap(cmap_name)    # mpl >= 3.6
            except AttributeError:
                cmap = plt.get_cmap(cmap_name)              # older mpl
            colors = cmap(np.linspace(0, 1, n))
   
        ax.set_prop_cycle(color=colors)   

        panel[top].plot(ax=ax, lw=1.6)
        ax.set_title(title)
        ax.set_xlabel('Date')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        if ylim is not None:
            ax.set_ylim(ylim)
        # Put the legend outside the plot area
        ax.legend(title=ylabel.split()[0], fontsize=8, ncol=2 if panel.shape[1] > 12 else 1, frameon=False, loc='upper left', bbox_to_anchor=(1, 1))
        plt.tight_layout()
        return fig

    def plot_metric_panel(self, panel: pd.DataFrame, *, title: str, ylabel: str, top_k: int = 10, ylim: tuple | None = None, cmap_name: str = "tab20"):
        return self.plot_degree_panel(panel, title=title, ylabel=ylabel, top_k=top_k, ylim=ylim, cmap_name=cmap_name)

    def snapshot_bipartite(self, A_s2b: pd.DataFrame, A_b2s: pd.DataFrame, *, title: str):
        if A_s2b.empty and A_b2s.empty:
            return None
        G = nx.DiGraph()
        banks = list(A_s2b.columns if not A_s2b.empty else A_b2s.index)
        rates = list(A_s2b.index if not A_s2b.empty else A_b2s.columns)
        G.add_nodes_from((b, {'type': 'bank'}) for b in banks)
        G.add_nodes_from((r, {'type': 'swap'}) for r in rates)
        for r in A_s2b.index:
            for b, flag in A_s2b.loc[r].items():
                if bool(flag):
                    G.add_edge(r, b, edge_type='swap_to_bank')
        for b in A_b2s.index:
            for r, flag in A_b2s.loc[b].items():
                if bool(flag):
                    G.add_edge(b, r, edge_type='bank_to_swap')
        pos = {}
        yb = np.linspace(0, 1, len(banks), endpoint=True)
        yr = np.linspace(0, 1, len(rates), endpoint=True)
        for i, n in enumerate(sorted(banks)):
            pos[n] = (0.0, yb[i])
        for i, n in enumerate(sorted(rates)):
            pos[n] = (1.0, yr[i])
        fig, ax = plt.subplots(figsize=(13, 9))
        nx.draw_networkx_nodes(G, pos, nodelist=banks, node_shape='s', node_color='#6baed6',
                               edgecolors='white', linewidths=0.7, node_size=450, alpha=0.95, ax=ax)
        nx.draw_networkx_nodes(G, pos, nodelist=rates, node_shape='o', node_color='#fd8d3c',
                               edgecolors='white', linewidths=0.7, node_size=450, alpha=0.95, ax=ax)
        edges_s2b = [(u, v) for u, v, data in G.edges(data=True) if data.get('edge_type') == 'swap_to_bank']
        edges_b2s = [(u, v) for u, v, data in G.edges(data=True) if data.get('edge_type') == 'bank_to_swap']
        nx.draw_networkx_edges(G, pos, edgelist=edges_s2b, edge_color='#2ca02c', arrows=True,
                               arrowstyle='-|>', min_target_margin=8, alpha=0.55, connectionstyle="arc3,rad=0.06", ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=edges_b2s, edge_color='#1f77b4', arrows=True,
                               arrowstyle='-|>', min_target_margin=8, alpha=0.35, connectionstyle="arc3,rad=0.06", ax=ax)
        deg = dict(G.degree())
        top_nodes = [n for n, _ in sorted(deg.items(), key=lambda t: t[1], reverse=True)[:25]]
        nx.draw_networkx_labels(G, pos, labels={n: n for n in top_nodes}, font_size=8, font_weight='bold', ax=ax)
        legend_lines = [
            Line2D([0], [0], color='#2ca02c', lw=2.5, label='swap → bank'),
            Line2D([0], [0], color='#1f77b4', lw=2.5, label='bank → swap'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor='#6baed6', markersize=10, label='bank'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#fd8d3c', markersize=10, label='rate'),
        ]
        ax.legend(handles=legend_lines, loc='upper center', ncol=2, frameon=False)
        ax.set_title(title)
        ax.set_axis_off()
        plt.tight_layout()
        return fig





    