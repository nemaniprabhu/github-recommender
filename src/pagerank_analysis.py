"""
pagerank_analysis.py
--------------------
Influence analysis. PageRank is computed on
  * the FOLLOW graph  (u -> v if u follows v): "who do many (important) developers follow?"
  * the COLLABORATION graph: "who works with many (important) developers?"
A composite influence score blends both with betweenness (bridging role).
"""
import networkx as nx
import pandas as pd


def _minmax(s: pd.Series) -> pd.Series:
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 0 else s * 0.0


def compute_influence(follow_graph: nx.DiGraph, collab_graph: nx.Graph,
                      betweenness: pd.Series | None = None, damping: float = 0.85,
                      weights=(0.6, 0.25, 0.15)) -> pd.DataFrame:
    """Return DataFrame indexed by login with pagerank_follow, pagerank_collab, influence_score, influence_rank."""
    pr_f = nx.pagerank(follow_graph, alpha=damping) if follow_graph.number_of_edges() else \
        {n: 1 / max(follow_graph.number_of_nodes(), 1) for n in follow_graph}
    pr_c = nx.pagerank(collab_graph, alpha=damping, weight="weight")
    df = pd.DataFrame({"pagerank_follow": pr_f, "pagerank_collab": pr_c}).rename_axis("login")
    df = df.fillna(0.0)
    if betweenness is None:
        betweenness = pd.Series(nx.betweenness_centrality(collab_graph), name="betweenness")
    w1, w2, w3 = weights
    df["influence_score"] = (w1 * _minmax(df.pagerank_follow) + w2 * _minmax(df.pagerank_collab)
                             + w3 * _minmax(betweenness.reindex(df.index).fillna(0.0))) * 100
    df["influence_rank"] = df.influence_score.rank(ascending=False, method="min").astype(int)
    return df.sort_values("influence_rank")


def top_influencers(metrics: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return metrics.sort_values("influence_score", ascending=False).head(n)
