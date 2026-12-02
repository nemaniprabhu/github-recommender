"""
visualization.py
----------------
Plotly figures (interactive, used by Streamlit) and Matplotlib figures (static PNGs for reports).
Plotly is imported lazily so the rest of the project works without it.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AC", "#EECA3B"]


def color_for(cid: int) -> str:
    return PALETTE[cid % len(PALETTE)]


def ego_subgraph(G: nx.Graph, user: str, radius: int = 1, max_nodes: int = 60) -> nx.Graph:
    """Neighbourhood around a developer, trimmed to the strongest ties for readability."""
    sub = nx.ego_graph(G, user, radius=radius)
    if sub.number_of_nodes() > max_nodes:
        keep = sorted(sub.nodes, key=lambda n: -sub.degree(n, weight="weight"))[:max_nodes]
        sub = sub.subgraph(set(keep) | {user})
    return sub.copy()


def network_figure(G: nx.Graph, communities: dict | None = None, scores: pd.Series | None = None,
                   highlight: str | None = None, title: str = ""):
    """Interactive network: colour = community, size = influence score."""
    import plotly.graph_objects as go
    pos = nx.spring_layout(G, seed=42, weight="weight", k=0.6 / max(G.number_of_nodes() ** 0.5, 1))
    ex, ey = [], []
    for a, b in G.edges:
        ex += [pos[a][0], pos[b][0], None]
        ey += [pos[a][1], pos[b][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.5, color="#BBBBBB"),
                               hoverinfo="none", showlegend=False))
    communities = communities or {}
    groups = {}
    for n in G.nodes:
        groups.setdefault(communities.get(n, 0), []).append(n)
    for cid, nodes in sorted(groups.items()):
        size = [10 + (scores.get(n, 0) / (scores.max() or 1)) * 22 if scores is not None else 12 for n in nodes]
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers", name=f"Community {cid}",
            marker=dict(size=size, color=color_for(cid), line=dict(width=[3 if n == highlight else 0.5 for n in nodes], color="black")),
            text=[f"<b>{n}</b><br>degree: {G.degree(n)}" + (f"<br>influence: {scores.get(n, 0):.1f}" if scores is not None else "") for n in nodes],
            hoverinfo="text"))
    fig.update_layout(title=title, showlegend=True, height=620, margin=dict(l=10, r=10, t=50, b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False), plot_bgcolor="white")
    return fig


def influencer_bar(df: pd.DataFrame, col: str = "influence_score", n: int = 10):
    import plotly.express as px
    top = df.sort_values(col, ascending=False).head(n).reset_index()
    return px.bar(top.iloc[::-1], x=col, y="login", orientation="h", color=col,
                  color_continuous_scale="Blues", title=f"Top {n} developers by {col.replace('_', ' ')}")


def community_size_bar(summary: pd.DataFrame):
    import plotly.express as px
    return px.bar(summary, x="community", y="size", color="top_language", title="Community sizes by dominant language")


def centrality_scatter(metrics: pd.DataFrame):
    import plotly.express as px
    return px.scatter(metrics.reset_index(), x="degree_centrality", y="betweenness", size="influence_score",
                      color=metrics["community"].astype(str).values, hover_name="login",
                      title="Degree vs Betweenness centrality (size = influence)")


# --------------------------------------------------------- static (Matplotlib) exports
def save_network_png(G, communities, path="results/network.png", scores: pd.Series | None = None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pos = nx.spring_layout(G, seed=42, weight="weight")
    colors = [color_for(communities.get(n, 0)) for n in G.nodes]
    sizes = [60 + (scores.get(n, 0) * 6 if scores is not None else 20) for n in G.nodes]
    plt.figure(figsize=(11, 8))
    nx.draw_networkx_edges(G, pos, alpha=0.15, width=0.6)
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=sizes, linewidths=0)
    plt.title("Developer collaboration network (colour = community, size = influence)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_influencer_png(metrics: pd.DataFrame, path="results/top_influencers.png", n=10):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    top = metrics.sort_values("influence_score", ascending=False).head(n).iloc[::-1]
    plt.figure(figsize=(8, 5))
    plt.barh(top.index, top.influence_score, color="#4C78A8")
    plt.xlabel("Influence score (0-100)")
    plt.title(f"Top {n} influential developers")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
