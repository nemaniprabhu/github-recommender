"""
network_builder.py
------------------
Turns the CSV dataset into NetworkX graphs and computes node-level centrality metrics.

Graphs
    collaboration graph  (undirected, weighted): developers who contributed to the same repo
    follow graph         (directed): follower -> followed
    bipartite graph      developer <-> repository
"""
import itertools
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


def load_data(data_dir="data"):
    """Read the four CSVs and clean missing values. Returns (users, repos, contrib, follows)."""
    d = Path(data_dir)
    need = ["users", "repos", "contributors", "follows"]
    missing = [n for n in need if not (d / f"{n}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"Missing CSVs in {d}: {missing}. Run github_data or generate demo data.")
    users, repos, contrib, follows = (pd.read_csv(d / f"{n}.csv") for n in need)
    for col in ("name", "location", "company", "bio"):
        if col in users:
            users[col] = users[col].fillna("")
    repos["language"] = repos["language"].fillna("Unknown")
    repos["topics"] = repos["topics"].fillna("")
    return users, repos, contrib, follows


def user_language_profile(contrib: pd.DataFrame, repos: pd.DataFrame) -> pd.DataFrame:
    """Developer x language matrix, weighted by log(1 + contributions)."""
    m = contrib.merge(repos[["repo", "language"]], on="repo")
    m["w"] = np.log1p(m["contributions"])
    return m.pivot_table(index="login", columns="language", values="w", aggfunc="sum", fill_value=0.0)


def build_collaboration_graph(users, contrib, max_contributors_per_repo=40) -> nx.Graph:
    """Edge (a, b) weight = number of repositories both developers contributed to."""
    G = nx.Graph()
    for row in users.itertuples():
        G.add_node(row.login, name=row.name, followers=int(row.followers),
                   public_repos=int(row.public_repos), location=row.location)
    c = contrib[contrib.login.isin(set(users.login))]
    for repo, grp in c.groupby("repo"):
        top = grp.nlargest(max_contributors_per_repo, "contributions").login.tolist()  # avoid giant cliques
        for a, b in itertools.combinations(top, 2):
            if G.has_edge(a, b):
                G[a][b]["weight"] += 1
                G[a][b]["repos"].append(repo)
            else:
                G.add_edge(a, b, weight=1, repos=[repo])
    return G


def build_follow_graph(users, follows) -> nx.DiGraph:
    """Directed graph: edge u -> v means 'u follows v'."""
    F = nx.DiGraph()
    valid = set(users.login)
    F.add_nodes_from(valid)
    F.add_edges_from((s, t) for s, t in zip(follows.source, follows.target) if s in valid and t in valid)
    return F


def build_bipartite_graph(users, repos, contrib) -> nx.Graph:
    """Developer-repository bipartite graph (edge weight = number of contributions)."""
    B = nx.Graph()
    B.add_nodes_from(users.login, bipartite=0)
    B.add_nodes_from(repos.repo, bipartite=1)
    B.add_weighted_edges_from(contrib[["login", "repo", "contributions"]].itertuples(index=False))
    return B


def centrality_table(G: nx.Graph, betweenness_sample: int | None = 300) -> pd.DataFrame:
    """Degree, betweenness and closeness centrality for every node."""
    n = G.number_of_nodes()
    k = betweenness_sample if betweenness_sample and n > betweenness_sample else None  # sample on big graphs
    return pd.DataFrame({
        "degree": dict(G.degree()),
        "degree_centrality": nx.degree_centrality(G),
        "betweenness": nx.betweenness_centrality(G, k=k, seed=42),
        "closeness": nx.closeness_centrality(G),
    }).rename_axis("login")


def graph_summary(G: nx.Graph) -> dict:
    comps = list(nx.connected_components(G))
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
            "density": round(nx.density(G), 4),
            "avg_clustering": round(nx.average_clustering(G), 4),
            "connected_components": len(comps),
            "largest_component": max((len(c) for c in comps), default=0)}


def save_graph(G, directory="results", name="collab_graph"):
    """Persist graph as pickle (fast reload) and GraphML (Gephi-compatible)."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    with open(Path(directory) / f"{name}.pkl", "wb") as f:
        pickle.dump(G, f)
    H = G.copy()
    for _, _, d in H.edges(data=True):
        if "repos" in d:
            d["repos"] = ";".join(d["repos"])
    nx.write_graphml(H, Path(directory) / f"{name}.graphml")


def load_graph(path):
    with open(path, "rb") as f:
        return pickle.load(f)
