"""
community_detection.py
----------------------
Detects developer communities in the collaboration graph.
  * Louvain             - greedy modularity optimisation, fast, best default
  * Greedy modularity   - Clauset-Newman-Moore agglomerative merging
  * Label propagation   - near-linear time; labels spread through neighbours
(Girvan-Newman is O(m^2 n), so it is documented but not run by default.)
"""
import networkx as nx
import pandas as pd

METHODS = ("louvain", "greedy_modularity", "label_propagation")


def detect_communities(G: nx.Graph, method: str = "louvain", seed: int = 42) -> dict:
    """Return {node: community_id}; community 0 is the largest."""
    if method == "louvain":
        comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    elif method == "greedy_modularity":
        comms = nx.community.greedy_modularity_communities(G, weight="weight")
    elif method == "label_propagation":
        comms = nx.community.asyn_lpa_communities(G, weight="weight", seed=seed)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose from {METHODS}")
    comms = sorted((set(c) for c in comms), key=len, reverse=True)
    return {node: i for i, c in enumerate(comms) for node in c}


def modularity_score(G: nx.Graph, mapping: dict) -> float:
    groups = {}
    for node, cid in mapping.items():
        groups.setdefault(cid, set()).add(node)
    return nx.community.modularity(G, list(groups.values()), weight="weight")


def compare_algorithms(G: nx.Graph) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        mp = detect_communities(G, m)
        rows.append({"algorithm": m, "communities": len(set(mp.values())),
                     "modularity": round(modularity_score(G, mp), 4)})
    return pd.DataFrame(rows)


def summarize_communities(G, mapping, users, repos, contrib, metrics=None) -> pd.DataFrame:
    """One row per community: size, dominant language, top members, density."""
    m = contrib.merge(repos[["repo", "language"]], on="repo")
    m["community"] = m.login.map(mapping)
    rows = []
    for cid in sorted(set(mapping.values())):
        members = [n for n, c in mapping.items() if c == cid]
        langs = m[m.community == cid].groupby("language").contributions.sum().sort_values(ascending=False)
        order = sorted(members, key=lambda n: -(metrics.loc[n, "influence_score"] if metrics is not None else G.degree(n)))
        rows.append({"community": cid, "size": len(members),
                     "top_language": langs.index[0] if len(langs) else "n/a",
                     "top_members": ", ".join(order[:3]),
                     "density": round(nx.density(G.subgraph(members)), 3) if len(members) > 1 else 0.0})
    return pd.DataFrame(rows)
