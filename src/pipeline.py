"""
pipeline.py
-----------
Single entry point that wires every module together. Used by both the Streamlit app and run_pipeline.py.
"""
import networkx as nx
import pandas as pd

from .community_detection import detect_communities, summarize_communities
from .network_builder import (build_bipartite_graph, build_collaboration_graph, build_follow_graph,
                              centrality_table, graph_summary, load_data)
from .pagerank_analysis import compute_influence
from .recommendation import Recommender


def build_artifacts(data_dir: str = "data", community_method: str = "louvain") -> dict:
    users, repos, contrib, follows = load_data(data_dir)
    G = build_collaboration_graph(users, contrib)
    F = build_follow_graph(users, follows)
    B = build_bipartite_graph(users, repos, contrib)

    cent = centrality_table(G)
    infl = compute_influence(F, G, betweenness=cent["betweenness"])
    communities = detect_communities(G, community_method)

    metrics = (users.set_index("login").join(cent).join(infl))
    metrics["community"] = pd.Series(communities)
    metrics = metrics.sort_values("influence_rank")

    return {
        "users": users, "repos": repos, "contrib": contrib, "follows": follows,
        "G": G, "F": F, "B": B, "metrics": metrics, "communities": communities,
        "community_summary": summarize_communities(G, communities, users, repos, contrib, metrics),
        "summary": graph_summary(G),
        "recommender": Recommender(G, users, repos, contrib, communities),
    }
