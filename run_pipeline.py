"""
run_pipeline.py
---------------
Command-line runner: (optionally fetch data) -> graphs -> metrics -> communities -> SQLite -> PNGs/CSVs.

    python run_pipeline.py --demo                       # synthetic data, no token needed
    python run_pipeline.py --fetch --seeds torvalds gvanrossum
    python run_pipeline.py                              # reuse CSVs already in data/
"""
import argparse

from src import database
from src.community_detection import compare_algorithms
from src.github_data import GitHubClient, collect_dataset, save_csvs
from src.network_builder import save_graph
from src.pipeline import build_artifacts
from src.sample_data import generate_demo_data
from src.visualization import save_influencer_png, save_network_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="generate synthetic dataset")
    ap.add_argument("--fetch", action="store_true", help="collect real data via GitHub API")
    ap.add_argument("--seeds", nargs="+", default=[])
    ap.add_argument("--max-users", type=int, default=150)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--results-dir", default="results")
    a = ap.parse_args()

    if a.demo:
        generate_demo_data(a.data_dir)
    elif a.fetch:
        if not a.seeds:
            raise SystemExit("--fetch needs --seeds <github usernames>")
        save_csvs(collect_dataset(GitHubClient(), a.seeds, max_users=a.max_users), a.data_dir)

    art = build_artifacts(a.data_dir)
    print("Graph summary:", art["summary"])

    save_graph(art["G"], a.results_dir, "collab_graph")
    save_graph(art["F"], a.results_dir, "follow_graph")
    art["metrics"].to_csv(f"{a.results_dir}/developer_metrics.csv")
    art["community_summary"].to_csv(f"{a.results_dir}/communities.csv", index=False)
    compare_algorithms(art["G"]).to_csv(f"{a.results_dir}/algorithm_comparison.csv", index=False)
    art["metrics"].head(20)[["influence_score", "pagerank_follow", "pagerank_collab", "community"]].to_csv(
        f"{a.results_dir}/top_influencers.csv")

    db = f"{a.data_dir}/github.db"
    database.store_dataset(art["users"], art["repos"], art["contrib"], art["follows"], db)
    database.store_metrics(art["metrics"].reset_index()[["login", "degree", "degree_centrality", "betweenness", "closeness",
                                                       "pagerank_follow", "pagerank_collab", "influence_score", "community"]].set_index("login"), db)
    top_user = art["metrics"].index[0]
    database.store_recommendations(top_user, "collaborator", art["recommender"].recommend_collaborators(top_user), "developer", db)

    save_network_png(art["G"], art["communities"], f"{a.results_dir}/network.png", art["metrics"]["influence_score"])
    save_influencer_png(art["metrics"], f"{a.results_dir}/top_influencers.png")
    print("Evaluation:", art["recommender"].evaluate_link_prediction())
    print(f"Done. Outputs in {a.results_dir}/ and {db}")


if __name__ == "__main__":
    main()
