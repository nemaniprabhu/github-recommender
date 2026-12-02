"""Run with:  pytest -q   (uses synthetic data, no network needed)"""
import numpy as np
import pytest

from src import database
from src.community_detection import METHODS, detect_communities, modularity_score
from src.pipeline import build_artifacts
from src.sample_data import generate_demo_data


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    generate_demo_data(str(d), n_users=60)
    a = build_artifacts(str(d))
    a["dir"] = str(d)
    return a


def test_graph_built(art):
    assert art["G"].number_of_nodes() == 60 and art["G"].number_of_edges() > 0
    assert all(d["weight"] >= 1 for _, _, d in art["G"].edges(data=True))


def test_pagerank_sums_to_one(art):
    assert abs(art["metrics"]["pagerank_collab"].sum() - 1.0) < 1e-6
    assert abs(art["metrics"]["pagerank_follow"].sum() - 1.0) < 1e-6


def test_influence_ranking_is_consistent(art):
    m = art["metrics"]
    assert m.influence_score.between(0, 100).all()
    assert m.influence_score.iloc[0] == m.influence_score.max()


@pytest.mark.parametrize("method", METHODS)
def test_communities_cover_all_nodes(art, method):
    mp = detect_communities(art["G"], method)
    assert set(mp) == set(art["G"].nodes)
    assert modularity_score(art["G"], mp) > 0.2


def test_collaborator_recs_exclude_existing_and_self(art):
    G, rec = art["G"], art["recommender"]
    u = art["metrics"].index[3]
    out = rec.recommend_collaborators(u, 10)
    assert 0 < len(out) <= 10
    assert u not in set(out.developer) and not (set(out.developer) & set(G[u]))
    assert out.score.is_monotonic_decreasing


def test_similar_developers_sorted_and_no_self(art):
    u = art["metrics"].index[0]
    out = art["recommender"].similar_developers(u, 5)
    assert u not in set(out.developer) and out.similarity.is_monotonic_decreasing


def test_repo_recs_are_new_repos(art):
    u = art["metrics"].index[0]
    mine = set(art["contrib"][art["contrib"].login == u].repo)
    out = art["recommender"].recommend_repositories(u, 5)
    assert not (set(out.repo) & mine)


def test_unknown_user_raises(art):
    with pytest.raises(ValueError):
        art["recommender"].recommend_collaborators("does_not_exist")


def test_link_prediction_beats_random(art):
    res = art["recommender"].evaluate_link_prediction(k=10)
    random_baseline = 10 / art["G"].number_of_nodes()
    assert res["precision@k"] > random_baseline


def test_sqlite_roundtrip(art, tmp_path):
    db = str(tmp_path / "t.db")
    database.store_dataset(art["users"], art["repos"], art["contrib"], art["follows"], db)
    assert database.query("SELECT COUNT(*) n FROM users", db_path=db).n[0] == 60
    assert database.query("SELECT COUNT(*) n FROM contributions", db_path=db).n[0] == len(art["contrib"])
