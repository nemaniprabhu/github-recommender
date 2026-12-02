"""
recommendation.py
-----------------
Graph-based recommendation engine.

1. recommend_collaborators  -> LINK PREDICTION on the collaboration graph
       score = 0.35*AdamicAdar + 0.20*Jaccard + 0.15*ResourceAllocation
             + 0.20*language-profile cosine + 0.10*same-community bonus
       (scores min-max normalised). Existing collaborators are excluded.
2. similar_developers       -> cosine similarity of language profiles + neighbour Jaccard
3. recommend_repositories   -> neighbourhood collaborative filtering: repos that your
       collaborators work on (weighted by tie strength & contributions), boosted by
       your language affinity and mild popularity prior.
"""
import numpy as np
import networkx as nx
import pandas as pd

from .network_builder import user_language_profile


def _norm(values: dict) -> dict:
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    return {k: (v - lo) / (hi - lo) if hi > lo else 0.0 for k, v in values.items()}


class Recommender:
    def __init__(self, G: nx.Graph, users, repos, contrib, communities: dict | None = None):
        self.G = G
        self.users = users.set_index("login")
        self.repos = repos.set_index("repo")
        self.contrib = contrib
        self.communities = communities or {}
        self.profile = user_language_profile(contrib, repos).reindex(list(G.nodes), fill_value=0.0)
        self._unit = self.profile.div(np.linalg.norm(self.profile.values, axis=1).clip(min=1e-9), axis=0)
        self._repos_of = contrib.groupby("login")["repo"].apply(set).to_dict()

    # ------------------------------------------------------------------ helpers
    def _check(self, user):
        if user not in self.G:
            raise ValueError(f"Developer '{user}' is not in the network.")

    def lang_similarity(self, a, b) -> float:
        return float(self._unit.loc[a].values @ self._unit.loc[b].values)

    def _candidates(self, user):
        nbrs = set(self.G[user])
        two_hop = {w for n in nbrs for w in self.G[n]} - nbrs - {user}
        if len(two_hop) >= 5:
            return list(two_hop)
        return [n for n in self.G if n != user and n not in nbrs]  # cold-start fallback

    # ------------------------------------------------------------ 1. collaborators
    def recommend_collaborators(self, user: str, k: int = 10) -> pd.DataFrame:
        self._check(user)
        cands = self._candidates(user)
        if not cands:
            return pd.DataFrame()
        pairs = [(user, c) for c in cands]
        aa = _norm({v: s for _, v, s in nx.adamic_adar_index(self.G, pairs)})
        ja = _norm({v: s for _, v, s in nx.jaccard_coefficient(self.G, pairs)})
        ra = _norm({v: s for _, v, s in nx.resource_allocation_index(self.G, pairs)})
        rows = []
        for c in cands:
            common = len(list(nx.common_neighbors(self.G, user, c)))
            lang = self.lang_similarity(user, c)
            same = int(self.communities.get(user) is not None and self.communities.get(user) == self.communities.get(c))
            score = 0.35 * aa[c] + 0.20 * ja[c] + 0.15 * ra[c] + 0.20 * lang + 0.10 * same
            rows.append({"developer": c, "score": round(score, 4), "common_collaborators": common,
                         "language_similarity": round(lang, 3), "same_community": bool(same)})
        out = pd.DataFrame(rows).sort_values("score", ascending=False).head(k).reset_index(drop=True)
        out["reason"] = out.apply(lambda r: f"{r.common_collaborators} mutual collaborator(s)"
                                  + (", same community" if r.same_community else "")
                                  + f", {r.language_similarity:.0%} language match", axis=1)
        return out

    # ------------------------------------------------------------ 2. similar developers
    def similar_developers(self, user: str, k: int = 10) -> pd.DataFrame:
        self._check(user)
        sims = self._unit.values @ self._unit.loc[user].values
        nu = set(self.G[user])
        rows = []
        for other, s in zip(self._unit.index, sims):
            if other == user:
                continue
            no = set(self.G[other])
            jac = len(nu & no) / len(nu | no) if (nu | no) else 0.0
            rows.append({"developer": other, "similarity": round(0.8 * float(s) + 0.2 * jac, 4),
                         "language_cosine": round(float(s), 3), "neighbour_jaccard": round(jac, 3),
                         "already_collaborating": other in nu})
        return pd.DataFrame(rows).sort_values("similarity", ascending=False).head(k).reset_index(drop=True)

    # ------------------------------------------------------------ 3. repositories
    def recommend_repositories(self, user: str, k: int = 10) -> pd.DataFrame:
        self._check(user)
        mine = self._repos_of.get(user, set())
        scores = {}
        for nb in self.G[user]:
            tie = self.G[user][nb]["weight"]
            for repo in self._repos_of.get(nb, set()) - mine:
                c = self.contrib[(self.contrib.login == nb) & (self.contrib.repo == repo)].contributions.iloc[0]
                scores[repo] = scores.get(repo, 0.0) + tie * np.log1p(c)
        if not scores:
            return pd.DataFrame()
        sc = _norm(scores)
        rows = []
        for repo, s in sc.items():
            info = self.repos.loc[repo] if repo in self.repos.index else None
            if info is None:
                continue
            aff = float(self.profile.loc[user].get(info.language, 0.0))
            aff = aff / (self.profile.loc[user].max() or 1.0)
            final = 0.65 * s + 0.25 * aff + 0.10 * min(np.log1p(info.stars) / 8, 1)
            rows.append({"repo": repo, "score": round(final, 4), "language": info.language,
                         "stars": int(info.stars), "topics": info.topics,
                         "recommended_by": sum(1 for nb in self.G[user] if repo in self._repos_of.get(nb, set()))})
        return pd.DataFrame(rows).sort_values("score", ascending=False).head(k).reset_index(drop=True)

    # ------------------------------------------------------------ evaluation
    def evaluate_link_prediction(self, test_fraction=0.1, k=10, seed=42) -> dict:
        """Hide a fraction of edges, then measure Hit@k / Precision@k on recovering them."""
        rng = np.random.default_rng(seed)
        edges = list(self.G.edges)
        hidden = [edges[i] for i in rng.choice(len(edges), int(len(edges) * test_fraction), replace=False)]
        train = self.G.copy()
        train.remove_edges_from(hidden)
        tmp = Recommender(train, self.users.reset_index(), self.repos.reset_index(), self.contrib, self.communities)
        truth = {}
        for a, b in hidden:
            truth.setdefault(a, set()).add(b)
            truth.setdefault(b, set()).add(a)
        hits = prec = 0
        for u, targets in truth.items():
            recs = set(tmp.recommend_collaborators(u, k).get("developer", []))
            hits += bool(recs & targets)
            prec += len(recs & targets) / k
        n = max(len(truth), 1)
        return {"hit_rate@k": round(hits / n, 3), "precision@k": round(prec / n, 3), "k": k, "users_tested": n}
