"""
sample_data.py
--------------
Generates a realistic SYNTHETIC GitHub-like dataset (same CSV schema as github_data.py).
Lets you develop, test and demo without an API token or internet access.
"""
import random

import numpy as np
import pandas as pd

from .github_data import save_csvs

ECOSYSTEMS = {
    "Python": ["machine-learning", "data-science", "pandas", "deep-learning"],
    "JavaScript": ["react", "frontend", "nodejs", "web"],
    "Rust": ["systems", "cli", "performance", "wasm"],
    "Java": ["spring", "backend", "microservices", "android"],
    "Go": ["kubernetes", "cloud", "devops", "networking"],
}


def generate_demo_data(out_dir="data", n_users=120, seed=42):
    rng, nprng = random.Random(seed), np.random.default_rng(seed)
    langs = list(ECOSYSTEMS)
    rows = []
    for i in range(n_users):
        lang = langs[i % len(langs)]
        rows.append({"login": f"dev_{lang.lower()}_{i:03d}", "name": f"Dev {i:03d}",
                     "followers": int(nprng.pareto(1.5) * 20), "following": rng.randint(5, 200),
                     "public_repos": rng.randint(3, 80),
                     "location": rng.choice(["Bengaluru", "Berlin", "SF", "London", "Pune"]),
                     "company": rng.choice(["", "Acme", "OpenLab", "Freelance"]), "bio": f"{lang} developer",
                     "avatar_url": "", "html_url": "", "_lang": lang})
    udf = pd.DataFrame(rows)
    by_lang = {l: udf[udf._lang == l].login.tolist() for l in langs}
    pop = dict(zip(udf.login, udf.followers + 1.0))

    repos, contribs = [], []
    for r in range(70):
        lang = rng.choice(langs)
        name = f"{rng.choice(by_lang[lang])}/{lang.lower()}-project-{r}"
        repos.append({"repo": name, "owner": name.split("/")[0], "language": lang,
                      "stars": int(nprng.pareto(1.2) * 50), "forks": rng.randint(0, 200),
                      "topics": ";".join(rng.sample(ECOSYSTEMS[lang], 2)), "description": f"A {lang} project"})
        team = rng.sample(by_lang[lang], rng.randint(3, 8))
        if rng.random() < 0.25:                      # cross-community collaborators ("bridges")
            team += rng.sample(udf.login.tolist(), 2)
        for login in set(team):
            contribs.append({"repo": name, "login": login, "contributions": int(nprng.pareto(1.0) * 20) + 1})

    follows = set()
    for _, u in udf.iterrows():
        for _ in range(rng.randint(3, 15)):
            pool = by_lang[u._lang] if rng.random() < 0.7 else udf.login.tolist()
            tgt = rng.choices(pool, weights=[pop[p] for p in pool])[0]   # preferential attachment
            if tgt != u.login:
                follows.add((u.login, tgt))

    frames = {"users": udf.drop(columns="_lang"), "repos": pd.DataFrame(repos),
              "contributors": pd.DataFrame(contribs).drop_duplicates(["repo", "login"]),
              "follows": pd.DataFrame(sorted(follows), columns=["source", "target"])}
    save_csvs(frames, out_dir)
    return frames
