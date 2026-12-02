"""
github_data.py
--------------
Collects data from the GitHub REST API (v3) and stores it as CSV files.

Output files (in the chosen data directory):
    users.csv         one row per developer
    repos.csv         one row per repository
    contributors.csv  (repo, login, contributions)  -> collaboration evidence
    follows.csv       (source, target)              -> "source follows target"

Usage:
    python -m src.github_data --seeds gvanrossum torvalds --out data
"""
import argparse
import os
import time
from pathlib import Path

import pandas as pd
import requests

try:  # optional: load GITHUB_TOKEN from a .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover
    pass


class GitHubClient:
    """Thin wrapper around the GitHub REST API with pagination and rate-limit handling."""

    BASE = "https://api.github.com"

    def __init__(self, token: str | None = None, timeout: int = 20):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "github-dev-recommender",
        })
        token = token or os.getenv("GITHUB_TOKEN")
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"
        else:
            print("[warn] No GITHUB_TOKEN found: limited to 60 requests/hour.")

    def _get(self, path: str, params: dict | None = None):
        """GET a path; sleeps if rate-limited; returns parsed JSON or None."""
        url = path if path.startswith("http") else f"{self.BASE}{path}"
        for _ in range(3):
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                print(f"[warn] network error {exc}; retrying")
                time.sleep(2)
                continue
            if r.status_code == 403 and r.headers.get("X-RateLimit-Remaining") == "0":
                wait = max(int(r.headers.get("X-RateLimit-Reset", 0)) - time.time(), 0) + 2
                print(f"[info] rate limit hit; sleeping {int(wait)}s")
                time.sleep(min(wait, 3700))
                continue
            if r.status_code in (204, 404, 409, 451):  # empty repo / missing / blocked
                return None
            r.raise_for_status()
            return r.json()
        return None

    def _paginate(self, path: str, max_items: int = 100, extra: dict | None = None) -> list:
        items, page = [], 1
        while len(items) < max_items:
            params = {"per_page": min(100, max_items), "page": page, **(extra or {})}
            data = self._get(path, params)
            if not data:
                break
            items.extend(data)
            if len(data) < params["per_page"]:
                break
            page += 1
        return items[:max_items]

    # ---- endpoints -------------------------------------------------------
    def get_user(self, login):
        return self._get(f"/users/{login}")

    def get_user_repos(self, login, max_items=30):
        repos = self._paginate(f"/users/{login}/repos", max_items=max_items,
                               extra={"type": "owner", "sort": "pushed"})
        return [r for r in repos if not r.get("fork")]

    def get_contributors(self, full_name, max_items=30):
        return self._paginate(f"/repos/{full_name}/contributors", max_items=max_items)

    def get_following(self, login, max_items=100):
        return self._paginate(f"/users/{login}/following", max_items=max_items)

    def get_followers(self, login, max_items=100):
        return self._paginate(f"/users/{login}/followers", max_items=max_items)


def _is_bot(login: str) -> bool:
    return login.endswith("[bot]") or login.lower().endswith("-bot")


def collect_dataset(client: GitHubClient, seeds: list[str], repos_per_seed: int = 5,
                    repos_per_other: int = 2, contributors_per_repo: int = 30,
                    max_users: int = 150, max_follow: int = 100) -> dict[str, pd.DataFrame]:
    """Snowball-sample GitHub starting from seed users. Returns dict of DataFrames."""
    users, repos, contribs, follows = {}, {}, [], set()

    def add_user(login):
        if login in users or len(users) >= max_users or _is_bot(login):
            return
        p = client.get_user(login)
        if p:
            users[login] = {
                "login": login, "name": p.get("name") or login,
                "followers": p.get("followers", 0), "following": p.get("following", 0),
                "public_repos": p.get("public_repos", 0), "location": p.get("location") or "",
                "company": p.get("company") or "", "bio": (p.get("bio") or "").replace("\n", " "),
                "avatar_url": p.get("avatar_url", ""), "html_url": p.get("html_url", ""),
            }

    def harvest_repos(login, limit):
        for r in sorted(client.get_user_repos(login, 30), key=lambda x: -x["stargazers_count"])[:limit]:
            name = r["full_name"]
            if name in repos:
                continue
            repos[name] = {
                "repo": name, "owner": r["owner"]["login"], "language": r.get("language") or "Unknown",
                "stars": r["stargazers_count"], "forks": r["forks_count"],
                "topics": ";".join(r.get("topics", [])), "description": (r.get("description") or "")[:200],
            }
            for c in client.get_contributors(name, contributors_per_repo):
                if _is_bot(c["login"]):
                    continue
                contribs.append({"repo": name, "login": c["login"], "contributions": c["contributions"]})
                add_user(c["login"])

    for s in seeds:                          # phase 1: seed profiles
        add_user(s)
    for s in seeds:                          # phase 1b: seed repositories + contributors
        if s in users:
            harvest_repos(s, repos_per_seed)
    for login in list(users):                # phase 2: enrich non-seed users
        if login not in seeds:
            harvest_repos(login, repos_per_other)
    for login in list(users):                # phase 3: follow edges inside the sample
        for f in client.get_following(login, max_follow):
            if f["login"] in users and f["login"] != login:
                follows.add((login, f["login"]))

    contrib_df = pd.DataFrame(contribs, columns=["repo", "login", "contributions"])
    contrib_df = contrib_df[contrib_df.login.isin(users)].drop_duplicates(["repo", "login"])
    return {
        "users": pd.DataFrame(users.values()),
        "repos": pd.DataFrame(repos.values()),
        "contributors": contrib_df.reset_index(drop=True),
        "follows": pd.DataFrame(sorted(follows), columns=["source", "target"]),
    }


def save_csvs(frames: dict[str, pd.DataFrame], out_dir: str = "data") -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_csv(Path(out_dir) / f"{name}.csv", index=False)
        print(f"[saved] {out_dir}/{name}.csv  ({len(df)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Collect GitHub data into CSV files")
    ap.add_argument("--seeds", nargs="+", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-users", type=int, default=150)
    ap.add_argument("--repos-per-seed", type=int, default=5)
    a = ap.parse_args()
    frames = collect_dataset(GitHubClient(), a.seeds, repos_per_seed=a.repos_per_seed, max_users=a.max_users)
    save_csvs(frames, a.out)
