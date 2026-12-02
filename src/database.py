"""
database.py
-----------
SQLite persistence layer (standard library only).

Tables: users, repositories, contributions, follows, user_metrics, recommendations
"""
import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    login TEXT PRIMARY KEY, name TEXT, followers INTEGER, following INTEGER,
    public_repos INTEGER, location TEXT, company TEXT, bio TEXT);
CREATE TABLE IF NOT EXISTS repositories (
    repo TEXT PRIMARY KEY, owner TEXT, language TEXT, stars INTEGER, forks INTEGER,
    topics TEXT, description TEXT);
CREATE TABLE IF NOT EXISTS contributions (
    repo TEXT, login TEXT, contributions INTEGER,
    PRIMARY KEY (repo, login),
    FOREIGN KEY (repo) REFERENCES repositories(repo), FOREIGN KEY (login) REFERENCES users(login));
CREATE TABLE IF NOT EXISTS follows (
    source TEXT, target TEXT, PRIMARY KEY (source, target),
    FOREIGN KEY (source) REFERENCES users(login), FOREIGN KEY (target) REFERENCES users(login));
CREATE TABLE IF NOT EXISTS user_metrics (
    login TEXT PRIMARY KEY, degree INTEGER, degree_centrality REAL, betweenness REAL, closeness REAL,
    pagerank_follow REAL, pagerank_collab REAL, influence_score REAL, community INTEGER,
    FOREIGN KEY (login) REFERENCES users(login));
CREATE TABLE IF NOT EXISTS recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, login TEXT, rec_type TEXT, target TEXT, score REAL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS idx_contrib_login ON contributions(login);
CREATE INDEX IF NOT EXISTS idx_rec_login ON recommendations(login, rec_type);
"""


def connect(db_path="data/github.db") -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path="data/github.db") -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def _replace(conn, table, df):
    conn.execute(f"DELETE FROM {table}")
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})") if r[1] not in ("id", "created_at")]
    df[[c for c in cols if c in df.columns]].to_sql(table, conn, if_exists="append", index=False)


def store_dataset(users, repos, contrib, follows, db_path="data/github.db") -> None:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = OFF")  # bulk replace in dependency-free order
        _replace(conn, "users", users)
        _replace(conn, "repositories", repos)
        _replace(conn, "contributions", contrib.rename(columns={}))
        _replace(conn, "follows", follows)


def store_metrics(metrics: pd.DataFrame, db_path="data/github.db") -> None:
    init_db(db_path)
    with connect(db_path) as conn:
        _replace(conn, "user_metrics", metrics.reset_index())


def store_recommendations(login, rec_type, df, target_col, db_path="data/github.db") -> None:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute("DELETE FROM recommendations WHERE login=? AND rec_type=?", (login, rec_type))
        conn.executemany("INSERT INTO recommendations(login, rec_type, target, score) VALUES (?,?,?,?)",
                         [(login, rec_type, r[target_col], float(r.get("score", r.get("similarity", 0)))) for _, r in df.iterrows()])


def query(sql, params=(), db_path="data/github.db") -> pd.DataFrame:
    with connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)
