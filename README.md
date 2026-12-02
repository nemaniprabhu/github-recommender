<img width="4032" height="2159" alt="image" src="https://github.com/user-attachments/assets/b944e85a-d2a0-4bbf-a355-f93dc30911d5" /># GitHub Developer Recommendation System using Social Network Analysis
 GitHub Developer Recommendation System
Live Demo
🚀 Streamlit App: https://app-recommender-snrivlttkaehbb5buuyweb.streamlit.app

Features
Developer recommendation
Community detection
PageRank analysis
Network visualization
Influencer ranking


Recommends collaborators, similar developers and repositories from GitHub data using graph algorithms
(NetworkX), finds developer communities, ranks influencers with PageRank, and presents everything in a Streamlit dashboard.

## 1. Problem statement
GitHub has 100M+ developers, but finding the *right* people to collaborate with, follow or learn from is mostly
manual. Search is keyword-based and ignores the **social structure** (who works with whom). This project models GitHub
as a network and uses Social Network Analysis (SNA) to:
1. recommend collaborators (link prediction), similar developers and repositories,
2. discover developer communities,
3. rank the most influential developers.

**Applications:** recruiting & talent sourcing, open-source maintainer discovery, mentor/team matching,
"who to follow" features, spotting bridge developers between ecosystems, community health analysis.

## 2. Architecture & data flow
```
GitHub REST API ──► github_data.py ──► CSV files (data/) ──► SQLite (data/github.db)
 (users, repos,       (pagination,       users, repos,                │
  contributors,        rate limits)       contributors, follows       ▼
  following)                                              network_builder.py
                                                    ┌─────────┼───────────────┐
                                                    ▼         ▼               ▼
                                             collaboration  follow graph   bipartite
                                             graph (undir.) (directed)     dev–repo graph
                                                    │         │
        ┌───────────────────────┬──────────────────┴─────────┴───────────┐
        ▼                       ▼                                         ▼
 community_detection.py   pagerank_analysis.py                    recommendation.py
 (Louvain, CNM, LPA)      (PageRank + composite score)       (link prediction, similarity, CF)
        └───────────────────────┴───────────────┬───────────────────────────┘
                                                ▼
                         pipeline.py ──► visualization.py ──► app.py (Streamlit) / results/ PNG+CSV
```
**Flow:** API → CSV → graphs → metrics (centrality, PageRank, communities) → recommender → dashboard.

## 3. SNA concepts used
| Concept | Meaning in this project |
|---|---|
| **Node** | A developer (bipartite graph: also a repository) |
| **Edge** | Collaboration = contributed to the same repo (weight = #shared repos); follow edge = A follows B (directed) |
| **Degree centrality** | Fraction of developers a person collaborates with → popularity/connectedness |
| **Betweenness** | How often a developer lies on shortest paths between others → *bridge* between communities |
| **Closeness** | Inverse average distance to all others → how fast information can reach everyone |
| **PageRank** | Importance weighted by the importance of those who link to you (follow graph: followed by important people) |
| **Community detection** | Groups denser inside than outside (Louvain maximises modularity) |
| **Link prediction** | Predict missing edges → recommended collaborators (Adamic-Adar, Jaccard, Resource Allocation) |

## 4. Getting a GitHub token
1. GitHub → **Settings → Developer settings → Personal access tokens → Fine-grained tokens** (or *Tokens (classic)*).
2. **Generate new token**, name it, set expiry. No scopes needed (public data only).
3. Copy it once. `cp .env.example .env` and paste: `GITHUB_TOKEN=ghp_xxx`. Never commit `.env`.
Authenticated limit: 5,000 requests/hour (vs 60 anonymous).

## 5. Installation
```bash
git clone <your-repo> && cd github-dev-recommender
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 6. Run
```bash
python run_pipeline.py --demo                                # synthetic data (no token) -> results/, data/github.db
python run_pipeline.py --fetch --seeds gvanrossum torvalds --max-users 150   # real GitHub data
streamlit run app.py                                         # dashboard at http://localhost:8501
pytest -q                                                    # tests
```
Real-data tip: choose 3–6 seed users from **different ecosystems** (Python, JS, Rust…) so communities emerge.
A 150-user crawl takes ~600–900 API calls.

## 7. Method details
* **Collaborator recommendation:** candidates = 2-hop neighbours not yet connected;
  `score = .35·AdamicAdar + .20·Jaccard + .15·ResourceAllocation + .20·languageCosine + .10·sameCommunity`.
* **Similar developers:** cosine similarity of log-weighted language profiles (80%) + neighbour Jaccard (20%).
* **Repository recommendation:** collaborative filtering over neighbours' repos, weighted by tie strength × log(contributions),
  plus language affinity and a small star-popularity prior.
* **Influence score (0–100):** 0.60·PageRank(follow) + 0.25·PageRank(collab) + 0.15·betweenness (min-max normalised).
* **Evaluation:** hide 10% of edges, recommend top-10, report Hit@10 and Precision@10 (`Recommender.evaluate_link_prediction`).
  On the synthetic demo: Hit@10 ≈ 0.94–0.99 (synthetic communities are cleaner than real ones; expect lower on real data).

## 8. Database (SQLite)
`users`, `repositories`, `contributions(repo, login, contributions)`, `follows(source, target)`,
`user_metrics(login, degree, betweenness, closeness, pagerank_*, influence_score, community)`,
`recommendations(login, rec_type, target, score, created_at)`. See `src/database.py`.

## 9. Folder structure
```
├── app.py                  Streamlit dashboard (7 pages)
├── run_pipeline.py         CLI: fetch/demo → analyse → save results + SQLite
├── requirements.txt  .env.example  .gitignore
├── data/                   CSVs + github.db
├── notebooks/              exploration notebooks
├── results/                graphs (.pkl/.graphml), metrics CSVs, PNGs
├── src/
│   ├── github_data.py        GitHub API client + dataset collector
│   ├── sample_data.py        synthetic dataset generator
│   ├── network_builder.py    graph construction, centrality, save/load
│   ├── pagerank_analysis.py  PageRank + composite influence score
│   ├── community_detection.py  Louvain / CNM / label propagation, summaries
│   ├── recommendation.py     collaborator / similar-dev / repo recommenders + evaluation
│   ├── visualization.py      Plotly (interactive) + Matplotlib (static)
│   ├── database.py           SQLite schema & helpers
│   └── pipeline.py           wires everything together
└── tests/test_pipeline.py
```

## 10. Limitations & future scope
Sampling bias (snowball from seeds), API rate limits, language as the only content feature. Future: node2vec / GNN
embeddings (GraphSAGE), topic/README text embeddings, temporal link prediction, issue/PR review edges, deployment on Streamlit Cloud.

## 11. Resume content
**Title:** GitHub Developer Recommendation System using Social Network Analysis
**Description:** Built an end-to-end graph analytics and recommendation platform that models GitHub developers as collaboration and
follow networks, recommends collaborators/repositories via link prediction, detects communities and ranks influencers with PageRank, served via Streamlit.
**Technologies:** Python, NetworkX, Pandas, scikit-learn, GitHub REST API, SQLite, Plotly, Matplotlib, Streamlit, Pytest.
**Bullets:**
* Engineered a GitHub REST API crawler (pagination, rate-limit handling) that built a dataset of N developers, M repositories and K collaboration edges.
* Modelled collaboration, follow and bipartite networks in NetworkX; computed degree/betweenness/closeness centrality and PageRank to rank influencers.
* Designed a hybrid recommender (Adamic-Adar, Jaccard, Resource Allocation + language-profile cosine) achieving Hit@10 of X% on hidden-edge evaluation.
* Applied Louvain, greedy-modularity and label-propagation community detection (modularity 0.6+) to uncover ecosystem clusters.
* Delivered a 7-page Streamlit dashboard with interactive network visualisation, SQLite persistence and 12 automated tests.
