"""
app.py - Streamlit dashboard for the GitHub Developer Recommendation System.
Run:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

from src import visualization as viz
from src.community_detection import METHODS, compare_algorithms
from src.pagerank_analysis import top_influencers
from src.pipeline import build_artifacts
from src.sample_data import generate_demo_data

st.set_page_config(page_title="GitHub Developer Recommender", page_icon="🕸️", layout="wide")


@st.cache_resource(show_spinner="Building graphs and computing metrics...")
def load(data_dir: str, method: str):
    return build_artifacts(data_dir, method)


# ----------------------------------------------------------------- sidebar
st.sidebar.title("🕸️ GitHub Dev Recommender")
data_dir = st.sidebar.text_input("Data folder", "data")
method = st.sidebar.selectbox("Community algorithm", METHODS)
page = st.sidebar.radio("Navigate", ["Home", "Search Developer", "Developer Profile", "Recommended Collaborators",
                                     "Community Analysis", "Top Influencers", "Network Visualization"])

if not (Path(data_dir) / "users.csv").exists():
    st.title("GitHub Developer Recommendation System")
    st.warning(f"No dataset found in '{data_dir}/'. Fetch real data with `python -m src.github_data --seeds <user>` "
               "or generate a synthetic demo dataset.")
    if st.button("Generate demo dataset"):
        generate_demo_data(data_dir)
        st.rerun()
    st.stop()

A = load(data_dir, method)
M, G, rec = A["metrics"], A["G"], A["recommender"]
if "selected" not in st.session_state:
    st.session_state.selected = M.index[0]


def pick_developer(label="Developer"):
    idx = list(M.index).index(st.session_state.selected) if st.session_state.selected in M.index else 0
    st.session_state.selected = st.selectbox(label, M.index, index=idx)
    return st.session_state.selected


# ----------------------------------------------------------------- pages
if page == "Home":
    st.title("GitHub Developer Recommendation System")
    st.caption("Social Network Analysis on GitHub collaboration data")
    s = A["summary"]
    c = st.columns(5)
    c[0].metric("Developers", s["nodes"]); c[1].metric("Collaboration ties", s["edges"])
    c[2].metric("Repositories", len(A["repos"])); c[3].metric("Communities", len(set(A["communities"].values())))
    c[4].metric("Avg clustering", s["avg_clustering"])
    st.markdown("""
**What it does**
- 🔍 Find developers and view their network position (degree, betweenness, closeness, PageRank)
- 🤝 Recommend collaborators via link prediction (Adamic-Adar, Jaccard, Resource Allocation)
- 👯 Recommend similar developers and repositories
- 🧩 Detect communities (Louvain / greedy modularity / label propagation)
- 🌟 Rank influencers with PageRank on follow + collaboration graphs
""")
    left, right = st.columns(2)
    left.plotly_chart(viz.influencer_bar(M, n=8), use_container_width=True)
    right.plotly_chart(viz.community_size_bar(A["community_summary"]), use_container_width=True)

elif page == "Search Developer":
    st.header("🔍 Search Developer")
    q = st.text_input("Search by username, name, or location").strip().lower()
    df = M.reset_index()
    if q:
        mask = df.apply(lambda r: q in f"{r.login} {r['name']} {r.location} {r.company}".lower(), axis=1)
        df = df[mask]
    st.dataframe(df[["login", "name", "location", "followers", "degree", "influence_score", "community"]].head(50),
                 use_container_width=True, hide_index=True)
    if len(df):
        choice = st.selectbox("Open profile", df.login.head(50))
        if st.button("View profile"):
            st.session_state.selected = choice
            st.success(f"Selected {choice}. Open 'Developer Profile' from the sidebar.")

elif page == "Developer Profile":
    st.header("👤 Developer Profile")
    u = pick_developer()
    row = M.loc[u]
    st.subheader(f"{row['name']} (@{u})")
    c = st.columns(4)
    c[0].metric("Influence score", f"{row.influence_score:.1f}", f"rank #{int(row.influence_rank)}")
    c[1].metric("Collaborators", int(row.degree)); c[2].metric("Followers", int(row.followers))
    c[3].metric("Community", int(row.community))
    st.write(f"📍 {row.location or 'n/a'}  |  🏢 {row.company or 'n/a'}  |  {row.bio}")
    cc = st.columns(3)
    cc[0].metric("Degree centrality", f"{row.degree_centrality:.3f}")
    cc[1].metric("Betweenness", f"{row.betweenness:.3f}"); cc[2].metric("Closeness", f"{row.closeness:.3f}")
    st.markdown("**Language profile**")
    st.bar_chart(rec.profile.loc[u][rec.profile.loc[u] > 0])
    st.markdown("**Repositories contributed to**")
    st.dataframe(A["contrib"][A["contrib"].login == u].merge(A["repos"], on="repo")[["repo", "language", "stars", "contributions"]],
                 hide_index=True, use_container_width=True)
    st.markdown("**Similar developers**")
    st.dataframe(rec.similar_developers(u, 8), hide_index=True, use_container_width=True)

elif page == "Recommended Collaborators":
    st.header("🤝 Recommended Collaborators")
    u = pick_developer()
    k = st.slider("How many recommendations", 3, 20, 10)
    t1, t2 = st.tabs(["Collaborators", "Repositories"])
    with t1:
        df = rec.recommend_collaborators(u, k)
        st.dataframe(df, hide_index=True, use_container_width=True)
        if len(df):
            sub = G.subgraph([u] + df.developer.tolist()).copy()
            sub.add_edges_from((u, d) for d in df.developer)  # dashed-intent: show prospective links too
            st.plotly_chart(viz.network_figure(sub, A["communities"], M.influence_score, highlight=u,
                                               title="You + recommended collaborators"), use_container_width=True)
    with t2:
        st.dataframe(rec.recommend_repositories(u, k), hide_index=True, use_container_width=True)

elif page == "Community Analysis":
    st.header("🧩 Community Analysis")
    st.dataframe(A["community_summary"], hide_index=True, use_container_width=True)
    st.plotly_chart(viz.community_size_bar(A["community_summary"]), use_container_width=True)
    st.subheader("Algorithm comparison (modularity: higher = stronger community structure)")
    st.dataframe(compare_algorithms(G), hide_index=True)
    cid = st.selectbox("Inspect community", sorted(set(A["communities"].values())))
    members = [n for n, c in A["communities"].items() if c == cid]
    st.dataframe(M.loc[members, ["name", "degree", "influence_score"]].sort_values("influence_score", ascending=False))

elif page == "Top Influencers":
    st.header("🌟 Top Influencers (PageRank)")
    n = st.slider("Top N", 5, 30, 10)
    top = top_influencers(M, n)
    st.plotly_chart(viz.influencer_bar(M, n=n), use_container_width=True)
    st.dataframe(top[["name", "influence_score", "pagerank_follow", "pagerank_collab", "betweenness", "community"]],
                 use_container_width=True)
    st.plotly_chart(viz.centrality_scatter(M), use_container_width=True)

elif page == "Network Visualization":
    st.header("🕸️ Network Visualization")
    mode = st.radio("View", ["Whole network", "Ego network of a developer"], horizontal=True)
    if mode == "Whole network":
        st.plotly_chart(viz.network_figure(G, A["communities"], M.influence_score, title="Collaboration network"),
                        use_container_width=True)
    else:
        u = pick_developer()
        r = st.slider("Radius", 1, 3, 1)
        st.plotly_chart(viz.network_figure(viz.ego_subgraph(G, u, r), A["communities"], M.influence_score, highlight=u,
                                           title=f"Ego network of {u}"), use_container_width=True)
