# =============================================================================
# app_gui.py
# AI Movie Recommendation System - Streamlit Web Interface
# Run with: streamlit run app_gui.py
# =============================================================================

import streamlit as st
import pandas as pd
from recommender import MovieRecommender

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f0f1a; }
    .block-container { padding-top: 2rem; }
    h1 { color: #eaeaea; font-family: Georgia, serif; }
    .stSelectbox label, .stRadio label, .stSlider label {
        color: #aaaacc !important; font-weight: 600;
    }
    .stButton > button {
        background-color: #e94560;
        color: white;
        font-weight: bold;
        border: none;
        border-radius: 6px;
        padding: 0.5rem 2rem;
        width: 100%;
    }
    .stButton > button:hover { background-color: #c73652; }
    .result-card {
        background: #1a1a2e;
        border-left: 4px solid #e94560;
        padding: 10px 16px;
        margin: 6px 0;
        border-radius: 4px;
        color: #eaeaea;
        font-family: monospace;
    }
    .badge-content      { background:#0f3460; color:#4ecca3; padding:2px 8px; border-radius:12px; font-size:0.75rem; }
    .badge-collab       { background:#1a1a2e; color:#f5a623; padding:2px 8px; border-radius:12px; font-size:0.75rem; border:1px solid #f5a623; }
    .badge-both         { background:#e94560; color:white;   padding:2px 8px; border-radius:12px; font-size:0.75rem; }
    .genre-tag          { color:#4ecca3; font-size:0.82rem; }
    .stat-box           { background:#1a1a2e; padding:10px; border-radius:8px; text-align:center; }
    .stat-num           { font-size:1.6rem; font-weight:bold; color:#e94560; }
    .stat-label         { font-size:0.78rem; color:#8888aa; }
</style>
""", unsafe_allow_html=True)


# ── Load engine (cached — loads only once per session) ───────────────────────
@st.cache_resource(show_spinner="Loading recommendation engine…")
def load_engine():
    return MovieRecommender()


# ── Helper: render one result card ───────────────────────────────────────────
def render_card(rank: int, title: str, score: float, source: str):
    badge_class = {
        "Content":       "badge-content",
        "Collaborative": "badge-collab",
        "Both":          "badge-both",
    }.get(source, "badge-content")

    st.markdown(f"""
    <div class="result-card">
        <b>{rank}.</b>&nbsp; {title}
        &nbsp;&nbsp;
        <span style="color:#8888aa; font-size:0.85rem;">score: {score:.4f}</span>
        &nbsp;
        <span class="{badge_class}">{source}</span>
    </div>
    """, unsafe_allow_html=True)


# ── Main app ──────────────────────────────────────────────────────────────────
def main():

    # ── Header ───────────────────────────────────────────────────────────────
    st.markdown("# 🎬 AI Movie Recommendation System")
    st.markdown("---")

    # ── Load engine ──────────────────────────────────────────────────────────
    try:
        rec = load_engine()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    all_titles   = rec.get_all_titles()
    all_user_ids = rec.get_all_user_ids()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## ⚙️ Settings")

        mode = st.radio(
            "Recommendation Mode",
            ["Content-Based", "Collaborative", "Hybrid"],
            index=0,
        )

        st.markdown("---")

        selected_movie = None
        selected_user  = None

        # Movie selector — shown for Content-Based and Hybrid
        if mode in ("Content-Based", "Hybrid"):
            selected_movie = st.selectbox("🎥 Select a Movie", all_titles)
            if selected_movie:
                genres = rec.get_movie_genres(selected_movie)
                st.markdown(f'<p class="genre-tag">🏷️ {genres}</p>',
                            unsafe_allow_html=True)

        # User selector — shown for Collaborative and Hybrid
        if mode in ("Collaborative", "Hybrid"):
            selected_user = st.selectbox(
                "👤 Select User ID",
                all_user_ids,
                format_func=lambda x: f"User {x}",
            )
            if selected_user:
                stats = rec.get_user_stats(selected_user)
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"""
                    <div class="stat-box">
                        <div class="stat-num">{stats.get('total_rated', 0)}</div>
                        <div class="stat-label">Movies Rated</div>
                    </div>""", unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                    <div class="stat-box">
                        <div class="stat-num">{stats.get('avg_rating', 0)}</div>
                        <div class="stat-label">Avg Rating ★</div>
                    </div>""", unsafe_allow_html=True)

        st.markdown("---")
        n             = st.slider("Number of Results", min_value=5, max_value=20, value=10)
        recommend_btn = st.button("🔍 Get Recommendations")

    # ── Main panel ────────────────────────────────────────────────────────────
    if recommend_btn:
        results = []

        with st.spinner("Computing recommendations…"):
            try:
                if mode == "Content-Based":
                    if not selected_movie:
                        st.warning("Please select a movie.")
                        st.stop()
                    raw     = rec.content_recommend(selected_movie, n)
                    results = [(t, s, "Content") for t, s in raw]

                elif mode == "Collaborative":
                    if selected_user is None:
                        st.warning("Please select a User ID.")
                        st.stop()
                    raw     = rec.collab_recommend(selected_user, n)
                    results = [(t, s, "Collaborative") for t, s in raw]

                elif mode == "Hybrid":
                    if not selected_movie or selected_user is None:
                        st.warning("Hybrid mode requires both a movie and a User ID.")
                        st.stop()
                    results = rec.hybrid_recommend(selected_movie, selected_user, n)

            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()

        # ── Results header ────────────────────────────────────────────────────
        if mode == "Content-Based":
            st.markdown(f"### Results for **{selected_movie}**")
        elif mode == "Collaborative":
            st.markdown(f"### Results for **User {selected_user}**")
        else:
            st.markdown(f"### Hybrid results — **{selected_movie}** + **User {selected_user}**")

        st.markdown(f"`{len(results)} recommendations` · mode: **{mode}**")

        # ── Badge legend ──────────────────────────────────────────────────────
        if mode == "Hybrid":
            st.markdown(
                '<span class="badge-content" style="background:#0f3460;color:#4ecca3;'
                'padding:2px 8px;border-radius:12px;font-size:0.75rem;">Content</span>&nbsp;'
                'Genre similarity &nbsp;|&nbsp; '
                '<span style="background:#1a1a2e;color:#f5a623;padding:2px 8px;'
                'border-radius:12px;font-size:0.75rem;border:1px solid #f5a623;">Collaborative</span>&nbsp;'
                'User behaviour &nbsp;|&nbsp; '
                '<span style="background:#e94560;color:white;padding:2px 8px;'
                'border-radius:12px;font-size:0.75rem;">Both</span>&nbsp;'
                'Highest confidence',
                unsafe_allow_html=True
            )

        st.markdown("")

        # ── Result cards ──────────────────────────────────────────────────────
        if not results:
            st.info("No recommendations found. Try a different movie or user.")
        else:
            for i, row in enumerate(results, 1):
                render_card(i, row[0], row[1], row[2])

            # ── CSV export ────────────────────────────────────────────────────
            st.markdown("---")
            df = pd.DataFrame(
                [(i + 1, r[0], r[1], r[2]) for i, r in enumerate(results)],
                columns=["Rank", "Title", "Score", "Source"],
            )
            csv_data = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️  Export Results as CSV",
                data=csv_data,
                file_name="recommendations.csv",
                mime="text/csv",
            )

    else:
        # ── Welcome / info screen ─────────────────────────────────────────────
        st.markdown("### 👈 Configure your settings in the sidebar and click **Get Recommendations**")
        st.markdown("")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            **📖 Content-Based**

            Recommends movies similar to one you pick, based on genre
            similarity using TF-IDF vectorisation and cosine similarity.
            """)
        with col2:
            st.markdown("""
            **👥 Collaborative**

            Finds users with similar taste and recommends movies they
            loved that you haven't seen yet, using user-user similarity.
            """)
        with col3:
            st.markdown("""
            **⭐ Hybrid**

            Blends both approaches with a 50/50 weighted score for
            more diverse and accurate results. Movies in both lists
            score highest.
            """)

        st.markdown("---")
        st.caption(
            "Dataset: Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets. "
            "*ACM Transactions on Interactive Intelligent Systems, 5*(4). "
            "https://doi.org/10.1145/2827872"
        )


main()