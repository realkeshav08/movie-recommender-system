"""
Movie Recommendation Engine — Streamlit App
============================================
Serves personalised top-N movie recommendations using SVD, User-Based CF,
or Item-Based CF models trained on the MovieLens 100K dataset.

Run with:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Path setup ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import load_processed
from src.recommenders.svd_model import SVDRecommender
from src.recommenders.user_based import UserBasedCF
from src.recommenders.item_based import ItemBasedCF

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
ASSETS_DIR = Path(__file__).parent / "assets"

GENRE_COLUMNS = [
    "unknown", "Action", "Adventure", "Animation", "Childrens",
    "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Film_Noir", "Horror", "Musical", "Mystery", "Romance",
    "Sci_Fi", "Thriller", "War", "Western",
]

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── CSS injection ─────────────────────────────────────────────────────────────
def inject_css() -> None:
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


inject_css()


# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset …")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ratings, movies = load_processed()
    users_path = ROOT / "data" / "raw" / "ml-100k" / "u.user"
    users = pd.read_csv(
        users_path, sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
    )
    return ratings, movies, users


@st.cache_resource(show_spinner="Loading SVD model …")
def load_svd() -> SVDRecommender | None:
    path = MODELS_DIR / "svd_model.pkl"
    if not path.exists():
        return None
    return SVDRecommender.load(MODELS_DIR)


@st.cache_resource(show_spinner="Loading User-Based CF …")
def load_user_cf() -> UserBasedCF | None:
    path = MODELS_DIR / "user_similarity_matrix.pkl"
    if not path.exists():
        return None
    return UserBasedCF.load(MODELS_DIR)


@st.cache_resource(show_spinner="Loading Item-Based CF …")
def load_item_cf() -> ItemBasedCF | None:
    path = MODELS_DIR / "item_similarity_matrix.pkl"
    if not path.exists():
        return None
    return ItemBasedCF.load(MODELS_DIR)


# ── Helper utilities ──────────────────────────────────────────────────────────
def get_movie_genres(row: pd.Series) -> list[str]:
    return [g for g in GENRE_COLUMNS if g in row.index and row[g] == 1]


def star_string(rating: float) -> str:
    full = int(rating)
    return "★" * full + "☆" * (5 - full)


def render_movie_card(movie_row: pd.Series, predicted_rating: float | None = None) -> None:
    title = movie_row.get("title", "Unknown")
    year = movie_row.get("release_year", "")
    year_str = f"({int(year)})" if pd.notna(year) and year != "" else ""
    genres = get_movie_genres(movie_row)
    avg = movie_row.get("avg_rating", None)
    count = movie_row.get("rating_count", None)

    genre_html = " ".join(
        f'<span class="genre-tag">{g}</span>' for g in genres[:4]
    )
    pred_html = ""
    if predicted_rating is not None:
        stars = star_string(round(predicted_rating))
        pred_html = f'<div class="predicted-rating">{stars} {predicted_rating:.2f} predicted</div>'

    meta_parts = []
    if year_str:
        meta_parts.append(year_str)
    if avg and count:
        meta_parts.append(f"⭐ {avg:.2f} ({int(count)} ratings)")
    meta_str = "  ·  ".join(meta_parts)

    st.markdown(
        f"""
        <div class="movie-card">
            <div class="movie-title">🎬 {title}</div>
            <div class="movie-meta">{meta_str}</div>
            <div>{genre_html}</div>
            {pred_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_user_genre_preferences(user_id: int, ratings: pd.DataFrame, movies: pd.DataFrame) -> dict:
    user_movies = ratings[ratings["user_id"] == user_id].merge(movies, on="movie_id")
    prefs = {}
    for g in GENRE_COLUMNS:
        if g in user_movies.columns:
            genre_subset = user_movies[user_movies[g] == 1]
            if len(genre_subset) >= 2:
                prefs[g] = genre_subset["rating"].mean()
    return prefs


def radar_chart(genre_prefs: dict) -> go.Figure:
    genres = list(genre_prefs.keys())
    values = list(genre_prefs.values())
    values_closed = values + [values[0]]
    genres_closed = genres + [genres[0]]

    fig = go.Figure(
        go.Scatterpolar(
            r=values_closed,
            theta=genres_closed,
            fill="toself",
            fillcolor="rgba(96,165,250,0.2)",
            line=dict(color="#60a5fa", width=2),
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[1, 5])),
        showlegend=False,
        margin=dict(l=40, r=40, t=40, b=40),
        height=350,
    )
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎬 Movie Recommender")
    st.markdown("*Collaborative Filtering · Matrix Factorization*")
    st.divider()

    mode = st.radio("Mode", ["Existing User", "Movie Explorer"], label_visibility="collapsed")
    st.divider()

    selected_user_id: int | None = None
    if mode == "Existing User":
        selected_user_id = st.selectbox(
            "Select User ID",
            options=list(range(1, 944)),
            index=0,
            format_func=lambda x: f"User {x}",
        )

    top_n = st.slider("Recommendations", min_value=5, max_value=20, value=10)

    algo = st.selectbox(
        "Algorithm",
        ["SVD (recommended)", "User-Based CF", "Item-Based CF"],
    )
    st.divider()
    st.caption("MovieLens 100K · 943 users · 1,682 movies · 100,000 ratings")


# ── Load data & models ────────────────────────────────────────────────────────
ratings, movies, users = load_data()
svd_model = load_svd()
user_cf   = load_user_cf()
item_cf   = load_item_cf()

models_loaded = {
    "SVD (recommended)": svd_model,
    "User-Based CF": user_cf,
    "Item-Based CF": item_cf,
}
active_model = models_loaded[algo]


# ── Main layout ───────────────────────────────────────────────────────────────
tab_home, tab_analytics = st.tabs(["🏠 Recommendations", "📊 Analytics"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_home:
    # ── Hero ──
    st.markdown(
        """
        <div>
            <div class="hero-title">Movie Recommendation Engine</div>
            <div class="hero-subtitle">
                Powered by Collaborative Filtering &amp; SVD Matrix Factorization
                &nbsp;·&nbsp; MovieLens 100K Dataset
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("")

    # ── Mode: Existing User ──────────────────────────────────────────────────
    if mode == "Existing User" and selected_user_id is not None:
        user_row = users[users["user_id"] == selected_user_id]

        col_profile, col_recs = st.columns([1, 2], gap="large")

        # ── User Profile ──
        with col_profile:
            st.subheader("👤 User Profile")
            if not user_row.empty:
                u = user_row.iloc[0]
                st.markdown(f"**Age:** {u['age']}")
                st.markdown(f"**Gender:** {'Male' if u['gender'] == 'M' else 'Female'}")
                st.markdown(f"**Occupation:** {u['occupation'].capitalize()}")

            st.markdown("##### Top 5 Rated Movies")
            top5 = (
                ratings[ratings["user_id"] == selected_user_id]
                .sort_values("rating", ascending=False)
                .head(5)
                .merge(movies, on="movie_id")
            )
            for _, row in top5.iterrows():
                st.markdown(
                    f"- **{row['title']}** &nbsp; {star_string(int(row['rating']))} ({int(row['rating'])}★)",
                    unsafe_allow_html=True,
                )

            st.markdown("##### Genre Preferences")
            genre_prefs = get_user_genre_preferences(selected_user_id, ratings, movies)
            if genre_prefs:
                fig_radar = radar_chart(genre_prefs)
                st.plotly_chart(fig_radar, use_container_width=True)

        # ── Recommendations ──
        with col_recs:
            if active_model is None:
                st.warning(
                    f"⚠️ **{algo}** model not found in `models/`.  "
                    "Run the corresponding notebook to train and save it first."
                )
            else:
                st.subheader(f"🎯 Top {top_n} Recommendations ({algo})")

                t0 = time.perf_counter()
                recs = active_model.recommend(selected_user_id, top_n=top_n)
                elapsed = time.perf_counter() - t0

                st.markdown(
                    f'<span class="timing-badge">⚡ Generated in {elapsed:.3f}s</span>',
                    unsafe_allow_html=True,
                )
                st.markdown("")

                if not recs:
                    st.info("No recommendations available for this user.")
                else:
                    for movie_id, predicted_score in recs:
                        movie_row = movies[movies["movie_id"] == movie_id]
                        if not movie_row.empty:
                            render_movie_card(movie_row.iloc[0], predicted_score)

    # ── Mode: Movie Explorer ─────────────────────────────────────────────────
    else:
        st.subheader("🔍 Movie Explorer")
        search_term = st.text_input("Search for a movie:", placeholder="e.g. Star Wars")

        if search_term:
            results = movies[movies["title"].str.contains(search_term, case=False, na=False)]
            if results.empty:
                st.info("No movies found.")
            else:
                selected_title = st.selectbox(
                    "Select a movie:",
                    options=results["title"].tolist(),
                )
                sel_row = results[results["title"] == selected_title].iloc[0]
                sel_movie_id = int(sel_row["movie_id"])

                col_detail, col_similar = st.columns([1, 1], gap="large")

                with col_detail:
                    st.markdown("#### Movie Details")
                    render_movie_card(sel_row)
                    st.markdown(
                        f"**Average Rating:** {sel_row.get('avg_rating', 'N/A'):.2f}  "
                        f"**· Ratings:** {int(sel_row.get('rating_count', 0)):,}"
                    )

                with col_similar:
                    st.markdown("#### Users who liked this also liked …")
                    if item_cf is None:
                        st.warning("Item-Based CF model not loaded.")
                    else:
                        similar = item_cf.recommend_similar_movies(sel_movie_id, top_n=8)
                        if not similar:
                            st.info("Not enough data for this movie.")
                        else:
                            for sim_id, sim_score in similar:
                                sim_row = movies[movies["movie_id"] == sim_id]
                                if not sim_row.empty:
                                    render_movie_card(sim_row.iloc[0])
        else:
            st.info("Type a movie title in the search box above to explore.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_analytics:
    st.subheader("📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            '<div class="stat-card"><div class="stat-number">943</div>'
            '<div class="stat-label">Users</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            '<div class="stat-card"><div class="stat-number">1,682</div>'
            '<div class="stat-label">Movies</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            '<div class="stat-card"><div class="stat-number">100K</div>'
            '<div class="stat-label">Ratings</div></div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            '<div class="stat-card"><div class="stat-number">93.7%</div>'
            '<div class="stat-label">Sparse</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### Rating Distribution")
        import plotly.express as px
        rating_counts = ratings["rating"].value_counts().sort_index().reset_index()
        rating_counts.columns = ["rating", "count"]
        fig_bar = px.bar(
            rating_counts, x="rating", y="count",
            color="count", color_continuous_scale="Blues",
            labels={"rating": "Stars", "count": "# Ratings"},
        )
        fig_bar.update_layout(showlegend=False, height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_r:
        st.markdown("#### Genre Popularity")
        genre_rows = []
        for g in GENRE_COLUMNS:
            if g in movies.columns:
                movie_ids_g = movies.loc[movies[g] == 1, "movie_id"]
                cnt = ratings[ratings["movie_id"].isin(movie_ids_g)].shape[0]
                if cnt > 0:
                    genre_rows.append({"genre": g, "ratings": cnt})
        gdf = pd.DataFrame(genre_rows).sort_values("ratings", ascending=True)
        fig_genre = px.bar(
            gdf, x="ratings", y="genre", orientation="h",
            color="ratings", color_continuous_scale="Viridis",
            labels={"ratings": "Total Ratings", "genre": "Genre"},
        )
        fig_genre.update_layout(showlegend=False, height=400, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_genre, use_container_width=True)

    # Model comparison
    st.markdown("#### Model Performance")
    comparison_path = REPORTS_DIR / "model_comparison.json"
    if comparison_path.exists():
        with open(comparison_path) as f:
            comparison = json.load(f)

        rows = []
        name_map = {
            "user_based_cf": "User-Based CF",
            "item_based_cf": "Item-Based CF",
            "svd": "SVD (Best)",
        }
        for key, display in name_map.items():
            if key in comparison:
                rmse = comparison[key].get("rmse")
                mae = comparison[key].get("mae")
                if rmse is not None:
                    rows.append({"Model": display, "RMSE": rmse, "MAE": mae})

        if rows:
            df_cmp = pd.DataFrame(rows)
            fig_cmp = px.bar(
                df_cmp.melt(id_vars="Model", value_vars=["RMSE", "MAE"]),
                x="Model", y="value", color="variable", barmode="group",
                color_discrete_map={"RMSE": "#60a5fa", "MAE": "#f59e0b"},
                labels={"value": "Error", "variable": "Metric"},
            )
            fig_cmp.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_cmp, use_container_width=True)
            st.dataframe(df_cmp, use_container_width=True)
    else:
        st.info("Run all notebooks first to generate `reports/model_comparison.json`.")
