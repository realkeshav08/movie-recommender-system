"""
Preprocessing utilities: cleans raw DataFrames and saves processed CSVs.
Also builds the user-item matrix needed by collaborative filtering models.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"

GENRE_COLUMNS = [
    "unknown", "Action", "Adventure", "Animation", "Childrens",
    "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Film_Noir", "Horror", "Musical", "Mystery", "Romance",
    "Sci_Fi", "Thriller", "War", "Western",
]


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, keep ratings 1-5, sort by timestamp."""
    df = ratings.drop_duplicates(subset=["user_id", "movie_id"])
    df = df[(df["rating"] >= 1) & (df["rating"] <= 5)].copy()
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def enrich_movies(movies: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Add avg_rating and rating_count columns to movies DataFrame."""
    stats = (
        ratings.groupby("movie_id")["rating"]
        .agg(avg_rating="mean", rating_count="count")
        .reset_index()
    )
    df = movies.merge(stats, on="movie_id", how="left")
    df["avg_rating"] = df["avg_rating"].round(3)
    df["rating_count"] = df["rating_count"].fillna(0).astype(int)
    return df


# ---------------------------------------------------------------------------
# User-item matrix
# ---------------------------------------------------------------------------

def build_user_item_matrix(
    ratings: pd.DataFrame,
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """
    Build a sparse CSR user-item matrix from ratings.

    Returns
    -------
    matrix : scipy.sparse.csr_matrix, shape (n_users, n_items)
    user_ids : 1-D array of user ids corresponding to matrix rows
    movie_ids : 1-D array of movie ids corresponding to matrix columns
    """
    user_ids = np.sort(ratings["user_id"].unique())
    movie_ids = np.sort(ratings["movie_id"].unique())

    user_idx = {u: i for i, u in enumerate(user_ids)}
    movie_idx = {m: i for i, m in enumerate(movie_ids)}

    rows = ratings["user_id"].map(user_idx).values
    cols = ratings["movie_id"].map(movie_idx).values
    data = ratings["rating"].values.astype(np.float32)

    matrix = sp.csr_matrix(
        (data, (rows, cols)),
        shape=(len(user_ids), len(movie_ids)),
    )
    return matrix, user_ids, movie_ids


def compute_sparsity(matrix: sp.csr_matrix) -> float:
    """Return the fraction of zero entries in the user-item matrix."""
    total = matrix.shape[0] * matrix.shape[1]
    filled = matrix.nnz
    return (1 - filled / total) * 100


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_processed(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    processed_dir: Path = PROCESSED_DIR,
) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    ratings.to_csv(processed_dir / "ratings_clean.csv", index=False)
    movies.to_csv(processed_dir / "movies_enriched.csv", index=False)
    print(f"Saved processed data to {processed_dir}")


def load_processed(
    processed_dir: Path = PROCESSED_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ratings = pd.read_csv(processed_dir / "ratings_clean.csv", parse_dates=["timestamp"])
    movies = pd.read_csv(processed_dir / "movies_enriched.csv")
    return ratings, movies
