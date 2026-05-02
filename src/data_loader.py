"""
Loads the raw MovieLens 100K files from data/raw/ml-100k/ into clean DataFrames.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).parent.parent / "data" / "raw" / "ml-100k"

GENRE_COLUMNS = [
    "unknown", "Action", "Adventure", "Animation", "Childrens",
    "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Film_Noir", "Horror", "Musical", "Mystery", "Romance",
    "Sci_Fi", "Thriller", "War", "Western",
]


def load_ratings(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load u.data → DataFrame with columns [user_id, movie_id, rating, timestamp]."""
    path = raw_dir / "u.data"
    df = pd.read_csv(
        path,
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        dtype={"user_id": np.int32, "movie_id": np.int32, "rating": np.float32, "timestamp": np.int64},
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    return df


def load_movies(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load u.item → DataFrame with movie metadata and genre binary flags."""
    path = raw_dir / "u.item"
    columns = [
        "movie_id", "title", "release_date", "video_release_date", "imdb_url",
    ] + GENRE_COLUMNS
    df = pd.read_csv(
        path,
        sep="|",
        names=columns,
        encoding="latin-1",
        dtype={"movie_id": np.int32},
    )
    df.drop(columns=["video_release_date", "imdb_url"], inplace=True)
    df["release_date"] = pd.to_datetime(df["release_date"], format="%d-%b-%Y", errors="coerce")
    df["release_year"] = df["title"].str.extract(r"\((\d{4})\)$").astype(float)
    return df


def load_users(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load u.user → DataFrame with [user_id, age, gender, occupation, zip_code]."""
    path = raw_dir / "u.user"
    df = pd.read_csv(
        path,
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
        dtype={"user_id": np.int32, "age": np.int32},
    )
    return df


def load_genres(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load u.genre → DataFrame with [genre_name, genre_id]."""
    path = raw_dir / "u.genre"
    df = pd.read_csv(path, sep="|", names=["genre_name", "genre_id"])
    return df


def load_all(raw_dir: Path = RAW_DIR) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience loader. Returns (ratings, movies, users)."""
    return load_ratings(raw_dir), load_movies(raw_dir), load_users(raw_dir)
