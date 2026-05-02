"""
Item-Based Collaborative Filtering.

Algorithm
---------
1. Transpose the user-item matrix to get an item-user matrix.
2. Compute pairwise cosine similarity between all items (movies).
3. recommend_similar_movies: return the k most similar movies to a given movie.
4. recommend_for_user_itembased: for each movie the target user has rated,
   look at the most similar unseen movies weighted by (similarity × user_rating).
   Aggregate and return top-N.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity

MODELS_DIR = Path(__file__).parent.parent.parent / "models"


class ItemBasedCF:
    """Item-Based Collaborative Filtering recommender."""

    def __init__(self, k_similar: int = 30) -> None:
        self.k_similar = k_similar
        self.matrix: sp.csr_matrix | None = None
        self.similarity: np.ndarray | None = None
        self.user_ids: np.ndarray | None = None
        self.movie_ids: np.ndarray | None = None
        self._user_idx: dict = {}
        self._movie_idx: dict = {}
        self._idx_movie: dict = {}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(
        self,
        matrix: sp.csr_matrix,
        user_ids: np.ndarray,
        movie_ids: np.ndarray,
    ) -> "ItemBasedCF":
        """Compute item-item cosine similarity on the transposed matrix."""
        self.matrix = matrix
        self.user_ids = user_ids
        self.movie_ids = movie_ids
        self._user_idx = {u: i for i, u in enumerate(user_ids)}
        self._movie_idx = {m: i for i, m in enumerate(movie_ids)}
        self._idx_movie = {i: m for m, i in self._movie_idx.items()}

        print("Computing item-item cosine similarity …")
        # matrix.T: shape (n_items, n_users) — each row is an item's rating vector
        self.similarity = cosine_similarity(matrix.T)
        print(f"Item similarity matrix shape: {self.similarity.shape}")
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict the rating user_id would give movie_id."""
        if user_id not in self._user_idx or movie_id not in self._movie_idx:
            return 0.0
        u_idx = self._user_idx[user_id]
        m_idx = self._movie_idx[movie_id]
        return float(self._predict_single(u_idx, m_idx))

    def recommend(
        self, user_id: int, top_n: int = 10
    ) -> List[Tuple[int, float]]:
        """Return [(movie_id, predicted_rating), …] sorted descending."""
        return self.recommend_for_user_itembased(user_id, top_n=top_n)

    # ------------------------------------------------------------------
    # Core recommendation logic
    # ------------------------------------------------------------------

    def recommend_similar_movies(
        self, movie_id: int, top_n: int = 10
    ) -> List[Tuple[int, float]]:
        """Return the top_n most similar movies to movie_id."""
        if movie_id not in self._movie_idx:
            return []
        m_idx = self._movie_idx[movie_id]
        sim_row = self.similarity[m_idx]
        top_indices = np.argsort(sim_row)[::-1][1 : top_n + 1]
        return [
            (int(self._idx_movie[i]), round(float(sim_row[i]), 4))
            for i in top_indices
        ]

    def recommend_for_user_itembased(
        self, user_id: int, top_n: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Aggregate item-based scores for all unseen movies.

        For each movie m not rated by the user, the score is:
            score(m) = Σ sim(m, r) * rating(r)  /  Σ sim(m, r)
        where r iterates over movies the user HAS rated.
        """
        if user_id not in self._user_idx:
            return []

        u_idx = self._user_idx[user_id]
        user_row = self.matrix[u_idx].toarray().flatten()
        rated_indices = np.where(user_row > 0)[0]
        unrated_indices = np.where(user_row == 0)[0]

        if len(rated_indices) == 0:
            return []

        scores = {}
        for m_idx in unrated_indices:
            sim_vec = self.similarity[m_idx, rated_indices]
            top_k = np.argsort(sim_vec)[::-1][: self.k_similar]
            sims = sim_vec[top_k]
            ratings_vec = user_row[rated_indices[top_k]]
            mask = sims > 0
            if mask.sum() == 0:
                continue
            score = np.dot(sims[mask], ratings_vec[mask]) / np.sum(sims[mask])
            if score > 0:
                scores[m_idx] = score

        top_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return [(int(self._idx_movie[m]), round(score, 3)) for m, score in top_items]

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def evaluate(
        self, test_ratings: pd.DataFrame
    ) -> Tuple[float, float]:
        """Compute RMSE and MAE on a held-out test set."""
        preds, actuals = [], []
        for _, row in test_ratings.iterrows():
            p = self.predict(int(row["user_id"]), int(row["movie_id"]))
            if p > 0:
                preds.append(p)
                actuals.append(row["rating"])

        preds_arr = np.array(preds)
        actuals_arr = np.array(actuals)
        rmse = float(np.sqrt(np.mean((preds_arr - actuals_arr) ** 2)))
        mae = float(np.mean(np.abs(preds_arr - actuals_arr)))
        return rmse, mae

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, models_dir: Path = MODELS_DIR) -> None:
        models_dir.mkdir(parents=True, exist_ok=True)
        with open(models_dir / "item_similarity_matrix.pkl", "wb") as f:
            pickle.dump(
                {
                    "similarity": self.similarity,
                    "user_ids": self.user_ids,
                    "movie_ids": self.movie_ids,
                    "matrix": self.matrix,
                    "k_similar": self.k_similar,
                },
                f,
            )
        print(f"Saved item similarity matrix → {models_dir / 'item_similarity_matrix.pkl'}")

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "ItemBasedCF":
        with open(models_dir / "item_similarity_matrix.pkl", "rb") as f:
            data = pickle.load(f)
        obj = cls(k_similar=data["k_similar"])
        obj.similarity = data["similarity"]
        obj.user_ids = data["user_ids"]
        obj.movie_ids = data["movie_ids"]
        obj.matrix = data["matrix"]
        obj._user_idx = {u: i for i, u in enumerate(obj.user_ids)}
        obj._movie_idx = {m: i for i, m in enumerate(obj.movie_ids)}
        obj._idx_movie = {i: m for m, i in obj._movie_idx.items()}
        return obj

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _predict_single(self, u_idx: int, m_idx: int) -> float:
        user_row = self.matrix[u_idx].toarray().flatten()
        rated_indices = np.where(user_row > 0)[0]
        if len(rated_indices) == 0:
            return 0.0
        sim_vec = self.similarity[m_idx, rated_indices]
        top_k = np.argsort(sim_vec)[::-1][: self.k_similar]
        sims = sim_vec[top_k]
        ratings_vec = user_row[rated_indices[top_k]]
        mask = sims > 0
        if mask.sum() == 0:
            return 0.0
        return float(np.dot(sims[mask], ratings_vec[mask]) / np.sum(sims[mask]))
