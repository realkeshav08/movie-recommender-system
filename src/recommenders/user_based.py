"""
User-Based Collaborative Filtering.

Algorithm
---------
1. Build a sparse user-item matrix.
2. Compute pairwise cosine similarity between all users.
3. For a target user, find the k most similar neighbours.
4. Aggregate neighbour ratings (weighted by similarity) to predict ratings
   for unseen movies.
5. Return the top-N predicted movies.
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


class UserBasedCF:
    """User-Based Collaborative Filtering recommender."""

    def __init__(self, k_neighbors: int = 30) -> None:
        self.k_neighbors = k_neighbors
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
    ) -> "UserBasedCF":
        """Compute user-user cosine similarity matrix."""
        self.matrix = matrix
        self.user_ids = user_ids
        self.movie_ids = movie_ids
        self._user_idx = {u: i for i, u in enumerate(user_ids)}
        self._movie_idx = {m: i for i, m in enumerate(movie_ids)}
        self._idx_movie = {i: m for m, i in self._movie_idx.items()}

        print("Computing user-user cosine similarity …")
        self.similarity = cosine_similarity(matrix)
        print(f"Similarity matrix shape: {self.similarity.shape}")
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict the rating user_id would give movie_id."""
        if user_id not in self._user_idx or movie_id not in self._movie_idx:
            return 0.0
        u = self._user_idx[user_id]
        m = self._movie_idx[movie_id]
        return float(self._predict_single(u, m))

    def recommend(
        self, user_id: int, top_n: int = 10, k_neighbors: int | None = None
    ) -> List[Tuple[int, float]]:
        """Return [(movie_id, predicted_rating), …] sorted descending."""
        return self.recommend_for_user(user_id, top_n=top_n, k_neighbors=k_neighbors)

    # ------------------------------------------------------------------
    # Core recommendation logic
    # ------------------------------------------------------------------

    def recommend_for_user(
        self,
        user_id: int,
        top_n: int = 10,
        k_neighbors: int | None = None,
    ) -> List[Tuple[int, float]]:
        """
        Recommend top_n movies for user_id using the k nearest neighbours.

        Returns list of (movie_id, predicted_score) tuples.
        """
        k = k_neighbors or self.k_neighbors
        if user_id not in self._user_idx:
            return []

        u_idx = self._user_idx[user_id]
        sim_row = self.similarity[u_idx]

        # k nearest neighbours (exclude self)
        top_k_indices = np.argsort(sim_row)[::-1][1 : k + 1]
        top_k_sims = sim_row[top_k_indices]

        # Movies already rated by target user
        already_rated = set(np.where(self.matrix[u_idx].toarray().flatten() > 0)[0])

        # Weighted-average prediction for all unseen movies
        scores = {}
        for m_idx in range(self.matrix.shape[1]):
            if m_idx in already_rated:
                continue
            pred = self._predict_from_neighbours(top_k_indices, top_k_sims, m_idx)
            if pred > 0:
                scores[m_idx] = pred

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
        with open(models_dir / "user_similarity_matrix.pkl", "wb") as f:
            pickle.dump(
                {
                    "similarity": self.similarity,
                    "user_ids": self.user_ids,
                    "movie_ids": self.movie_ids,
                    "matrix": self.matrix,
                    "k_neighbors": self.k_neighbors,
                },
                f,
            )
        print(f"Saved user similarity matrix → {models_dir / 'user_similarity_matrix.pkl'}")

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "UserBasedCF":
        with open(models_dir / "user_similarity_matrix.pkl", "rb") as f:
            data = pickle.load(f)
        obj = cls(k_neighbors=data["k_neighbors"])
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
        sim_row = self.similarity[u_idx]
        top_k_indices = np.argsort(sim_row)[::-1][1 : self.k_neighbors + 1]
        top_k_sims = sim_row[top_k_indices]
        return self._predict_from_neighbours(top_k_indices, top_k_sims, m_idx)

    def _predict_from_neighbours(
        self,
        neighbour_indices: np.ndarray,
        neighbour_sims: np.ndarray,
        m_idx: int,
    ) -> float:
        ratings_col = self.matrix[:, m_idx].toarray().flatten()
        neighbour_ratings = ratings_col[neighbour_indices]
        mask = neighbour_ratings > 0
        if mask.sum() == 0:
            return 0.0
        weighted_sum = np.dot(neighbour_sims[mask], neighbour_ratings[mask])
        sim_sum = np.sum(np.abs(neighbour_sims[mask]))
        return weighted_sum / sim_sum if sim_sum > 0 else 0.0
