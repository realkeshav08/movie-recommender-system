"""
SVD Matrix Factorization using the Surprise library.

The Surprise SVD decomposes the user-item matrix into latent factor vectors:
    r_ui ≈ μ + b_u + b_i + q_i · p_u
where p_u and q_i are k-dimensional latent vectors, b_u and b_i are biases,
and μ is the global mean rating.

Tuning target: RMSE ≤ 0.92 on the MovieLens 100K test split.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from surprise import SVD, Dataset, Reader
from surprise.model_selection import GridSearchCV, train_test_split

MODELS_DIR = Path(__file__).parent.parent.parent / "models"
REPORTS_DIR = Path(__file__).parent.parent.parent / "reports"


class SVDRecommender:
    """Wrapper around Surprise SVD with fit/predict/recommend interface."""

    def __init__(self, **svd_params: Any) -> None:
        self.svd_params = svd_params or {"n_factors": 100, "n_epochs": 20}
        self.model: SVD | None = None
        self.trainset = None
        self.best_params: Dict = {}
        self._all_movie_ids: List[int] = []
        self._user_rated: Dict[int, set] = {}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(self, ratings: pd.DataFrame, tune: bool = False) -> "SVDRecommender":
        """
        Train the SVD model.

        Parameters
        ----------
        ratings : DataFrame with [user_id, movie_id, rating]
        tune    : run GridSearchCV to find best hyperparameters first
        """
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            ratings[["user_id", "movie_id", "rating"]], reader
        )

        if tune:
            print("Running GridSearchCV …")
            self.best_params = self._grid_search(data)
            print(f"Best params: {self.best_params}")
            self.svd_params = self.best_params
        else:
            self.best_params = self.svd_params

        self.trainset = data.build_full_trainset()
        self.model = SVD(**self.svd_params)
        self.model.fit(self.trainset)

        self._all_movie_ids = ratings["movie_id"].unique().tolist()
        self._user_rated = (
            ratings.groupby("user_id")["movie_id"]
            .apply(set)
            .to_dict()
        )
        print("SVD model trained.")
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict the rating user_id would give movie_id."""
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        pred = self.model.predict(str(user_id), str(movie_id))
        return round(pred.est, 3)

    def recommend(
        self, user_id: int, top_n: int = 10
    ) -> List[Tuple[int, float]]:
        """Return [(movie_id, predicted_rating), …] sorted descending."""
        return self.recommend_top_n(user_id, n=top_n)

    # ------------------------------------------------------------------
    # Core recommendation logic
    # ------------------------------------------------------------------

    def recommend_top_n(
        self, user_id: int, n: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Predict ratings for all movies the user hasn't rated, return top-N.
        """
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        rated = self._user_rated.get(user_id, set())
        candidates = [m for m in self._all_movie_ids if m not in rated]

        predictions = [
            (mid, self.model.predict(str(user_id), str(mid)).est)
            for mid in candidates
        ]
        predictions.sort(key=lambda x: x[1], reverse=True)
        return [(int(mid), round(score, 3)) for mid, score in predictions[:n]]

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_on_surprise_testset(
        self, ratings: pd.DataFrame, random_state: int = 42
    ) -> Tuple[float, float, List]:
        """
        Perform an 80/20 split inside Surprise and compute RMSE + MAE.

        Returns (rmse, mae, raw_predictions).
        """
        from surprise import accuracy
        from surprise.model_selection import train_test_split as surprise_split

        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            ratings[["user_id", "movie_id", "rating"]], reader
        )
        trainset, testset = surprise_split(data, test_size=0.2, random_state=random_state)

        self.model = SVD(**self.svd_params)
        self.model.fit(trainset)

        predictions = self.model.test(testset)
        rmse = accuracy.rmse(predictions, verbose=False)
        mae = accuracy.mae(predictions, verbose=False)
        return round(rmse, 4), round(mae, 4), predictions

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, models_dir: Path = MODELS_DIR) -> None:
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, models_dir / "svd_model.pkl")
        print(f"Saved SVD model → {models_dir / 'svd_model.pkl'}")

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "SVDRecommender":
        return joblib.load(models_dir / "svd_model.pkl")

    def save_metrics(
        self,
        user_based_metrics: Dict,
        item_based_metrics: Dict,
        reports_dir: Path = REPORTS_DIR,
    ) -> None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        comparison = {
            "user_based_cf": user_based_metrics,
            "item_based_cf": item_based_metrics,
            "svd": {
                "rmse": self.best_params.get("rmse", None),
                "mae": self.best_params.get("mae", None),
                "best_params": {
                    k: v for k, v in self.best_params.items()
                    if k not in ("rmse", "mae")
                },
            },
        }
        path = reports_dir / "model_comparison.json"
        with open(path, "w") as f:
            json.dump(comparison, f, indent=2)
        print(f"Saved model comparison → {path}")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _grid_search(data) -> Dict:
        param_grid = {
            "n_factors": [50, 100, 150],
            "n_epochs": [10, 20, 30],
            "lr_all": [0.002, 0.005, 0.01],
            "reg_all": [0.02, 0.1],
        }
        gs = GridSearchCV(SVD, param_grid, measures=["rmse", "mae"], cv=3, n_jobs=-1)
        gs.fit(data)
        best = gs.best_params["rmse"].copy()
        best["rmse"] = round(gs.best_score["rmse"], 4)
        best["mae"] = round(gs.best_score["mae"], 4)
        return best
