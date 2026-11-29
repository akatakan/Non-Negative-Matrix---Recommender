from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from utils.util import read_dat


def load_data():
    directory = Path(__file__).resolve().parents[1] / "ml-1m"
    movies = read_dat(directory / "movies.dat", ";", ["movie_id", "moviename", "genre"])
    ratings = read_dat(directory / "ratings.dat", ";", ["user_id", "movie_id", "rating", "timestamp"])
    return movies.set_index("movie_id"), ratings


@dataclass
class Model:
    users: pd.Index
    items: pd.Index
    W: np.ndarray
    H: np.ndarray


def train(ratings, rank=55, epochs=12, penalty=1.0):
    """Regularized coordinate descent on the residuals of observed entries."""
    u, users = pd.factorize(ratings.user_id)
    i, items = pd.factorize(ratings.movie_id)
    y = ratings.rating.to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    scale = np.sqrt(y.mean() / rank)
    W = rng.uniform(0.5, 1.5, (len(users), rank)) * scale
    H = rng.uniform(0.5, 1.5, (len(items), rank)) * scale
    residual = y.copy()
    for j in range(rank):
        residual -= W[u, j] * H[i, j]

    for _ in range(epochs):
        for j in range(rank):
            h = H[i, j]
            residual += W[u, j] * h
            W[:, j] = np.maximum(0, np.bincount(u, residual * h) /
                                 (np.bincount(u, h * h) + penalty))
            w = W[u, j]
            H[:, j] = np.maximum(0, np.bincount(i, residual * w) /
                                 (np.bincount(i, w * w) + penalty))
            residual -= w * H[i, j]
    return Model(users, items, W, H)


def recommend(movies, ratings, model, user_id=None, feedback=None, genres=(), n=10, k=10):
    history = (ratings.loc[ratings.user_id == user_id].set_index("movie_id").rating
               if feedback is None else pd.Series(feedback, dtype=float))
    stats = ratings.groupby("movie_id").rating.agg(["sum", "count"]).reindex(movies.index).fillna(0)
    prior = (stats["sum"] + 20 * ratings.rating.mean()) / (stats["count"] + 20)
    features = movies.genre.str.get_dummies("|")
    matrix = features.to_numpy(dtype=float)
    matrix /= np.maximum(1, np.linalg.norm(matrix, axis=1, keepdims=True))
    profile = features.columns.isin(genres).astype(float)
    if len(history):
        positions = movies.index.get_indexer(history.index)
        valid = positions >= 0
        profile += matrix[positions[valid]].T @ (history.values[valid] - 3)
    cb = (prior + matrix @ (profile / max(1, np.linalg.norm(profile)))).clip(1, 5)
    cf = pd.Series(np.nan, index=movies.index)
    known = model.items.intersection(history.index)
    weight = 0.
    if len(known):
        if feedback is None and user_id in model.users:
            vector = model.W[model.users.get_loc(user_id)]
        else:
            factors = model.H[model.items.get_indexer(known)]
            from scipy.optimize import nnls
            rank = factors.shape[1]
            vector, _ = nnls(np.vstack([factors, np.eye(rank)]),
                             np.r_[history.loc[known].values, np.zeros(rank)])
        cf.update(pd.Series((model.H @ vector).clip(1, 5), index=model.items))
        weight = len(known) / (len(known) + k)
    scores = movies.assign(cf=cf, cb=cb, hybrid=cb + weight * (cf.fillna(cb) - cb))
    ranked = scores.drop(history.index, errors="ignore").sort_values("hybrid", ascending=False, kind="stable")
    if history.empty and not len(genres):
        # Seed the initial list with the best film from each primary genre.
        first = ranked.loc[~ranked.genre.str.split("|", regex=False).str[0].duplicated()]
        ranked = pd.concat([first, ranked.drop(first.index)])
    return ranked.head(n), weight
