import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def build_genre_matrix(movie_data: pd.DataFrame) -> pd.DataFrame:
    """Her film için multi-hot genre vektörü."""
    return movie_data.set_index("movie_id")["genre"].str.get_dummies("|")


def build_similarity_matrix(genre_matrix: pd.DataFrame) -> pd.DataFrame:
    """Film-film cosine benzerlik matrisi (genre uzayında)."""
    sim = cosine_similarity(genre_matrix)
    return pd.DataFrame(sim, index=genre_matrix.index, columns=genre_matrix.index)


def cb_score(
    user_id,
    movie_id,
    rating_matrix: pd.DataFrame,
    sim_matrix: pd.DataFrame,
    global_mean: float,
) -> float:
    """
    Kullanıcının izlediği filmlere cosine benzerliğiyle ağırlıklandırılmış
    içerik tabanlı puan tahmini.
    """
    if movie_id not in sim_matrix.index:
        return global_mean

    user_ratings = rating_matrix.loc[user_id].dropna()
    common = user_ratings.index.intersection(sim_matrix.index)

    if common.empty:
        return global_mean

    sims = sim_matrix.loc[movie_id, common].values
    ratings = user_ratings[common].values
    denom = sims.sum()

    return float(np.dot(sims, ratings) / denom) if denom > 0 else global_mean


def hybrid_recommend(
    user_index: int,
    rating_matrix: pd.DataFrame,
    cf_pred_df: pd.DataFrame,
    sim_matrix: pd.DataFrame,
    global_mean: float,
    n: int = 2,
    warm_threshold: int = 20,
) -> dict:
    """
    CF + CB hibrit öneri.

    alpha = min(1, num_ratings / warm_threshold)
    - Cold user (az rating): alpha düşük → CB ağır basar
    - Warm user (çok rating): alpha yüksek → CF ağır basar
    """
    user_id = rating_matrix.index[user_index]
    num_ratings = int(rating_matrix.loc[user_id].notna().sum())
    alpha = min(1.0, num_ratings / warm_threshold)

    unrated = rating_matrix.loc[user_id][rating_matrix.loc[user_id].isna()].index

    scores = {}
    for movie_id in unrated:
        cf = float(cf_pred_df.loc[user_id, movie_id]) if movie_id in cf_pred_df.columns else global_mean
        cb = cb_score(user_id, movie_id, rating_matrix, sim_matrix, global_mean)
        scores[movie_id] = alpha * cf + (1 - alpha) * cb

    return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n])
