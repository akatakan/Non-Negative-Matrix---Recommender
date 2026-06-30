from utils.util import read_dat
from utils.content import build_genre_matrix, build_similarity_matrix, hybrid_recommend
from sklearn.decomposition import NMF
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from math import sqrt
import numpy as np
import pandas as pd
import os

base_dir = "./ml-1m/"
movie_path = "movies.dat"
rating_path = "ratings.dat"
users_path = "users.dat"


def compute_rmse(actual_matrix, predicted_matrix):
    actual = actual_matrix.values.flatten()
    predicted = predicted_matrix.values.flatten()
    mask = ~np.isnan(actual)
    return sqrt(mean_squared_error(actual[mask], predicted[mask]))


def train(ratings_matrix, ratings_matrix_filled, n):
    nmf = NMF(n_components=n, init="nndsvd", random_state=42, max_iter=500)
    W = nmf.fit_transform(ratings_matrix_filled)
    H = nmf.components_
    ratings_pred = np.dot(W, H)
    ratings_pred_df = pd.DataFrame(
        ratings_pred, index=ratings_matrix.index, columns=ratings_matrix.columns
    )
    return ratings_pred, ratings_pred_df


def test_n_component(ratings_matrix, ratings_matrix_filled):
    component_range = [5, 15, 25, 40, 55, 110]
    results = []

    for n in component_range:
        _, ratings_pred_df = train(ratings_matrix, ratings_matrix_filled, n)
        rmse = compute_rmse(ratings_matrix, ratings_pred_df)
        results.append((n, rmse))

    plt.figure(figsize=(8, 5))
    plt.plot([x[0] for x in results], [x[1] for x in results], marker="o")
    plt.title("RMSE vs Number of Components")
    plt.xlabel("Number of Components")
    plt.ylabel("RMSE")
    plt.xticks(component_range)
    plt.show()


def main():
    movie_data: pd.DataFrame = read_dat(
        os.path.join(base_dir) + movie_path,
        ";",
        ["movie_id", "moviename", "genre"],
    )

    rating_data: pd.DataFrame = read_dat(
        os.path.join(base_dir) + rating_path,
        ";",
        ["user_id", "movie_id", "rating", "timestamp"],
    )

    pivot = rating_data.pivot(columns="movie_id", index="user_id", values="rating")

    # Item mean imputation: her filmin ortalamasıyla doldur.
    # Hiç rating almamış film varsa global ortalamaya düş.
    global_mean = float(pivot.stack().mean())
    pivot_filled = pivot.fillna(pivot.mean()).fillna(global_mean)

    # test_n_component(pivot, pivot_filled)
    _, ratings_pred_df = train(pivot, pivot_filled, 55)

    # Content-based için genre benzerlik matrisi
    genre_matrix = build_genre_matrix(movie_data)
    sim_matrix = build_similarity_matrix(genre_matrix)

    user_index = 66
    top_recommendations = hybrid_recommend(
        user_index, pivot, ratings_pred_df, sim_matrix, global_mean, n=5
    )

    user_id = pivot.index[user_index]
    num_ratings = int(pivot.loc[user_id].notna().sum())
    alpha = min(1.0, num_ratings / 20)
    print(f"User {user_id} — {num_ratings} rating, alpha={alpha:.2f} (CF ağırlığı)")
    print()

    for movie_id, score in top_recommendations.items():
        moviename = movie_data.loc[movie_data["movie_id"] == movie_id, "moviename"].values
        name = moviename[0] if len(moviename) > 0 else f"Film {movie_id}"
        print(f"{name} — Hybrid Score: {score:.3f}")


if __name__ == "__main__":
    main()
