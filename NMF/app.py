import os
import numpy as np
import pandas as pd
import streamlit as st
from utils.util import read_dat
from utils.content import build_genre_matrix, build_similarity_matrix, cb_score
from sklearn.decomposition import NMF

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

BASE_DIR = "./ml-1m/"


# ── Veri ve model yükle (cache) ───────────────────────────────────────────────

@st.cache_data(show_spinner="Veriler yükleniyor...")
def load_data():
    movie_data = read_dat(BASE_DIR + "movies.dat", ";", ["movie_id", "moviename", "genre"])
    rating_data = read_dat(BASE_DIR + "ratings.dat", ";", ["user_id", "movie_id", "rating", "timestamp"])
    user_data  = read_dat(BASE_DIR + "users.dat",  ";", ["user_id", "gender", "age", "occupation", "zip"])
    pivot = rating_data.pivot(columns="movie_id", index="user_id", values="rating")
    global_mean = float(pivot.stack().mean())
    pivot_filled = pivot.fillna(pivot.mean()).fillna(global_mean)
    return movie_data, pivot, pivot_filled, global_mean, user_data


@st.cache_resource(show_spinner="Model eğitiliyor...")
def train_model(n_components: int):
    _, pivot, pivot_filled, _, _ = load_data()
    nmf = NMF(n_components=n_components, init="nndsvd", random_state=42, max_iter=500)
    W = nmf.fit_transform(pivot_filled)
    H = nmf.components_
    pred = np.dot(W, H)
    pred_df = pd.DataFrame(pred, index=pivot.index, columns=pivot.columns)
    return pred_df


@st.cache_data(show_spinner="Benzerlik matrisi hesaplanıyor...")
def load_similarity():
    movie_data, _, _, _, _ = load_data()
    genre_matrix = build_genre_matrix(movie_data)
    return build_similarity_matrix(genre_matrix)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Ayarlar")
    st.divider()

    n_components = st.slider("NMF Bileşen Sayısı", 5, 120, 55, 5,
                             help="Daha yüksek = daha karmaşık örüntüler, daha uzun eğitim")
    n_recs = st.slider("Öneri Sayısı", 2, 20, 10)
    warm_threshold = st.slider("Warm-Start Eşiği", 5, 50, 20,
                               help="Bu kadar rating'den sonra kullanıcı 'warm' sayılır (CF ağırlığı maks)")

    st.divider()
    movie_data, pivot, pivot_filled, global_mean, user_data = load_data()
    all_users = pivot.index.tolist()
    selected_user = st.selectbox("Kullanıcı Seç", all_users, index=66)


# ── Model & similarity ────────────────────────────────────────────────────────

pred_df   = train_model(n_components)
sim_matrix = load_similarity()


# ── Kullanıcı istatistikleri ──────────────────────────────────────────────────

user_ratings   = pivot.loc[selected_user].dropna()
num_ratings    = len(user_ratings)
alpha          = min(1.0, num_ratings / warm_threshold)
user_info      = user_data[user_data["user_id"] == selected_user]

st.title("🎬 Film Öneri Sistemi")
st.caption("NMF tabanlı Collaborative Filtering + Content-Based Hybrid")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Kullanıcı ID", selected_user)
col2.metric("Verdiği Rating", num_ratings)
col3.metric("CF Ağırlığı (α)", f"{alpha:.0%}")
col4.metric("Durum", "🔥 Warm" if alpha >= 0.8 else "❄️ Cold")

if not user_info.empty:
    gender_map = {"M": "Erkek", "F": "Kadın"}
    age_map = {1:"<18", 18:"18-24", 25:"25-34", 35:"35-44", 45:"45-49", 50:"50-55", 56:"56+"}
    g = gender_map.get(str(user_info["gender"].values[0]), "-")
    a = age_map.get(int(user_info["age"].values[0]), "-")
    st.caption(f"Cinsiyet: **{g}** · Yaş grubu: **{a}**")

st.divider()


# ── Öneriler ─────────────────────────────────────────────────────────────────

unrated = pivot.loc[selected_user][pivot.loc[selected_user].isna()].index

scores = []
for movie_id in unrated:
    cf = float(pred_df.loc[selected_user, movie_id]) if movie_id in pred_df.columns else global_mean
    cb = cb_score(selected_user, movie_id, pivot, sim_matrix, global_mean)
    hybrid = alpha * cf + (1 - alpha) * cb
    scores.append({"movie_id": movie_id, "cf": cf, "cb": cb, "hybrid": hybrid})

scores_df = (
    pd.DataFrame(scores)
    .sort_values("hybrid", ascending=False)
    .head(n_recs)
    .reset_index(drop=True)
)

scores_df = scores_df.merge(
    movie_data[["movie_id", "moviename", "genre"]], on="movie_id", how="left"
)

st.subheader(f"Top {n_recs} Öneri")

for _, row in scores_df.iterrows():
    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown(f"### {row['moviename']}")
            genres = row["genre"].replace("|", " · ")
            st.caption(genres)
        with c2:
            m1, m2, m3 = st.columns(3)
            m1.metric("Hybrid", f"{row['hybrid']:.2f}")
            m2.metric("CF", f"{row['cf']:.2f}")
            m3.metric("CB", f"{row['cb']:.2f}")

st.divider()


# ── Kullanıcının izledikleri ──────────────────────────────────────────────────

with st.expander(f"📋 Kullanıcı {selected_user}'nin İzledikleri ({num_ratings} film)"):
    watched = (
        user_ratings.reset_index()
        .rename(columns={"movie_id": "movie_id", selected_user: "rating"})
        .merge(movie_data[["movie_id", "moviename", "genre"]], on="movie_id", how="left")
        .sort_values("rating", ascending=False)
        .reset_index(drop=True)
    )
    watched.index += 1
    st.dataframe(
        watched[["moviename", "genre", "rating"]].rename(
            columns={"moviename": "Film", "genre": "Tür", "rating": "Puan"}
        ),
        use_container_width=True,
    )
