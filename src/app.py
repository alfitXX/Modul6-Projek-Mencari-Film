
import streamlit as st
import pandas as pd
import joblib
import re
from scipy.sparse import hstack
from difflib import get_close_matches


# ==========================================
# 1. KONFIGURASI DASHBOARD
# ==========================================

st.set_page_config(
    page_title="Content-Based Movie Recommendation",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Content-Based Movie Recommendation")
st.write(
    "Sistem rekomendasi film berdasarkan kemiripan judul "
    "dan genre menggunakan TF-IDF dan Nearest Neighbors."
)


# ==========================================
# 2. FUNGSI PREPROCESSING
# ==========================================

def remove_year(title):
    return re.sub(r"\s*\(\d{4}\)\s*", " ", str(title)).strip()


def normalize_title(title):
    title = remove_year(title)
    title = title.lower()
    title = re.sub(r"[^a-z0-9\s]", " ", title)
    title = re.sub(r"\s+", " ", title)
    return title.strip()


# ==========================================
# 3. LOAD DATASET DAN MODEL
# ==========================================

@st.cache_data
def load_data():
    movies = pd.read_csv("src/movies.csv")
    ratings = pd.read_csv("src/ratings.csv")
    titles_index = pd.read_csv("src/titles_index.csv")

    return movies, ratings, titles_index


@st.cache_resource
def load_models():
    tfidf_title = joblib.load("src/tfidf_title.pkl")
    tfidf_genre = joblib.load("src/tfidf_genre.pkl")
    nn_model = joblib.load("src/nn_model.pkl")

    return tfidf_title, tfidf_genre, nn_model


try:
    movies, ratings, titles_index = load_data()
    tfidf_title, tfidf_genre, nn_model = load_models()

except Exception as e:
    st.error(f"Gagal memuat dataset atau model: {e}")
    st.stop()


# ==========================================
# 4. PREPROCESSING DATASET
# ==========================================

movies = movies[["movieId", "title", "genres"]].copy()

movies = movies.drop_duplicates(subset="movieId")

movies["title_clean"] = movies["title"].apply(remove_year)

movies["title_norm"] = movies["title"].apply(normalize_title)

movies["genres_clean"] = (
    movies["genres"]
    .fillna("")
    .str.replace("|", " ", regex=False)
)

# Menghubungkan dataset dengan indeks training
data = titles_index[["training_index", "movieId"]].merge(
    movies,
    on="movieId",
    how="inner"
)

data = data.sort_values("training_index").reset_index(drop=True)


# ==========================================
# 5. MEMBANGUN FEATURE MATRIX
# ==========================================

try:
    title_features = tfidf_title.transform(data["title_clean"])

    genre_features = tfidf_genre.transform(data["genres_clean"])

    X = hstack(
        [title_features, genre_features]
    ).tocsr()

    if X.shape[0] != len(data):
        st.error("Jumlah data tidak sesuai dengan training index.")
        st.stop()

except Exception as e:
    st.error(f"Gagal membangun feature matrix: {e}")
    st.stop()


# Membuat pemetaan judul ke indeks
norm_to_index = {}

for index, title in enumerate(data["title_norm"]):
    norm_to_index[title] = index


# ==========================================
# 6. FUNGSI REKOMENDASI FILM
# ==========================================

def recommend_movies(movie_title, n_recommendations=5):

    normalized_input = normalize_title(movie_title)

    if normalized_input not in norm_to_index:

        suggestions = get_close_matches(
            normalized_input,
            list(norm_to_index.keys()),
            n=5,
            cutoff=0.4
        )

        return None, suggestions

    movie_index = norm_to_index[normalized_input]

    distances, indices = nn_model.kneighbors(
        X[movie_index],
        n_neighbors=min(
            n_recommendations + 1,
            len(data)
        )
    )

    recommendations = []
    seen = set()

    for distance, index in zip(distances[0], indices[0]):

        if index == movie_index:
            continue

        recommended_movie = data.iloc[index]

        movie_id = recommended_movie["movieId"]

        if movie_id in seen:
            continue

        seen.add(movie_id)

        similarity = max(0, 1 - distance)

        recommendations.append({
            "Movie Title": recommended_movie["title"],
            "Genre": recommended_movie["genres"],
            "Similarity": f"{similarity:.2%}"
        })

        if len(recommendations) >= n_recommendations:
            break

    return pd.DataFrame(recommendations), []


# ==========================================
# 7. DASHBOARD
# ==========================================

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Movies", f"{len(movies):,}")

with col2:
    st.metric("Total Ratings", f"{len(ratings):,}")

with col3:
    st.metric("Recommendation Model", "Nearest Neighbors")


# Menampilkan daftar film
with st.expander("Lihat Daftar Film"):
    st.dataframe(
        movies[["movieId", "title", "genres"]],
        use_container_width=True
    )


# ==========================================
# 8. INPUT DAN HASIL REKOMENDASI
# ==========================================

st.subheader("Cari Rekomendasi Film")

movie_input = st.text_input(
    "Masukkan judul film:",
    placeholder="Contoh: Toy Story"
)

number_of_recommendations = st.number_input(
    "Jumlah rekomendasi:",
    min_value=1,
    max_value=20,
    value=5,
    step=1
)

if st.button("Cari Rekomendasi", type="primary"):

    if not movie_input.strip():
        st.warning("Silakan masukkan judul film terlebih dahulu.")

    else:

        results, suggestions = recommend_movies(
            movie_input,
            int(number_of_recommendations)
        )

        if results is None:

            st.warning(
                f"Film '{movie_input}' tidak ditemukan."
            )

            if suggestions:
                st.write("Mungkin yang kamu maksud:")

                for suggestion in suggestions:
                    st.write(
                        "- " + data.iloc[
                            norm_to_index[suggestion]
                        ]["title"]
                    )

        elif results.empty:

            st.info("Tidak ditemukan rekomendasi untuk film tersebut.")

        else:

            st.success(
                f"Rekomendasi film untuk '{movie_input}':"
            )

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )

st.divider()

st.caption(
    "Codelab Modul 6 - Content-Based Movie Recommendation"
)
