
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from urllib.parse import quote
import ast
import json

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="CineMatch | Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# ---------------- TOP POSTERS API KEY ----------------
try:
    TOP_POSTERS_API_KEY = st.secrets["TOP_POSTERS_API_KEY"]
except Exception:
    TOP_POSTERS_API_KEY = ""


# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #171323;
    color: white;
}

.main-title {
    text-align: center;
    color: #E8A0BF;
    font-family: 'Forte', cursive;
    font-size: 58px;
    font-weight: normal;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #C8B8D8;
    font-size: 18px;
    margin-bottom: 30px;
}

.movie-card {
    background-color: #292139;
    padding: 18px;
    border-radius: 15px;
    border: 1px solid #49365D;
    margin-bottom: 15px;
}

.movie-title {
    color: #E9B8FF;
    font-size: 22px;
    font-weight: bold;
}

.movie-description {
    color: #D5CADD;
    font-size: 15px;
    line-height: 1.6;
}

div[data-testid="stMetric"] {
    background-color: #292139;
    padding: 15px;
    border-radius: 12px;
}

.stButton button {
    background-color: #B889D6;
    color: #171323;
    border-radius: 10px;
    font-weight: bold;
    width: 100%;
}

.stButton button:hover {
    background-color: #E9B8FF;
    color: #171323;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL FILES ----------------
@st.cache_resource
def load_model():

    folder = Path(__file__).resolve().parent

    with open(folder / "movie_data.pkl", "rb") as f:
        movie_data = pickle.load(f)

    with open(folder / "tfidf_matrix.pkl", "rb") as f:
        tfidf_matrix = pickle.load(f)

    with open(folder / "tfidf_vectorizer.pkl", "rb") as f:
        tfidf_vectorizer = pickle.load(f)

    return movie_data, tfidf_matrix, tfidf_vectorizer


try:
    movie_data, tfidf_matrix, tfidf_vectorizer = load_model()

except FileNotFoundError:
    st.error(
        "Model files not found. Check that all three pickle files "
        "are beside app.py."
    )
    st.stop()


# ---------------- VALIDATE DATA ----------------
required_columns = ["id", "title", "genres", "overview"]

if not all(col in movie_data.columns for col in required_columns):
    st.error("Your movie_data.pkl is missing required columns.")
    st.stop()

if len(movie_data) != tfidf_matrix.shape[0]:
    st.error("Movie data and TF-IDF matrix have different numbers of rows.")
    st.stop()


# ---------------- POSTER FUNCTION ----------------
def get_poster_url(movie_id):

    if not TOP_POSTERS_API_KEY:
        return None

    try:
        movie_id = int(movie_id)
        api_key = quote(TOP_POSTERS_API_KEY, safe="")

        return (
            f"https://api.top-posters.com/"
            f"{api_key}/tmdb/poster/movie-{movie_id}.jpg"
        )

    except (ValueError, TypeError):
        return None


# ---------------- EXTRACT GENRES ----------------
def extract_genres(genre_data):

    if genre_data is None:
        return []

    if isinstance(genre_data, list):
        genres = genre_data

    elif isinstance(genre_data, str):

        if not genre_data.strip():
            return []

        try:
            genres = json.loads(genre_data)

        except json.JSONDecodeError:

            try:
                genres = ast.literal_eval(genre_data)

            except (ValueError, SyntaxError):

                return [
                    genre.strip()
                    for genre in genre_data.split(",")
                    if genre.strip()
                ]

    else:
        return []

    if isinstance(genres, list):

        result = []

        for genre in genres:

            if isinstance(genre, dict) and "name" in genre:
                result.append(str(genre["name"]))

            elif isinstance(genre, str):
                result.append(genre)

        return result

    return []


# ---------------- RECOMMENDATION FUNCTION ----------------
def recommend_movies(movie_title, number_of_recommendations):

    movie_indices = movie_data.index[
        movie_data["title"] == movie_title
    ].tolist()

    if not movie_indices:
        return pd.DataFrame()

    movie_index = movie_indices[0]

    scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    similar_indices = scores.argsort()[::-1]

    recommendations = []

    for index in similar_indices:

        if index == movie_index:
            continue

        recommendations.append(index)

        if len(recommendations) == number_of_recommendations:
            break

    return movie_data.iloc[recommendations].copy()


# ---------------- DISPLAY MOVIE DETAILS ----------------
def display_movie_details(movie):

    genres = (
        movie["genres"]
        if pd.notna(movie["genres"])
        else "Not available"
    )

    overview = (
        movie["overview"]
        if pd.notna(movie["overview"])
        else "No overview available"
    )

    # Native Streamlit container prevents HTML appearing as code
    with st.container(border=True):

        st.markdown(
            f"<div class='movie-title'>{movie['title']}</div>",
            unsafe_allow_html=True
        )

        st.markdown("**Genres:**")
        st.write(genres)

        st.markdown("**Overview:**")
        st.write(overview)


# ---------------- DISPLAY MOVIE WITH POSTER ----------------
def display_movie(movie, number=None):

    poster_col, details_col = st.columns([1, 3])

    with poster_col:

        poster_url = get_poster_url(movie["id"])

        if poster_url:
            st.image(
                poster_url,
                use_container_width=True
            )
        else:
            st.info("Poster unavailable")

    with details_col:

        if number is not None:
            st.markdown(f"### {number}. {movie['title']}")

        display_movie_details(movie)


# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">CineMatch ✨</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Where every movie finds its match.</div>',
    unsafe_allow_html=True
)


# ---------------- DASHBOARD ----------------
st.subheader("📊 Movie Dashboard")

all_genres = [
    genre
    for genre_list in movie_data["genres"].apply(extract_genres)
    for genre in genre_list
]

col1, col2 = st.columns(2)

with col1:
    st.metric("🎥 Total Movies", f"{len(movie_data):,}")

with col2:
    st.metric("🎭 Unique Genres", len(set(all_genres)))

st.divider()


# ---------------- EXPLORE BY GENRE ----------------
st.subheader("🎭 Explore by Genre")

st.markdown(
    "Discover movies based on your favourite genre 💜"
)

if all_genres:

    genre_options = sorted(set(all_genres))

    selected_genre = st.selectbox(
        "Choose your favourite genre",
        genre_options,
        key="genre_selector"
    )

    genre_movies = movie_data[
        movie_data["genres"].apply(
            lambda x: selected_genre in extract_genres(x)
        )
    ]

    st.write(
        f"🎬 Found **{len(genre_movies)} movies** in {selected_genre}."
    )

    display_movies = genre_movies.head(8)

    cols = st.columns(4)

    for index, (_, movie) in enumerate(display_movies.iterrows()):

        with cols[index % 4]:

            poster_url = get_poster_url(movie["id"])

            if poster_url:
                st.image(
                    poster_url,
                    use_container_width=True
                )
            else:
                st.caption("Poster unavailable")

            st.markdown(f"**{movie['title']}**")

else:
    st.warning("No genres found in your dataset.")


# ---------------- SURPRISE ME ----------------
st.divider()

st.subheader("🎲 Feeling Lucky?")

st.markdown(
    "Can't decide what to watch? Let CineMatch surprise you! 💜"
)

if st.button("✨ Surprise Me", key="surprise_button"):

    random_movie = movie_data.sample(n=1).iloc[0]

    st.session_state["surprise_movie_id"] = random_movie["id"]
    st.session_state["show_surprise"] = True
    st.session_state["show_surprise_recommendations"] = False


if st.session_state.get("show_surprise", False):

    surprise_details = movie_data[
        movie_data["id"] == st.session_state["surprise_movie_id"]
    ].iloc[0]

    st.markdown("### 🌟 Your Surprise Movie!")

    display_movie(surprise_details)

    if st.button(
        "🍿 Get Recommendations for This Movie",
        key="surprise_recommend_button"
    ):

        st.session_state["show_surprise_recommendations"] = True

    if st.session_state.get("show_surprise_recommendations", False):

        recommendations = recommend_movies(
            surprise_details["title"],
            5
        )

        st.markdown("### 💜 Movies You Might Also Like")

        if recommendations.empty:
            st.warning("No recommendations found.")

        else:

            for number, (_, movie) in enumerate(
                recommendations.iterrows(),
                start=1
            ):

                display_movie(movie, number)


# ---------------- MOVIE SELECTION ----------------
st.divider()

st.subheader("🍿 Find Your Next Movie")

movie_titles = movie_data["title"].dropna().tolist()

selected_movie = st.selectbox(
    "Choose a movie you like",
    movie_titles,
    key="main_movie_selector"
)

number_of_recommendations = st.slider(
    "Number of recommendations",
    min_value=1,
    max_value=10,
    value=5
)


# ---------------- DISCOVER BUTTON ----------------
if st.button("✨ Discover Movies", key="discover_button"):

    recommendations = recommend_movies(
        selected_movie,
        number_of_recommendations
    )

    if recommendations.empty:

        st.warning("No recommendations found.")

    else:

        selected_details = movie_data[
            movie_data["title"] == selected_movie
        ].iloc[0]

        st.divider()

        st.subheader("🎬 Your Selected Movie")

        display_movie(selected_details)

        st.subheader("💜 Movies You Might Like")

        for number, (_, movie) in enumerate(
            recommendations.iterrows(),
            start=1
        ):

            display_movie(movie, number)


# ---------------- FOOTER ----------------
st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#A99AB8;">
    Made with 💜 using Python, Streamlit and Machine Learning
    <br>
    <b>CineMatch – Find your next favourite movie!</b>
</div>
""", unsafe_allow_html=True)
