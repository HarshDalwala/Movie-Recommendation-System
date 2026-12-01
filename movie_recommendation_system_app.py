import ast
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommendation System")
st.write("Explore movies and get recommendations using Content-Based, Collaborative Filtering and Popularity-Based methods.")

# -------------------- DATASET PATHS --------------------
BASE_PATH = r"C:\Users\admin\Desktop\Tops Technology\Machine Learning\data set\0 Projects\0 Final Projects\Project 9 - Recomendation system streamlit app"
MOVIES_PATH = BASE_PATH + r"\movies_metadata.csv"
RATINGS_PATH = BASE_PATH + r"\ratings_small.csv"
LINKS_PATH = BASE_PATH + r"\links_small.csv"

PAGES = [
    "Data Collection", "Data Cleaning", "EDA",
    "Content-Based Recommendation", "Collaborative Filtering",
    "Popularity-Based Recommendation", "Download Results"
]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]

with st.sidebar:
    st.header("Navigation")
    for page_name in PAGES:
        if st.button(
            page_name,
            use_container_width=True,
            type="primary" if st.session_state.page == page_name else "secondary"
        ):
            st.session_state.page = page_name

# -------------------- LOAD DATA --------------------
@st.cache_data(show_spinner=False)
def load_datasets(movies_path, ratings_path, links_path):
    movies = pd.read_csv(movies_path, low_memory=False)
    ratings = pd.read_csv(ratings_path)
    links = pd.read_csv(links_path)
    return movies, ratings, links

@st.cache_data(show_spinner=False)
def clean_and_merge(movies, ratings, links):
    movies = movies.copy()
    ratings = ratings.copy()
    links = links.copy()

    movies.columns = movies.columns.str.strip()
    ratings.columns = ratings.columns.str.strip()
    links.columns = links.columns.str.strip()

    movies["tmdb_id"] = pd.to_numeric(movies["id"], errors="coerce")
    movies = movies.dropna(subset=["tmdb_id"])
    movies["tmdb_id"] = movies["tmdb_id"].astype(int)
    movies = movies.drop_duplicates(subset=["tmdb_id"])
    movies["title"] = movies["title"].fillna(movies["original_title"])
    movies["title"] = movies["title"].fillna("Unknown Title")
    movies["overview"] = movies["overview"].fillna("")
    movies["genres"] = movies["genres"].fillna("[]")

    def get_genres(value):
        try:
            parsed = ast.literal_eval(value) if isinstance(value, str) else []
            if isinstance(parsed, list):
                return " ".join(
                    str(item.get("name", "")) for item in parsed if isinstance(item, dict)
                )
        except (ValueError, SyntaxError, TypeError):
            pass
        return ""

    movies["genre_text"] = movies["genres"].apply(get_genres)
    movies["content_text"] = (
        movies["title"].astype(str) + " " +
        movies["genre_text"].astype(str) + " " +
        movies["overview"].astype(str)
    )
    movies["vote_average"] = pd.to_numeric(movies["vote_average"], errors="coerce").fillna(0)
    movies["vote_count"] = pd.to_numeric(movies["vote_count"], errors="coerce").fillna(0)
    movies["popularity"] = pd.to_numeric(movies["popularity"], errors="coerce").fillna(0)

    ratings["userId"] = pd.to_numeric(ratings["userId"], errors="coerce")
    ratings["movieId"] = pd.to_numeric(ratings["movieId"], errors="coerce")
    ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    ratings = ratings.dropna(subset=["userId", "movieId", "rating"])
    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings = ratings.drop_duplicates(subset=["userId", "movieId"], keep="last")

    links["movieId"] = pd.to_numeric(links["movieId"], errors="coerce")
    links["tmdbId"] = pd.to_numeric(links["tmdbId"], errors="coerce")
    links = links.dropna(subset=["movieId", "tmdbId"])
    links["movieId"] = links["movieId"].astype(int)
    links["tmdbId"] = links["tmdbId"].astype(int)
    links = links.drop_duplicates(subset=["movieId"])

    movie_catalog = links.merge(
        movies, left_on="tmdbId", right_on="tmdb_id", how="inner"
    )
    movie_catalog = movie_catalog.drop_duplicates(subset=["movieId"])
    ratings_with_movies = ratings.merge(
        movie_catalog[["movieId", "title", "genre_text", "vote_average", "vote_count", "popularity"]],
        on="movieId", how="inner"
    )
    return movies, ratings, links, movie_catalog, ratings_with_movies

try:
    with st.spinner("Loading your three movie datasets..."):
        raw_movies, raw_ratings, raw_links = load_datasets(
            MOVIES_PATH, RATINGS_PATH, LINKS_PATH
        )
        movies, ratings, links, movie_catalog, ratings_with_movies = clean_and_merge(
            raw_movies, raw_ratings, raw_links
        )
except FileNotFoundError as error:
    st.error("A required CSV file was not found. Make sure all three files are saved in your Project 9 folder.")
    st.code(MOVIES_PATH + "\n" + RATINGS_PATH + "\n" + LINKS_PATH)
    st.exception(error)
    st.stop()
except Exception as error:
    st.error(f"Could not load or prepare the datasets: {error}")
    st.stop()

# Build lookups and sparse rating matrix once and cache.
@st.cache_data(show_spinner=False)
def build_rating_matrix(ratings_data):
    matrix = ratings_data.pivot_table(
        index="userId", columns="movieId", values="rating", aggfunc="mean"
    ).fillna(0)
    sparse_matrix = csr_matrix(matrix.values)
    return matrix, sparse_matrix

rating_matrix, sparse_rating_matrix = build_rating_matrix(ratings)

# -------------------- RECOMMENDATION FUNCTIONS --------------------
@st.cache_data(show_spinner=False)
def build_content_features(catalog):
    vectorizer = TfidfVectorizer(
        stop_words="english", max_features=15000,
        ngram_range=(1, 2), min_df=2
    )
    matrix = vectorizer.fit_transform(catalog["content_text"].fillna(""))
    return matrix

def content_recommendations(movie_title, number_of_recommendations):
    content_matrix = build_content_features(movie_catalog)
    matches = movie_catalog.index[movie_catalog["title"] == movie_title].tolist()
    if not matches:
        return pd.DataFrame()
    movie_index = matches[0]
    similarities = cosine_similarity(
        content_matrix[movie_index], content_matrix
    ).flatten()
    similar_indices = np.argsort(similarities)[::-1]
    similar_indices = [i for i in similar_indices if i != movie_index][:number_of_recommendations]
    result = movie_catalog.iloc[similar_indices][
        ["movieId", "title", "genre_text", "vote_average", "popularity"]
    ].copy()
    result["Similarity"] = similarities[similar_indices]
    return result.reset_index(drop=True)

def collaborative_recommendations(user_id, number_of_recommendations):
    if user_id not in rating_matrix.index:
        return pd.DataFrame()
    user_position = rating_matrix.index.get_loc(user_id)
    similarities = cosine_similarity(
        sparse_rating_matrix[user_position], sparse_rating_matrix
    ).flatten()
    similarities[user_position] = 0

    nearest_positions = np.argsort(similarities)[::-1]
    nearest_positions = nearest_positions[similarities[nearest_positions] > 0][:30]
    if len(nearest_positions) == 0:
        return pd.DataFrame()

    neighbor_weights = similarities[nearest_positions]
    neighbor_ratings = rating_matrix.iloc[nearest_positions].values
    weighted_scores = np.dot(neighbor_weights, neighbor_ratings) / (
        np.sum(neighbor_weights) + 1e-9
    )
    candidate_movie_ids = rating_matrix.columns.to_numpy()
    already_rated = rating_matrix.loc[user_id].to_numpy() > 0
    weighted_scores[already_rated] = -1

    top_positions = np.argsort(weighted_scores)[::-1]
    top_positions = [
        pos for pos in top_positions
        if weighted_scores[pos] >= 0
    ][:number_of_recommendations]
    if not top_positions:
        return pd.DataFrame()

    recommendations = pd.DataFrame({
        "movieId": candidate_movie_ids[top_positions],
        "Predicted Rating": weighted_scores[top_positions]
    })
    recommendations = recommendations.merge(
        movie_catalog[["movieId", "title", "genre_text", "vote_average", "popularity"]],
        on="movieId", how="left"
    )
    return recommendations.dropna(subset=["title"]).reset_index(drop=True)

@st.cache_data(show_spinner=False)
def popularity_table(ratings_data, catalog):
    stats = ratings_data.groupby("movieId")["rating"].agg(
        Average_Rating="mean", Rating_Count="count"
    ).reset_index()
    # Bayesian weighted rating avoids ranking a movie highly from only a few ratings.
    C = stats["Average_Rating"].mean()
    m = stats["Rating_Count"].quantile(0.70)
    stats["Weighted_Score"] = (
        (stats["Rating_Count"] / (stats["Rating_Count"] + m)) * stats["Average_Rating"]
        + (m / (stats["Rating_Count"] + m)) * C
    )
    result = stats.merge(
        catalog[["movieId", "title", "genre_text", "vote_average", "popularity"]],
        on="movieId", how="inner"
    )
    return result.sort_values(
        ["Weighted_Score", "Rating_Count"], ascending=False
    ).reset_index(drop=True)

popular_movies = popularity_table(ratings, movie_catalog)

# -------------------- PAGE CONTENT --------------------
page = st.session_state.page

if page == "Data Collection":
    st.header("1. Data Collection")
    st.write(
        "This project uses three local CSV files: movies_metadata.csv for movie details, "
        "ratings_small.csv for user ratings, and links_small.csv to connect MovieLens "
        "movie IDs with TMDB movie IDs. No Kaggle link or file upload is used in this app."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Movie Metadata Rows", f"{len(raw_movies):,}")
    c2.metric("Rating Records", f"{len(raw_ratings):,}")
    c3.metric("Movie Link Rows", f"{len(raw_links):,}")
    st.subheader("Movies Metadata Preview")
    st.dataframe(raw_movies[["id", "title", "genres", "release_date", "vote_average"]].head(10),
                 use_container_width=True)
    st.subheader("Ratings Preview")
    st.dataframe(raw_ratings.head(10), use_container_width=True)
    st.subheader("Links Preview")
    st.dataframe(raw_links.head(10), use_container_width=True)
    st.caption("All three datasets are loaded automatically from your Project 9 folder.")

elif page == "Data Cleaning":
    st.header("2. Data Cleaning and Dataset Integration")
    c1, c2, c3 = st.columns(3)
    c1.metric("Clean Movie Metadata", f"{len(movies):,}")
    c2.metric("Clean Ratings", f"{len(ratings):,}")
    c3.metric("Matched Movie Catalog", f"{len(movie_catalog):,}")
    st.write("Cleaning and integration steps:")
    st.markdown(
        "1. Convert movie IDs, ratings and numeric fields to numeric types.\n"
        "2. Remove rows with invalid essential IDs or ratings.\n"
        "3. Fill missing movie titles and overviews.\n"
        "4. Extract genre names from the metadata genre field.\n"
        "5. Remove duplicate movie IDs and user-movie rating pairs.\n"
        "6. Join links_small.csv with movies_metadata.csv using TMDB IDs.\n"
        "7. Join ratings_small.csv with the matched movie catalog using MovieLens movie IDs."
    )
    st.subheader("Integrated Movie-Rating Data")
    st.dataframe(ratings_with_movies.head(20), use_container_width=True)
    st.subheader("Missing Values in Integrated Data")
    st.dataframe(
        ratings_with_movies.isna().sum().rename("Missing Values").to_frame(),
        use_container_width=True
    )

elif page == "EDA":
    st.header("3. Exploratory Data Analysis")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unique Users", f"{ratings['userId'].nunique():,}")
    c2.metric("Rated Movies", f"{ratings['movieId'].nunique():,}")
    c3.metric("Ratings", f"{len(ratings):,}")
    c4.metric("Average Rating", f"{ratings['rating'].mean():.2f} / 5")

    st.subheader("Rating Distribution")
    rating_counts = ratings["rating"].value_counts().sort_index().rename_axis("Rating").reset_index(name="Count")
    st.plotly_chart(px.bar(rating_counts, x="Rating", y="Count", title="Number of Ratings by Score"),
                    use_container_width=True)

    st.subheader("Top 15 Most Rated Movies")
    most_rated = ratings_with_movies.groupby("title").size().sort_values(ascending=False).head(15)
    most_rated_df = most_rated.rename("Rating Count").reset_index()
    st.plotly_chart(px.bar(most_rated_df.sort_values("Rating Count"),
                           x="Rating Count", y="title", orientation="h",
                           title="Top 15 Movies by Number of Ratings"),
                    use_container_width=True)

    st.subheader("Ratings per User")
    per_user = ratings.groupby("userId").size().rename("Number of Ratings").reset_index()
    st.plotly_chart(px.histogram(per_user, x="Number of Ratings", nbins=30,
                                 title="Distribution of Ratings per User"),
                    use_container_width=True)

    st.subheader("Top Rated Movies (minimum 50 ratings)")
    top_rated = popular_movies[popular_movies["Rating_Count"] >= 50].head(15)
    st.dataframe(top_rated[["title", "Average_Rating", "Rating_Count", "Weighted_Score"]],
                 use_container_width=True, hide_index=True)

elif page == "Content-Based Recommendation":
    st.header("4. Content-Based Recommendation")
    st.write(
        "This method recommends movies with similar genres and story descriptions. "
        "TF-IDF converts movie text into numerical features and cosine similarity "
        "compares movies."
    )
    movie_options = sorted(movie_catalog["title"].dropna().unique().tolist())
    selected_movie = st.selectbox("Choose a movie", movie_options)
    number = st.slider("Number of recommendations", 5, 20, 10, key="content_n")
    if st.button("Get Content-Based Recommendations", type="primary"):
        with st.spinner("Finding similar movies..."):
            result = content_recommendations(selected_movie, number)
        st.session_state.content_result = result
    result = st.session_state.get("content_result")
    if result is not None:
        st.subheader(f"Movies similar to {selected_movie}")
        st.dataframe(result, use_container_width=True, hide_index=True)

elif page == "Collaborative Filtering":
    st.header("5. Collaborative Filtering")
    st.write(
        "This method uses user rating patterns. It finds users with similar rating "
        "behaviour and recommends movies they rated highly that the selected user "
        "has not rated yet."
    )
    user_ids = sorted(rating_matrix.index.astype(int).tolist())
    selected_user = st.selectbox("Select User ID", user_ids)
    number = st.slider("Number of recommendations", 5, 20, 10, key="collab_n")
    if st.button("Get Collaborative Recommendations", type="primary"):
        with st.spinner("Finding users with similar rating patterns..."):
            result = collaborative_recommendations(int(selected_user), number)
        st.session_state.collab_result = result
    result = st.session_state.get("collab_result")
    if result is not None:
        st.subheader(f"Recommendations for User {selected_user}")
        if result.empty:
            st.warning("No recommendations found for this user.")
        else:
            st.dataframe(result, use_container_width=True, hide_index=True)

elif page == "Popularity-Based Recommendation":
    st.header("6. Popularity-Based Recommendation")
    st.write(
        "This method recommends movies using rating count and average rating. "
        "A weighted rating is used so a movie with very few ratings does not "
        "automatically rank above consistently well-rated movies."
    )
    min_ratings = st.slider("Minimum number of ratings", 1, 200, 50)
    number = st.slider("Number of recommendations", 5, 30, 10, key="popular_n")
    result = popular_movies[popular_movies["Rating_Count"] >= min_ratings].head(number)
    st.dataframe(
        result[["title", "genre_text", "Average_Rating", "Rating_Count", "Weighted_Score"]],
        use_container_width=True, hide_index=True
    )

elif page == "Download Results":
    st.header("7. Download Results")
    st.write("Download the cleaned datasets and recommendation outputs.")
    st.download_button(
        "Download Cleaned Movie Metadata",
        movies.to_csv(index=False).encode("utf-8"),
        "cleaned_movies_metadata.csv", "text/csv"
    )
    st.download_button(
        "Download Cleaned Ratings",
        ratings.to_csv(index=False).encode("utf-8"),
        "cleaned_ratings_small.csv", "text/csv"
    )
    st.download_button(
        "Download Integrated Movie Ratings",
        ratings_with_movies.to_csv(index=False).encode("utf-8"),
        "integrated_movie_ratings.csv", "text/csv"
    )
    st.download_button(
        "Download Popularity Recommendations",
        popular_movies.to_csv(index=False).encode("utf-8"),
        "popularity_recommendations.csv", "text/csv"
    )
    if st.session_state.get("content_result") is not None:
        st.download_button(
            "Download Content-Based Recommendations",
            st.session_state.content_result.to_csv(index=False).encode("utf-8"),
            "content_based_recommendations.csv", "text/csv"
        )
    if st.session_state.get("collab_result") is not None:
        st.download_button(
            "Download Collaborative Recommendations",
            st.session_state.collab_result.to_csv(index=False).encode("utf-8"),
            "collaborative_recommendations.csv", "text/csv"
        )

st.divider()
st.caption("Movie Recommendation System | Datasets: movies_metadata.csv, ratings_small.csv, links_small.csv")
