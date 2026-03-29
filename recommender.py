# =============================================================================
# recommender.py
# AI Movie Recommendation System - Core Engine
# Foundation: MovieLens Dataset by GroupLens Research (Harper & Konstan, 2015)
#   https://grouplens.org/datasets/movielens/
# Extended with: Hybrid filtering mode, Streamlit GUI, user rating input
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import os


class MovieRecommender:
    """
    A hybrid movie recommendation system combining:
      - Content-Based Filtering (TF-IDF on genres + cosine similarity)
      - Collaborative Filtering  (user-user cosine similarity on rating matrix)
      - Hybrid Mode              (merges both with weighted scoring)
    """

    def __init__(self, movies_path="movies.csv", ratings_path="ratings.csv"):
        """Load datasets and build both recommendation models."""
        print("[INFO] Loading datasets...")
        self._validate_files(movies_path, ratings_path)

        self.movies  = pd.read_csv(movies_path)
        self.ratings = pd.read_csv(ratings_path)

        print(f"[INFO] Loaded {len(self.movies):,} movies and "
              f"{len(self.ratings):,} ratings.")

        print("[INFO] Building content-based model...")
        self._build_content_model()

        print("[INFO] Building collaborative filtering model...")
        self._build_collab_model()

        print("[INFO] Recommendation engine ready.\n")

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------
    def _validate_files(self, movies_path, ratings_path):
        for path in [movies_path, ratings_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"\n[ERROR] '{path}' not found.\n"
                    "Please download the MovieLens Small dataset from:\n"
                    "  https://files.grouplens.org/datasets/movielens/ml-latest-small.zip\n"
                    "Extract movies.csv and ratings.csv into this folder."
                )

    # -------------------------------------------------------------------------
    # Content-Based Filtering
    # -------------------------------------------------------------------------
    def _build_content_model(self):
        """
        Build TF-IDF matrix over movie genres and compute cosine similarity.
        Each movie's genres (pipe-separated) are treated as a text document.
        """
        self.movies["genres_clean"] = (
            self.movies["genres"]
            .str.replace("|", " ", regex=False)
            .str.replace("(no genres listed)", "", regex=False)
        )

        tfidf        = TfidfVectorizer(stop_words="english")
        tfidf_matrix = tfidf.fit_transform(self.movies["genres_clean"])

        # Pairwise cosine similarity between every pair of movies
        self.content_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

        # Map movie title → DataFrame index (drop duplicate titles)
        self.movie_indices = (
            pd.Series(self.movies.index, index=self.movies["title"])
            .drop_duplicates()
        )

    def content_recommend(self, title: str, n: int = 10) -> list:
        """
        Return the top-n movies most similar to `title` based on genre content.
        FIX: Skips the query movie itself by title match (not just index).

        Returns list of (title, similarity_score) tuples
        """
        if title not in self.movie_indices:
            return []

        idx        = self.movie_indices[title]
        sim_scores = list(enumerate(self.content_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        results = []
        for movie_idx, score in sim_scores:
            t = self.movies["title"].iloc[movie_idx]
            if t == title:          # ── FIX: skip the query movie itself ──
                continue
            results.append((t, round(float(score), 4)))
            if len(results) == n:
                break

        return results

    # -------------------------------------------------------------------------
    # Collaborative Filtering
    # -------------------------------------------------------------------------
    def _build_collab_model(self):
        """
        Build a user-movie rating matrix and compute user-user cosine similarity.
        Missing ratings are filled with 0.
        """
        self.user_movie_matrix = self.ratings.pivot_table(
            index="userId", columns="movieId", values="rating"
        ).fillna(0)

        user_sim_array = cosine_similarity(self.user_movie_matrix)

        self.user_sim_df = pd.DataFrame(
            user_sim_array,
            index=self.user_movie_matrix.index,
            columns=self.user_movie_matrix.index,
        )

    def collab_recommend(self, user_id: int, n: int = 10) -> list:
        """
        Return top-n movie recommendations for `user_id` using user-user
        collaborative filtering.

        Returns list of (title, predicted_score) tuples
        """
        if user_id not in self.user_sim_df.index:
            return []

        # Find 10 most similar users (excluding the user themselves)
        similar_users = (
            self.user_sim_df[user_id]
            .sort_values(ascending=False)
            .iloc[1:11]
            .index
        )

        # Average ratings of similar users
        avg_ratings = self.user_movie_matrix.loc[similar_users].mean()

        # Movies the target user has already rated
        already_rated = self.user_movie_matrix.loc[user_id]
        already_rated = already_rated[already_rated > 0].index

        # Drop already-rated movies
        candidates = avg_ratings.drop(already_rated, errors="ignore")
        top_ids    = candidates.nlargest(n).index

        results = []
        for movie_id in top_ids:
            row = self.movies[self.movies["movieId"] == movie_id]
            if not row.empty:
                title = row["title"].values[0]
                score = round(float(candidates[movie_id]), 4)
                results.append((title, score))

        return results

    # -------------------------------------------------------------------------
    # Hybrid Filtering
    # -------------------------------------------------------------------------
    def hybrid_recommend(self, title: str, user_id: int, n: int = 10) -> list:
        """
        Hybrid approach: merges content-based and collaborative results.
        FIX: Each source contributes independently with half-weight scores,
             ensuring collaborative results always appear in the output.

        Source labels:
          "Both"          — movie appeared in both lists (highest scores)
          "Content"       — from content-based only
          "Collaborative" — from collaborative only

        Returns list of (title, blended_score, source) tuples
        """
        content_results = self.content_recommend(title, n)
        collab_results  = self.collab_recommend(user_id, n)

        content_titles = {t: s for t, s in content_results}
        collab_titles  = {t: s for t, s in collab_results}

        all_titles = set(content_titles) | set(collab_titles)
        scored     = []

        for t in all_titles:
            c_score  = content_titles.get(t, 0)
            cf_score = collab_titles.get(t, 0)

            # Normalise collaborative score (0–5 stars) to 0–1 range
            cf_norm = cf_score / 5.0

            if t in content_titles and t in collab_titles:
                # Full blend: appears in both lists
                combined = round(0.5 * c_score + 0.5 * cf_norm, 4)
                source   = "Both"
            elif t in content_titles:
                # Content-only: half weight
                combined = round(0.5 * c_score, 4)
                source   = "Content"
            else:
                # Collaborative-only: half weight
                combined = round(0.5 * cf_norm, 4)
                source   = "Collaborative"

            scored.append((t, combined, source))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:n]

    # -------------------------------------------------------------------------
    # Utility helpers
    # -------------------------------------------------------------------------
    def get_all_titles(self) -> list:
        return sorted(self.movies["title"].dropna().tolist())

    def get_all_user_ids(self) -> list:
        return sorted(self.ratings["userId"].unique().tolist())

    def get_movie_genres(self, title: str) -> str:
        row = self.movies[self.movies["title"] == title]
        if row.empty:
            return "Unknown"
        return row["genres"].values[0].replace("|", " • ")

    def get_user_stats(self, user_id: int) -> dict:
        user_ratings = self.ratings[self.ratings["userId"] == user_id]
        if user_ratings.empty:
            return {}
        return {
            "total_rated": len(user_ratings),
            "avg_rating":  round(user_ratings["rating"].mean(), 2),
            "min_rating":  user_ratings["rating"].min(),
            "max_rating":  user_ratings["rating"].max(),
        }