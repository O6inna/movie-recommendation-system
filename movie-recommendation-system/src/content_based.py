"""
Content-Based Filtering

This module implements content-based recommendations using
movie genre features.

Author: Obinna Ukanwa
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedFiltering:
    """
    Content-Based Recommendation System.
    
    Uses movie genre features to find similar movies and generate
    personalized recommendations.
    """
    
    GENRE_COLS = [
        'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir',
        'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi',
        'Thriller', 'War', 'Western'
    ]
    
    def __init__(self, movies_df, ratings_df=None):
        """
        Initialize the content-based filtering system.
        
        Parameters:
        -----------
        movies_df : pd.DataFrame
            DataFrame with movie_id, title, and genre columns
        ratings_df : pd.DataFrame, optional
            DataFrame with user_id, movie_id, rating for personalized recommendations
        """
        self.movies = movies_df
        self.ratings = ratings_df
        self.content_similarity = None
        self.movie_features = None
        
        self._build_content_matrix()
    
    def _build_content_matrix(self):
        """Build the content feature matrix and similarity matrix."""
        # Get genre columns that exist in the dataframe
        genre_cols = [col for col in self.GENRE_COLS if col in self.movies.columns]
        
        # Create movie feature matrix
        self.movie_features = self.movies[['movie_id'] + genre_cols].set_index('movie_id')
        
        # Calculate content similarity
        content_sim = cosine_similarity(self.movie_features)
        self.content_similarity = pd.DataFrame(
            content_sim,
            index=self.movie_features.index,
            columns=self.movie_features.index
        )
    
    def get_movie_genres(self, movie_id):
        """
        Get the genres of a movie.
        
        Parameters:
        -----------
        movie_id : int
            Movie ID
            
        Returns:
        --------
        list
            List of genre names
        """
        if movie_id not in self.movie_features.index:
            return []
        
        movie_row = self.movie_features.loc[movie_id]
        genres = [col for col in movie_row.index if movie_row[col] == 1]
        return genres
    
    def get_similar_movies(self, movie_id, n=10):
        """
        Get movies with similar genres.
        
        Parameters:
        -----------
        movie_id : int
            Target movie ID
        n : int
            Number of similar movies
            
        Returns:
        --------
        pd.DataFrame
            Similar movies with similarity scores
        """
        if movie_id not in self.content_similarity.index:
            raise ValueError(f"Movie {movie_id} not found")
        
        similar = self.content_similarity[movie_id].sort_values(ascending=False)
        similar = similar.drop(movie_id)  # Exclude self
        top_similar = similar.head(n)
        
        result = pd.DataFrame({
            'movie_id': top_similar.index,
            'similarity': top_similar.values
        })
        result = result.merge(self.movies[['movie_id', 'title']], on='movie_id')
        
        return result
    
    def recommend(self, user_id, n_recommendations=10, min_rating=4):
        """
        Generate personalized recommendations based on user's liked movies.
        
        Parameters:
        -----------
        user_id : int
            Target user ID
        n_recommendations : int
            Number of recommendations
        min_rating : int
            Minimum rating to consider a movie "liked"
            
        Returns:
        --------
        pd.DataFrame
            Recommended movies with similarity scores
        """
        if self.ratings is None:
            raise ValueError("Ratings data required for personalized recommendations")
        
        # Get user's highly-rated movies
        user_ratings = self.ratings[self.ratings['user_id'] == user_id]
        liked_movies = user_ratings[user_ratings['rating'] >= min_rating]['movie_id'].tolist()
        
        if not liked_movies:
            raise ValueError(f"User {user_id} has no movies rated >= {min_rating}")
        
        # Get movies the user hasn't rated
        all_rated = user_ratings['movie_id'].tolist()
        unrated_movies = [m for m in self.movie_features.index if m not in all_rated]
        
        # Calculate average similarity to liked movies
        recommendations = {}
        
        for movie_id in unrated_movies:
            if movie_id in self.content_similarity.index:
                similarities = [
                    self.content_similarity.loc[movie_id, liked]
                    for liked in liked_movies
                    if liked in self.content_similarity.columns
                ]
                if similarities:
                    recommendations[movie_id] = np.mean(similarities)
        
        # Sort and get top recommendations
        recommendations = pd.Series(recommendations).sort_values(ascending=False)
        top_recommendations = recommendations.head(n_recommendations)
        
        result = pd.DataFrame({
            'movie_id': top_recommendations.index,
            'similarity_score': top_recommendations.values
        })
        result = result.merge(self.movies[['movie_id', 'title']], on='movie_id')
        
        return result
    
    def get_genre_profile(self, user_id):
        """
        Get a user's genre preference profile.
        
        Parameters:
        -----------
        user_id : int
            Target user ID
            
        Returns:
        --------
        pd.Series
            Average rating per genre
        """
        if self.ratings is None:
            raise ValueError("Ratings data required")
        
        user_ratings = self.ratings[self.ratings['user_id'] == user_id]
        user_movies = user_ratings.merge(self.movies, on='movie_id')
        
        genre_cols = [col for col in self.GENRE_COLS if col in user_movies.columns]
        
        profile = {}
        for genre in genre_cols:
            genre_movies = user_movies[user_movies[genre] == 1]
            if len(genre_movies) > 0:
                profile[genre] = genre_movies['rating'].mean()
            else:
                profile[genre] = 0
        
        return pd.Series(profile).sort_values(ascending=False)


if __name__ == "__main__":
    print("Content-Based Filtering module loaded successfully.")
    print("Use ContentBasedFiltering class for genre-based recommendations.")
