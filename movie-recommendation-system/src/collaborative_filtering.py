"""
Collaborative Filtering Recommendation Algorithms

This module implements user-based and item-based collaborative filtering
for movie recommendations.

Author: Obinna Ukanwa
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class CollaborativeFiltering:
    """
    Collaborative Filtering Recommendation System.
    
    Supports both user-based and item-based approaches.
    """
    
    def __init__(self, ratings_df, movies_df):
        """
        Initialize the collaborative filtering system.
        
        Parameters:
        -----------
        ratings_df : pd.DataFrame
            DataFrame with columns: user_id, movie_id, rating
        movies_df : pd.DataFrame
            DataFrame with columns: movie_id, title, and genre columns
        """
        self.ratings = ratings_df
        self.movies = movies_df
        self.user_item_matrix = None
        self.user_similarity = None
        self.item_similarity = None
        
        self._build_matrices()
    
    def _build_matrices(self):
        """Build user-item matrix and similarity matrices."""
        # Create user-item matrix
        self.user_item_matrix = self.ratings.pivot_table(
            index='user_id',
            columns='movie_id',
            values='rating'
        )
        
        # Fill NaN with 0 for similarity calculations
        user_item_filled = self.user_item_matrix.fillna(0)
        
        # Calculate user-user similarity
        user_sim = cosine_similarity(user_item_filled)
        self.user_similarity = pd.DataFrame(
            user_sim,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index
        )
        
        # Calculate item-item similarity
        item_sim = cosine_similarity(user_item_filled.T)
        self.item_similarity = pd.DataFrame(
            item_sim,
            index=self.user_item_matrix.columns,
            columns=self.user_item_matrix.columns
        )
    
    def get_similar_users(self, user_id, n=10):
        """
        Get the n most similar users to a given user.
        
        Parameters:
        -----------
        user_id : int
            The target user ID
        n : int
            Number of similar users to return
            
        Returns:
        --------
        pd.Series
            Similar users with their similarity scores
        """
        similar_users = self.user_similarity[user_id].sort_values(ascending=False)
        similar_users = similar_users.drop(user_id)  # Exclude self
        return similar_users.head(n)
    
    def get_similar_movies(self, movie_id, n=10):
        """
        Get the n most similar movies to a given movie.
        
        Parameters:
        -----------
        movie_id : int
            The target movie ID
        n : int
            Number of similar movies to return
            
        Returns:
        --------
        pd.DataFrame
            Similar movies with their similarity scores and titles
        """
        similar_movies = self.item_similarity[movie_id].sort_values(ascending=False)
        similar_movies = similar_movies.drop(movie_id)  # Exclude self
        top_similar = similar_movies.head(n)
        
        result = pd.DataFrame({
            'movie_id': top_similar.index,
            'similarity': top_similar.values
        })
        result = result.merge(self.movies[['movie_id', 'title']], on='movie_id')
        return result
    
    def user_based_recommendations(self, user_id, n_recommendations=10, n_similar_users=20):
        """
        Generate recommendations using user-based collaborative filtering.
        
        Parameters:
        -----------
        user_id : int
            The target user ID
        n_recommendations : int
            Number of recommendations to return
        n_similar_users : int
            Number of similar users to consider
            
        Returns:
        --------
        pd.DataFrame
            Recommended movies with predicted ratings
        """
        # Get similar users
        similar_users = self.get_similar_users(user_id, n_similar_users)
        
        # Get movies the user hasn't rated
        user_ratings = self.user_item_matrix.loc[user_id]
        unrated_movies = user_ratings[user_ratings.isna()].index
        
        # Calculate weighted average rating from similar users
        recommendations = {}
        
        for movie_id in unrated_movies:
            weighted_sum = 0
            similarity_sum = 0
            
            for similar_user, similarity in similar_users.items():
                if not pd.isna(self.user_item_matrix.loc[similar_user, movie_id]):
                    weighted_sum += similarity * self.user_item_matrix.loc[similar_user, movie_id]
                    similarity_sum += similarity
            
            if similarity_sum > 0:
                recommendations[movie_id] = weighted_sum / similarity_sum
        
        # Sort and get top recommendations
        recommendations = pd.Series(recommendations).sort_values(ascending=False)
        top_recommendations = recommendations.head(n_recommendations)
        
        result = pd.DataFrame({
            'movie_id': top_recommendations.index,
            'predicted_rating': top_recommendations.values
        })
        result = result.merge(self.movies[['movie_id', 'title']], on='movie_id')
        
        return result
    
    def item_based_recommendations(self, user_id, n_recommendations=10):
        """
        Generate recommendations using item-based collaborative filtering.
        
        Parameters:
        -----------
        user_id : int
            The target user ID
        n_recommendations : int
            Number of recommendations to return
            
        Returns:
        --------
        pd.DataFrame
            Recommended movies with predicted ratings
        """
        # Get user's ratings
        user_ratings = self.user_item_matrix.loc[user_id].dropna()
        
        # Get unrated movies
        all_movies = set(self.user_item_matrix.columns)
        rated_movies = set(user_ratings.index)
        unrated_movies = all_movies - rated_movies
        
        # Calculate predicted ratings
        recommendations = {}
        
        for movie_id in unrated_movies:
            weighted_sum = 0
            similarity_sum = 0
            
            for rated_movie, rating in user_ratings.items():
                similarity = self.item_similarity.loc[movie_id, rated_movie]
                if similarity > 0:
                    weighted_sum += similarity * rating
                    similarity_sum += similarity
            
            if similarity_sum > 0:
                recommendations[movie_id] = weighted_sum / similarity_sum
        
        # Sort and get top recommendations
        recommendations = pd.Series(recommendations).sort_values(ascending=False)
        top_recommendations = recommendations.head(n_recommendations)
        
        result = pd.DataFrame({
            'movie_id': top_recommendations.index,
            'predicted_rating': top_recommendations.values
        })
        result = result.merge(self.movies[['movie_id', 'title']], on='movie_id')
        
        return result


if __name__ == "__main__":
    # Example usage
    print("Collaborative Filtering module loaded successfully.")
    print("Use CollaborativeFiltering class for recommendations.")
