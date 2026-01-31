"""
Matrix Factorization for Recommendations

This module implements SVD-based matrix factorization for 
collaborative filtering recommendations.

Author: Obinna Ukanwa
"""

import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD


class MatrixFactorization:
    """
    SVD-based Matrix Factorization for Recommendations.
    
    Decomposes the user-item matrix into latent factors to predict
    ratings for unrated items.
    """
    
    def __init__(self, ratings_df, movies_df, n_components=50):
        """
        Initialize the matrix factorization model.
        
        Parameters:
        -----------
        ratings_df : pd.DataFrame
            DataFrame with columns: user_id, movie_id, rating
        movies_df : pd.DataFrame
            DataFrame with columns: movie_id, title
        n_components : int
            Number of latent factors
        """
        self.ratings = ratings_df
        self.movies = movies_df
        self.n_components = n_components
        self.svd = None
        self.user_factors = None
        self.item_factors = None
        self.predicted_ratings = None
        self.user_item_matrix = None
        
        self._fit()
    
    def _fit(self):
        """Fit the SVD model."""
        # Create user-item matrix
        self.user_item_matrix = self.ratings.pivot_table(
            index='user_id',
            columns='movie_id',
            values='rating'
        ).fillna(0)
        
        # Apply SVD
        self.svd = TruncatedSVD(n_components=self.n_components, random_state=42)
        self.user_factors = self.svd.fit_transform(self.user_item_matrix)
        self.item_factors = self.svd.components_.T
        
        # Reconstruct ratings matrix
        predicted = np.dot(self.user_factors, self.svd.components_)
        self.predicted_ratings = pd.DataFrame(
            predicted,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.columns
        )
    
    def get_explained_variance(self):
        """Get the explained variance ratio."""
        return self.svd.explained_variance_ratio_.sum()
    
    def predict_rating(self, user_id, movie_id):
        """
        Predict rating for a user-movie pair.
        
        Parameters:
        -----------
        user_id : int
            User ID
        movie_id : int
            Movie ID
            
        Returns:
        --------
        float
            Predicted rating (clipped to 1-5 range)
        """
        if user_id not in self.predicted_ratings.index:
            return None
        if movie_id not in self.predicted_ratings.columns:
            return None
            
        rating = self.predicted_ratings.loc[user_id, movie_id]
        return np.clip(rating, 1, 5)
    
    def recommend(self, user_id, n_recommendations=10):
        """
        Generate recommendations for a user.
        
        Parameters:
        -----------
        user_id : int
            Target user ID
        n_recommendations : int
            Number of recommendations
            
        Returns:
        --------
        pd.DataFrame
            Recommended movies with predicted ratings
        """
        if user_id not in self.user_item_matrix.index:
            raise ValueError(f"User {user_id} not found in training data")
        
        # Get user's actual ratings
        user_actual = self.user_item_matrix.loc[user_id]
        unrated_movies = user_actual[user_actual == 0].index
        
        # Get predicted ratings for unrated movies
        user_predictions = self.predicted_ratings.loc[user_id, unrated_movies]
        top_recommendations = user_predictions.sort_values(ascending=False).head(n_recommendations)
        
        result = pd.DataFrame({
            'movie_id': top_recommendations.index,
            'predicted_rating': np.clip(top_recommendations.values, 1, 5)
        })
        result = result.merge(self.movies[['movie_id', 'title']], on='movie_id')
        
        return result
    
    def get_similar_users_latent(self, user_id, n=10):
        """
        Find similar users in the latent factor space.
        
        Parameters:
        -----------
        user_id : int
            Target user ID
        n : int
            Number of similar users
            
        Returns:
        --------
        list
            List of (user_id, similarity) tuples
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        user_idx = list(self.user_item_matrix.index).index(user_id)
        user_vector = self.user_factors[user_idx].reshape(1, -1)
        
        similarities = cosine_similarity(user_vector, self.user_factors)[0]
        similar_indices = np.argsort(similarities)[::-1][1:n+1]
        
        result = []
        for idx in similar_indices:
            uid = self.user_item_matrix.index[idx]
            sim = similarities[idx]
            result.append((uid, sim))
        
        return result


if __name__ == "__main__":
    print("Matrix Factorization module loaded successfully.")
    print("Use MatrixFactorization class for SVD-based recommendations.")
