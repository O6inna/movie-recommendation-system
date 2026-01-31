"""
User Segmentation using K-Means Clustering

This module implements user segmentation based on genre preferences
to identify distinct user personas.

Author: Obinna Ukanwa
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns


class UserSegmentation:
    """
    User Segmentation using K-Means Clustering.
    
    Clusters users based on their genre preferences to identify
    distinct viewing personas.
    """
    
    GENRE_COLS = [
        'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir',
        'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi',
        'Thriller', 'War', 'Western'
    ]
    
    def __init__(self, ratings_df, movies_df, n_clusters=5):
        """
        Initialize the user segmentation model.
        
        Parameters:
        -----------
        ratings_df : pd.DataFrame
            DataFrame with user_id, movie_id, rating
        movies_df : pd.DataFrame
            DataFrame with movie_id, title, and genre columns
        n_clusters : int
            Number of clusters/personas
        """
        self.ratings = ratings_df
        self.movies = movies_df
        self.n_clusters = n_clusters
        self.user_features = None
        self.scaler = None
        self.kmeans = None
        self.cluster_profiles = None
        
        self._build_user_features()
        self._fit_clusters()
    
    def _build_user_features(self):
        """Build user feature matrix based on genre preferences."""
        genre_cols = [col for col in self.GENRE_COLS if col in self.movies.columns]
        
        user_genre_ratings = []
        
        for user_id in self.ratings['user_id'].unique():
            user_data = {'user_id': user_id}
            user_ratings = self.ratings[self.ratings['user_id'] == user_id]
            user_movies = user_ratings.merge(self.movies, on='movie_id')
            
            for genre in genre_cols:
                genre_movies = user_movies[user_movies[genre] == 1]
                if len(genre_movies) > 0:
                    user_data[genre] = genre_movies['rating'].mean()
                else:
                    user_data[genre] = 0
            
            user_genre_ratings.append(user_data)
        
        self.user_features = pd.DataFrame(user_genre_ratings).set_index('user_id')
    
    def _fit_clusters(self):
        """Fit K-Means clustering model."""
        # Scale features
        self.scaler = StandardScaler()
        features_scaled = self.scaler.fit_transform(self.user_features)
        
        # Fit K-Means
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.user_features['cluster'] = self.kmeans.fit_predict(features_scaled)
        
        # Calculate cluster profiles
        genre_cols = [col for col in self.user_features.columns if col != 'cluster']
        self.cluster_profiles = self.user_features.groupby('cluster')[genre_cols].mean()
    
    def find_optimal_k(self, k_range=range(2, 11)):
        """
        Find optimal number of clusters using elbow method.
        
        Parameters:
        -----------
        k_range : range
            Range of k values to test
            
        Returns:
        --------
        dict
            Dictionary of k values to inertia scores
        """
        features_scaled = self.scaler.transform(
            self.user_features.drop('cluster', axis=1, errors='ignore')
        )
        
        inertias = {}
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(features_scaled)
            inertias[k] = kmeans.inertia_
        
        return inertias
    
    def get_user_cluster(self, user_id):
        """
        Get the cluster assignment for a user.
        
        Parameters:
        -----------
        user_id : int
            Target user ID
            
        Returns:
        --------
        int
            Cluster ID
        """
        if user_id not in self.user_features.index:
            raise ValueError(f"User {user_id} not found")
        return self.user_features.loc[user_id, 'cluster']
    
    def get_cluster_users(self, cluster_id):
        """
        Get all users in a cluster.
        
        Parameters:
        -----------
        cluster_id : int
            Cluster ID
            
        Returns:
        --------
        list
            List of user IDs
        """
        return self.user_features[self.user_features['cluster'] == cluster_id].index.tolist()
    
    def get_cluster_profile(self, cluster_id):
        """
        Get the genre preference profile for a cluster.
        
        Parameters:
        -----------
        cluster_id : int
            Cluster ID
            
        Returns:
        --------
        pd.Series
            Average rating per genre for the cluster
        """
        return self.cluster_profiles.loc[cluster_id].sort_values(ascending=False)
    
    def get_persona_name(self, cluster_id):
        """
        Generate a persona name based on top genres.
        
        Parameters:
        -----------
        cluster_id : int
            Cluster ID
            
        Returns:
        --------
        str
            Persona name
        """
        profile = self.get_cluster_profile(cluster_id)
        top_genres = profile.head(2).index.tolist()
        
        # Map genre combinations to persona names
        if 'Action' in top_genres and ('Thriller' in top_genres or 'Sci-Fi' in top_genres):
            return "Action Seekers"
        elif 'Drama' in top_genres and 'Romance' in top_genres:
            return "Drama & Romance Lovers"
        elif 'Comedy' in top_genres:
            return "Comedy Enthusiasts"
        elif 'Sci-Fi' in top_genres or 'Fantasy' in top_genres:
            return "Sci-Fi/Fantasy Fans"
        elif 'Documentary' in top_genres or 'Film-Noir' in top_genres:
            return "Art Film Buffs"
        elif 'Children' in top_genres or 'Animation' in top_genres:
            return "Family Viewers"
        else:
            return f"Diverse Viewers (Cluster {cluster_id})"
    
    def get_all_personas(self):
        """
        Get summary of all personas.
        
        Returns:
        --------
        pd.DataFrame
            Summary of all clusters/personas
        """
        summaries = []
        for cluster_id in range(self.n_clusters):
            profile = self.get_cluster_profile(cluster_id)
            top_genres = profile.head(3).index.tolist()
            
            summaries.append({
                'cluster': cluster_id,
                'persona': self.get_persona_name(cluster_id),
                'size': len(self.get_cluster_users(cluster_id)),
                'top_genres': ', '.join(top_genres),
                'avg_rating': profile.head(3).mean()
            })
        
        return pd.DataFrame(summaries)
    
    def plot_cluster_profiles(self, figsize=(14, 8)):
        """
        Plot heatmap of cluster profiles.
        
        Parameters:
        -----------
        figsize : tuple
            Figure size
        """
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            self.cluster_profiles.T,
            annot=True,
            fmt='.2f',
            cmap='YlOrRd',
            ax=ax,
            cbar_kws={'label': 'Average Rating'}
        )
        ax.set_title('User Cluster Profiles by Genre Preferences', fontsize=14, fontweight='bold')
        ax.set_xlabel('Cluster')
        ax.set_ylabel('Genre')
        plt.tight_layout()
        return fig


if __name__ == "__main__":
    print("User Segmentation module loaded successfully.")
    print("Use UserSegmentation class for K-Means clustering of users.")
