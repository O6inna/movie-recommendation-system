#!/usr/bin/env python3
"""
Movie Recommendation System - Example Usage

This script demonstrates how to use the recommendation system
to generate movie recommendations using different algorithms.

Author: Obinna Ukanwa
"""

import pandas as pd
from src.collaborative_filtering import CollaborativeFiltering
from src.matrix_factorization import MatrixFactorization
from src.content_based import ContentBasedFiltering
from src.user_segmentation import UserSegmentation


def load_data():
    """Load the MovieLens 100K dataset."""
    print("Loading MovieLens 100K dataset...")
    
    ratings = pd.read_csv(
        'data/ml-100k/u.data',
        sep='\t',
        names=['user_id', 'movie_id', 'rating', 'timestamp']
    )
    
    movies = pd.read_csv(
        'data/ml-100k/u.item',
        sep='|',
        encoding='latin-1',
        names=['movie_id', 'title', 'release_date', 'video_release', 'imdb_url',
               'unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
               'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
               'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']
    )
    
    print(f"Loaded {len(ratings):,} ratings for {ratings['movie_id'].nunique():,} movies")
    return ratings, movies


def main():
    """Run the recommendation system demo."""
    
    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("=" * 60)
    
    # Load data
    ratings, movies = load_data()
    
    # Demo user
    demo_user_id = 1
    
    # ============================================
    # 1. Collaborative Filtering
    # ============================================
    print("\n" + "=" * 60)
    print("1. COLLABORATIVE FILTERING")
    print("=" * 60)
    
    cf = CollaborativeFiltering(ratings, movies)
    
    # User-based recommendations
    print(f"\nUser-Based Recommendations for User {demo_user_id}:")
    print("-" * 40)
    user_based_recs = cf.user_based_recommendations(demo_user_id, n_recommendations=5)
    print(user_based_recs[['title', 'predicted_rating']].to_string(index=False))
    
    # Item-based recommendations
    print(f"\nItem-Based Recommendations for User {demo_user_id}:")
    print("-" * 40)
    item_based_recs = cf.item_based_recommendations(demo_user_id, n_recommendations=5)
    print(item_based_recs[['title', 'predicted_rating']].to_string(index=False))
    
    # Similar movies
    print("\nMovies similar to 'Toy Story (1995)':")
    print("-" * 40)
    similar = cf.get_similar_movies(1, n=5)
    print(similar[['title', 'similarity']].to_string(index=False))
    
    # ============================================
    # 2. Matrix Factorization (SVD)
    # ============================================
    print("\n" + "=" * 60)
    print("2. MATRIX FACTORIZATION (SVD)")
    print("=" * 60)
    
    mf = MatrixFactorization(ratings, movies, n_components=50)
    print(f"\nExplained variance: {mf.get_explained_variance():.2%}")
    
    print(f"\nSVD Recommendations for User {demo_user_id}:")
    print("-" * 40)
    svd_recs = mf.recommend(demo_user_id, n_recommendations=5)
    print(svd_recs[['title', 'predicted_rating']].to_string(index=False))
    
    # ============================================
    # 3. Content-Based Filtering
    # ============================================
    print("\n" + "=" * 60)
    print("3. CONTENT-BASED FILTERING")
    print("=" * 60)
    
    cb = ContentBasedFiltering(movies, ratings)
    
    print("\nContent-Similar Movies to 'Toy Story (1995)' (by genre):")
    print("-" * 40)
    content_similar = cb.get_similar_movies(1, n=5)
    print(content_similar[['title', 'similarity']].to_string(index=False))
    
    print(f"\nContent-Based Recommendations for User {demo_user_id}:")
    print("-" * 40)
    content_recs = cb.recommend(demo_user_id, n_recommendations=5)
    print(content_recs[['title', 'similarity_score']].to_string(index=False))
    
    # ============================================
    # 4. User Segmentation
    # ============================================
    print("\n" + "=" * 60)
    print("4. USER SEGMENTATION (K-MEANS)")
    print("=" * 60)
    
    segmentation = UserSegmentation(ratings, movies, n_clusters=5)
    
    print("\nIdentified User Personas:")
    print("-" * 40)
    personas = segmentation.get_all_personas()
    print(personas[['cluster', 'persona', 'size', 'top_genres']].to_string(index=False))
    
    user_cluster = segmentation.get_user_cluster(demo_user_id)
    print(f"\nUser {demo_user_id} belongs to: {segmentation.get_persona_name(user_cluster)}")
    
    # ============================================
    # Summary
    # ============================================
    print("\n" + "=" * 60)
    print("DEMO COMPLETE!")
    print("=" * 60)
    print("""
Available classes:
  - CollaborativeFiltering: User-based and Item-based CF
  - MatrixFactorization: SVD-based recommendations
  - ContentBasedFiltering: Genre-based recommendations
  - UserSegmentation: K-Means user clustering

Example usage:
  cf = CollaborativeFiltering(ratings, movies)
  recommendations = cf.user_based_recommendations(user_id=1, n_recommendations=10)
""")


if __name__ == "__main__":
    main()
