"""
Movie Recommendation System

A comprehensive recommendation system implementing multiple algorithms:
- Collaborative Filtering (User-based and Item-based)
- Matrix Factorization (SVD)
- Content-Based Filtering
- User Segmentation (K-Means)

Author: Obinna Ukanwa
"""

from .collaborative_filtering import CollaborativeFiltering
from .matrix_factorization import MatrixFactorization
from .content_based import ContentBasedFiltering
from .user_segmentation import UserSegmentation

__all__ = [
    'CollaborativeFiltering',
    'MatrixFactorization',
    'ContentBasedFiltering',
    'UserSegmentation'
]

__version__ = '1.0.0'
__author__ = 'Obinna Ukanwa'
