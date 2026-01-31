# Movie Recommendation System

A comprehensive recommendation system implementing multiple algorithms including collaborative filtering, matrix factorization, content-based filtering, and user segmentation.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Overview

This project builds a movie recommendation system using the MovieLens 100K dataset. It implements and compares multiple recommendation approaches to understand their strengths and trade-offs.

### Key Features

- **User-Based Collaborative Filtering**: Recommends movies based on similar users' preferences
- **Item-Based Collaborative Filtering**: Recommends movies similar to what the user has liked
- **Matrix Factorization (SVD)**: Discovers latent factors that explain user-movie interactions
- **Content-Based Filtering**: Recommends movies with similar genres
- **User Segmentation**: K-Means clustering to identify user personas

### Performance Metrics

| Metric | Score |
|--------|-------|
| **RMSE** | 0.92 |
| **MAE** | 0.73 |
| **Precision@10** | 0.31 |
| **Recall@10** | 0.18 |

## 🔍 Dataset

- **Source**: [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/)
- **Ratings**: 100,000 ratings from 943 users on 1,682 movies
- **Scale**: 1-5 stars
- **Sparsity**: 93.7% (most user-movie pairs have no rating)

### Data Files

| File | Description |
|------|-------------|
| `u.data` | User ratings (user_id, movie_id, rating, timestamp) |
| `u.item` | Movie metadata (movie_id, title, genres) |
| `u.user` | User demographics (user_id, age, gender, occupation) |

## 🛠️ Algorithms Implemented

### 1. User-Based Collaborative Filtering

Finds users with similar rating patterns and recommends movies they liked.

```python
# Similarity between users using cosine similarity
similarity(user_a, user_b) = cos(ratings_a, ratings_b)

# Predicted rating = weighted average of similar users' ratings
predicted_rating = Σ(similarity * rating) / Σ(similarity)
```

**Pros**: Intuitive, captures user taste
**Cons**: Doesn't scale well, cold start problem

### 2. Item-Based Collaborative Filtering

Finds movies similar to what the user has rated highly.

```python
# Similarity between movies based on rating patterns
similarity(movie_a, movie_b) = cos(ratings_a, ratings_b)
```

**Pros**: More stable than user-based, scales better
**Cons**: Tends to recommend popular items

### 3. Matrix Factorization (SVD)

Decomposes the user-item matrix into latent factors.

```python
R ≈ U × Σ × V^T

# U: User factors (what users like)
# V: Item factors (what movies represent)
# Σ: Importance of each factor
```

**Pros**: Handles sparsity well, discovers latent patterns
**Cons**: Less interpretable

### 4. Content-Based Filtering

Recommends movies with similar attributes (genres).

```python
# Movie similarity based on genre overlap
similarity = cos(genre_vector_a, genre_vector_b)
```

**Pros**: No cold start for new items, transparent
**Cons**: Limited to known features, no serendipity

### 5. User Segmentation (K-Means)

Clusters users into personas based on genre preferences.

**Identified Personas**:
- **Cluster 0**: Action & Thriller enthusiasts
- **Cluster 1**: Drama & Romance lovers
- **Cluster 2**: Comedy & Family viewers
- **Cluster 3**: Sci-Fi & Fantasy fans
- **Cluster 4**: Documentary & Art film buffs

## 📁 Project Structure

```
movie-recommendation-system/
├── main.py                 # Run the demo
├── notebooks/
│   └── recommendation_system.ipynb
├── src/
│   ├── __init__.py
│   ├── collaborative_filtering.py
│   ├── content_based.py
│   ├── matrix_factorization.py
│   └── user_segmentation.py
├── data/
│   └── ml-100k/
│       ├── u.data
│       ├── u.item
│       └── u.user
├── outputs/
│   └── *.png (generated plots)
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/o6inna/movie-recommendation-system.git
cd movie-recommendation-system
pip install -r requirements.txt
```

### Download Data

```bash
# Download MovieLens 100K
wget https://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip ml-100k.zip -d data/
```

### Run the Notebook

```bash
jupyter notebook notebooks/recommendation_system.ipynb
```

### Get Recommendations

```python
from src.collaborative_filtering import CollaborativeFiltering
import pandas as pd

# Load your data
ratings = pd.read_csv('data/ml-100k/u.data', sep='\t', 
                      names=['user_id', 'movie_id', 'rating', 'timestamp'])
movies = pd.read_csv('data/ml-100k/u.item', sep='|', encoding='latin-1',
                     names=['movie_id', 'title', ...])  # Add all columns

# Initialize and get recommendations
cf = CollaborativeFiltering(ratings, movies)
recommendations = cf.user_based_recommendations(user_id=1, n_recommendations=10)
print(recommendations)
```

### Run the Demo

```bash
python main.py
```

## 📊 Key Findings

### Rating Patterns
- Average rating: 3.53 (users tend to rate movies they like)
- Most ratings: 4 stars (35%)
- Sparsity: 93.7% (recommendation challenge)

### Genre Insights
- Most common: Drama (725 movies), Comedy (505), Action (251)
- Highest rated: Film-Noir (3.92), War (3.89), Documentary (3.77)

### User Behavior
- Power users: Some users rated 700+ movies
- Average: 106 ratings per user
- Long tail: Most users rated <50 movies

## 🔧 Requirements

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
scipy>=1.7.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
```

## 📈 Future Improvements

1. **Deep Learning**: Implement neural collaborative filtering
2. **Hybrid Model**: Combine collaborative and content-based approaches
3. **Real-time**: Add online learning for new ratings
4. **Evaluation**: A/B testing framework
5. **Explainability**: Add recommendation explanations

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 👤 Author

**Obinna Ukanwa**

- GitHub: [@o6inna](https://github.com/o6inna)
- Email: thiago11ukanwa@gmail.com

## 🙏 Acknowledgments

- [GroupLens Research](https://grouplens.org/) for the MovieLens dataset
- Research papers on collaborative filtering and matrix factorization
