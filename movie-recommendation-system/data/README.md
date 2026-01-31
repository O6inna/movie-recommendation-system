# Data Directory

## MovieLens 100K Dataset

Download the dataset from: https://files.grouplens.org/datasets/movielens/ml-100k.zip

Extract the contents into this directory so you have:
```
data/
└── ml-100k/
    ├── u.data    (ratings)
    ├── u.item    (movies)
    ├── u.user    (users)
    └── ...
```

### Download Instructions

```bash
# Using wget
wget https://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip ml-100k.zip

# Or using curl
curl -O https://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip ml-100k.zip
```

The dataset is provided by [GroupLens Research](https://grouplens.org/).
