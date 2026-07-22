import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import urllib.request
import os

print("="*60)
print("MOVIE RECOMMENDATION SYSTEM (CONTENT-BASED FILTERING)")
print("="*60)

# ==========================================
# 1. DOWNLOAD & LOAD DATASET
# ==========================================
url = "https://raw.githubusercontent.com/rashida048/Some-NLP-Projects/master/movie_dataset.csv"
file_path = "movie_dataset.csv"

if not os.path.exists(file_path):
    print("\nDownloading movie dataset (this may take a moment)...")
    urllib.request.urlretrieve(url, file_path)
    print("Download complete!")

df = pd.read_csv(file_path)
print(f"\nDataset loaded successfully: {df.shape[0]} movies and {df.shape[1]} features.")

# ==========================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
print("Generating EDA plots...")

# Plot 1: Distribution of Vote Averages
plt.figure(figsize=(8, 5))
sns.histplot(df['vote_average'], bins=30, kde=True, color='#4C72B0')
plt.title('Distribution of Movie Ratings (Vote Average)')
plt.xlabel('Rating')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('rating_distribution.png', dpi=120)
plt.close()

# Plot 2: Top 10 Most Popular Movies
top_popular = df.sort_values('popularity', ascending=False).head(10)
plt.figure(figsize=(10, 6))
sns.barplot(x='popularity', y='title', data=top_popular, palette='viridis')
plt.title('Top 10 Most Popular Movies')
plt.xlabel('Popularity Score')
plt.ylabel('')
plt.tight_layout()
plt.savefig('top_movies.png', dpi=120)
plt.close()

print("EDA plots saved as 'rating_distribution.png' and 'top_movies.png'.")

# ==========================================
# 3. DATA PREPROCESSING
# ==========================================
print("\nPreprocessing text features...")

# Select features to determine movie similarity
features = ['keywords', 'cast', 'genres', 'director', 'tagline']

# Fill missing values with empty strings
for feature in features:
    df[feature] = df[feature].fillna('')

# Combine all selected features into a single string for each movie
def combine_features(row):
    return f"{row['keywords']} {row['cast']} {row['genres']} {row['director']} {row['tagline']}"

df['combined_features'] = df.apply(combine_features, axis=1)

# ==========================================
# 4. MODEL BUILDING (TF-IDF & Cosine Similarity)
# ==========================================
print("Extracting features and computing similarity matrix...")

# Convert a collection of text documents to a matrix of token counts
cv = TfidfVectorizer(stop_words='english')
count_matrix = cv.fit_transform(df['combined_features'])

# Compute the cosine similarity matrix
cosine_sim = cosine_similarity(count_matrix)

# ==========================================
# 5. RECOMMENDATION ENGINE
# ==========================================
def get_title_from_index(index):
    return df[df.index == index]["title"].values[0]

def get_index_from_title(title):
    try:
        return df[df.title.str.lower() == title.lower()]["index"].values[0]
    except IndexError:
        return None

def recommend_movies(movie_user_likes, num_recommendations=5):
    movie_index = get_index_from_title(movie_user_likes)
    
    if movie_index is None:
        return f"\nError: Movie '{movie_user_likes}' not found in the database."
    
    # Get a list of similar movies formatted as (movie_index, similarity_score)
    similar_movies = list(enumerate(cosine_sim[movie_index]))
    
    # Sort the movies based on the similarity scores in descending order
    sorted_similar_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)
    
    print(f"\nTop {num_recommendations} recommendations based on '{get_title_from_index(movie_index)}':")
    print("-" * 50)
    
    # Start loop from 1 to skip the first item (which is the movie itself)
    for i in range(1, num_recommendations + 1):
        movie_title = get_title_from_index(sorted_similar_movies[i][0])
        sim_score = sorted_similar_movies[i][1]
        print(f"{i}. {movie_title} (Similarity: {sim_score:.4f})")

# ==========================================
# 6. TEST THE SYSTEM
# ==========================================
# Feel free to change these test cases!
test_movies = ["The Dark Knight", "Avatar", "The Avengers"]

for movie in test_movies:
    recommend_movies(movie, num_recommendations=5)

print("\n" + "="*60)
print("PROJECT EXECUTION COMPLETE")
print("="*60)