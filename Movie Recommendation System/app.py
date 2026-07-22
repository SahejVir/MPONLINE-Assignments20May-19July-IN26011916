import pandas as pd
import urllib.request
import os
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Page Config ---
st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 Content-Based Movie Recommender")
st.write("Discover your next favorite film based on cast, crew, and genres!")

# --- Load Data & Train Model (Cached for Speed) ---
@st.cache_data
def load_and_prep_data():
    url = "https://raw.githubusercontent.com/rashida048/Some-NLP-Projects/master/movie_dataset.csv"
    file_path = "movie_dataset.csv"

    if not os.path.exists(file_path):
        urllib.request.urlretrieve(url, file_path)

    df = pd.read_csv(file_path)
    
    # Fill missing values and combine features
    features = ['keywords', 'cast', 'genres', 'director', 'tagline']
    for feature in features:
        df[feature] = df[feature].fillna('')
        
    df['combined_features'] = df.apply(
        lambda row: f"{row['keywords']} {row['cast']} {row['genres']} {row['director']} {row['tagline']}", axis=1
    )

    # Vectorize and compute similarity
    cv = TfidfVectorizer(stop_words='english')
    count_matrix = cv.fit_transform(df['combined_features'])
    cosine_sim = cosine_similarity(count_matrix)
    
    return df, cosine_sim

# --- Run the Backend ---
with st.spinner('Loading movies and computing similarity...'):
    df, cosine_sim = load_and_prep_data()

# --- Frontend UI ---
movie_list = df['title'].dropna().tolist()
selected_movie = st.selectbox("Type or select a movie you like:", movie_list)

if st.button("Recommend Movies"):
    try:
        # Find the index of the selected movie
        movie_index = df[df.title == selected_movie]["index"].values[0]
        
        # Get similar movies and sort them
        similar_movies = list(enumerate(cosine_sim[movie_index]))
        sorted_similar_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)
        
        st.subheader(f"Because you liked *{selected_movie}*:")
        
        # Display top 5 recommendations
        for i in range(1, 6):
            movie_title = df[df.index == sorted_similar_movies[i][0]]["title"].values[0]
            sim_score = sorted_similar_movies[i][1]
            st.write(f"**{i}. {movie_title}** *(Match: {sim_score:.2f})*")
            
    except Exception as e:
        st.error("Something went wrong finding that movie.")