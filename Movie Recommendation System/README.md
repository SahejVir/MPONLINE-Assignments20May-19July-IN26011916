# 🎬 Content-Based Movie Recommendation System

## 📌 Project Overview
This project is an interactive, content-based movie recommendation system built with Python and Streamlit. By analyzing movie metadata (genres, keywords, cast, director, and taglines), the machine learning model calculates cosine similarity to suggest movies that closely match a user's favorite film.

## 🚀 Features
* **Interactive Web Interface:** Clean, user-friendly, and responsive UI powered by Streamlit.
* **Natural Language Processing (NLP):** Utilizes `TfidfVectorizer` (Term Frequency-Inverse Document Frequency) to extract features and convert text metadata into numerical vectors.
* **Cosine Similarity:** Mathematically computes the distance between movie vectors to find the most accurate recommendations.
* **Automated Data Fetching:** Automatically downloads the TMDB 4,800-movie dataset in the background on the first run.

## 🛠️ Tech Stack
* **Language:** Python
* **Machine Learning:** scikit-learn, pandas, numpy
* **Frontend:** Streamlit
* **Data Retrieval:** urllib, requests

## 📂 Repository Structure
    Movie-Recommendation-System/
    ├── app.py                 # Main Streamlit application and ML logic
    ├── requirements.txt       # Project dependencies
    ├── .gitignore             # Ignored files (dataset, cache, etc.)
    └── README.md              # Project documentation