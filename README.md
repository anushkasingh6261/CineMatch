# 🎬 CineMatch – Movie Recommendation System

**Where every movie finds its match. ✨**

CineMatch is a content-based movie recommendation web application built using Python and Streamlit. It recommends movies similar to the user's selected movie using TF-IDF vectorization and cosine similarity.

## 🚀 Live Demo

[Click here to explore CineMatch](YOUR_STREAMLIT_APP_LINK)

## ✨ Features

- 🎥 **Movie Recommendations:** Get similar movie recommendations based on your selected movie.
- 🎲 **Surprise Me:** Discover a random movie and explore its recommendations.
- 🎭 **Explore by Genre:** Browse movies based on different genres.
- 🖼️ **Movie Posters:** View movie posters alongside movie details.
- 📊 **Dashboard:** Explore movie statistics, including total movies and unique genres.
- 💜 **Interactive UI:** Enjoy a visually appealing dark-themed interface.

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity

## ⚙️ How It Works

1. Movie information is loaded from a preprocessed dataset.
2. TF-IDF vectorization converts movie-related text into numerical features.
3. Cosine similarity measures the similarity between movies.
4. The application recommends movies with the highest similarity to the selected movie.

## 💻 Run Locally

Clone the repository:

```bash
https://github.com/anushkasingh6261/CineMatch/tree/main
```

Navigate to the project folder:

```bash
cd CineMatch
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
CineMatch/
│
├── app.py
├── movie_data.pkl
├── tfidf_matrix.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
└── README.md
```

## 👩‍💻 Author

Created with ❤️ using Python and Streamlit.

**CineMatch – Discover your next favourite movie! 🍿**
