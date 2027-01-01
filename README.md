# 🎬 CineMatch – Movie Recommendation System

**Where every movie finds its match. ✨**

CineMatch is a content-based movie recommendation web application developed using Python and Streamlit. It recommends movies similar to the user's selected movie using TF-IDF Vectorization and Cosine Similarity.

## 🚀 Live Demo

🎬 **[Click here to try CineMatch](https://cinematch-vbywzcgze6u8g6cyjmvtgw.streamlit.app/)**

## ✨ Features

- 🎥 **Movie Recommendations:** Get similar movie recommendations based on your selected movie.
- 🎲 **Surprise Me:** Discover a random movie and explore its recommendations.
- 🎭 **Explore by Genre:** Browse movies across different genres.
- 🖼️ **Movie Posters:** View movie posters along with movie details.
- 📊 **Dashboard:** Explore statistics such as total movies and unique genres.
- 💜 **Interactive UI:** Enjoy an attractive dark-themed interface.

## 📸 Application Screenshots

### 🏠 Home & Movie Dashboard
![CineMatch Home](screenshots/home.png)

### 🎭 Explore by Genre
![Explore by Genre](screenshots/genre.png)

### 🎬 Find Your Next Movie
![Movie Selection](screenshots/movie-selection.png)

### 💜 Movie Recommendations
![Movie Recommendations](screenshots/recommendations.png)

### 🎲 Surprise Me
![Surprise Me](screenshots/surprise-me.png)

### 🍿 More Movie Recommendations
![More Recommendations](screenshots/more-recommendations.png)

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
2. TF-IDF Vectorization converts movie-related text into numerical features.
3. Cosine Similarity measures similarity between movies.
4. Movies with the highest similarity scores are recommended to the user.

## 💻 Run Locally

**1. Clone the repository**

```bash
https://github.com/anushkasingh6261/CineMatch.git
```

**2. Navigate to the project folder**

```bash
cd CineMatch
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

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

## 👩‍💻 About the Developer

**Anushka Singh**

- GitHub: [@anushkasingh6261](https://github.com/anushkasingh6261)
- Project Repository: [CineMatch](https://github.com/anushkasingh6261/CineMatch)
- Live Application: [CineMatch](https://cinematch-vbywzcgze6u8g6cyjmvtgw.streamlit.app/)

---

⭐ If you like this project, consider giving it a star!

**Built with Python, powered by recommendations, and designed for movie lovers. 🎬✨**

*Discover your next favourite movie with CineMatch! 🍿*
