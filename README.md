# AI Movie Recommendation System

A hybrid movie recommendation system built with Python using the [MovieLens Small dataset](https://grouplens.org/datasets/movielens/latest/) by GroupLens Research.

## Features

| Feature | Description |
|---|---|
| **Content-Based Filtering** | TF-IDF on movie genres + cosine similarity |
| **Collaborative Filtering** | User-user cosine similarity on rating matrix |
| **Hybrid Mode** | Weighted blend of both approaches |
| **Streamlit Web UI** | Browser-based interface with sidebar controls |
| **CSV Export** | Download recommendations as a spreadsheet |

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
Download **ml-latest-small.zip** from:
> https://files.grouplens.org/datasets/movielens/ml-latest-small.zip

Extract and copy **`movies.csv`** and **`ratings.csv`** into this project folder.

### 3. Run the application
```bash
streamlit run app_gui.py
```
Then open your browser at `http://localhost:8501`

## Project Structure

```
AI-RECOMMENDATION-SYSTEM/
├── app_gui.py            # Streamlit web application
├── recommender.py        # Core recommendation engine
├── movies.csv            # MovieLens dataset (download separately)
├── ratings.csv           # MovieLens dataset (download separately)
├── requirements.txt      # Python dependencies
└── README.md
```

## How It Works

### Content-Based Filtering
Each movie's genres are transformed into a TF-IDF vector. Cosine similarity between vectors determines how closely two movies match. A query movie returns the top-n closest neighbours, excluding itself.

### Collaborative Filtering
A user-movie rating matrix is built and user similarity is computed via cosine similarity. For a given user, the 10 most similar users are identified and their average ratings predict which unseen movies the target user would enjoy.

### Hybrid Mode
Both lists are generated independently, then blended with a weighted score:
- Movies in **both** lists: `0.5 × content_score + 0.5 × collab_score` (highest confidence)
- Movies in **content only**: `0.5 × content_score`
- Movies in **collaborative only**: `0.5 × collab_score`

Results are sorted by blended score and labelled by source (Content / Collaborative / Both).

## Dataset Citation

Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM Transactions on Interactive Intelligent Systems, 5*(4), 1–19. https://doi.org/10.1145/2827872

## License

For educational use. Dataset licensed under GroupLens Research terms.