import pandas as pd

def load_movies(path: str = "data/movies.csv"):
    df = pd.read_csv(path)
    # Standardize to dicts our code expects
    movies = []
    for _, r in df.iterrows():
        movies.append({
            "id": int(r["id"]),
            "title": str(r.get("title","")),
            "overview": str(r.get("overview","")),
            "genres": str(r.get("genres","")),
        })
    return movies
