from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
import numpy as np

# Singleton-ish caches
_model = None
_item_texts: List[str] = []
_item_ids: List[int] = []
_item_titles: List[str] = []
_item_genres: List[str] = []
_item_embs: np.ndarray | None = None

def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms

# Run once per movie list change
def build_corpus(movies: List[Dict]) -> None:
    global _item_texts, _item_ids, _item_titles, _item_genres, _item_embs
    _item_texts = [(m.get("title") or "") + " " + (m.get("overview") or "") for m in movies]
    _item_ids = [int(m.get("id")) for m in movies]
    _item_titles = [str(m.get("title") or "") for m in movies]
    _item_genres = [str(m.get("genres") or "") for m in movies]
    _item_embs = None  # force rebuild on next search

# Ensure embeddings are built. It converts each movie text into a vector.
def _ensure_embeddings() -> None:
    global _item_embs
    if _item_embs is not None:
        return
    if not _item_texts:
        raise RuntimeError("Corpus is empty. Call build_corpus(movies) first.")
    model = _get_model()
    embs = model.encode(_item_texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=False)
    _item_embs = _normalize_rows(embs)


# Cosine similarity search, k results
def semantic_search(movies: List[Dict], query: str, k: int = 5) -> List[Dict]:
    # Build corpus on first call or when movies changed
    if not _item_texts or len(_item_texts) != len(movies):
        build_corpus(movies)
    _ensure_embeddings()

    model = _get_model()
    q = model.encode([query], convert_to_numpy=True, normalize_embeddings=False)
    q = _normalize_rows(q)[0]  # shape (d,)

    sims = (_item_embs @ q)  # cosine because both are L2-normalized
    idx = np.argsort(-sims)[: max(1, min(k, len(sims)))]
    results = []
    for i in idx:
        results.append({
            "id": _item_ids[i],
            "title": _item_titles[i],
            "genres": _item_genres[i],
            "score": float(sims[i]),
        })
    return results

# Build and L2-normalize embeddings for a list of texts
def _encode_normalized(texts: list[str]) -> np.ndarray:
    model = _get_model()
    embs = model.encode(texts, convert_to_numpy=True, normalize_embeddings=False)
    return _normalize_rows(embs)

# Mean genre centroid
def _genre_centroid(movies: List[Dict], genres: List[str]) -> np.ndarray | None:
    if not genres:
        return None
    _ensure_embeddings()
    want = set(g.lower() for g in genres)
    idxs = []
    for i, m in enumerate(movies):
        gset = set(str(m.get("genres", "")).lower().split("|"))
        if gset & want:
            idxs.append(i)
    if not idxs:
        return None
    centroid = _item_embs[idxs].mean(axis=0, keepdims=True)  # (1, d)
    return _normalize_rows(centroid)[0]

# Weighted semantic search with optional anchor text and genre labels
def semantic_search_weighted(
    movies: List[Dict],
    query_text: str,
    k: int = 5,
    anchor_text: str | None = None,
    genre_labels: List[str] | None = None,
    weights: tuple[float, float, float] = (1.0, 0.7, 0.4),
) -> List[Dict]:
    # (Re)build corpus/embs if needed
    if not _item_texts or len(_item_texts) != len(movies):
        build_corpus(movies)
    _ensure_embeddings()

    wq, wa, wg = weights

    # Base query vector
    q_vec = _encode_normalized([query_text])[0]

    if anchor_text:
        a_vec = _encode_normalized([anchor_text])[0]
    else:
        a_vec = None

    g_vec = _genre_centroid(movies, genre_labels or [])

    # Weighted combination (only add parts that exist)
    v = wq * q_vec
    if a_vec is not None:
        v = v + wa * a_vec
    if g_vec is not None:
        v = v + wg * g_vec

    # Final normalize
    v = v / (np.linalg.norm(v) + 1e-12)

    # Cosine similarity with items
    sims = (_item_embs @ v)
    idx = np.argsort(-sims)[: max(1, min(k, len(sims)))]
    results = []
    for i in idx:
        results.append({
            "id": _item_ids[i],
            "title": _item_titles[i],
            "genres": _item_genres[i],
            "score": float(sims[i]),
        })
    return results
