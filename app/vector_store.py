import os, json
from typing import List, Dict, Optional, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from .config import SETTINGS

INDEX_PATH = SETTINGS.faiss_index_path
META_PATH  = SETTINGS.faiss_meta_path
MODEL_NAME = SETTINGS.model_name

_model: Optional[SentenceTransformer] = None
_index: Optional[faiss.IndexFlatIP] = None
_item_ids: List[int] = []
_item_titles: List[str] = []
_item_genres: List[str] = []
_dim: Optional[int] = None

def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def _encode_norm(texts: List[str]) -> np.ndarray:
    embs = _get_model().encode(texts, convert_to_numpy=True, normalize_embeddings=False)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12
    return embs / norms

def _load_meta() -> bool:
    global _item_ids, _item_titles, _item_genres, _dim
    if not os.path.exists(META_PATH):
        return False
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    _item_ids    = meta["item_ids"]
    _item_titles = meta["item_titles"]
    _item_genres = meta["item_genres"]
    _dim         = meta["dim"]
    return True

def _save_meta():
    meta = {
        "item_ids": _item_ids,
        "item_titles": _item_titles,
        "item_genres": _item_genres,
        "dim": _dim,
    }
    os.makedirs(os.path.dirname(META_PATH), exist_ok=True)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f)

def _load_index() -> bool:
    global _index
    if not os.path.exists(INDEX_PATH):
        return False
    _index = faiss.read_index(INDEX_PATH)
    return True

def _save_index():
    assert _index is not None
    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    faiss.write_index(_index, INDEX_PATH)

def ensure_loaded() -> bool:
    ok_meta = _load_meta()
    ok_idx  = _load_index()
    return ok_meta and ok_idx

def build_from_movies(movies: List[Dict]):
    global _index, _item_ids, _item_titles, _item_genres, _dim
    texts = [(m.get("title") or "") + " " + (m.get("overview") or "") for m in movies]
    _item_ids    = [int(m.get("id")) for m in movies]
    _item_titles = [str(m.get("title") or "") for m in movies]
    _item_genres = [str(m.get("genres") or "") for m in movies]

    vecs = _encode_norm(texts).astype(np.float32)
    _dim = int(vecs.shape[1])

    _index = faiss.IndexFlatIP(_dim)  # cosine via normalized inner product
    _index.add(vecs)

    _save_index()
    _save_meta()

def size() -> int:
    return len(_item_ids)

# ---------- query vector building with weights ----------
def genre_centroid(genre_labels: List[str]) -> Optional[np.ndarray]:
    if not genre_labels:
        return None
    want = set(g.lower() for g in genre_labels)
    # Simple approx: average title+genres for items in those genres
    texts = []
    for t, g in zip(_item_titles, _item_genres):
        gset = set(g.lower().split("|")) if g else set()
        if gset & want:
            texts.append((t + " " + g).strip())
    if not texts:
        return None
    v = _encode_norm(texts).mean(axis=0)
    v /= (np.linalg.norm(v) + 1e-12)
    return v

def build_query_vector(
    query_text: str,
    anchor_text: Optional[str],
    genre_labels: List[str],
    weights: Tuple[float, float, float] = (1.0, 0.8, 0.5),
) -> np.ndarray:
    wq, wa, wg = weights
    q_vec = _encode_norm([query_text])[0]
    comp = wq * q_vec
    if anchor_text:
        a_vec = _encode_norm([anchor_text])[0]
        comp = comp + wa * a_vec
    g_vec = genre_centroid(genre_labels or [])
    if g_vec is not None:
        comp = comp + wg * g_vec
    comp = comp / (np.linalg.norm(comp) + 1e-12)
    return comp.astype(np.float32)

def search_vectors(query_vec: np.ndarray, k: int = 5) -> List[Dict]:
    assert _index is not None
    scores, idxs = _index.search(query_vec.reshape(1, -1), min(k, size()))
    idxs = idxs[0]; scores = scores[0]
    out = []
    for i, s in zip(idxs, scores):
        if i < 0:
            continue
        out.append({
            "id": _item_ids[i],
            "title": _item_titles[i],
            "genres": _item_genres[i],
            "score": float(s),
        })
    return out
