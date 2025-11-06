# app/bm25_store.py
import os
import json
import pickle
from typing import List, Dict, Optional
from rank_bm25 import BM25Okapi
from .text import normalize
from .config import SETTINGS

BM25_PATH = SETTINGS.bm25_path
BM25_META = SETTINGS.bm25_meta

_bm25: Optional[BM25Okapi] = None
_item_ids: List[int] = []
_item_titles: List[str] = []
_item_genres: List[str] = []

# ---------------------------- helpers ----------------------------

def _doc_text(m: Dict) -> str:
    # Title + overview as one document
    return f"{m.get('title','')} {m.get('overview','')}"

def _tokenize_for_bm25(text: str) -> List[str]:
    # Reuse your normalizer for lexical indexing
    return [tok for tok in normalize(text).split() if tok]


def ensure_loaded() -> bool:
    """
    Load a previously built BM25 index and metadata from disk.
    Returns True if successful.
    """
    global _bm25, _item_ids, _item_titles, _item_genres
    if not (os.path.exists(BM25_PATH) and os.path.exists(BM25_META)):
        return False
    with open(BM25_META, "r", encoding="utf-8") as f:
        meta = json.load(f)
    _item_ids    = meta["item_ids"]
    _item_titles = meta["item_titles"]
    _item_genres = meta["item_genres"]
    with open(BM25_PATH, "rb") as f:
        _bm25 = pickle.load(f)
    return True

# Build BM25 index from a list of movie dicts
def build_from_movies(movies: List[Dict]):
    global _bm25, _item_ids, _item_titles, _item_genres

    _item_ids    = [int(m.get("id")) for m in movies]
    _item_titles = [str(m.get("title") or "") for m in movies]
    _item_genres = [str(m.get("genres") or "") for m in movies]

    docs_tokens = [_tokenize_for_bm25(_doc_text(m)) for m in movies]
    _bm25 = BM25Okapi(docs_tokens)

    os.makedirs(os.path.dirname(BM25_PATH) or ".", exist_ok=True)
    with open(BM25_PATH, "wb") as f:
        pickle.dump(_bm25, f)
    with open(BM25_META, "w", encoding="utf-8") as f:
        json.dump(
            {
                "item_ids": _item_ids,
                "item_titles": _item_titles,
                "item_genres": _item_genres,
            },
            f,
        )

def size() -> int:
    return len(_item_ids)

# ---------------------------- search ----------------------------

# Lexical BM25 search over title+overview
def search_bm25(query_text: str, k: int = 50) -> List[Dict]:
    assert _bm25 is not None, "BM25 index not loaded. Call ensure_loaded() or build_from_movies()."
    q_tokens = _tokenize_for_bm25(query_text)
    scores = _bm25.get_scores(q_tokens)  # length == corpus size

    # top-k indices by score
    idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: min(k, len(scores))]

    results: List[Dict] = []
    for i in idxs:
        results.append(
            {
                "id": _item_ids[i],
                "title": _item_titles[i],
                "genres": _item_genres[i],
                "score": float(scores[i]),
            }
        )
    return results
