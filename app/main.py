from fastapi import FastAPI, Query
from .schemas import SearchRequest, SearchResponse, SearchResult
from .data_loader import load_movies
from .query import parse_query, expand_for_embeddings

# Semantic (FAISS)
from .vector_store import (
    ensure_loaded as faiss_loaded,
    build_from_movies as faiss_build,
    build_query_vector,
    search_vectors,
)

# Lexical (BM25)
from .bm25_store import (
    ensure_loaded as bm25_loaded,
    build_from_movies as bm25_build,
    search_bm25,
)

# Fusion
from .hybrid import combine_hybrid, combine_rrf_two

app = FastAPI(title="Movies API", version="0.3.2")

# Data + Index boot 
MOVIES = load_movies()

if not faiss_loaded():
    faiss_build(MOVIES)

if not bm25_loaded():
    bm25_build(MOVIES)

MAX_K = 50
def _safe_k(k: int | None, default: int = 10) -> int:
    if not k:
        return default
    return max(1, min(int(k), MAX_K))

def _has_any_genre(genre_str: str, required: set[str]) -> bool:
    if not genre_str:
        return False
    gset = set(genre_str.lower().split("|"))
    return bool(gset & required)

def _filter_hits_by_genres(hits, required_genres: list[str]):
    if not required_genres:
        return hits
    req = set(g.lower() for g in required_genres)
    return [h for h in hits if _has_any_genre(h.get("genres", ""), req)]

# Routes
@app.get("/health")
def health():
    return {"status": "ok", "movies": len(MOVIES)}

@app.post("/search/semantic/faiss", response_model=SearchResponse)
def search_semantic_faiss(req: SearchRequest) -> SearchResponse:
    titles = [m["title"] for m in MOVIES]
    q = parse_query(req.query, titles, movies=MOVIES)
    expanded = expand_for_embeddings(q)

    # Optional anchor (title + overview)
    anchor_text = None
    if q.anchor_title:
        for m in MOVIES:
            if m["title"] == q.anchor_title:
                anchor_text = f"{m.get('title','')} {m.get('overview','')}".strip()
                break

    # Build weighted query vector
    q_vec = build_query_vector(
        query_text=(expanded or req.query),
        anchor_text=anchor_text,
        genre_labels=q.genres or [],
        weights=(1.0, 0.8, 0.5),
    )

    k = _safe_k(req.k)
    hits = search_vectors(q_vec, k=max(100, k * 10))  # pull a decent pool

    # Hard-filter for kids/family if requested or implied
    required = list(q.genres or [])
    if getattr(q, "audience_kids", False) and "family" not in required:
        required.append("family")
    if getattr(q, "audience_kids", False) and "animation" not in required:
        required.append("animation")

    if required:
        hits = _filter_hits_by_genres(hits, required)

    # Trim to k for response
    hits = hits[:k]
    return SearchResponse(query=req.query, results=[SearchResult(**h) for h in hits])

@app.post("/search/hybrid")
def search_hybrid(
    req: SearchRequest,
    method: str = Query("rrf", pattern="^(rrf|linear)$"),
    alpha: float = Query(0.6, ge=0.0, le=1.0),   # only for linear
    rrf_k: int = Query(10, ge=1),                # only for rrf
    k: int | None = Query(None),
):
    titles = [m["title"] for m in MOVIES]
    q = parse_query(req.query, titles, movies=MOVIES)
    expanded = expand_for_embeddings(q)

    anchor_text = None
    if q.anchor_title:
        for m in MOVIES:
            if m["title"] == q.anchor_title:
                anchor_text = f"{m.get('title','')} {m.get('overview','')}".strip()
                break

    q_vec = build_query_vector(
        query_text=(expanded or req.query),
        anchor_text=anchor_text,
        genre_labels=q.genres or [],
        weights=(1.0, 0.8, 0.5),
    )

    final_k = _safe_k(k or req.k)
    topn = max(100, final_k * 10)

    faiss_hits = search_vectors(q_vec, k=topn)
    bm25_hits  = search_bm25(req.query, k=topn)

    # Kids/family filtering if applicable
    required = list(q.genres or [])
    if getattr(q, "audience_kids", False) and "family" not in required:
        required.append("family")
    if getattr(q, "audience_kids", False) and "animation" not in required:
        required.append("animation")

    if required:
        faiss_hits = _filter_hits_by_genres(faiss_hits, required)
        bm25_hits  = _filter_hits_by_genres(bm25_hits, required)

    if method == "linear":
        merged = combine_hybrid(faiss_hits, bm25_hits, alpha=alpha, k=final_k)
        results = [
            {"id": m["id"], "title": m["title"], "genres": m.get("genres", ""), "score": float(m["score"])}
            for m in merged
        ]
    else:
        # RRF with min–max normalization to 0–100 for nicer scores
        merged = combine_rrf_two(faiss_hits, bm25_hits, k=final_k, rrf_k=rrf_k, normalize=True, scale=100.0)
        results = [
            {"id": m["id"], "title": m["title"], "genres": m.get("genres", ""), "score": float(m["score"])}
            for m in merged
        ]

    return {"query": req.query, "method": method, "alpha": alpha if method == "linear" else None,
            "rrf_k": rrf_k if method == "rrf" else None, "results": results}
