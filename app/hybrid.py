from typing import List, Dict, Tuple

# ---------- Linear min–max fusion (semantic + lexical) ----------
def _minmax(scores: List[float]) -> List[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return [0.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]

def combine_hybrid(
    faiss_hits: List[Dict],
    bm25_hits: List[Dict],
    alpha: float = 0.6,
    k: int = 10
) -> List[Dict]:
    f_scores = _minmax([h["score"] for h in faiss_hits])
    b_scores = _minmax([h["score"] for h in bm25_hits])

    faiss_map = {int(h["id"]): (f_scores[i], h) for i, h in enumerate(faiss_hits)}
    bm25_map  = {int(h["id"]): (b_scores[i], h) for i, h in enumerate(bm25_hits)}

    ids = set(faiss_map.keys()) | set(bm25_map.keys())
    merged = []
    for id_ in ids:
        fs, f = faiss_map.get(id_, (0.0, None))
        bs, b = bm25_map.get(id_, (0.0, None))
        final = alpha * fs + (1.0 - alpha) * bs
        meta = f if f is not None else b
        merged.append({
            "id": id_,
            "title": meta["title"],
            "genres": meta.get("genres",""),
            "score_sem": float(fs),
            "score_lex": float(bs),
            "score": float(final),
        })
    merged.sort(key=lambda x: x["score"], reverse=True)
    return merged[:min(k, len(merged))]

# ---------- Reciprocal Rank Fusion (scale-free; optional normalization) ----------
def combine_rrf(
    ranked_lists: List[List[Dict]],
    k: int = 10,
    rrf_k: int = 60,
    normalize: bool = True,
    scale: float = 1.0,
) -> List[Dict]:
    id_to_best_meta: Dict[int, Dict] = {}
    id_to_rrf: Dict[int, float] = {}
    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            id_ = int(item["id"])
            id_to_rrf[id_] = id_to_rrf.get(id_, 0.0) + (1.0 / (rrf_k + rank))
            if id_ not in id_to_best_meta:
                id_to_best_meta[id_] = item

    merged = []
    for id_, score in id_to_rrf.items():
        m = id_to_best_meta[id_]
        merged.append({"id": id_, "title": m.get("title",""), "genres": m.get("genres",""), "score_raw": float(score)})

    if normalize and merged:
        vals = [x["score_raw"] for x in merged]
        lo, hi = min(vals), max(vals)
        rng = hi - lo if hi > lo else 1e-12
        for x in merged:
            x["score"] = ((x["score_raw"] - lo) / rng) * scale
    else:
        for x in merged:
            x["score"] = x["score_raw"]

    merged.sort(key=lambda x: x["score_raw"], reverse=True)
    return merged[:min(k, len(merged))]

def combine_rrf_two(
    faiss_hits: List[Dict],
    bm25_hits: List[Dict],
    k: int = 10,
    rrf_k: int = 60,
    normalize: bool = True,
    scale: float = 1.0,
) -> List[Dict]:
    return combine_rrf([faiss_hits, bm25_hits], k=k, rrf_k=rrf_k, normalize=normalize, scale=scale)
