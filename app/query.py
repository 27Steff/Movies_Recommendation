from dataclasses import dataclass
from typing import List, Dict, Optional, Set
from .text import normalize
from .ontology import load_genres, expand_related_concepts, genre_name_set, load_concepts, concept_name_map, concept_phrases
from .ner import extract_entities
from .ner_gazetteer import get_gazetteers
from dataclasses import dataclass


STOPWORDS = {
    "the","a","an","and","or","to","of","in","on","at","for","with","by","from",
    "like","similar","type","kind","movie","movies","film","films","about","around",
    "show","shows","tv","tvshow","tvshows"
}

@dataclass
class QueryParse:
    raw: str
    normalized: str
    tokens: List[str]
    anchor_title: Optional[str] = None
    genres: List[str] = None
    concepts: List[str] = None
    entities: List[Dict[str, str]] = None
    intent: str = "keyword"
    audience_kids: bool = False

_KIDS_PATTERNS = {"kids", "kid", "children", "childrens", "for kids", "kid friendly", "kid-friendly", "family friendly", "family-friendly"}


def _detect_audience_kids(raw: str) -> bool:
    t = normalize(raw)
    return any(p in t for p in _KIDS_PATTERNS)


def _tokenize(text: str) -> List[str]:
    t = normalize(text)
    toks = [tok for tok in t.split() if tok.isalnum()]
    return [t for t in toks if t not in STOPWORDS]


# Detect concepts from text using the concepts ontology, find multi-word themes.
def _detect_concepts_from_text(raw: str) -> list[str]:
    concepts_cfg = load_concepts()
    if not concepts_cfg:
        return []

    phrase_list = concept_phrases(concepts_cfg)  # longest first
    text = raw.lower()
    hits: list[str] = []

    used_spans: list[tuple[int, int]] = []
    for ph in phrase_list:
        ph_norm = ph.lower()
        idx = text.find(ph_norm)
        if idx >= 0:
            span = (idx, idx + len(ph_norm))
            # avoid overlaps
            if not any(max(s[0], span[0]) < min(s[1], span[1]) for s in used_spans):
                hits.append(ph_norm)
                used_spans.append(span)

    # map aliases to canonical names
    alias_map = concept_name_map(concepts_cfg)
    canon = []
    for h in hits:
        c = alias_map.get(h, h)
        if c not in canon:
            canon.append(c)

    return canon

def parse_query(raw: str, titles: List[str], movies: List[Dict] = None) -> QueryParse:
    norm = normalize(raw)
    toks = _tokenize(raw)
    ents = extract_entities(raw)

    # 1) Gazetteer title match
    anchor = None
    if movies:
        gaz = get_gazetteers(movies)
        title_hits = gaz.match_titles(raw)
        if title_hits:
            anchor = sorted(title_hits, key=lambda x: len(x[0]), reverse=True)[0][0]

    # 2) Fallback: normalized contains vs provided titles
    if not anchor:
        norm_titles = [normalize(t) for t in titles]
        for t_raw, t_norm in zip(titles, norm_titles):
            if t_norm and t_norm in norm:
                anchor = t_raw
                break

    # 3) NER WORK_OF_ART fallback to a known title
    if not anchor:
        for ent in ents:
            if ent["label"] == "WORK_OF_ART":
                for t_raw in titles:
                    if normalize(t_raw) == normalize(ent["text"]):
                        anchor = t_raw
                        break
            if anchor: break

    # 4) Genres via ontology
    genres_cfg = load_genres()
    names = genre_name_set(genres_cfg)
    found_genres = set()
    for tok in toks:
        if tok in names:
            # Map alias to canonical
            canon = next((g for g, meta in genres_cfg.items()
                          if tok == g or tok in meta.get("aliases", [])), None)
            if canon:
                found_genres.add(canon)

    intent = "similar" if anchor else "keyword"

    found_concepts = _detect_concepts_from_text(raw)

    intent = "similar" if anchor else "keyword"

    audience_kids = _detect_audience_kids(raw)


    return QueryParse(
        raw=raw,
        normalized=norm,
        tokens=toks,
        anchor_title=anchor,
        genres=sorted(found_genres),
        concepts=found_concepts, 
        entities=ents,
        intent=intent,
        audience_kids=audience_kids,
        )


def expand_for_embeddings(q: QueryParse) -> str:
    """
    Build rich text for embeddings using:
      - tokens
      - canonical genres
      - canonical concepts + a few related concepts
      - PERSON/ORG entities
      - intent/anchor hints
    """
    parts: list[str] = []

    # base tokens
    parts.append(" ".join(q.tokens))

    # genres
    for g in q.genres or []:
        parts.append(g)

    # concepts + related expansion
    concepts_cfg = load_concepts()
    if q.concepts:
        parts.extend(q.concepts)
        rel = expand_related_concepts(q.concepts, concepts_cfg, limit_per=2)
        parts.extend(rel[:3])  # at most 3 related terms total to avoid over-expansion

    # entities to bias toward actors/directors/studios
    for ent in (q.entities or []):
        if ent["label"] in {"PERSON", "ORG"}:
            parts.append(ent["text"])

    # intent + anchor
    if q.intent == "similar":
        parts.append("similar to")
    if q.anchor_title:
        parts.append(q.anchor_title)

    return " ".join([p for p in parts if p]).strip()