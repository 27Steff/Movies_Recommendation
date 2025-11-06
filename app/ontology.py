import os, yaml
from typing import Dict, List, Set

BASE = "data/ontologies"

def _load_yaml(name: str) -> dict:
    path = os.path.join(BASE, name)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def load_genres() -> Dict[str, Dict]:
    data = _load_yaml("genres.yaml")
    # normalize keys to lowercase
    genres = {}
    for k, v in (data.get("genres", {}) or {}).items():
        k2 = k.strip().lower()
        aliases = [a.strip().lower() for a in v.get("aliases", [])]
        genres[k2] = {"aliases": aliases}
    return genres

def genre_name_set(genres_cfg: Dict[str, Dict]) -> Set[str]:
    names = set()
    for g, meta in genres_cfg.items():
        names.add(g)
        for a in meta.get("aliases", []):
            names.add(a)
    return names


def load_concepts() -> Dict[str, Dict]:
    data = _load_yaml("concepts.yaml")
    concepts = {}
    for k, v in (data.get("concepts", {}) or {}).items():
        k2 = k.strip().lower()
        aliases = [a.strip().lower() for a in v.get("aliases", [])]
        related = [r.strip().lower() for r in v.get("related", [])]
        concepts[k2] = {"aliases": aliases, "related": related}
    return concepts

# Map any alias/canonical name to canonical name.
def concept_name_map(concepts_cfg: Dict[str, Dict]) -> Dict[str, str]:
    m: Dict[str, str] = {}
    for canon, meta in concepts_cfg.items():
        m[canon] = canon
        for a in meta.get("aliases", []):
            m[a] = canon
    return m

# List of all phrases (canon + aliases) for matching. Sorted by length desc for n-gram.
def concept_phrases(concepts_cfg: Dict[str, Dict]) -> List[str]:
    phrases = set()
    for canon, meta in concepts_cfg.items():
        phrases.add(canon)
        for a in meta.get("aliases", []):
            phrases.add(a)
    return sorted(phrases, key=len, reverse=True)

def expand_related_concepts(canon_list: List[str], concepts_cfg: Dict[str, Dict], limit_per=2) -> List[str]:
    out: List[str] = []
    for c in canon_list:
        rel = concepts_cfg.get(c, {}).get("related", []) or []
        out.extend(rel[:limit_per])
    # de-dup while keeping order
    seen = set()
    dedup = []
    for x in out:
        if x not in seen:
            seen.add(x); dedup.append(x)
    return dedup