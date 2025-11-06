# Intelligent Content Recommendation System

## Overview
The **Intelligent Content Recommendation System** is a modular, production-ready framework designed to explore and demonstrate the core technologies behind modern recommendation and retrieval systems. The system combines **Query Understanding**, **Semantic Search**, **Ontology-driven Expansion**, and **Hybrid Retrieval** (FAISS + BM25) to deliver meaningful and context-aware content recommendations.

This project was built incrementally, focusing on understanding how semantic search pipelines operate, how user intent is interpreted, and how ontology structures enrich retrieval accuracy.

---

## Architecture Summary
The system integrates both **semantic** and **lexical** retrieval methods, enriched by a layer of **linguistic and conceptual understanding**.

### Pipeline Overview
1. **User Query Input** → Raw natural language.
2. **Query Understanding Layer** → Interprets entities, genres, and intent.
3. **Semantic Vector Search (FAISS)** → Finds meaning-based similarities.
4. **Lexical BM25 Search** → Retrieves keyword-based matches.
5. **Hybrid Rank Fusion (RRF or Linear)** → Merges both lists for stable results.
6. **Filtered Results** → Optionally constrained by detected genres, concepts, or audiences (e.g., *kids/family*).

---

## Query Understanding
The query understanding component is the foundation of this system. It converts a user’s free-form text into a structured representation that drives all subsequent retrieval steps.

### Features
- **Normalization**: Standardizes casing, punctuation, and whitespace.
- **Named Entity Recognition (NER)**: Identifies movie titles, people, and organizations.
- **Gazetteer Matching**: Detects known movie titles, improving anchor precision.
- **Intent Classification**: Differentiates between *similar-to* searches (e.g., “movies like Interstellar”) and *keyword-based* searches.
- **Genre & Concept Detection**: Uses YAML ontologies to map terms to canonical categories (e.g., “sci fi” → `sci-fi`).
- **Audience Detection**: Flags kid/family intent via simple linguistic patterns (“kids”, “family-friendly”).

### Example
| Query | Parsed Intent | Detected Genres | Concepts | Audience |
|--------|----------------|----------------|-----------|-----------|
| “movies like Interstellar” | similar | Sci-Fi, Drama | space, time travel | – |
| “animated movies for kids” | keyword | Animation, Family | friendship, talking animals | Kids |

### Output
The parser produces a structured object containing:
```python
{
  'normalized': 'animated movies for kids',
  'intent': 'keyword',
  'anchor_title': None,
  'genres': ['animation', 'family'],
  'concepts': ['friendship', 'talking animals'],
  'audience_kids': True
}
```

This structured output is then used to enrich semantic embeddings and guide retrieval.

---

## Ontology System
The ontology layer enhances query understanding by linking **synonyms, genres, and abstract ideas**. It is defined in YAML files located in `data/ontologies/`:
- **`genres.yaml`** – Maps alternative expressions to canonical genres.
- **`concepts.yaml`** – Defines higher-level ideas (e.g., `pixar`, `robots`, `princess`) and their relationships.

### Example Entry
```yaml
concepts:
  pixar:
    aliases: ["disney pixar"]
    related: ["animation", "family", "friendship"]
```

### Role in Retrieval
The ontology system feeds additional contextual cues into the embedding expansion process. For example:
> “pixar robots movie” → adds related concepts like `animation`, `family`, and `sci-fi`, improving recall and ranking relevance.

---

## Semantic Search (FAISS)
The semantic engine is powered by **SentenceTransformers** and **FAISS**, storing vectorized representations of each movie’s title and description. Queries are converted to embeddings through weighted combinations of:
- The raw query text
- Anchor text (if referencing a known movie)
- Genre and concept centroids derived from ontology data

These embeddings are normalized and compared via cosine similarity. FAISS provides efficient similarity search, allowing real-time retrieval over large datasets.

### Responsibilities
- Encode movie text using transformer embeddings.
- Normalize vectors for cosine similarity.
- Build and persist FAISS index files.
- Query the index for nearest neighbors to a user embedding.

---

## Lexical Retrieval (BM25)
BM25 provides precise, keyword-based retrieval for queries where token overlap is important. It complements FAISS by capturing exact matches for names, rare terms, and entities.

### Responsibilities
- Tokenize normalized text using a shared `normalize()` method.
- Build a term-based BM25 index from titles and overviews.
- Compute relevance scores based on keyword overlap.
- Serialize index and metadata for fast reload.

---

## Hybrid Retrieval (RRF and Linear Fusion)
The hybrid layer merges semantic and lexical retrieval results, leveraging their complementary strengths.

### Methods
1. **Linear Fusion** – Combines normalized FAISS and BM25 scores using a weighted average (`alpha`).
2. **Reciprocal Rank Fusion (RRF)** – Rank-based fusion that is robust to scale differences between systems.

RRF is the default method, ensuring consistent ranking even when score distributions differ.

### Normalization
To produce user-friendly results, RRF scores are normalized to a 0–100 scale without affecting ranking order.

---

## Query Filtering and Personalization
The system supports conditional filtering based on detected genres and audience intent. For example:
- Queries flagged as `audience_kids=True` are filtered to include only `Family` or `Animation` genres.
- Genre-based filters automatically apply when relevant terms (e.g., "sci fi", "romantic") are detected.

This ensures that ambiguous terms such as “kids” no longer return unrelated adult titles.

---

## Tools and Libraries Used
| Component | Purpose | Library |
|------------|----------|----------|
| API Framework | REST endpoints | **FastAPI** |
| Semantic Embeddings | Text vectorization | **SentenceTransformers** |
| Vector Index | Similarity search | **FAISS** |
| Lexical Search | Token-based retrieval | **Rank-BM25** |
| NER and Tokenization | Linguistic parsing | **spaCy** |
| Ontology Parsing | Concept and genre mapping | **PyYAML** |
| Data Serialization | Persistent index and metadata storage | **JSON, Pickle** |
| Configuration | Centralized app settings | **Pydantic Settings** |

---



## Data Source and Setup

### Required CSV schema
Place a `movies.csv` file at `data/movies.csv` with the following columns:

| column  | type | description |
|---------|------|-------------|
| `id`    | int  | Stable unique identifier per title |
| `title` | str  | Movie title |
| `overview` | str | Short synopsis/description |
| `genres` | str | Pipe-delimited canonical genres (e.g., `Animation|Family|Comedy`) |

> Only these four columns are required by the current code. Extra columns are ignored.

### Movies Metadata (Kaggle)
1. Download the "The Movies Dataset" from Kaggle (file: `movies_metadata.csv`).
2. Convert its `genres` JSON array to a pipe-delimited string and select the four required columns:

```python
# tools/prepare_tmdb5000.py
import pandas as pd, json
src = "tmdb_5000_movies.csv"  # path to the Kaggle file

def to_pipe(genres_json):
    try:
        arr = json.loads(genres_json)
    except Exception:
        return ""
    names = [g.get("name", "").strip() for g in arr if g.get("name")]
    return "|".join(sorted({n for n in names if n}))

(df := pd.read_csv(src))
out = pd.DataFrame({
    "id": df["id"],
    "title": df["title"],
    "overview": df["overview"].fillna(""),
    "genres": df["genres"].map(to_pipe)
})
out.to_csv("data/movies.csv", index=False)
print("Wrote data/movies.csv")
```

Run:
```bash
python tools/prepare_tmdb5000.py
```



## Next Steps

### 1. Learning-to-Rank (LTR)
Introduce a **LambdaMART** or **LightGBM** ranking layer to learn from implicit feedback, refining the ranking of hybrid results. This would allow fine-tuned ordering using features such as:
- Semantic and lexical scores
- Genre overlap
- Query similarity and concept alignment

### 2. Personalization
Develop a **user-level profile** system leveraging prior searches, ratings, and clicks to tailor results. Candidate ideas include:
- User embedding spaces
- Preference-based weighting for genres and concepts
- Contextual reranking via collaborative filtering

### 3. Ontology Expansion and Graph Integration
Integrate the ontology into a **graph structure**, connecting movies, entities, and concepts. This would enable reasoning across linked relationships such as:
- "Movies about time and love"
- "Directors connected to Pixar films"

### 4. LLM-Enhanced Query Understanding
Augment the NER and concept expansion with dynamic query interpretation, while maintaining the current deterministic and explainable pipeline.

---

## Summary
This project represents a complete, transparent retrieval pipeline combining linguistic understanding, ontology-driven reasoning, and hybrid ranking. It provides a robust foundation for advanced retrieval systems and recommendation engines while remaining modular, interpretable, and extendable.

