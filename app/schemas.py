from pydantic import BaseModel
from typing import List, Optional

class SearchRequest(BaseModel):
    query: str
    k: int = 5

class SearchResult(BaseModel):
    id: int
    title: str
    genres: str
    score: float

class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
