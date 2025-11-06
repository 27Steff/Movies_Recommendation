import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Settings:
    data_dir: str = os.getenv("DATA_DIR", "data")
    faiss_index_path: str = os.getenv("FAISS_INDEX", "data/faiss.index")
    faiss_meta_path:  str = os.getenv("FAISS_META",  "data/faiss_meta.json")
    bm25_path:       str = os.getenv("BM25_PATH",   "data/bm25.pkl")
    bm25_meta:       str = os.getenv("BM25_META",   "data/bm25_meta.json")
    model_name:      str = os.getenv("MODEL_NAME",  "all-MiniLM-L6-v2")
    debug_endpoints: bool = os.getenv("DEBUG_ENDPOINTS", "0") == "1"

SETTINGS = Settings()
