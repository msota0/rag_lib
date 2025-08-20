# --------- persistence_helpers.py
import json, pickle, faiss, os, hashlib
from pathlib import Path

def _hash_folder(path: str, model_name: str) -> str:
    """Create a stable folder-hash so you can have several indexes side-by-side."""
    h = hashlib.md5((Path(path).resolve().as_posix() + model_name).encode()).hexdigest()
    return h[:12]

def save_vector_store(index, chunks, metadata,
                      folder_path: str, model_name="all-MiniLM-L6-v2"):
    base = Path(".vector_cache") / _hash_folder(folder_path, model_name)
    base.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, base / "index.faiss")
    with open(base / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    with open(base / "meta.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

def load_vector_store(folder_path: str, model_name="all-MiniLM-L6-v2"):
    base = Path(".vector_cache") / _hash_folder(folder_path, model_name)
    idx_file = base / "index.faiss"
    if not idx_file.exists():
        return None          # nothing cached yet

    index     = faiss.read_index(str(idx_file))
    chunks    = pickle.load(open(base / "chunks.pkl", "rb"))
    metadata  = json.load(open(base / "meta.json", "r", encoding="utf-8"))
    return index, chunks, metadata
