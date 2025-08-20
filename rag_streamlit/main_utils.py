# main_utils.py
import json, pickle, hashlib
from pathlib import Path
import fitz, faiss, numpy as np
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaLLM

# ─────────────────────────────────────── constants
CACHE_ROOT   = Path(".vector_cache")
CHUNK_SIZE   = 500
CHUNK_OVERLP = 50
EMB_MODEL    = "all-MiniLM-L6-v2"      # SBERT
LLM_MODEL    = "llama3"                # Ollama

# ─────────────────────────────────────── helpers
def _hash(folder: str, emb_model: str) -> Path:
    key = Path(folder).resolve().as_posix() + emb_model
    return CACHE_ROOT / hashlib.md5(key.encode()).hexdigest()[:12]

def _pdf_pages(folder: str):
    for pdf in Path(folder).glob("*.pdf"):
        doc = fitz.open(pdf)
        for i, page in enumerate(doc, 1):
            yield page.get_text(), f"{pdf.name} — page {i}"

def _split(pages, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap          # ← named, not positional
    )
    chunks, meta = [], []
    for txt, m in pages:
        pieces = splitter.split_text(txt)
        chunks.extend(pieces)
        meta.extend([m] * len(pieces))
    return chunks, meta

def _embed(chunks, model=EMB_MODEL):
    model = SentenceTransformer(model)
    emb   = model.encode(chunks, show_progress_bar=True).astype("float32")
    return model, emb

def _save(index, chunks, meta, cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)

    idx_path = cache_dir / "index.faiss"
    faiss.write_index(index, str(idx_path))      # ← convert to str

    with open(cache_dir / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    with open(cache_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

def _load(cache_dir: Path):
    f = cache_dir / "index.faiss"
    if not f.exists(): return None
    index = faiss.read_index(str(f))
    chunks = pickle.load(open(cache_dir/"chunks.pkl", "rb"))
    meta   = json.load(open(cache_dir/"meta.json", "r", encoding="utf-8"))
    return index, chunks, meta

# ─────────────────────────────────────── public API
def prepare_documents(pdf_folder: str, emb_model: str = EMB_MODEL):
    cache_dir = _hash(pdf_folder, emb_model)
    cached    = _load(cache_dir)
    if cached:
        print("✅  loaded cached vector store:", cache_dir)
        index, chunks, meta = cached
        embedder = SentenceTransformer(emb_model)   # encode new queries only
        return index, chunks, meta, embedder

    # first run → build & cache
    print("⚙️  building vector store …")
    pages              = list(_pdf_pages(pdf_folder))
    chunks, meta       = _split(pages)
    embedder, embs     = _embed(chunks, emb_model)
    index              = faiss.IndexFlatL2(embs.shape[1]); index.add(embs)
    _save(index, chunks, meta, cache_dir)
    print("📦 vector store cached →", cache_dir)
    return index, chunks, meta, embedder


def load_llm(model_name: str = LLM_MODEL):
    return OllamaLLM(model=model_name)


def ask(query, embedder, index, chunks, meta, llm, k=5):
    qv   = embedder.encode([query]).astype("float32")
    _, I = index.search(qv, k)

    ctx = "".join(f"[{meta[i]}]\n{chunks[i]}\n\n" for i in I[0])
    prompt = f"""Use the context to answer and cite page refs.

Context:
{ctx}
Question: {query}

Answer (with references):"""
    return llm.invoke(prompt, {"temperature":0.7,"max_tokens":350}).strip()


# ------------------------------------------------------------------------------------
#                                      HTML format 
# -------------------------------------------------------------------------------------

import re

CIT_RE = re.compile(r"\[(.*?)\]")     # anything inside [ … ]

def prettify_answer(raw_markdown: str,
                    body_size_px: int = 18,
                    cite_colour: str = "#008B8B") -> str:
    """
    • enlarges the whole answer (CSS)  
    • wraps each [reference] in a coloured <span>.
    """
    def colour_refs(match):
        ref = match.group(0)          # keep the surrounding [ ]
        return f"<span style='color:{cite_colour};font-weight:600'>{ref}</span>"

    html = CIT_RE.sub(colour_refs, raw_markdown)
    return f"<div style='font-size:{body_size_px}px; line-height:1.55'>{html}</div>"
