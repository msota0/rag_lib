from __future__ import annotations
import datetime, threading
from typing import Any, Dict, List
from main_utils import prepare_documents, load_llm, ask, prettify_answer
from logger_utils import log_dialogue, extract_refs

PDF_FOLDER = "papers"

class RAGService:
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.loaded = False
        self.index = None
        self.chunks: List[str] = []
        self.meta: Dict[str, Any] = {}
        self.embedder = None
        self.llm = None

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            idx, ch, meta, emb = prepare_documents(PDF_FOLDER)
            llm = load_llm()
            self.index, self.chunks, self.meta, self.embedder, self.llm = idx, ch, meta, emb, llm
            self.loaded = True

    def ask(self, query: str) -> Dict[str, Any]:
        self.ensure_loaded()
        raw_answer = ask(query, self.embedder, self.index, self.chunks, self.meta, self.llm)
        pretty = prettify_answer(raw_answer)
        log_dialogue(query, raw_answer)
        return {
            "answer_raw": raw_answer,
            "answer_pretty": pretty,
            "refs": extract_refs(raw_answer),
            "ts": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        }

    def stats(self) -> Dict[str, Any]:
        return {"loaded": self.loaded, "num_chunks": len(self.chunks) if self.chunks else 0}

rag = RAGService()
