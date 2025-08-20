# ── logger_utils.py ──────────────────────────────────────────
import re, json, datetime, pathlib

CIT_RE = re.compile(r"\[(.*?)\]")        # matches [file — page X]

LOG_PATH = pathlib.Path("rag_chat_log.jsonl")   # one JSON/object per line


def extract_refs(answer_markdown: str) -> list[str]:
    """Return unique filenames (w/out page numbers) cited in an answer."""
    return sorted({m.split(" —")[0] for m in CIT_RE.findall(answer_markdown)})


def log_dialogue(question: str, answer_raw: str):
    """Append a single turn to the JSONL log."""
    record = {
        "ts":   datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "q":    question,
        "a":    answer_raw,
        "refs": extract_refs(answer_raw)
    }
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
