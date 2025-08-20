# run_eval.py
import csv, json, re, sys
from pathlib import Path

# ── local imports ──────────────────────────────────────────────────────────
sys.path.append("..")                       # so Python finds main_utils.py
from main_utils import prepare_documents, load_llm, ask

# ── config ─────────────────────────────────────────────────────────────────
PDF_FOLDER   = "../policies"   # vector DB source
CSV_FILE     = "test.csv"      # evaluation prompts
TOP_K        = 8               # retrieved chunks per query
EMB_MODEL    = "all-MiniLM-L6-v2"

# ── load vector store and LLM once ─────────────────────────────────────────
index, chunks, meta, embedder = prepare_documents(PDF_FOLDER, EMB_MODEL)
llm = load_llm()

# ── regex to pull [file — page] citations out of answers ───────────────────
CIT_RE = re.compile(r"\[(.*?)\]")

def check_answer(answer: str, exp_sources: list[str]):
    """
    exp_sources = list of *filenames* (e.g. ["Official_Holidays.pdf"])
                  or empty list  → “out-of-scope” question
    """
    cited_files = {m.split(" —")[0] for m in CIT_RE.findall(answer)}

    if not cited_files:
        return "⚠ no_citations"

    if not exp_sources:                     # out-of-scope: shouldn’t cite anything
        return "✅ no_hallucination" if not cited_files else "❌ should_not_cite"

    if cited_files & set(exp_sources):      # ≥1 expected source cited
        return "✅ looks_good"
    return "❌ possible_hallucination"


# ── read CSV safely (handles BOM & comma/-tab) ─────────────────────────────
def open_csv(path: str):
    """
    Safe CSV opener that

    1. strips UTF-8 BOM (utf-8-sig)
    2. autodetects delimiter (comma vs tab)
    3. returns a fully-materialised list so
       the underlying file can be closed
    """
    with open(path, encoding="utf-8-sig", newline="") as fh:
        header = fh.readline()
        fh.seek(0)
        delim = "\t" if header.count("\t") > header.count(",") else ","
        reader = csv.DictReader(fh, delimiter=delim)
        return list(reader)          # ← materialise here


# ── run evaluation ─────────────────────────────────────────────────────────
results = []
missing_cols = set()
for row in open_csv(CSV_FILE):

    # mandatory columns ── ID, Question  (exp_sources optional)
    if not all(k in row for k in ("ID", "Question")):
        missing_cols.add(tuple(row.keys()))
        continue

    q_id   = row["ID"].strip()
    query  = row["Question"].strip()
    expect = row.get("exp_sources", "").split()  # split on whitespace

    answer  = ask(query, embedder, index, chunks, meta, llm, k=TOP_K)
    verdict = check_answer(answer, expect)

    results.append({"id": q_id, "verdict": verdict})
    print(f"{q_id:>4}: {verdict}")

# ── save report ────────────────────────────────────────────────────────────
Path("eval_results.json").write_text(json.dumps(results, indent=2))
print("\n✓ evaluation saved to eval_results.json")

if missing_cols:
    print("\n⚠ Skipped rows with unexpected columns:", missing_cols)
