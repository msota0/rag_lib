from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from schemas import AskRequest, AskResponse, HealthResponse
from rag_service import rag

app = FastAPI(title="RAG API", version="1.0.0")

# CORS – allow your Next.js dev origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],  # tighten in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok", **rag.stats()}

@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest):
    out = rag.ask(req.query)
    return out

@app.post("/warmup")
def warmup():
    rag.ensure_loaded()
    return {"status": "warmed"}
