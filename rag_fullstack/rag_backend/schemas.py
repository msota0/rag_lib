from pydantic import BaseModel, Field
from typing import List, Optional

class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: Optional[str] = None  # optional, for future per-session memory

class AskResponse(BaseModel):
    answer_raw: str
    answer_pretty: str
    refs: List[str]
    ts: str

class HealthResponse(BaseModel):
    status: str
    loaded: bool
    num_chunks: int
