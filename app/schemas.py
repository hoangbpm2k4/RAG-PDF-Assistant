from pydantic import BaseModel
from typing import List, Optional

class UploadResponse(BaseModel):
    document_id: int
    status: str

class DocumentOut(BaseModel):
    id: int
    filename: str
    status: str

class Citation(BaseModel):
    document_id: int
    filename: str
    page: int
    snippet: str
    # Law-specific metadata (optional)
    article: Optional[str] = None
    clause: Optional[int] = None
    point: Optional[str] = None

class ChatRequest(BaseModel):
    question: str
    document_ids: Optional[List[int]] = None

class ChatResponse(BaseModel):
    answer: str
    citations: List[Citation]
