import os
import shutil
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import SessionLocal
from app.db.init_db import init_db
from app.db.models import Document
from app.schemas import UploadResponse, DocumentOut, ChatRequest, ChatResponse
from app.tasks.worker import ingest_pdf_task
from app.services.rag import answer_question_graph

UPLOAD_DIR = "/app/data/uploads"

app = FastAPI(title=settings.app_name)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.on_event("startup")
def startup():
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    init_db()

@app.get("/health")
def health():
    return {"status": "ok", "app": settings.app_name}

@app.post("/upload", response_model=UploadResponse)
def upload_pdf(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    # Security: sanitize filename (basename + extension whitelist)
    # Prevent path traversal attacks (../../etc/passwd)
    safe_filename = os.path.basename(file.filename)  # Strip directory components

    # Validate extension
    if not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF is supported")

    # Additional security: remove any remaining path separators
    safe_filename = safe_filename.replace("/", "_").replace("\\", "_")

    # Store original filename in DB for display
    doc = Document(filename=safe_filename, status="queued")
    db.add(doc)
    db.commit()
    db.refresh(doc)

    # Use sanitized filename for storage
    dest = os.path.join(UPLOAD_DIR, f"{doc.id}_{safe_filename}")

    # Verify dest is still within UPLOAD_DIR (defense in depth)
    dest_real = os.path.realpath(dest)
    upload_real = os.path.realpath(UPLOAD_DIR)
    if not dest_real.startswith(upload_real):
        raise HTTPException(status_code=400, detail="Invalid filename")

    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    ingest_pdf_task.delay(doc.id, dest)
    return UploadResponse(document_id=doc.id, status=doc.status)

@app.get("/documents", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(Document).order_by(Document.id.desc()).all()
    return [DocumentOut(id=d.id, filename=d.filename, status=d.status) for d in docs]

@app.delete("/documents/{document_id}")
def delete_document(document_id: int, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Delete file if exists
    file_path = os.path.join(UPLOAD_DIR, f"{doc.id}_{doc.filename}")
    if os.path.exists(file_path):
        os.remove(file_path)
    
    # Delete from Qdrant
    from app.services.qdrant_store import get_qdrant_client
    client = get_qdrant_client()
    try:
        client.delete(
            collection_name=settings.qdrant_collection,
            points_selector={"filter": {"must": [{"key": "document_id", "match": {"value": document_id}}]}}
        )
    except Exception as e:
        print(f"Error deleting from Qdrant: {e}")
    
    # Delete from database
    db.delete(doc)
    db.commit()
    return {"message": "Document deleted successfully"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, db: Session = Depends(get_db)):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question is required")
    answer, citations = answer_question_graph(db, req.question, req.document_ids)
    return ChatResponse(answer=answer, citations=citations)
