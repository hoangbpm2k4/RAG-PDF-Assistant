import os
from sqlalchemy.orm import Session

from app.tasks.celery_app import celery_app
from app.db.session import SessionLocal
from app.services.ingest import ingest_pdf

@celery_app.task(name="ingest_pdf_task")
def ingest_pdf_task(document_id: int, pdf_path: str):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(pdf_path)

    db: Session = SessionLocal()
    try:
        ingest_pdf(db, document_id=document_id, pdf_path=pdf_path)
        return {"status": "done", "document_id": document_id}
    finally:
        db.close()
