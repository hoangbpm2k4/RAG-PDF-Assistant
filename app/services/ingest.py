import uuid
import logging
import hashlib
from typing import Iterable, Optional
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Document, Chunk
from app.services.embeddings import get_embeddings
from app.services.qdrant_store import ensure_collection, upsert_points
from app.services.law_parser import LawTextParser, fallback_chunk_text

logger = logging.getLogger(__name__)


def generate_stable_chunk_id(
    document_id: int,
    article_num: Optional[int] = None,
    clause_num: Optional[int] = None,
    point: Optional[str] = None,
    page_start: Optional[int] = None,
    text: str = "",
    chunk_index: int = 0,
) -> str:
    """
    Generate stable chunk ID based on metadata + content hash

    Format: {doc_id}:{article}:{clause}:{point}:{page}:{hash}

    Args:
        document_id: Document ID
        article_num: Article number (normalized int)
        clause_num: Clause number (normalized int)
        point: Point letter
        page_start: Start page
        text: Chunk text
        chunk_index: Index within document

    Returns:
        Stable chunk ID string
    """
    # Create hash of first 200 chars (for collision resistance)
    text_sample = text[:200] if len(text) > 200 else text
    text_hash = hashlib.md5(text_sample.encode()).hexdigest()[:8]

    # Build ID from metadata
    parts = [str(document_id)]
    parts.append(str(article_num) if article_num is not None else "X")
    parts.append(str(clause_num) if clause_num is not None else "X")
    parts.append(point if point else "X")
    parts.append(str(page_start) if page_start is not None else "X")
    parts.append(str(chunk_index))
    parts.append(text_hash)

    return ":".join(parts)

def iter_pages_text(pdf_path: str) -> Iterable[tuple[int, str]]:
    """Extract text from PDF page by page with accurate page numbers"""
    with pdfplumber.open(pdf_path) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                yield idx, text

def ingest_pdf(db: Session, document_id: int, pdf_path: str) -> None:
    """
    Ingest PDF with law-aware chunking and metadata normalization
    - Accurate page tracking from pdfplumber page index
    - Normalized metadata (article_num, clause_num)
    - Hierarchy context prepended to chunks
    - BM25 index rebuild after ingestion
    """
    doc = db.get(Document, document_id)
    if not doc:
        raise ValueError(f"Document {document_id} not found")

    doc.status = "processing"
    db.commit()

    ensure_collection()
    embeddings = get_embeddings()
    points: list[tuple[str, list[float], dict]] = []

    if settings.use_law_parser:
        logger.info(f"Using LawTextParser for document {document_id}")
        # Collect all pages first (page numbers are accurate from pdfplumber)
        pages = list(iter_pages_text(pdf_path))

        # Parse with law parser
        parser = LawTextParser(min_chunk_chars=settings.min_chunk_chars)
        law_chunks = parser.parse_document(pages)

        if not law_chunks:
            logger.warning(f"Law parser found no chunks, falling back to simple chunking")
            # Fallback to simple chunking
            for page_num, page_text in pages:
                simple_chunks = fallback_chunk_text(page_text, settings.chunk_size, settings.chunk_overlap)
                for i, chunk_text in enumerate(simple_chunks):
                    ch = Chunk(document_id=document_id, page=page_num, chunk_index=i, text=chunk_text)
                    db.add(ch)
                    db.flush()

                    vec = embeddings.embed_query(chunk_text)
                    # Generate stable chunk ID for fallback
                    stable_id = generate_stable_chunk_id(
                        document_id=document_id,
                        page_start=page_num,
                        text=chunk_text,
                        chunk_index=i,
                    )
                    payload = {
                        "chunk_id": stable_id,
                        "document_id": document_id,
                        "filename": doc.filename,
                        "page": page_num,
                        "page_start": page_num,
                        "page_end": page_num,
                        "chunk_index": i,
                        "text": chunk_text,
                    }
                    points.append((str(uuid.uuid4()), vec, payload))
        else:
            # Use law chunks with full metadata
            for i, law_chunk in enumerate(law_chunks):
                ch = Chunk(document_id=document_id, page=law_chunk.page_start or 0, chunk_index=i, text=law_chunk.text)
                db.add(ch)
                db.flush()

                vec = embeddings.embed_query(law_chunk.text)
                # Generate stable chunk ID
                stable_id = generate_stable_chunk_id(
                    document_id=document_id,
                    article_num=law_chunk.article_num,
                    clause_num=law_chunk.clause_num,
                    point=law_chunk.point,
                    page_start=law_chunk.page_start,
                    text=law_chunk.text,
                    chunk_index=i,
                )
                payload = {
                    "chunk_id": stable_id,  # Stable ID for deduplication
                    "document_id": document_id,
                    "filename": doc.filename,
                    "text": law_chunk.text,
                    # Law-specific metadata (display strings)
                    "chapter": law_chunk.chapter,
                    "chapter_title": law_chunk.chapter_title,
                    "section": law_chunk.section,
                    "section_title": law_chunk.section_title,
                    "article": law_chunk.article,
                    "article_title": law_chunk.article_title,
                    # Normalized numbers for filtering
                    "chapter_num": law_chunk.chapter_num,
                    "section_num": law_chunk.section_num,
                    "article_num": law_chunk.article_num,
                    "clause_num": law_chunk.clause_num,
                    "clause": law_chunk.clause_num,  # Alias for backward compat
                    "point": law_chunk.point,
                    # Context
                    "parent_article_heading": law_chunk.parent_article_heading,
                    # Pages (accurate from pdfplumber page index)
                    "page": law_chunk.page_start,  # For backward compat
                    "page_start": law_chunk.page_start,
                    "page_end": law_chunk.page_end,
                }
                points.append((str(uuid.uuid4()), vec, payload))

    else:
        # Original simple chunking
        logger.info(f"Using simple chunking for document {document_id}")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        for page_num, page_text in iter_pages_text(pdf_path):
            chunks = splitter.split_text(page_text)
            for i, chunk_text in enumerate(chunks):
                ch = Chunk(document_id=document_id, page=page_num, chunk_index=i, text=chunk_text)
                db.add(ch)
                db.flush()

                vec = embeddings.embed_query(chunk_text)
                # Generate stable chunk ID
                stable_id = generate_stable_chunk_id(
                    document_id=document_id,
                    page_start=page_num,
                    text=chunk_text,
                    chunk_index=i,
                )
                payload = {
                    "chunk_id": stable_id,
                    "document_id": document_id,
                    "filename": doc.filename,
                    "page": page_num,
                    "page_start": page_num,
                    "page_end": page_num,
                    "chunk_index": i,
                    "text": chunk_text,
                }
                points.append((str(uuid.uuid4()), vec, payload))

    db.commit()
    if points:
        upsert_points(points)
        logger.info(f"Upserted {len(points)} points to Qdrant for document {document_id}")

    # Rebuild BM25 index for this document
    if settings.enable_hybrid:
        try:
            from app.services.hybrid_retriever import rebuild_bm25_index
            rebuild_bm25_index([document_id])
            logger.info(f"BM25 index rebuilt for document {document_id}")
        except Exception as e:
            logger.warning(f"Failed to rebuild BM25 index: {e}")

    doc.status = "done"
    db.commit()
