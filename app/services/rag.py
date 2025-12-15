import logging
from typing import List, Optional, Tuple
from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.llm import get_llm
from app.services.hybrid_retriever import HybridRetriever
from app.services.task_router import get_router
from app.services.prompts import get_prompt, format_context_chunks
from app.services.answer_formatter import AnswerFormatter
from app.db.models import Document
from app.schemas import Citation

logger = logging.getLogger(__name__)

def answer_question(db: Session, question: str, document_ids: Optional[List[int]] = None) -> Tuple[str, List[Citation]]:
    """
    Enhanced answer_question with:
    - Task routing
    - Hybrid retrieval
    - Task-specific prompts
    - Answer formatting + anti-hallucination
    """
    logger.info(f"Processing question: {question[:100]}")

    # Validate document IDs
    if document_ids:
        existing = {d.id for d in db.query(Document).filter(Document.id.in_(document_ids)).all()}
        document_ids = [i for i in document_ids if i in existing] or None

    # 1. Route task
    if settings.enable_task_router:
        router = get_router(mode=settings.router_mode)
        router_output = router.route(question)
        logger.info(f"Task routed: {router_output.to_dict()}")
    else:
        from app.services.task_router import RouterOutput, TaskType
        router_output = RouterOutput(
            task_type=TaskType.GENERAL,
            needs_citation=True,
            retrieval_mode="hybrid",
            top_k=settings.top_k,
            original_query=question,
        )

    # 2. Retrieve context
    if settings.enable_hybrid and router_output.retrieval_mode == "hybrid":
        retriever = HybridRetriever(top_k=router_output.top_k)
        chunks = retriever.retrieve(
            query=question,
            document_ids=document_ids,
            filters=router_output.filters,
        )
    else:
        # Fallback to simple vector search
        from app.services.qdrant_store import get_qdrant_client, ensure_collection
        from app.services.embeddings import get_embeddings
        from qdrant_client.http import models as qm

        ensure_collection()
        client = get_qdrant_client()
        embeddings = get_embeddings()

        must = []
        if document_ids:
            must.append(qm.FieldCondition(key="document_id", match=qm.MatchAny(any=document_ids)))
        qfilter = qm.Filter(must=must) if must else None

        qvec = embeddings.embed_query(question)
        results = client.search(
            collection_name=settings.qdrant_collection,
            query_vector=qvec,
            limit=router_output.top_k,
            with_payload=True,
            query_filter=qfilter,
        )

        from app.services.hybrid_retriever import RetrievedChunk
        chunks = [RetrievedChunk.from_qdrant_point(r) for r in results]

    if not chunks:
        logger.warning("No chunks retrieved")
        return ("Không tìm thấy thông tin phù hợp trong tài liệu đã cung cấp."), []

    # 3. Build context and generate prompt
    context_str = format_context_chunks(chunks, max_chunks=settings.max_context_chunks)
    prompt = get_prompt(router_output.task_type, context_str, question)

    logger.debug(f"Prompt length: {len(prompt)} chars")

    # 4. Generate answer
    llm = get_llm()
    resp = llm.invoke(prompt)
    raw_answer = getattr(resp, "content", str(resp)).strip()

    # IMPORTANT: HuggingFace text-generation returns prompt + generated text
    # We need to strip the prompt to get only the generated answer
    if settings.llm_provider.lower() in ["huggingface", "hf"]:
        # Remove the prompt from the response
        if raw_answer.startswith(prompt):
            raw_answer = raw_answer[len(prompt):].strip()
        # Alternative: try to extract text after "Trả lời:" marker
        elif "Trả lời:" in raw_answer:
            parts = raw_answer.split("Trả lời:", 1)
            if len(parts) > 1:
                raw_answer = parts[1].strip()

    # 5. Format answer and check hallucination
    formatter = AnswerFormatter()
    formatted = formatter.format_answer(
        raw_answer=raw_answer,
        context_chunks=chunks,
        needs_citation=router_output.needs_citation,
    )

    logger.info(
        f"Answer generated: confidence={formatted.confidence}, "
        f"hallucination={formatted.has_hallucination}, "
        f"citations={len(formatted.citations)}"
    )

    return formatted.answer, formatted.citations

def answer_question_graph(db: Session, question: str, document_ids: Optional[List[int]] = None):
    """
    LangGraph wrapper for the enhanced RAG pipeline.
    Now uses the new answer_question implementation.
    """
    # Simply delegate to the enhanced answer_question
    return answer_question(db, question, document_ids)
