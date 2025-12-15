"""
Hybrid retrieval combining TRUE BM25 (keyword) and Vector (semantic) search
Uses rank_bm25 for real BM25 scoring with disk-based index caching
"""
import logging
import pickle
import hashlib
import numpy as np
from pathlib import Path
from typing import Any, List, Optional, Dict, Tuple
from dataclasses import dataclass
from qdrant_client.http import models as qm

try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    BM25Okapi = None
    HAS_BM25 = False

from app.core.config import settings
from app.services.qdrant_store import get_qdrant_client
from app.services.embeddings import get_embeddings

logger = logging.getLogger(__name__)

# BM25 index cache directory
BM25_INDEX_DIR = Path("data/bm25_cache")  # Relative to project root
BM25_INDEX_DIR.mkdir(parents=True, exist_ok=True)


# === UNIFIED FILTER FUNCTIONS ===

def build_qdrant_filter(
    document_ids: Optional[List[int]] = None,
    filters: Optional[Dict[str, Any]] = None
) -> Optional[qm.Filter]:
    """
    Build Qdrant Filter object from standard filter schema

    Args:
        document_ids: List of document IDs to filter by
        filters: Additional metadata filters, e.g.:
            {
                "article_num": 10,
                "clause_num": 2,
                "point": "a",
                "page_start": 5
            }

    Returns:
        Qdrant Filter object or None if no filters
    """
    must_conditions = []

    # Document ID filter
    if document_ids:
        must_conditions.append(
            qm.FieldCondition(key="document_id", match=qm.MatchAny(any=document_ids))
        )

    # Metadata filters
    if filters:
        for key, value in filters.items():
            must_conditions.append(
                qm.FieldCondition(key=key, match=qm.MatchValue(value=value))
            )

    return qm.Filter(must=must_conditions) if must_conditions else None


def apply_filters_to_chunk(
    chunk_data: Dict[str, Any],
    document_ids: Optional[List[int]] = None,
    filters: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Check if a chunk matches filter criteria (for BM25 post-filtering)

    Args:
        chunk_data: Chunk payload dictionary
        document_ids: List of allowed document IDs
        filters: Metadata filters to match

    Returns:
        True if chunk passes all filters, False otherwise
    """
    # Check document_ids filter
    if document_ids:
        chunk_doc_id = chunk_data.get("document_id")
        if chunk_doc_id not in document_ids:
            return False

    # Check metadata filters
    if filters:
        for key, value in filters.items():
            if chunk_data.get(key) != value:
                return False

    return True


@dataclass
class RetrievedChunk:
    """Unified chunk from retrieval"""
    text: str
    score: float
    document_id: int
    filename: str
    chunk_id: Optional[str] = None  # Unique ID for deduplication
    # Law metadata (optional)
    chapter: Optional[str] = None
    section: Optional[str] = None
    article: Optional[str] = None
    article_num: Optional[int] = None  # Normalized article number
    clause: Optional[int] = None
    clause_num: Optional[int] = None  # Same as clause (for consistency)
    point: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None

    @classmethod
    def from_qdrant_point(cls, point: qm.ScoredPoint) -> "RetrievedChunk":
        """Create from Qdrant scored point"""
        payload = point.payload or {}
        return cls(
            text=payload.get("text", ""),
            score=point.score,
            document_id=int(payload.get("document_id", 0)),
            filename=payload.get("filename", "unknown"),
            chunk_id=payload.get("chunk_id") or str(point.id),
            chapter=payload.get("chapter"),
            section=payload.get("section"),
            article=payload.get("article"),
            article_num=payload.get("article_num"),
            clause=payload.get("clause") or payload.get("clause_num"),
            clause_num=payload.get("clause_num") or payload.get("clause"),
            point=payload.get("point"),
            page_start=payload.get("page_start") or payload.get("page"),
            page_end=payload.get("page_end") or payload.get("page"),
        )

    def get_citation(self) -> str:
        """Generate citation string"""
        parts = []
        parts.append(f"Doc {self.document_id}")
        parts.append(self.filename)

        law_parts = []
        if self.article:
            law_parts.append(self.article)
        if self.clause or self.clause_num:
            law_parts.append(f"Khoản {self.clause or self.clause_num}")
        if self.point:
            law_parts.append(f"Điểm {self.point}")

        if law_parts:
            parts.append(" ".join(law_parts))
        elif self.page_start:
            parts.append(f"Trang {self.page_start}")

        return " | ".join(parts)


class BM25IndexManager:
    """Manage BM25 index building, caching, and loading"""

    @staticmethod
    def _get_index_path(document_ids: Optional[List[int]] = None) -> Path:
        """Get cache path for BM25 index"""
        if document_ids:
            # Hash document IDs for consistent cache key
            key = hashlib.md5(str(sorted(document_ids)).encode()).hexdigest()
            return BM25_INDEX_DIR / f"bm25_docs_{key}.pkl"
        else:
            return BM25_INDEX_DIR / "bm25_global.pkl"

    @staticmethod
    def build_index(corpus_chunks: List[Dict]) -> Tuple[BM25Okapi, List[Dict]]:
        """
        Build BM25 index from corpus

        Args:
            corpus_chunks: List of chunk dicts with 'text' field

        Returns:
            (BM25 index, chunk metadata list)
        """
        if not HAS_BM25:
            raise RuntimeError("rank-bm25 not installed. Install with: pip install rank-bm25")

        # Tokenize corpus (simple split for now)
        tokenized_corpus = [chunk["text"].lower().split() for chunk in corpus_chunks]

        # Build BM25 index
        bm25 = BM25Okapi(tokenized_corpus)

        logger.info(f"Built BM25 index with {len(corpus_chunks)} documents")
        return bm25, corpus_chunks

    @staticmethod
    def save_index(bm25: BM25Okapi, chunks: List[Dict], document_ids: Optional[List[int]] = None):
        """Save BM25 index to disk"""
        path = BM25IndexManager._get_index_path(document_ids)

        with open(path, 'wb') as f:
            pickle.dump({'bm25': bm25, 'chunks': chunks}, f)

        logger.info(f"Saved BM25 index to {path}")

    @staticmethod
    def load_index(document_ids: Optional[List[int]] = None) -> Optional[Tuple[BM25Okapi, List[Dict]]]:
        """Load BM25 index from disk"""
        path = BM25IndexManager._get_index_path(document_ids)

        if not path.exists():
            logger.debug(f"BM25 index not found at {path}")
            return None

        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            logger.info(f"Loaded BM25 index from {path}")
            return data['bm25'], data['chunks']
        except Exception as e:
            logger.error(f"Error loading BM25 index: {e}")
            return None


class HybridRetriever:
    """Hybrid retriever combining TRUE BM25 and vector search"""

    def __init__(
        self,
        bm25_weight: float = None,
        vector_weight: float = None,
        top_k: int = None,
    ):
        self.bm25_weight = bm25_weight or settings.bm25_weight
        self.vector_weight = vector_weight or settings.vector_weight
        self.top_k = top_k or settings.top_k

        # Normalize weights (guard against zero)
        total = self.bm25_weight + self.vector_weight
        if total <= 0:
            raise ValueError("BM25 and vector weights must sum to > 0")
        self.bm25_weight /= total
        self.vector_weight /= total

        self.client = get_qdrant_client()
        self.embeddings = get_embeddings()
        self.bm25_index_manager = BM25IndexManager()

        logger.info(
            f"HybridRetriever initialized: BM25={self.bm25_weight:.2f}, "
            f"Vector={self.vector_weight:.2f}, top_k={self.top_k}, "
            f"BM25_enabled={HAS_BM25}"
        )

    @staticmethod
    def normalize_vector_score(raw_score: float, metric: str = "cosine") -> float:
        """
        Normalize vector score to [0, 1] based on distance metric

        Args:
            raw_score: Raw similarity/distance score from Qdrant
            metric: Distance metric ("cosine", "dot", "euclidean")

        Returns:
            Normalized score in [0, 1]
        """
        if metric == "cosine":
            # Qdrant returns cosine similarity in [-1, 1]
            # Map to [0, 1]: (score + 1) / 2
            # Guard: clamp to [-1, 1] in case of numerical errors
            clamped = max(-1.0, min(1.0, raw_score))
            return (clamped + 1) / 2
        elif metric == "dot":
            # Dot product - unbounded, use sigmoid or min-max
            # For now, assume normalized embeddings → dot ≈ cosine
            clamped = max(-1.0, min(1.0, raw_score))
            return (clamped + 1) / 2
        elif metric == "euclidean":
            # Euclidean distance - lower is better
            # Convert to similarity: 1 / (1 + distance)
            return 1.0 / (1.0 + abs(raw_score))
        else:
            # Unknown metric - assume already in [0, 1] and clamp
            return max(0.0, min(1.0, raw_score))

    @staticmethod
    def normalize_bm25_scores(scores: np.ndarray) -> np.ndarray:
        """
        Normalize BM25 scores to [0, 1] using min-max normalization

        Args:
            scores: Raw BM25 scores

        Returns:
            Normalized scores in [0, 1]
        """
        if len(scores) == 0:
            return scores

        max_score = scores.max()
        min_score = scores.min()

        # Guard against all zeros or single value
        if max_score - min_score < 1e-9:
            # All scores are the same - return uniform
            return np.ones_like(scores) * 0.5 if max_score > 0 else np.zeros_like(scores)

        # Min-max normalization to [0, 1]
        return (scores - min_score) / (max_score - min_score)

    def retrieve(
        self,
        query: str,
        document_ids: Optional[List[int]] = None,
        filters: Optional[dict] = None,
        top_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """
        Hybrid retrieval with TRUE BM25 + Vector

        Args:
            query: Search query
            document_ids: Filter by document IDs
            filters: Additional metadata filters (e.g., {"article_num": 10})
            top_k: Override default top_k

        Returns:
            List of retrieved chunks sorted by hybrid score
        """
        k = top_k or self.top_k

        # Build Qdrant filter using unified function
        qfilter = build_qdrant_filter(document_ids=document_ids, filters=filters)

        # 1. Vector search
        vector_results = self._vector_search(query, qfilter, k * 3)  # Fetch more for fusion

        # 2. BM25 search
        bm25_results = []
        if HAS_BM25 and settings.enable_hybrid:
            bm25_results = self._bm25_search(query, document_ids, filters, k * 3)

        # 3. Merge and re-rank
        merged = self._merge_results(vector_results, bm25_results, k)

        logger.info(
            f"Retrieved {len(merged)} chunks (vector={len(vector_results)}, bm25={len(bm25_results)})"
        )
        return merged

    def _vector_search(
        self, query: str, qfilter: Optional[qm.Filter], limit: int
    ) -> List[RetrievedChunk]:
        """Vector semantic search"""
        query_vec = self.embeddings.embed_query(query)

        results = self.client.search(
            collection_name=settings.qdrant_collection,
            query_vector=query_vec,
            limit=limit,
            with_payload=True,
            query_filter=qfilter,
        )

        # Normalize scores to [0, 1] using proper normalization
        chunks = []
        for r in results:
            chunk = RetrievedChunk.from_qdrant_point(r)
            # Normalize using static method (handles clamping, etc.)
            chunk.score = self.normalize_vector_score(chunk.score, metric="cosine")
            chunks.append(chunk)

        return chunks

    def _bm25_search(
        self,
        query: str,
        document_ids: Optional[List[int]],
        filters: Optional[dict],
        limit: int,
    ) -> List[RetrievedChunk]:
        """
        TRUE BM25 keyword search

        Args:
            query: Search query
            document_ids: Filter by documents
            filters: Additional filters
            limit: Max results

        Returns:
            List of scored chunks
        """
        # Try to load cached index
        bm25_data = self.bm25_index_manager.load_index(document_ids)

        if bm25_data is None:
            # Build index on-the-fly
            logger.info("BM25 index not found, building from Qdrant...")
            bm25_data = self._build_bm25_index(document_ids)

            if bm25_data is None:
                logger.warning("Failed to build BM25 index")
                return []

            # Cache for next time
            self.bm25_index_manager.save_index(bm25_data[0], bm25_data[1], document_ids)

        bm25, corpus_chunks = bm25_data

        # Tokenize query
        tokenized_query = query.lower().split()

        # Get BM25 scores
        scores = bm25.get_scores(tokenized_query)

        # Normalize scores to [0, 1] with guards
        scores = self.normalize_bm25_scores(scores)

        # Create scored chunks
        scored_chunks = []
        for i, (score, chunk_data) in enumerate(zip(scores, corpus_chunks)):
            if score < 0.01:  # Skip very low scores
                continue

            # Apply filters using unified function (ensures consistency with Vector search)
            if not apply_filters_to_chunk(chunk_data, document_ids=document_ids, filters=filters):
                continue

            scored_chunk = RetrievedChunk(
                text=chunk_data.get("text", ""),
                score=float(score),
                document_id=chunk_data.get("document_id", 0),
                filename=chunk_data.get("filename", "unknown"),
                chunk_id=chunk_data.get("chunk_id"),
                article=chunk_data.get("article"),
                article_num=chunk_data.get("article_num"),
                clause=chunk_data.get("clause"),
                clause_num=chunk_data.get("clause_num"),
                point=chunk_data.get("point"),
                page_start=chunk_data.get("page_start"),
                page_end=chunk_data.get("page_end"),
            )
            scored_chunks.append(scored_chunk)

        # Sort by score and return top results
        scored_chunks.sort(key=lambda x: x.score, reverse=True)
        return scored_chunks[:limit]

    def _build_bm25_index(
        self, document_ids: Optional[List[int]]
    ) -> Optional[Tuple[BM25Okapi, List[Dict]]]:
        """Build BM25 index from Qdrant corpus"""
        try:
            # Fetch all chunks from Qdrant (scroll) using unified filter
            qfilter = build_qdrant_filter(document_ids=document_ids)

            all_chunks = []
            offset = None

            while True:
                results, next_offset = self.client.scroll(
                    collection_name=settings.qdrant_collection,
                    scroll_filter=qfilter,
                    limit=1000,
                    offset=offset,
                    with_payload=True,
                )

                for point in results:
                    payload = point.payload or {}
                    all_chunks.append({
                        "text": payload.get("text", ""),
                        "chunk_id": payload.get("chunk_id") or str(point.id),
                        "document_id": payload.get("document_id"),
                        "filename": payload.get("filename"),
                        "article": payload.get("article"),
                        "article_num": payload.get("article_num"),
                        "clause": payload.get("clause"),
                        "clause_num": payload.get("clause_num"),
                        "point": payload.get("point"),
                        "page_start": payload.get("page_start") or payload.get("page"),
                        "page_end": payload.get("page_end") or payload.get("page"),
                    })

                if next_offset is None:
                    break
                offset = next_offset

            if not all_chunks:
                return None

            return self.bm25_index_manager.build_index(all_chunks)

        except Exception as e:
            logger.error(f"Error building BM25 index: {e}")
            return None

    def _merge_results(
        self,
        vector_results: List[RetrievedChunk],
        bm25_results: List[RetrievedChunk],
        top_k: int,
    ) -> List[RetrievedChunk]:
        """
        Merge and re-rank results using weighted scores
        Deduplicates by chunk_id and handles tie-breaking
        """
        # Create lookup by chunk_id for proper deduplication
        merged_map: Dict[str, RetrievedChunk] = {}

        # Add vector results
        for chunk in vector_results:
            key = chunk.chunk_id or chunk.text[:100]
            if key not in merged_map:
                chunk.score = chunk.score * self.vector_weight
                merged_map[key] = chunk
            else:
                merged_map[key].score += chunk.score * self.vector_weight

        # Add BM25 results
        for chunk in bm25_results:
            key = chunk.chunk_id or chunk.text[:100]
            if key not in merged_map:
                chunk.score = chunk.score * self.bm25_weight
                merged_map[key] = chunk
            else:
                merged_map[key].score += chunk.score * self.bm25_weight

        # Sort by merged score and return top_k
        merged_list = list(merged_map.values())
        merged_list.sort(key=lambda x: x.score, reverse=True)

        return merged_list[:top_k]


# Utility function for rebuilding BM25 index after ingestion
def rebuild_bm25_index(document_ids: Optional[List[int]] = None):
    """
    Rebuild BM25 index for given documents (or all documents if None)
    Call this after ingesting new documents
    """
    if not HAS_BM25:
        logger.warning("rank-bm25 not installed, skipping index rebuild")
        return

    retriever = HybridRetriever()
    bm25_data = retriever._build_bm25_index(document_ids)

    if bm25_data:
        BM25IndexManager.save_index(bm25_data[0], bm25_data[1], document_ids)
        logger.info(f"BM25 index rebuilt successfully for documents: {document_ids or 'all'}")
    else:
        logger.error("Failed to rebuild BM25 index")
