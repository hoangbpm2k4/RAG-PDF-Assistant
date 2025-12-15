"""
Lightweight evaluation harness for RAG system

Supports two evaluation modes:
1. retrieval_eval: Measures retriever quality WITHOUT LLM (recall@k, keyword coverage in chunks)
2. generation_eval: Measures full RAG pipeline WITH LLM (answer quality, citations, hallucination)
"""
import json
import csv
import logging
from pathlib import Path
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass, asdict
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class EvalQuestion:
    """Test question with expected metadata"""
    question: str
    expected_citations: Optional[List[str]] = None  # e.g., ["Điều 10", "Điều 25"]
    expected_keywords: Optional[List[str]] = None  # Keywords that should appear in answer
    category: Optional[str] = None  # e.g., "locate", "definition"


@dataclass
class RetrievalEvalResult:
    """Retrieval-only evaluation result (no LLM)"""
    question: str
    num_retrieved: int
    # Retrieval metrics
    citation_recall_at_k: float  # Recall of expected citations in top-k
    keyword_coverage: float  # % of expected keywords in retrieved chunks
    # Timing
    latency_ms: float


@dataclass
class GenerationEvalResult:
    """Full RAG evaluation result (with LLM)"""
    question: str
    answer: str
    citations: List[Dict]
    # Generation metrics
    has_citation: bool
    citation_recall: float  # Recall of expected citations in final answer citations
    keyword_hit_rate: float  # % of expected keywords in answer
    hallucination_detected: bool
    confidence: str
    # Timing
    latency_ms: float


class EvalHarness:
    """Lightweight evaluation harness for RAG with separate retrieval and generation eval"""

    def __init__(self):
        self.retrieval_results: List[RetrievalEvalResult] = []
        self.generation_results: List[GenerationEvalResult] = []

    def load_questions(self, jsonl_path: str) -> List[EvalQuestion]:
        """
        Load test questions from JSONL file

        Format:
        {"question": "...", "expected_citations": ["Điều 10"], "expected_keywords": ["..."], "category": "locate"}
        """
        questions = []
        path = Path(jsonl_path)

        if not path.exists():
            logger.warning(f"Questions file not found: {jsonl_path}")
            return []

        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    questions.append(EvalQuestion(
                        question=data['question'],
                        expected_citations=data.get('expected_citations'),
                        expected_keywords=data.get('expected_keywords'),
                        category=data.get('category'),
                    ))
                except Exception as e:
                    logger.error(f"Error parsing line {line_num}: {e}")

        logger.info(f"Loaded {len(questions)} test questions from {jsonl_path}")
        return questions

    def retrieval_eval(
        self,
        retriever_fn: Callable,  # (db, question) -> List[retrieved_chunks]
        db,
        questions: List[EvalQuestion],
    ) -> Dict:
        """
        Evaluate retriever quality WITHOUT running LLM

        Measures:
        - recall@k: % of expected citations retrieved in top-k
        - keyword_coverage: % of expected keywords appearing in retrieved chunks

        Args:
            retriever_fn: Function that takes (db, question) and returns list of retrieved chunks
            db: Database session
            questions: List of test questions

        Returns:
            Summary metrics dict
        """
        import time

        self.retrieval_results = []

        for i, q in enumerate(questions, 1):
            logger.info(f"[Retrieval Eval] Question {i}/{len(questions)}: {q.question[:50]}...")

            start = time.time()
            try:
                retrieved_chunks = retriever_fn(db, q.question)
                latency_ms = (time.time() - start) * 1000
            except Exception as e:
                logger.error(f"Error retrieving for question: {e}")
                retrieved_chunks = []
                latency_ms = 0

            # Compute retrieval metrics
            citation_recall_at_k = self._compute_retrieval_recall(q, retrieved_chunks)
            keyword_coverage = self._compute_keyword_coverage(q, retrieved_chunks)

            result = RetrievalEvalResult(
                question=q.question,
                num_retrieved=len(retrieved_chunks),
                citation_recall_at_k=citation_recall_at_k,
                keyword_coverage=keyword_coverage,
                latency_ms=latency_ms,
            )

            self.retrieval_results.append(result)

        # Compute summary
        summary = self._compute_retrieval_summary()
        return summary

    def generation_eval(
        self,
        answer_fn: Callable,  # (db, question) -> (answer, citations, confidence)
        db,
        questions: List[EvalQuestion],
    ) -> Dict:
        """
        Evaluate full RAG pipeline WITH LLM

        Measures:
        - has_citation_rate: % of answers with citations
        - citation_recall: recall of expected citations in final answer
        - keyword_hit_rate: % of expected keywords in generated answer
        - hallucination_rate: % of answers with detected hallucinations

        Args:
            answer_fn: Function that takes (db, question) and returns (answer, citations, confidence)
            db: Database session
            questions: List of test questions

        Returns:
            Summary metrics dict
        """
        import time

        self.generation_results = []

        for i, q in enumerate(questions, 1):
            logger.info(f"[Generation Eval] Question {i}/{len(questions)}: {q.question[:50]}...")

            start = time.time()
            try:
                result_tuple = answer_fn(db, q.question)
                # Handle both (answer, citations) and (answer, citations, confidence)
                if len(result_tuple) == 3:
                    answer, citations, confidence = result_tuple
                else:
                    answer, citations = result_tuple
                    confidence = "unknown"
                latency_ms = (time.time() - start) * 1000
            except Exception as e:
                logger.error(f"Error answering question: {e}")
                answer = ""
                citations = []
                confidence = "unknown"
                latency_ms = 0

            # Compute generation metrics
            has_citation = len(citations) > 0
            citation_recall = self._compute_citation_recall(q, citations)
            keyword_hit_rate = self._compute_keyword_hit(q, answer)
            hallucination_detected = self._check_simple_hallucination(answer, citations)

            result = GenerationEvalResult(
                question=q.question,
                answer=answer,
                citations=[{"doc_id": c.document_id, "article": getattr(c, 'article', None), "page": c.page} for c in citations],
                has_citation=has_citation,
                citation_recall=citation_recall,
                keyword_hit_rate=keyword_hit_rate,
                hallucination_detected=hallucination_detected,
                confidence=confidence,
                latency_ms=latency_ms,
            )

            self.generation_results.append(result)

        # Compute summary
        summary = self._compute_generation_summary()
        return summary

    def _compute_retrieval_recall(self, question: EvalQuestion, chunks: List) -> float:
        """
        Compute recall@k: % of expected citations in retrieved chunks (NO LLM)

        Args:
            question: Question with expected_citations
            chunks: Retrieved chunks (RetrievedChunk objects with .article attribute)

        Returns:
            Recall score [0, 1]
        """
        if not question.expected_citations:
            return 1.0  # No ground truth, assume perfect

        if not chunks:
            return 0.0

        # Extract articles from retrieved chunks
        retrieved_articles = set()
        for chunk in chunks:
            article = getattr(chunk, 'article', None)
            if article:
                retrieved_articles.add(article)

        # Check overlap with expected citations
        expected = set(question.expected_citations)
        found = expected & retrieved_articles

        recall = len(found) / len(expected) if expected else 0.0
        return recall

    def _compute_keyword_coverage(self, question: EvalQuestion, chunks: List) -> float:
        """
        Compute keyword coverage: % of expected keywords in retrieved chunks (NO LLM)

        Args:
            question: Question with expected_keywords
            chunks: Retrieved chunks

        Returns:
            Coverage score [0, 1]
        """
        if not question.expected_keywords:
            return 1.0

        if not chunks:
            return 0.0

        # Combine all chunk text
        all_text = " ".join([getattr(chunk, 'text', '') for chunk in chunks]).lower()

        # Check how many keywords appear
        hits = sum(1 for kw in question.expected_keywords if kw.lower() in all_text)
        coverage = hits / len(question.expected_keywords)
        return coverage

    def _compute_citation_recall(self, question: EvalQuestion, citations: List) -> float:
        """Compute recall of expected citations in final answer citations (WITH LLM)"""
        if not question.expected_citations:
            return 1.0  # No expected citations, assume perfect

        if not citations:
            return 0.0

        # Extract article numbers from citations
        retrieved_articles = set()
        for c in citations:
            article = getattr(c, 'article', None)
            if article:
                retrieved_articles.add(article)

        # Check how many expected citations were found
        expected = set(question.expected_citations)
        found = expected & retrieved_articles

        recall = len(found) / len(expected) if expected else 0.0
        return recall

    def _compute_keyword_hit(self, question: EvalQuestion, answer: str) -> float:
        """Compute % of expected keywords in answer"""
        if not question.expected_keywords:
            return 1.0

        answer_lower = answer.lower()
        hits = sum(1 for kw in question.expected_keywords if kw.lower() in answer_lower)
        hit_rate = hits / len(question.expected_keywords)
        return hit_rate

    def _check_simple_hallucination(self, answer: str, citations: List) -> bool:
        """Simple hallucination check: answer too long vs citations"""
        if not citations:
            return False

        # If answer is very long (>500 chars) but only 1-2 citations, likely hallucination
        if len(answer) > 500 and len(citations) <= 2:
            return True

        return False

    def _compute_retrieval_summary(self) -> Dict:
        """Compute summary metrics for retrieval evaluation (NO LLM)"""
        if not self.retrieval_results:
            return {}

        total = len(self.retrieval_results)
        avg_recall_at_k = sum(r.citation_recall_at_k for r in self.retrieval_results) / total
        avg_keyword_coverage = sum(r.keyword_coverage for r in self.retrieval_results) / total
        avg_num_retrieved = sum(r.num_retrieved for r in self.retrieval_results) / total
        avg_latency = sum(r.latency_ms for r in self.retrieval_results) / total

        summary = {
            "eval_type": "retrieval",
            "total_questions": total,
            "avg_recall_at_k": avg_recall_at_k,
            "avg_keyword_coverage": avg_keyword_coverage,
            "avg_num_retrieved": avg_num_retrieved,
            "avg_latency_ms": avg_latency,
        }

        logger.info(f"Retrieval evaluation summary: {summary}")
        return summary

    def _compute_generation_summary(self) -> Dict:
        """Compute summary metrics for generation evaluation (WITH LLM)"""
        if not self.generation_results:
            return {}

        total = len(self.generation_results)
        has_citation_count = sum(1 for r in self.generation_results if r.has_citation)
        avg_citation_recall = sum(r.citation_recall for r in self.generation_results) / total
        avg_keyword_hit = sum(r.keyword_hit_rate for r in self.generation_results) / total
        hallucination_count = sum(1 for r in self.generation_results if r.hallucination_detected)
        avg_latency = sum(r.latency_ms for r in self.generation_results) / total

        summary = {
            "eval_type": "generation",
            "total_questions": total,
            "has_citation_rate": has_citation_count / total,
            "avg_citation_recall": avg_citation_recall,
            "avg_keyword_hit_rate": avg_keyword_hit,
            "hallucination_rate": hallucination_count / total,
            "avg_latency_ms": avg_latency,
        }

        logger.info(f"Generation evaluation summary: {summary}")
        return summary

    def save_results(self, csv_path: str, mode: str = "generation"):
        """
        Save results to CSV

        Args:
            csv_path: Path to save CSV
            mode: "retrieval" or "generation"
        """
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if mode == "retrieval":
            if not self.retrieval_results:
                logger.warning("No retrieval results to save")
                return

            with open(path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=[
                    'question', 'num_retrieved', 'citation_recall_at_k',
                    'keyword_coverage', 'latency_ms'
                ])
                writer.writeheader()

                for r in self.retrieval_results:
                    writer.writerow({
                        'question': r.question,
                        'num_retrieved': r.num_retrieved,
                        'citation_recall_at_k': f"{r.citation_recall_at_k:.2f}",
                        'keyword_coverage': f"{r.keyword_coverage:.2f}",
                        'latency_ms': f"{r.latency_ms:.1f}",
                    })

            logger.info(f"Retrieval results saved to {csv_path}")

        elif mode == "generation":
            if not self.generation_results:
                logger.warning("No generation results to save")
                return

            with open(path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=[
                    'question', 'answer', 'has_citation', 'citation_recall',
                    'keyword_hit_rate', 'hallucination_detected', 'latency_ms'
                ])
                writer.writeheader()

                for r in self.generation_results:
                    writer.writerow({
                        'question': r.question,
                        'answer': r.answer[:200],  # Truncate for CSV
                        'has_citation': r.has_citation,
                        'citation_recall': f"{r.citation_recall:.2f}",
                        'keyword_hit_rate': f"{r.keyword_hit_rate:.2f}",
                        'hallucination_detected': r.hallucination_detected,
                        'latency_ms': f"{r.latency_ms:.1f}",
                    })

            logger.info(f"Generation results saved to {csv_path}")
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'retrieval' or 'generation'")

    def print_report(self, mode: str = "both"):
        """
        Print evaluation report to console

        Args:
            mode: "retrieval", "generation", or "both"
        """
        if mode in ["retrieval", "both"] and self.retrieval_results:
            summary = self._compute_retrieval_summary()

            print("\n" + "="*70)
            print("RETRIEVAL EVALUATION REPORT (NO LLM)")
            print("="*70)
            print(f"Total questions: {summary['total_questions']}")
            print(f"Avg recall@k: {summary['avg_recall_at_k']:.1%}")
            print(f"Avg keyword coverage: {summary['avg_keyword_coverage']:.1%}")
            print(f"Avg num retrieved: {summary['avg_num_retrieved']:.1f}")
            print(f"Avg latency: {summary['avg_latency_ms']:.1f} ms")
            print("="*70)

            # Print detailed results
            print("\nDETAILED RETRIEVAL RESULTS:")
            for i, r in enumerate(self.retrieval_results, 1):
                print(f"\n{i}. {r.question}")
                print(f"   Retrieved: {r.num_retrieved} chunks")
                print(f"   Citation recall@k: {r.citation_recall_at_k:.1%}, "
                      f"Keyword coverage: {r.keyword_coverage:.1%}")

        if mode in ["generation", "both"] and self.generation_results:
            summary = self._compute_generation_summary()

            print("\n" + "="*70)
            print("GENERATION EVALUATION REPORT (WITH LLM)")
            print("="*70)
            print(f"Total questions: {summary['total_questions']}")
            print(f"Has citation rate: {summary['has_citation_rate']:.1%}")
            print(f"Avg citation recall: {summary['avg_citation_recall']:.1%}")
            print(f"Avg keyword hit rate: {summary['avg_keyword_hit_rate']:.1%}")
            print(f"Hallucination rate: {summary['hallucination_rate']:.1%}")
            print(f"Avg latency: {summary['avg_latency_ms']:.1f} ms")
            print("="*70)

            # Print detailed results
            print("\nDETAILED GENERATION RESULTS:")
            for i, r in enumerate(self.generation_results, 1):
                print(f"\n{i}. {r.question}")
                print(f"   Answer: {r.answer[:150]}...")
                print(f"   Citations: {len(r.citations)}, Recall: {r.citation_recall:.1%}, "
                      f"Keyword Hit: {r.keyword_hit_rate:.1%}")
                if r.hallucination_detected:
                    print(f"   ⚠️ Hallucination detected")

        if mode not in ["retrieval", "generation", "both"]:
            print(f"Unknown mode: {mode}. Use 'retrieval', 'generation', or 'both'")
