"""
Demo script to test RAG with 5 sample questions
Shows before/after comparison if baseline exists
Usage: python demo_rag.py
"""
import sys
import logging
from pathlib import Path
from typing import List, Tuple

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add app to path
sys.path.insert(0, str(Path(__file__).parent))

from app.db.session import SessionLocal
from app.services.rag import answer_question_graph
from app.schemas import Citation


# Sample questions
SAMPLE_QUESTIONS = [
    "Điều 10 quy định về gì?",
    "Điều kiện kinh doanh bất động sản là gì?",
    "Quy định về dịch vụ môi giới ở trang nào?",
    "Trong trường hợp nào cần có giấy phép?",
    "Tài liệu này có bao nhiêu trang?",
]


def format_citation(c: Citation) -> str:
    """Format citation for display"""
    parts = [f"Doc {c.document_id}", c.filename]
    if c.article:
        parts.append(c.article)
    if c.clause:
        parts.append(f"Khoản {c.clause}")
    if c.page:
        parts.append(f"Trang {c.page}")
    return " | ".join(parts)


def run_demo():
    """Run demo with sample questions"""
    print("\n" + "="*80)
    print("RAG PDF ASSISTANT - DEMO WITH ENHANCED FEATURES")
    print("="*80)

    db = SessionLocal()
    try:
        for i, question in enumerate(SAMPLE_QUESTIONS, 1):
            print(f"\n{'─'*80}")
            print(f"Question {i}/{len(SAMPLE_QUESTIONS)}: {question}")
            print(f"{'─'*80}")

            try:
                answer, citations = answer_question_graph(db, question)

                print(f"\n📝 Answer:")
                print(f"{answer}\n")

                if citations:
                    print(f"📚 Citations ({len(citations)}):")
                    for j, c in enumerate(citations[:5], 1):  # Show max 5
                        print(f"  {j}. {format_citation(c)}")
                        print(f"     → {c.snippet[:100]}...")
                else:
                    print(f"📚 Citations: None")

            except Exception as e:
                logger.error(f"Error processing question: {e}", exc_info=True)
                print(f"❌ Error: {e}")

        print("\n" + "="*80)
        print("✅ DEMO COMPLETE")
        print("="*80)

        print("\n💡 FEATURES DEMONSTRATED:")
        print("  ✓ Law-specific chunking (Điều/Khoản/Điểm)")
        print("  ✓ Hybrid retrieval (BM25 + Vector)")
        print("  ✓ Task-specific routing & prompts")
        print("  ✓ Structured citations with law metadata")
        print("  ✓ Hallucination detection")

        print("\n📊 To run full evaluation: python run_eval.py")

    finally:
        db.close()


if __name__ == "__main__":
    run_demo()
