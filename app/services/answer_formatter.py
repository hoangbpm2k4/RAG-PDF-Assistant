"""
Answer formatting and hallucination prevention
"""
import logging
import re
from dataclasses import dataclass
from typing import List

from app.schemas import Citation

logger = logging.getLogger(__name__)


@dataclass
class FormattedAnswer:
    """Structured answer output"""
    answer: str
    citations: List[Citation]
    has_hallucination: bool = False
    confidence: str = "high"  # "high", "medium", "low"


class AnswerFormatter:
    """Format LLM output and check for hallucinations"""

    # Phrases indicating uncertainty or lack of info
    UNCERTAINTY_PHRASES = [
        "không tìm thấy",
        "không đủ thông tin",
        "không rõ",
        "không xác định",
        "không có thông tin",
        "tài liệu không đề cập",
    ]

    def __init__(self):
        pass

    def format_answer(
        self,
        raw_answer: str,
        context_chunks: List,
        needs_citation: bool = True,
    ) -> FormattedAnswer:
        """
        Format answer and generate citations

        Args:
            raw_answer: Raw LLM output
            context_chunks: Retrieved chunks (RetrievedChunk objects)
            needs_citation: Whether citations are required

        Returns:
            FormattedAnswer with clean answer + citations
        """
        # Clean answer
        answer = self._clean_answer(raw_answer)

        # Generate citations from context chunks
        citations = []
        if needs_citation and context_chunks:
            citations = self._generate_citations(context_chunks)

        # Check for hallucination
        has_hallucination = self._check_hallucination(answer, context_chunks)

        # Determine confidence
        confidence = self._determine_confidence(answer, citations)

        # If low confidence or hallucination, add disclaimer
        if has_hallucination or confidence == "low":
            if not any(phrase in answer.lower() for phrase in self.UNCERTAINTY_PHRASES):
                answer = f"{answer}\n\n(Lưu ý: Câu trả lời có thể không đầy đủ, vui lòng kiểm tra ngữ cảnh.)"

        return FormattedAnswer(
            answer=answer,
            citations=citations,
            has_hallucination=has_hallucination,
            confidence=confidence,
        )

    def _clean_answer(self, raw_answer: str) -> str:
        """Clean up LLM output"""
        answer = raw_answer.strip()

        # Remove common LLM artifacts
        answer = re.sub(r"^(Trả lời:|Answer:|A:)\s*", "", answer, flags=re.IGNORECASE)
        answer = re.sub(r"^Dựa trên (ngữ cảnh|tài liệu),?\s*", "", answer, flags=re.IGNORECASE)

        # Remove multiple newlines
        answer = re.sub(r"\n{3,}", "\n\n", answer)

        # No length limit - let LLM generate complete answers
        # (max_new_tokens in LLM config will control this instead)

        return answer.strip()

    def _generate_citations(self, chunks: List) -> List[Citation]:
        """Generate citation list from retrieved chunks"""
        citations = []
        seen = set()

        for chunk in chunks:
            # Create unique key to avoid duplicates
            key = (chunk.document_id, chunk.article, chunk.page_start)
            if key in seen:
                continue
            seen.add(key)

            # Get snippet (first 280 chars)
            snippet = chunk.text[:280].replace("\n", " ")

            # Build citation text
            citation_text = chunk.get_citation()

            citations.append(
                Citation(
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page=chunk.page_start or 0,
                    snippet=snippet,
                    # Add law-specific fields if available
                    article=chunk.article,
                    clause=chunk.clause,
                    point=chunk.point,
                )
            )

        return citations

    def _check_hallucination(self, answer: str, chunks: List) -> bool:
        """
        Simple hallucination check: verify answer tokens appear in context

        This is a heuristic approach. For production, consider more sophisticated methods.

        Args:
            answer: Generated answer
            chunks: Retrieved context chunks

        Returns:
            True if hallucination detected
        """
        if not chunks:
            return False

        # Skip check if answer is very short or uncertainty phrase
        if len(answer) < 20 or any(phrase in answer.lower() for phrase in self.UNCERTAINTY_PHRASES):
            return False

        # Combine all context text
        context_text = " ".join([chunk.text for chunk in chunks]).lower()

        # Extract content words from answer (ignore common words)
        answer_lower = answer.lower()
        content_words = self._extract_content_words(answer_lower)

        if not content_words:
            return False

        # Check how many content words appear in context
        found_count = sum(1 for word in content_words if word in context_text)
        coverage = found_count / len(content_words)

        # If less than 50% of content words found in context → likely hallucination
        if coverage < 0.5:
            logger.warning(f"Possible hallucination: only {coverage:.1%} of content words found in context")
            return True

        return False

    def _extract_content_words(self, text: str) -> List[str]:
        """
        Extract content words with improved Vietnamese tokenization
        Uses syllable-aware processing since Vietnamese is syllabic
        """
        # Extended Vietnamese stop words
        stop_words = {
            # Common function words
            "là", "của", "và", "có", "các", "được", "trong", "theo", "với", "để",
            "này", "đó", "khi", "về", "cho", "từ", "một", "người", "không", "tại",
            "bởi", "hoặc", "thì", "đã", "sẽ", "nếu", "vì", "như", "cũng", "còn",
            # Law-specific common words
            "điều", "khoản", "mục", "chương", "theo", "quy", "định",
            # Numbers and common terms
            "số", "năm", "ngày", "tháng", "đến", "giữa", "trên", "dưới",
        }

        # Normalize text
        text_lower = text.lower()

        # Extract syllables (Vietnamese words are space-separated syllables)
        # Use regex to capture Vietnamese syllables with diacritics
        syllables = re.findall(r'[a-záàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ]{2,}', text_lower)

        # Also extract multi-syllable PHRASES (2-3 words) with SPACE separator
        # This captures domain terms like "bất động sản", "kinh doanh"
        # FIXED: Use space instead of underscore to match actual text
        words = text_lower.split()
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words)-1)
                   if words[i] not in stop_words and words[i+1] not in stop_words]
        trigrams = [f"{words[i]} {words[i+1]} {words[i+2]}" for i in range(len(words)-2)
                    if all(w not in stop_words for w in [words[i], words[i+1], words[i+2]])]

        # Filter out stop words from syllables
        content_syllables = [s for s in syllables if s not in stop_words and len(s) >= 3]

        # Combine syllables and n-grams (limit to avoid explosion)
        all_terms = content_syllables + bigrams[:5] + trigrams[:3]

        return all_terms

    def _determine_confidence(self, answer: str, citations: List[Citation]) -> str:
        """Determine answer confidence level"""
        answer_lower = answer.lower()

        # Low confidence indicators
        if any(phrase in answer_lower for phrase in self.UNCERTAINTY_PHRASES):
            return "low"

        if not citations:
            return "low"

        if len(citations) < 2:
            return "medium"

        if len(answer) < 30:
            return "medium"

        return "high"
