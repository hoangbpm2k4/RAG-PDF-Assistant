"""
Law-specific text parser for Vietnamese legal documents.
Segments text by structure: Phần → Chương → Mục → Điều → Khoản → Điểm
With normalized numeric metadata and hierarchy context
"""
import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def parse_roman(roman: str) -> Optional[int]:
    """Parse Roman numeral to int"""
    roman_map = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
    result = 0
    prev = 0
    for char in reversed(roman.upper()):
        val = roman_map.get(char, 0)
        if val < prev:
            result -= val
        else:
            result += val
        prev = val
    return result if result > 0 else None


@dataclass
class LawChunk:
    """Structured chunk with normalized law metadata"""
    text: str
    # Display strings
    chapter: Optional[str] = None  # "CHƯƠNG I"
    chapter_title: Optional[str] = None
    section: Optional[str] = None  # "Mục 1"
    section_title: Optional[str] = None
    article: Optional[str] = None  # "Điều 10"
    article_title: Optional[str] = None

    # Normalized numbers for filtering
    chapter_num: Optional[int] = None  # 1, 2, 3...
    section_num: Optional[int] = None  # 1, 2, 3...
    article_num: Optional[int] = None  # 10, 25, 100...
    clause_num: Optional[int] = None  # 1, 2, 3 (khoản)
    point: Optional[str] = None  # "a", "b", "c" (điểm)

    # Hierarchy context (for small LLM understanding)
    parent_article_heading: Optional[str] = None  # e.g., "Điều 10. Điều kiện kinh doanh"

    # Page info
    page_start: Optional[int] = None
    page_end: Optional[int] = None

    def to_dict(self) -> Dict:
        """Convert to metadata dict for vectorstore"""
        return {
            "text": self.text,
            # Display strings
            "chapter": self.chapter,
            "chapter_title": self.chapter_title,
            "section": self.section,
            "section_title": self.section_title,
            "article": self.article,
            "article_title": self.article_title,
            # Normalized numbers
            "chapter_num": self.chapter_num,
            "section_num": self.section_num,
            "article_num": self.article_num,
            "clause_num": self.clause_num,
            "clause": self.clause_num,  # Alias for backward compat
            "point": self.point,
            # Context
            "parent_article_heading": self.parent_article_heading,
            # Pages
            "page_start": self.page_start,
            "page_end": self.page_end,
        }

    def get_citation(self) -> str:
        """Generate human-readable citation"""
        parts = []
        if self.article:
            parts.append(self.article)
        if self.clause_num:
            parts.append(f"Khoản {self.clause_num}")
        if self.point:
            parts.append(f"Điểm {self.point}")
        if self.section:
            parts.append(f"({self.section})")
        if self.chapter:
            parts.append(f"({self.chapter})")
        return " ".join(parts) if parts else "Không xác định"


class LawTextParser:
    """Parse Vietnamese legal text into structured chunks with hierarchy"""

    # Regex patterns for Vietnamese law structure
    # More patterns for variations
    PART_PATTERN = re.compile(r"^(PHẦN|Phần)\s+([IVXLCDM]+|[0-9]+)", re.IGNORECASE)
    CHAPTER_PATTERN = re.compile(r"^(CHƯƠNG|Chương)\s+([IVXLCDM]+)", re.IGNORECASE)
    SECTION_PATTERN = re.compile(r"^(MỤC|Mục)\s+(\d+)", re.IGNORECASE)
    SUBSECTION_PATTERN = re.compile(r"^(TIẾT|Tiết)\s+(\d+)", re.IGNORECASE)
    ARTICLE_PATTERN = re.compile(r"^(ĐIỀU|Điều)\s+(\d+)", re.IGNORECASE)
    CLAUSE_PATTERN = re.compile(r"^(\d+)\.\s+")  # "1. ", "2. "
    POINT_PATTERN = re.compile(r"^([a-z])\)\s+")  # "a) ", "b) "

    def __init__(self, min_chunk_chars: int = 50):
        self.min_chunk_chars = min_chunk_chars
        # Current context
        self.current_chapter = None
        self.current_chapter_num = None
        self.current_chapter_title = None
        self.current_section = None
        self.current_section_num = None
        self.current_section_title = None
        self.current_article = None
        self.current_article_num = None
        self.current_article_title = None
        self.current_article_heading = None  # Full heading: "Điều 10. Điều kiện..."

    def parse_page(self, page_text: str, page_num: int) -> List[LawChunk]:
        """Parse a single page into law chunks"""
        lines = page_text.split('\n')
        chunks: List[LawChunk] = []
        current_article_lines = []
        current_clause_num = None
        current_point = None

        for line in lines:
            line_stripped = line.strip()
            if not line_stripped:
                continue

            # Check for part (Phần)
            part_match = self.PART_PATTERN.match(line_stripped)
            if part_match:
                self._flush_article(chunks, current_article_lines, page_num, current_clause_num, current_point)
                current_article_lines = []
                # Don't track part for now, focus on Chương
                continue

            # Check for chapter
            chapter_match = self.CHAPTER_PATTERN.match(line_stripped)
            if chapter_match:
                self._flush_article(chunks, current_article_lines, page_num, current_clause_num, current_point)
                current_article_lines = []
                roman = chapter_match.group(2)
                self.current_chapter_num = parse_roman(roman)
                self.current_chapter = f"CHƯƠNG {roman}"
                # Next line might be title
                continue

            # Check for section (Mục)
            section_match = self.SECTION_PATTERN.match(line_stripped)
            if section_match:
                self._flush_article(chunks, current_article_lines, page_num, current_clause_num, current_point)
                current_article_lines = []
                section_num = int(section_match.group(2))
                self.current_section_num = section_num
                self.current_section = f"Mục {section_num}"
                continue

            # Check for article (Điều)
            article_match = self.ARTICLE_PATTERN.match(line_stripped)
            if article_match:
                # Flush previous article
                self._flush_article(chunks, current_article_lines, page_num, current_clause_num, current_point)
                current_article_lines = []
                current_clause_num = None
                current_point = None

                article_num = int(article_match.group(2))
                self.current_article_num = article_num
                self.current_article = f"Điều {article_num}"

                # Rest of line is article title
                title = line_stripped[article_match.end():].strip()
                # Remove trailing dots or colons
                title = re.sub(r'[:\.\s]+$', '', title)
                self.current_article_title = title

                # Store full heading for context
                self.current_article_heading = line_stripped

                current_article_lines.append(line_stripped)
                continue

            # Check for clause (Khoản) - FLUSH previous chunk before starting new clause
            clause_match = self.CLAUSE_PATTERN.match(line_stripped)
            if clause_match and self.current_article:
                # Flush previous clause/point chunk
                if current_article_lines:
                    self._flush_article(chunks, current_article_lines, page_num, current_clause_num, current_point)
                    current_article_lines = []

                # Start new clause
                current_clause_num = int(clause_match.group(1))
                current_point = None
                current_article_lines.append(line_stripped)
                continue

            # Check for point (Điểm) - FLUSH previous chunk before starting new point
            point_match = self.POINT_PATTERN.match(line_stripped)
            if point_match and self.current_article:
                # Flush previous point chunk
                if current_article_lines and current_point is not None:
                    self._flush_article(chunks, current_article_lines, page_num, current_clause_num, current_point)
                    current_article_lines = []

                # Start new point
                current_point = point_match.group(1)
                current_article_lines.append(line_stripped)
                continue

            # Regular content line
            if self.current_article:
                current_article_lines.append(line_stripped)

        # Flush remaining
        self._flush_article(chunks, current_article_lines, page_num, current_clause_num, current_point)

        return chunks

    def _flush_article(
        self,
        chunks: List[LawChunk],
        lines: List[str],
        page_num: int,
        clause_num: Optional[int],
        point: Optional[str]
    ):
        """Flush current article to chunks list with hierarchy context"""
        if not lines:
            return

        text = "\n".join(lines).strip()

        # Add parent article heading as context if chunking at clause/point level
        if clause_num or point:
            if self.current_article_heading and self.current_article_heading not in text:
                # Prepend article heading for context
                text = f"{self.current_article_heading}\n\n{text}"

        if len(text) < self.min_chunk_chars:
            return

        chunk = LawChunk(
            text=text,
            chapter=self.current_chapter,
            chapter_num=self.current_chapter_num,
            chapter_title=self.current_chapter_title,
            section=self.current_section,
            section_num=self.current_section_num,
            section_title=self.current_section_title,
            article=self.current_article,
            article_num=self.current_article_num,
            article_title=self.current_article_title,
            clause_num=clause_num,
            point=point,
            parent_article_heading=self.current_article_heading if (clause_num or point) else None,
            page_start=page_num,
            page_end=page_num,
        )
        chunks.append(chunk)
        logger.debug(f"Created chunk: {chunk.get_citation()} (page {page_num})")

    def parse_document(self, pages: List[Tuple[int, str]]) -> List[LawChunk]:
        """Parse entire document (list of (page_num, page_text))"""
        all_chunks: List[LawChunk] = []
        for page_num, page_text in pages:
            page_chunks = self.parse_page(page_text, page_num)
            all_chunks.extend(page_chunks)

        logger.info(f"Parsed {len(all_chunks)} law chunks from {len(pages)} pages")
        return all_chunks


def fallback_chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Fallback to simple chunking if law parser fails or returns no chunks"""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)
