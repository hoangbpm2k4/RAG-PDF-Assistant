"""
Task router to classify queries into specific task types
"""
import logging
import re
from typing import Dict, Optional, List
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class TaskType(str, Enum):
    """Supported task types for law Q&A"""
    LOCATE = "locate"  # "ở đâu / trang nào / điều nào"
    DEFINITION = "definition"  # "là gì"
    SUMMARY = "summary"  # "nói về gì / tóm tắt"
    EXTRACT_CONDITIONS = "extract_conditions"  # "trong trường hợp nào / khi nào / điều kiện"
    COMPARE = "compare"  # "khác nhau gì / so sánh"
    GENERAL = "general"  # Fallback


@dataclass
class RouterOutput:
    """Router output schema"""
    task_type: TaskType
    needs_citation: bool
    retrieval_mode: str  # "hybrid" or "vector"
    top_k: int
    filters: Optional[Dict[str, str]] = None  # Metadata filters
    original_query: str = ""

    def to_dict(self) -> Dict:
        return {
            "task_type": self.task_type.value,
            "needs_citation": self.needs_citation,
            "retrieval_mode": self.retrieval_mode,
            "top_k": self.top_k,
            "filters": self.filters or {},
            "original_query": self.original_query,
        }


class RuleBasedTaskRouter:
    """
    Rule-based task classifier using keyword patterns.
    Fast and deterministic.
    """

    # Keyword patterns for each task
    PATTERNS = {
        TaskType.LOCATE: [
            r"\bở\s+(đâu|trang|điều)\b",
            r"\btrang\s+nào\b",
            r"\bđiều\s+nào\b",
            r"\bkhoản\s+nào\b",
            r"\bvị\s+trí\b",
            r"\btìm\b.*\b(ở|trong)\b",
        ],
        TaskType.DEFINITION: [
            r"\blà\s+gì\b",
            r"\bđịnh\s+nghĩa\b",
            r"\bkhái\s+niệm\b",
            r"\bhiểu\s+thế\s+nào\b",
            r"\bý\s+nghĩa\b",
        ],
        TaskType.SUMMARY: [
            r"\bnói\s+về\s+gì\b",
            r"\btóm\s+tắt\b",
            r"\bchính\s+là\s+gì\b",
            r"\bnội\s+dung\b",
            r"\bquy\s+định\b.*\bthế\s+nào\b",
        ],
        TaskType.EXTRACT_CONDITIONS: [
            r"\btrong\s+trường\s+hợp\s+nào\b",
            r"\bkhi\s+nào\b",
            r"\bđiều\s+kiện\b",
            r"\bphải\s+.*\b(nếu|khi)\b",
            r"\byêu\s+cầu\b",
        ],
        TaskType.COMPARE: [
            r"\bkhác\s+(nhau|gì)\b",
            r"\bso\s+sánh\b",
            r"\bphân\s+biệt\b",
            r"\bgiống\s+và\s+khác\b",
        ],
    }

    # Article/clause extraction patterns
    ARTICLE_PATTERN = re.compile(r"\bđiều\s+(\d+)\b", re.IGNORECASE)
    CLAUSE_PATTERN = re.compile(r"\bkhoản\s+(\d+)\b", re.IGNORECASE)
    POINT_PATTERN = re.compile(r"\bđiểm\s+([a-z])\b", re.IGNORECASE)

    def route(self, query: str, default_top_k: int = 5) -> RouterOutput:
        """
        Route query to appropriate task with law-specific shortcuts

        Args:
            query: User query
            default_top_k: Default number of chunks to retrieve

        Returns:
            RouterOutput with task classification and parameters
        """
        query_lower = query.lower()

        # PRIORITY #1: Check for high-priority task types FIRST (before law shortcuts)
        # These patterns should override law shortcuts
        # Check COMPARE first (e.g., "So sánh Điều 10 và Điều 25")
        if any(re.search(p, query_lower, re.IGNORECASE) for p in self.PATTERNS[TaskType.COMPARE]):
            task_type = TaskType.COMPARE
            filters = self._extract_filters(query)
        # Check EXTRACT_CONDITIONS patterns (e.g., "Khi nào", "điều kiện", etc.)
        elif any(re.search(p, query_lower, re.IGNORECASE) for p in self.PATTERNS[TaskType.EXTRACT_CONDITIONS]):
            task_type = TaskType.EXTRACT_CONDITIONS
            filters = self._extract_filters(query)
        else:
            # PRIORITY #2: LAW SHORTCUT - Direct article/clause/point reference
            filters = self._extract_filters(query)
            if filters:
                # If query mentions specific article/clause/point, prioritize locate/summary
                if "article_num" in filters:
                    # "Điều 10 quy định gì?" → summary with filter
                    if any(word in query_lower for word in ["quy định", "nói về", "là gì"]):
                        task_type = TaskType.SUMMARY
                    else:
                        # "Điều 10 ở đâu?" → locate with filter
                        task_type = TaskType.LOCATE
                else:
                    # No article_num but has clause/point → still locate/summary
                    task_type = TaskType.SUMMARY
            else:
                # PRIORITY #3: Terminology definition (common patterns)
                if re.search(r"\b(là gì|khái niệm|giải thích|định nghĩa)\b", query_lower):
                    task_type = TaskType.DEFINITION
                else:
                    # PRIORITY #4: Regular pattern matching
                    task_type = TaskType.GENERAL
                    for ttype, patterns in self.PATTERNS.items():
                        # Skip already-checked types
                        if ttype in [TaskType.COMPARE, TaskType.EXTRACT_CONDITIONS]:
                            continue
                        for pattern in patterns:
                            if re.search(pattern, query_lower, re.IGNORECASE):
                                task_type = ttype
                                break
                        if task_type != TaskType.GENERAL:
                            break

        # Determine retrieval parameters
        if task_type == TaskType.LOCATE:
            # Locate needs fewer chunks but precise
            top_k = 3
            retrieval_mode = "hybrid"
            needs_citation = True
        elif task_type == TaskType.DEFINITION:
            # Definition needs precise chunk
            top_k = 2
            retrieval_mode = "vector"
            needs_citation = True
        elif task_type == TaskType.SUMMARY:
            # Summary might need more context
            top_k = 5
            retrieval_mode = "hybrid"
            needs_citation = True
        elif task_type == TaskType.EXTRACT_CONDITIONS:
            # Conditions need specific clauses
            top_k = 4
            retrieval_mode = "hybrid"
            needs_citation = True
        elif task_type == TaskType.COMPARE:
            # Compare needs multiple chunks
            top_k = 6
            retrieval_mode = "vector"
            needs_citation = True
        else:
            # General query
            top_k = default_top_k
            retrieval_mode = "hybrid"
            needs_citation = True

        output = RouterOutput(
            task_type=task_type,
            needs_citation=needs_citation,
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            filters=filters,
            original_query=query,
        )

        logger.info(f"Routed query to task={task_type.value}, top_k={top_k}, filters={filters}")
        return output

    def _extract_filters(self, query: str) -> Optional[Dict]:
        """
        Extract metadata filters from query
        Returns normalized numbers for precise filtering
        """
        filters = {}

        # Extract article number (normalized to int)
        article_match = self.ARTICLE_PATTERN.search(query)
        if article_match:
            article_num = int(article_match.group(1))
            filters["article_num"] = article_num
            filters["article"] = f"Điều {article_num}"  # Also keep display string

        # Extract clause number (normalized to int)
        clause_match = self.CLAUSE_PATTERN.search(query)
        if clause_match:
            clause_num = int(clause_match.group(1))
            filters["clause_num"] = clause_num
            filters["clause"] = clause_num  # Alias

        # Extract point (letter)
        point_match = self.POINT_PATTERN.search(query)
        if point_match:
            filters["point"] = point_match.group(1)

        return filters if filters else None


def get_router(mode: str = "rule") -> RuleBasedTaskRouter:
    """
    Get task router instance

    Args:
        mode: "rule" for rule-based (default), "llm" for LLM-based (TODO)

    Returns:
        Router instance
    """
    if mode == "rule":
        return RuleBasedTaskRouter()
    else:
        # TODO: Implement LLM-based router if needed
        raise NotImplementedError(f"Router mode '{mode}' not implemented")
