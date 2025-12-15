"""
Task-specific prompt templates optimized for small LLMs (1B-3B params)
"""
from typing import List

from app.services.task_router import TaskType

# Base system instruction (used for all tasks)
BASE_SYSTEM = """Bạn là trợ lý AI trả lời câu hỏi về văn bản luật.
QUY TẮC QUAN TRỌNG:
- CHỈ dùng thông tin từ NGỮ CẢNH
- KHÔNG bịa thêm thông tin
- Trả lời NGẮN GỌN, CHÍNH XÁC"""

# Task-specific prompts
TASK_PROMPTS = {
    TaskType.LOCATE: """Nhiệm vụ: Xác định VỊ TRÍ của thông tin trong tài liệu.

NGỮ CẢNH:
{context}

CÂU HỎI: {question}

Trả lời TRỰC TIẾP vị trí (Điều/Khoản/Điểm/Trang). Ví dụ:
- "Điều 25, Khoản 1"
- "Mục 3, trang 150"
Nếu không tìm thấy: "Không tìm thấy trong tài liệu."

Trả lời:""",

    TaskType.DEFINITION: """Nhiệm vụ: ĐỊNH NGHĨA khái niệm.

NGỮ CẢNH:
{context}

CÂU HỎI: {question}

Trả lời định nghĩa trong 1-2 câu ngắn gọn. KHÔNG thêm giải thích dài.

Trả lời:""",

    TaskType.SUMMARY: """Nhiệm vụ: TÓM TẮT nội dung.

NGỮ CẢNH:
{context}

CÂU HỎI: {question}

Tóm tắt nội dung chính trong 2-3 câu. KHÔNG liệt kê chi tiết.

Trả lời:""",

    TaskType.EXTRACT_CONDITIONS: """Nhiệm vụ: TRÍCH XUẤT điều kiện/yêu cầu.

NGỮ CẢNH:
{context}

CÂU HỎI: {question}

Liệt kê các điều kiện/yêu cầu (nếu có). Ví dụ:
- Điều kiện 1: ...
- Điều kiện 2: ...
Nếu không có điều kiện cụ thể: "Không quy định điều kiện cụ thể."

Trả lời:""",

    TaskType.COMPARE: """Nhiệm vụ: SO SÁNH các khái niệm/quy định.

NGỮ CẢNH:
{context}

CÂU HỎI: {question}

So sánh ngắn gọn (2-4 câu). Nêu ĐIỂM KHÁC BIỆT chính.

Trả lời:""",

    TaskType.GENERAL: """Nhiệm vụ: Trả lời câu hỏi dựa trên tài liệu.

NGỮ CẢNH:
{context}

CÂU HỎI: {question}

Trả lời ngắn gọn (1-3 câu), chỉ dựa trên ngữ cảnh.

Trả lời:""",
}


def get_prompt(task_type: TaskType, context: str, question: str) -> str:
    """
    Get task-specific prompt with BASE_SYSTEM prepended

    Args:
        task_type: Task classification
        context: Retrieved context chunks
        question: User question

    Returns:
        Full prompt string with system instruction + task template
    """
    template = TASK_PROMPTS.get(task_type, TASK_PROMPTS[TaskType.GENERAL])
    task_prompt = template.format(context=context, question=question)

    # FIXED: Prepend BASE_SYSTEM to ensure system instruction is always applied
    full_prompt = f"{BASE_SYSTEM}\n\n{task_prompt}"
    return full_prompt


def format_context_chunks(chunks: List, max_chunks: int = 5) -> str:
    """
    Format retrieved chunks into context string

    Args:
        chunks: List of RetrievedChunk objects
        max_chunks: Maximum number of chunks to include

    Returns:
        Formatted context string
    """
    if not chunks:
        return "[Không tìm thấy ngữ cảnh phù hợp]"

    context_parts = []
    for i, chunk in enumerate(chunks[:max_chunks], 1):
        citation = chunk.get_citation()
        text = chunk.text[:500]  # Limit chunk size for small LLM context
        context_parts.append(f"[Đoạn {i} | {citation}]\n{text}")

    return "\n\n".join(context_parts)
