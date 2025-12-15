# RAG PDF Assistant

Dự án **RAG (Retrieval-Augmented Generation)** để xử lý và hỏi đáp với tài liệu PDF, sử dụng **LangChain/LangGraph**, **Qdrant** (vector DB), **FastAPI**, và **LLM** (Ollama hoặc OpenAI).

## Tính năng chính

- Upload PDF → trích xuất text theo trang → chunking → embedding → lưu vào **Qdrant** (vector store)
- Chat hỏi đáp theo tài liệu (RAG) với **citations** chi tiết theo trang
- Hỗ trợ nhiều LLM providers: **Ollama** (local, free) hoặc **OpenAI**
- Background processing với **Celery** và **Redis**
- Database metadata với **PostgreSQL**

## Cài đặt

### Yêu cầu
- Python 3.11+
- PostgreSQL (local hoặc Docker)
- Qdrant (local hoặc Docker)
- Redis (local hoặc Docker)
- Ollama (nếu dùng LLM local)

### Cài đặt dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Cấu hình

Tạo file `.env` từ template:
```bash
cp .env.example .env
```

Chỉnh sửa `.env`:
```env
# LLM Provider
LLM_PROVIDER=ollama  # hoặc "openai"
OLLAMA_MODEL=llama3.2:1b  # hoặc model khác
OLLAMA_BASE_URL=http://localhost:11434

# Embeddings
EMBEDDINGS_PROVIDER=hf  # hoặc "openai"
EMBEDDINGS_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Database
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/ragdb

# Qdrant
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=rag_docs

# Redis (cho Celery)
REDIS_URL=redis://localhost:6379/0
```

### Khởi động services

**PostgreSQL:**
```bash
# Docker
docker run -d --name postgres -p 5432:5432 -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=ragdb postgres:16

# Hoặc cài local
```

**Qdrant:**
```bash
# Docker
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant:v1.12.5

# Hoặc cài local
```

**Redis:**
```bash
# Docker
docker run -d --name redis -p 6379:6379 redis:7-alpine

# Hoặc cài local
```

**Ollama (nếu dùng LLM local):**
```bash
# Cài Ollama từ https://ollama.ai
ollama pull llama3.2:1b  # hoặc model khác
```

## Chạy ứng dụng

### 1. Chạy API server (FastAPI)
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs: http://localhost:8000/docs

### 2. Chạy Celery worker (background processing)
```bash
celery -A app.tasks.celery_app worker -l info
```

### 3. Test với demo scripts

**Demo RAG đơn giản:**
```bash
python demo_rag.py
```

**Test với LLM local (Llama):**
```bash
python test_llama_local.py
```

**Test proof of concept:**
```bash
python test_proof_simple.py
```

## API Endpoints

### Health Check
```bash
GET /health
```

### Upload PDF
```bash
POST /upload
Content-Type: multipart/form-data
Body: file=@document.pdf
```

### List Documents
```bash
GET /documents
```

### Delete Document
```bash
DELETE /documents/{document_id}
```

### Chat (RAG Query)
```bash
POST /chat
Content-Type: application/json
{
  "question": "Tài liệu này nói về gì?",
  "document_ids": [1, 2]  // optional, để trống = search tất cả
}
```

Response:
```json
{
  "answer": "Câu trả lời từ LLM...",
  "citations": [
    {
      "document_id": 1,
      "filename": "document.pdf",
      "page": 5,
      "snippet": "Đoạn text liên quan..."
    }
  ]
}
```

## Demo Flow

1. Upload 1-2 file PDF qua API endpoint `/upload`
2. Đợi background processing hoàn tất (status = "done")
3. Gửi câu hỏi qua `/chat` endpoint
4. Nhận answer + citations với thông tin trang cụ thể

## Cấu trúc thư mục

```
rag_pdf_assistant/
├── app/                    # Core application
│   ├── core/              # Config, settings
│   ├── db/                # Database models, session
│   ├── services/          # RAG service, Qdrant
│   ├── tasks/             # Celery tasks
│   └── main.py            # FastAPI app
├── tests/                 # Unit tests
├── data/                  # Data storage
├── old/                   # Deprecated UI & Docker files
├── demo_rag.py           # Demo script
├── test_llama_local.py   # LLM test script
├── requirements.txt      # Dependencies
└── README.md
```

## Hướng mở rộng

- **Hybrid Search**: Kết hợp vector search + keyword search (BM25)
- **Reranking**: Thêm cross-encoder để tăng độ chính xác
- **Evaluation**: Sử dụng metrics (RAGAS, LangSmith)
- **Multi-tenancy**: Thêm ACL, user management
- **Advanced RAG**: Query routing, self-RAG, corrective RAG

## Notes

- Folder `old/` chứa code liên quan đến Docker và Streamlit UI (không dùng trong version hiện tại)
- Để chạy với OpenAI thay vì Ollama: set `LLM_PROVIDER=openai` và `OPENAI_API_KEY` trong `.env`

## License

MIT
