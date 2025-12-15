from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = Field(default="rag-pdf-assistant", alias="APP_NAME")
    env: str = Field(default="dev", alias="ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    database_url: str = Field(alias="DATABASE_URL")

    qdrant_url: str = Field(alias="QDRANT_URL")
    qdrant_collection: str = Field(default="docs", alias="QDRANT_COLLECTION")

    redis_url: str = Field(alias="REDIS_URL")

    llm_provider: str = Field(default="ollama", alias="LLM_PROVIDER")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")

    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="llama3.1", alias="OLLAMA_MODEL")

    huggingface_api_key: str | None = Field(default=None, alias="HUGGINGFACE_API_KEY")
    huggingface_model: str = Field(default="meta-llama/Llama-3.2-1B-Instruct", alias="HUGGINGFACE_MODEL")

    embeddings_provider: str = Field(default="hf", alias="EMBEDDINGS_PROVIDER")
    hf_embedding_model: str = Field(default="intfloat/multilingual-e5-small", alias="HF_EMBEDDING_MODEL")
    openai_embedding_model: str = Field(default="text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL")

    top_k: int = Field(default=5, alias="TOP_K")
    chunk_size: int = Field(default=900, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, alias="CHUNK_OVERLAP")
    max_context_chunks: int = Field(default=6, alias="MAX_CONTEXT_CHUNKS")

    # Hybrid retrieval config
    enable_hybrid: bool = Field(default=True, alias="ENABLE_HYBRID")
    bm25_weight: float = Field(default=0.4, alias="BM25_WEIGHT")
    vector_weight: float = Field(default=0.6, alias="VECTOR_WEIGHT")

    # Law-specific config
    use_law_parser: bool = Field(default=True, alias="USE_LAW_PARSER")
    min_chunk_chars: int = Field(default=50, alias="MIN_CHUNK_CHARS")

    # Task router config
    enable_task_router: bool = Field(default=True, alias="ENABLE_TASK_ROUTER")
    router_mode: str = Field(default="rule", alias="ROUTER_MODE")  # rule or llm

    # HuggingFace LLM config
    hf_do_sample: bool = Field(default=False, alias="HF_DO_SAMPLE")  # Deterministic by default
    hf_temperature: float = Field(default=0.0, alias="HF_TEMPERATURE")  # Greedy decoding

settings = Settings()
