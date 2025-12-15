from functools import lru_cache

from app.core.config import settings


@lru_cache(maxsize=1)
def get_embeddings():
    provider = settings.embeddings_provider.lower().strip()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required for EMBEDDINGS_PROVIDER=openai")
        return OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key)
    if provider == "hf":
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name=settings.hf_embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    raise ValueError(f"Unknown EMBEDDINGS_PROVIDER={settings.embeddings_provider}")
