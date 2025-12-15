from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from app.core.config import settings
from app.services.embeddings import get_embeddings

def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)

def ensure_collection():
    client = get_qdrant_client()
    embeddings = get_embeddings()
    dim = len(embeddings.embed_query("hello"))
    collections = [c.name for c in client.get_collections().collections]
    if settings.qdrant_collection in collections:
        return
    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
    )

def upsert_points(points: list[tuple[str, list[float], dict]]):
    client = get_qdrant_client()
    client.upsert(
        collection_name=settings.qdrant_collection,
        points=[qm.PointStruct(id=pid, vector=vec, payload=payload) for pid, vec, payload in points],
    )
