from celery import Celery
from app.core.config import settings

celery_app = Celery(
    "rag_pdf_assistant",
    broker=settings.redis_url,
    backend=settings.redis_url,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
)

# Import tasks để register với Celery
from app.tasks import worker  # noqa: E402, F401
