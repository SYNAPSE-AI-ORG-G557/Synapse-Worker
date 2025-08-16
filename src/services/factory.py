# Synapse-Worker/src/services/factory.py (Updated)

from contextlib import asynccontextmanager
from sqlalchemy.ext.asyncio import AsyncSession

# Import the session factory and redis client from the worker's own core/db modules
from src.db.session import AsyncSessionFactory
from src.core.redis_client import get_redis_client

# Import ALL the real service implementations
from src.services.real.db_service import RealDatabaseService
from src.services.real.redis_service import RealRedisService
from src.services.real.vector_store_service import RealVectorStoreService


@asynccontextmanager
async def db_service_provider():
    """A context manager to provide a database service to a Celery task."""
    session: AsyncSession = AsyncSessionFactory()
    try:
        yield RealDatabaseService(session)
    finally:
        await session.close()

@asynccontextmanager
async def redis_service_provider():
    """A context manager to provide a Redis service to a Celery task."""
    # The redis client's lifecycle is managed by its connection pool.
    yield RealRedisService(get_redis_client())

@asynccontextmanager
async def vector_store_service_provider():
    """A context manager to provide a vector store service to a Celery task."""
    vector_service = RealVectorStoreService()
    try:
        # Ensure the collection exists before using it.
        await vector_service.initialize_store()
        yield vector_service
    finally:
        # Cleanly close the connection to the Qdrant client.
        await vector_service.close()