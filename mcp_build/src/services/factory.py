# In Synapse-Worker/src/services/factory.py

from contextlib import asynccontextmanager
import redis.asyncio as redis
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

# Import the REAL services and the settings
from src.services.real.db_service import RealDatabaseService
from src.services.real.redis_service import RealRedisService
from src.core.config import settings

@asynccontextmanager
async def db_service_provider():
    """Provides a database service with a per-task engine and session."""
    engine = create_async_engine(str(settings.DATABASE_DSN), pool_pre_ping=True)
    AsyncSessionFactory = async_sessionmaker(
        engine, expire_on_commit=False, class_=AsyncSession
    )
    async with AsyncSessionFactory() as session:
        try:
            yield RealDatabaseService(session)
        finally:
            await engine.dispose()

# --- ADD THIS NEW FUNCTION ---
@asynccontextmanager
async def redis_service_provider():
    """Provides a Redis service with a per-task client."""
    # 1. Create a new client specifically for this task's event loop.
    redis_client = redis.from_url(str(settings.REDIS_URL), decode_responses=True)
    try:
        # 2. Yield the service with the new client.
        yield RealRedisService(redis_client)
    finally:
        # 3. Cleanly close the client and its connection.
        await redis_client.aclose()
# --- END OF ADDITION ---