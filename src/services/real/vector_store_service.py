# Synapse-Worker/src/services/real/vector_store_service.py

import uuid
from typing import List, Optional, Dict, Any
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession
from pgvector.sqlalchemy import Vector

# Import your MemoryEntity model
from src.db.models import MemoryEntity

class VectorStoreService:
    """
    A dedicated service for the retrieval part of Module 4: RAG.
    It handles storing and querying MemoryEntity objects in PostgreSQL with pgvector.
    """

    def __init__(self, session: AsyncSession):
        print("--- VectorStoreService Initializing ---")
        self._session = session
        print("--- VectorStoreService Ready ---")

    async def add_memory(
        self,
        user_id: uuid.UUID,
        content: str,
        embedding: List[float],
        extra_meta: Optional[Dict[str, Any]] = None
    ) -> MemoryEntity:
        """Adds a new memory entity to the database."""
        print(f"VECTOR_DB: Storing new memory for user {user_id}.")

        new_memory = MemoryEntity(
            user_id=user_id,
            content=content,
            embedding=embedding,
            extra_meta=extra_meta or {}
        )
        self._session.add(new_memory)
        await self._session.commit()
        await self._session.refresh(new_memory)
        return new_memory

    async def query_memories(
        self,
        user_id: uuid.UUID,
        query_embedding: List[float],
        top_k: int = 5
    ) -> List[MemoryEntity]:
        """
        Queries the vector store for memories similar to the given embedding,
        filtered by the user_id for personalization.
        """
        print(f"VECTOR_DB: Searching for top {top_k} memories for user {user_id}.")

        stmt = (
            select(MemoryEntity)
            .where(MemoryEntity.user_id == user_id)
            .order_by(MemoryEntity.embedding.cosine_distance(query_embedding))
            .limit(top_k)
        )

        result = await self._session.execute(stmt)
        return result.scalars().all()

    async def delete_all_user_memories(self, user_id: uuid.UUID) -> int:
        """
        Deletes all memories for a specific user.
        This is useful for testing purposes to prevent test pollution.
        """
        print(f"VECTOR_DB: Deleting all memories for user {user_id}.")

        stmt = (
            delete(MemoryEntity)
            .where(MemoryEntity.user_id == user_id)
        )

        result = await self._session.execute(stmt)
        await self._session.commit()
        
        # The number of rows deleted
        deleted_count = result.rowcount
        print(f"VECTOR_DB: Deleted {deleted_count} memories for user {user_id}.")
        return deleted_count