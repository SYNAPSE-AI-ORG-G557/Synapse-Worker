import json
import hashlib
from typing import List, Optional, Dict, Any
import structlog
from src.core.redis_client import get_redis_context

log = structlog.get_logger(__name__)

class MemoryCacheService:
    """
    Redis-based caching service for memory entities to improve RAG retrieval performance.
    """
    
    def __init__(self):
        self.cache_prefix = "memory:"
        self.embedding_cache_prefix = "embedding:"
        self.user_memory_list_prefix = "user_memories:"
        self.cache_ttl = 3600  # 1 hour default TTL
        
    def _get_memory_cache_key(self, memory_id: str) -> str:
        """Generate cache key for memory entity."""
        return f"{self.cache_prefix}{memory_id}"
    
    def _get_embedding_cache_key(self, text: str) -> str:
        """Generate cache key for embedding."""
        text_hash = hashlib.md5(text.encode()).hexdigest()
        return f"{self.embedding_cache_prefix}{text_hash}"
    
    def _get_user_memory_list_key(self, user_id: str) -> str:
        """Generate cache key for user's memory list."""
        return f"{self.user_memory_list_prefix}{user_id}"
    
    async def cache_memory(self, memory_id: str, memory_data: Dict[str, Any], ttl: Optional[int] = None) -> None:
        """Cache a memory entity in Redis."""
        async with get_redis_context() as redis_client:
            cache_key = self._get_memory_cache_key(memory_id)
            ttl = ttl or self.cache_ttl
            
            # Store memory data as JSON
            await redis_client.setex(
                cache_key,
                ttl,
                json.dumps(memory_data, default=str)
            )
            
            # Add to user's memory list for easy retrieval
            if "user_id" in memory_data:
                user_list_key = self._get_user_memory_list_key(memory_data["user_id"])
                await redis_client.sadd(user_list_key, memory_id)
                await redis_client.expire(user_list_key, ttl)
            
            log.debug("Cached memory entity", memory_id=memory_id, ttl=ttl)
    
    async def get_cached_memory(self, memory_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a cached memory entity from Redis."""
        async with get_redis_context() as redis_client:
            cache_key = self._get_memory_cache_key(memory_id)
            cached_data = await redis_client.get(cache_key)
            
            if cached_data:
                log.debug("Memory cache hit", memory_id=memory_id)
                return json.loads(cached_data)
            
            log.debug("Memory cache miss", memory_id=memory_id)
            return None
    
    async def cache_embedding(self, text: str, embedding: List[float], ttl: Optional[int] = None) -> None:
        """Cache an embedding in Redis."""
        async with get_redis_context() as redis_client:
            cache_key = self._get_embedding_cache_key(text)
            ttl = ttl or self.cache_ttl
            
            await redis_client.setex(
                cache_key,
                ttl,
                json.dumps(embedding)
            )
            
            log.debug("Cached embedding", text_hash=cache_key[-8:], ttl=ttl)
    
    async def get_cached_embedding(self, text: str) -> Optional[List[float]]:
        """Retrieve a cached embedding from Redis."""
        async with get_redis_context() as redis_client:
            cache_key = self._get_embedding_cache_key(text)
            cached_data = await redis_client.get(cache_key)
            
            if cached_data:
                log.debug("Embedding cache hit", text_hash=cache_key[-8:])
                return json.loads(cached_data)
            
            log.debug("Embedding cache miss", text_hash=cache_key[-8:])
            return None
    
    async def get_user_memory_ids(self, user_id: str) -> List[str]:
        """Get all cached memory IDs for a user."""
        async with get_redis_context() as redis_client:
            user_list_key = self._get_user_memory_list_key(user_id)
            memory_ids = await redis_client.smembers(user_list_key)
            return [mid.decode() if isinstance(mid, bytes) else mid for mid in memory_ids]
    
    async def cache_memory_batch(self, memories: List[Dict[str, Any]], ttl: Optional[int] = None) -> None:
        """Cache multiple memories in batch for better performance."""
        async with get_redis_context() as redis_client:
            ttl = ttl or self.cache_ttl
            pipe = redis_client.pipeline()
            
            for memory in memories:
                memory_id = memory.get("uuid") or memory.get("id")
                if not memory_id:
                    continue
                    
                cache_key = self._get_memory_cache_key(str(memory_id))
                pipe.setex(cache_key, ttl, json.dumps(memory, default=str))
                
                # Add to user's memory list
                if "user_id" in memory:
                    user_list_key = self._get_user_memory_list_key(memory["user_id"])
                    pipe.sadd(user_list_key, str(memory_id))
                    pipe.expire(user_list_key, ttl)
            
            await pipe.execute()
            log.info("Batch cached memories", count=len(memories), ttl=ttl)
    
    async def invalidate_memory(self, memory_id: str) -> None:
        """Remove a memory from cache."""
        async with get_redis_context() as redis_client:
            cache_key = self._get_memory_cache_key(memory_id)
            await redis_client.delete(cache_key)
            log.debug("Invalidated memory cache", memory_id=memory_id)
    
    async def invalidate_user_memories(self, user_id: str) -> None:
        """Remove all cached memories for a user."""
        async with get_redis_context() as redis_client:
            user_list_key = self._get_user_memory_list_key(user_id)
            memory_ids = await redis_client.smembers(user_list_key)
            
            if memory_ids:
                # Delete all memory entities
                pipe = redis_client.pipeline()
                for memory_id in memory_ids:
                    cache_key = self._get_memory_cache_key(memory_id.decode() if isinstance(memory_id, bytes) else memory_id)
                    pipe.delete(cache_key)
                
                # Delete user's memory list
                pipe.delete(user_list_key)
                await pipe.execute()
                
                log.info("Invalidated user memories", user_id=user_id, count=len(memory_ids))
    
    async def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics for monitoring."""
        async with get_redis_context() as redis_client:
            # Count memory entities
            memory_keys = await redis_client.keys(f"{self.cache_prefix}*")
            embedding_keys = await redis_client.keys(f"{self.embedding_cache_prefix}*")
            user_list_keys = await redis_client.keys(f"{self.user_memory_list_prefix}*")
            
            return {
                "memory_entities_cached": len(memory_keys),
                "embeddings_cached": len(embedding_keys),
                "user_memory_lists": len(user_list_keys),
                "total_cache_keys": len(memory_keys) + len(embedding_keys) + len(user_list_keys)
            }
    
    async def clear_cache(self) -> None:
        """Clear all memory-related cache."""
        async with get_redis_context() as redis_client:
            # Get all memory-related keys
            memory_keys = await redis_client.keys(f"{self.cache_prefix}*")
            embedding_keys = await redis_client.keys(f"{self.embedding_cache_prefix}*")
            user_list_keys = await redis_client.keys(f"{self.user_memory_list_prefix}*")
            
            all_keys = memory_keys + embedding_keys + user_list_keys
            
            if all_keys:
                await redis_client.delete(*all_keys)
                log.info("Cleared memory cache", keys_deleted=len(all_keys))
            else:
                log.info("No memory cache to clear")
