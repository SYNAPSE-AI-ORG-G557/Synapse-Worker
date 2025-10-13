import uuid
import hashlib
import json
from typing import List, Optional, Dict, Any
from qdrant_client import AsyncQdrantClient, models
from src.core.config import settings
from src.services.interfaces._vector_store import IVectorStoreService
import structlog

log = structlog.get_logger(__name__)


class RealVectorStoreService(IVectorStoreService):
    """
    Real implementation of the vector store service using Qdrant.
    This service is responsible for vector search and storage.
    """

    _collection_name: str = "synapse_memory"

    def __init__(self):
        self._client = AsyncQdrantClient(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
            grpc_port=settings.QDRANT_GRPC_PORT,
            prefer_grpc=True,
        )
        # Cache for frequently accessed embeddings
        self._embedding_cache: Dict[str, List[float]] = {}
        self._cache_hits = 0
        self._cache_misses = 0

    async def initialize_store(self):
        """Ensures the required collection exists in Qdrant with optimized settings."""
        try:
            collection_info = await self._client.get_collection(collection_name=self._collection_name)
            log.info(f"Vector collection '{self._collection_name}' already exists.", 
                    vectors_count=collection_info.vectors_count)
        except Exception:
            log.info(f"Vector collection '{self._collection_name}' not found. Creating with optimizations...")
            await self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=models.VectorParams(
                    size=768,  # Size for BGE embedding model
                    distance=models.Distance.COSINE,
                    # Optimize for fast retrieval
                    hnsw_config=models.HnswConfigDiff(
                        m=16,  # Number of bi-directional links for each node
                        ef_construct=100,  # Size of dynamic candidate list
                        full_scan_threshold=10000,  # Use HNSW for collections smaller than this
                    ),
                    # Optimize quantization for memory efficiency
                    quantization_config=models.ScalarQuantization(
                        scalar=models.ScalarQuantizationConfig(
                            type=models.ScalarType.INT8,
                            quantile=0.99,
                            always_ram=True,
                        )
                    ),
                ),
                # Optimize payload indexing
                payload_schema={
                    "user_id": models.PayloadSchemaType.KEYWORD,
                    "conversation_id": models.PayloadSchemaType.KEYWORD,
                    "content": models.PayloadSchemaType.TEXT,
                    "created_at": models.PayloadSchemaType.DATETIME,
                    "importance_score": models.PayloadSchemaType.FLOAT,
                    "access_count": models.PayloadSchemaType.INTEGER,
                }
            )
            log.info("Collection created successfully with optimizations.")

    def _get_embedding_cache_key(self, text: str) -> str:
        """Generate cache key for embedding."""
        return hashlib.md5(text.encode()).hexdigest()
    
    async def add_document_to_memory(
        self, doc_id: uuid.UUID, embedding: List[float], metadata: dict
    ):
        """Adds or updates a single document vector in the Qdrant collection."""
        point = models.PointStruct(
            id=str(doc_id),
            vector=embedding,
            payload=metadata
        )
        await self._client.upsert(
            collection_name=self._collection_name,
            points=[point],
            wait=True
        )
        
        # Cache the embedding for potential reuse
        if "content" in metadata:
            cache_key = self._get_embedding_cache_key(metadata["content"])
            self._embedding_cache[cache_key] = embedding

    async def add_documents_batch(
        self, documents: List[Dict[str, Any]]
    ):
        """Batch add multiple documents for better performance."""
        points = []
        for doc in documents:
            point = models.PointStruct(
                id=str(doc["id"]),
                vector=doc["embedding"],
                payload=doc["metadata"]
            )
            points.append(point)
            
            # Cache embeddings
            if "content" in doc["metadata"]:
                cache_key = self._get_embedding_cache_key(doc["metadata"]["content"])
                self._embedding_cache[cache_key] = doc["embedding"]
        
        if points:
            await self._client.upsert(
                collection_name=self._collection_name,
                points=points,
                wait=True
            )
            log.info(f"Batch upserted {len(points)} documents to vector store.")

    async def query_similar_documents(
        self,
        embedding: List[float],
        top_k: int = 5,
        metadata_filter: Optional[dict] = None,
        score_threshold: float = 0.0,
    ) -> List[dict]:
        """Queries Qdrant for documents similar to the given embedding with optimizations."""
        qdrant_filter = None
        if metadata_filter:
            # Convert our filter format to Qdrant's format
            if "must" in metadata_filter:
                must_conditions = []
                for condition in metadata_filter["must"]:
                    if condition["key"] == "user_id":
                        must_conditions.append(
                            models.FieldCondition(
                                key="user_id",
                                match=models.MatchValue(value=condition["match"]["value"])
                            )
                        )
                if must_conditions:
                    qdrant_filter = models.Filter(must=must_conditions)
        
        # Use optimized search parameters
        search_result = await self._client.search(
            collection_name=self._collection_name,
            query_vector=embedding,
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
            score_threshold=score_threshold,
            # Use HNSW search for better performance
            search_params=models.SearchParams(
                hnsw_ef=64,  # Size of dynamic candidate list for search
                exact=False,  # Use approximate search for speed
            )
        )
        
        results = [
            {"id": point.id, "score": point.score, "payload": point.payload}
            for point in search_result
        ]
        
        log.info(f"Vector search completed", 
                results_count=len(results), 
                top_score=results[0]["score"] if results else 0.0)
        
        return results

    def query_similar_documents_sync(
        self,
        session,  # Pass in a sync SQLAlchemy session
        user_id,
        embedding,
        top_k=5,
        metadata_filter=None  # Optionally pass {conversation_id: ...}
    ) -> list:
        """
        Perform a native pgvector search efficiently for sync Celery CPU workers using SQLAlchemy.
        """
        from sqlalchemy import text
        sql = (
            "SELECT uuid, content, embedding, access_count, importance_score, created_at, updated_at, "
            "(1 - embedding <=> :embedding) as score "
            "FROM memory_entities WHERE user_id = :user_id "
        )
        params = {'embedding': embedding, 'user_id': user_id}
        # Optionally filter by conversation_id if provided
        if metadata_filter and metadata_filter.get('conversation_id'):
            sql += 'AND conversation_id = :conversation_id '
            params['conversation_id'] = metadata_filter['conversation_id']
        sql += 'ORDER BY embedding <=> :embedding LIMIT :top_k'
        params['top_k'] = top_k
        rows = session.execute(text(sql), params)
        return [
            {
                'id': r[0],
                'content': r[1],
                'embedding': r[2],
                'access_count': r[3],
                'importance_score': r[4],
                'created_at': r[5],
                'updated_at': r[6],
                'score': r[7],
            }
            for r in rows
        ]

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics for monitoring."""
        total_requests = self._cache_hits + self._cache_misses
        hit_rate = (self._cache_hits / total_requests * 100) if total_requests > 0 else 0
        return {
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "hit_rate_percent": round(hit_rate, 2),
            "cache_size": len(self._embedding_cache)
        }
    
    def clear_cache(self):
        """Clear the embedding cache."""
        self._embedding_cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0
        log.info("Embedding cache cleared.")

    async def close(self):
        """Closes the connection to the Qdrant client."""
        log.info("Closing vector store service", cache_stats=self.get_cache_stats())
        await self._client.close()