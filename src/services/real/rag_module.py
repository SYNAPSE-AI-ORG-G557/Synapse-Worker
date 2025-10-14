# ==============================================================================
#  Production-Ready RAG Service Module (Synapse AI)
#
#  Author: Synapse AI Development Team
#  Version: 2.0.1
#  Date: 2025-08-18
#
#  Description:
#  This module provides a comprehensive, production-grade implementation of a
#  Retrieval-Augmented Generation (RAG) service. It is designed for high
#  accuracy, scalability, and maintainability, incorporating industry best
#  practices for configuration, logging, model selection, and serving.
# ==============================================================================

import os
import json
import math
import uuid
import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple
from abc import ABC, abstractmethod

# Third-party Libraries
import asyncpg
import httpx
import yaml
from redis import asyncio as aioredis
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, PostgresDsn, RedisDsn, SecretStr

# ML/AI Libraries - Lazily Imported for efficiency
# from sentence_transformers import SentenceTransformer, CrossEncoder
# import google.generativeai as genai

# ==============================================================================
#  1. Configuration Management (pydantic-settings)
# ==============================================================================

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """
    Centralized, type-safe configuration for the RAG service.
    Loads from environment variables or a .env file.
    """
    # --- Core Infrastructure ---
    DATABASE_URL: PostgresDsn = Field(..., description="PostgreSQL connection DSN for vector store.")
    REDIS_URL: RedisDsn = Field(..., description="Redis connection URL for cache and session store.")
    
    # --- LLM Generation Endpoint (OpenAI-Compatible) ---
    LLM_API_BASE_URL: str = Field("http://127.0.0.1:8000/v1", description="Base URL for the LLM serving endpoint (e.g., vLLM).")
    LLM_API_KEY: SecretStr = Field(SecretStr("NOT_SET"), description="API key for the LLM service.")
    LLM_MODEL: str = Field("meta-llama/Meta-Llama-3.1-8B-Instruct", description="Default model name for generation.")
    LLM_TIMEOUT_SECONDS: int = Field(120, description="Timeout for LLM API calls.")

    # --- Embedding & Reranking Models ---
    EMBEDDING_BACKEND: str = Field("local", description="Embedding provider ('local' or 'gemini').")
    LOCAL_EMBEDDING_MODEL: str = Field("BAAI/bge-large-en-v1.5", description="SOTA local embedding model.")
    LOCAL_RERANKER_MODEL: str = Field("BAAI/bge-reranker-large", description="SOTA local reranker model.")
    GEMINI_API_KEY: Optional[str] = Field(None, description="API Key for Google Gemini embedding.")
    GEMINI_EMBEDDING_MODEL: str = Field("models/text-embedding-004", description="Gemini embedding model name.")

    # --- RAG Pipeline Parameters ---
    MAX_CONTEXT_TOKENS: int = Field(4096, description="Maximum token limit for the LLM context.")
    DB_POOL_MIN_SIZE: int = Field(2, description="Minimum connections in the database pool.")
    DB_POOL_MAX_SIZE: int = Field(20, description="Maximum connections in the database pool.")
    
    # --- Personalization Weights ---
    W_OVERLAP: float = 0.002
    W_TOPIC: float = 0.03
    W_SOURCE: float = 0.02
    W_RECENCY: float = 0.02
    FRESHNESS_HALF_LIFE_DAYS: int = 30

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

# Instantiate settings globally for easy access
try:
    settings = Settings()
except Exception as e:
    logger.critical(f"Failed to load application settings: {e}")
    # In a real app, you might exit or raise a fatal exception here
    settings = None

# ==============================================================================
#  2. Service Interfaces (Abstract Base Classes)
# ==============================================================================

class EmbeddingProviderBase(ABC):
    @abstractmethod
    async def embed(self, text: str) -> List[float]:
        raise NotImplementedError("embed method must be implemented")

class RerankerBase(ABC):
    @abstractmethod
    async def rerank(self, query: str, items: List[Dict[str, Any]], top_n: int) -> List[Dict[str, Any]]:
        raise NotImplementedError("rerank method must be implemented")

class LLMGeneratorBase(ABC):
    @abstractmethod
    async def generate(self, prompt: str, session_id: Optional[str] = None) -> str:
        raise NotImplementedError("generate method must be implemented")

# ==============================================================================
#  3. Concrete Implementations of Services
# ==============================================================================

# --- Embedding Providers ---

class LocalEmbeddingProvider(EmbeddingProviderBase):
    _model = None

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._lazy_load_model()

    def _lazy_load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Lazily loading local embedding model: {self.model_name}")
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                logger.error("sentence-transformers library not found. Please install with `pip install sentence-transformers`.")
                raise
            except Exception as e:
                logger.error(f"Failed to load embedding model '{self.model_name}': {e}")
                raise

    async def embed(self, text: str) -> List[float]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, lambda: self._model.encode(text, normalize_embeddings=True).tolist()
        )

class GeminiEmbeddingProvider(EmbeddingProviderBase):
    def __init__(self, api_key: str, model: str):
        self.model = model
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            self._client = genai
            logger.info(f"Gemini Embedding Provider configured for model: {self.model}")
        except ImportError:
            logger.error("google-generativeai library not found. Please install with `pip install google-generativeai`.")
            raise

    async def embed(self, text: str) -> List[float]:
        def _call():
            resp = self._client.embed_content(model=self.model, content=text)
            return resp["embedding"]
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _call)

# --- Reranker Implementation ---

class CrossEncoderReranker(RerankerBase):
    _model = None

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._lazy_load_model()

    def _lazy_load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                logger.info(f"Lazily loading local reranker model: {self.model_name}")
                self._model = CrossEncoder(self.model_name)
            except ImportError:
                logger.error("sentence-transformers library not found. Please install with `pip install sentence-transformers`.")
                raise
            except Exception as e:
                logger.error(f"Failed to load reranker model '{self.model_name}': {e}")
                raise

    async def rerank(self, query: str, items: List[Dict[str, Any]], top_n: int = 20) -> List[Dict[str, Any]]:
        if not items:
            return []
        
        # Rerank only the top_n items for efficiency
        items_to_rerank = items[:top_n]
        other_items = items[top_n:]

        pairs = [(query, item["text"]) for item in items_to_rerank]
        loop = asyncio.get_running_loop()
        
        try:
            scores = await loop.run_in_executor(None, lambda: self._model.predict(pairs).tolist())
            for item, score in zip(items_to_rerank, scores):
                item["rerank_score"] = float(score)
            
            # Sort by the new rerank score, falling back to original score
            items_to_rerank.sort(key=lambda x: x.get("rerank_score", x.get("score", 0)), reverse=True)
        except Exception as e:
            logger.warning(f"Reranking failed: {e}. Returning items in original order.")
            # On failure, just return the original list without rerank scores
            return items

        return items_to_rerank + other_items

# --- LLM Generator Implementation ---

class OpenAILikeGenerator(LLMGeneratorBase):
    def __init__(self, base_url: str, api_key: SecretStr, model: str, timeout: int):
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        self.timeout = httpx.Timeout(timeout, connect=10.0)
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key.get_secret_value()}"
        }

    async def generate(self, prompt: str, session_id: Optional[str] = None) -> str:
        log_extra = {"session_id": session_id} if session_id else {}
        logger.info(f"Generating LLM response for session: {session_id}", extra=log_extra)

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,  # Simplified for this example; streaming is more complex
            "max_tokens": 1024,
            "temperature": 0.7,
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                resp = await client.post(self.url, json=payload, headers=self.headers)
                resp.raise_for_status()
                data = resp.json()
                
                if "choices" in data and data["choices"]:
                    message = data["choices"][0].get("message", {})
                    content = message.get("content", "")
                    logger.info(f"Successfully generated LLM response for session: {session_id}", extra=log_extra)
                    return content.strip()
                else:
                    logger.error(f"Invalid LLM response structure: {data}", extra=log_extra)
                    return "Error: Received an invalid response from the language model."

            except httpx.HTTPStatusError as e:
                logger.error(f"LLM API request failed with status {e.response.status_code}: {e.response.text}", extra=log_extra)
                return f"Error: The language model service failed with status code {e.response.status_code}."
            except httpx.RequestError as e:
                logger.error(f"LLM API request failed due to a network error: {e}", extra=log_extra)
                return "Error: Could not connect to the language model service."

# ==============================================================================
#  4. Data Stores (VectorDB and Redis)
# ==============================================================================

class VectorStore:
    """Manages interactions with the PostgreSQL/pgvector database."""
    def __init__(self, dsn: str, mapping_path: str, pool_min: int = 2, pool_max: int = 5):
        self.dsn = dsn
        self.pool_min = pool_min
        self.pool_max = pool_max
        self.pool: Optional[asyncpg.Pool] = None
        with open(mapping_path, "r", encoding="utf-8") as f:
            self.map = SQLMapping(yaml.safe_load(f))

    async def start(self):
        if not self.pool:
            try:
                self.pool = await asyncpg.create_pool(
                    dsn=self.dsn, 
                    min_size=self.pool_min, 
                    max_size=self.pool_max,
                    command_timeout=30,  # 30 second timeout for commands
                    server_settings={
                        'application_name': 'synapse_rag_module',
                        'tcp_keepalives_idle': '600',
                        'tcp_keepalives_interval': '30',
                        'tcp_keepalives_count': '3'
                    }
                )
                logger.info(f"Database connection pool started with min={self.pool_min}, max={self.pool_max} connections.")
            except Exception as e:
                logger.critical(f"Failed to create database connection pool: {e}")
                raise

    async def close(self):
        if self.pool:
            await self.pool.close()
            logger.info("Database connection pool closed.")
    
    async def vector_search(
        self,
        query_vec: List[float],
        top_k: int,
        owner_id: Optional[str],
        where_meta: Optional[Dict[str, Any]],
    ) -> List[dict]:
        d = self.map
        tbl = d.tbl("chunks")
        vec_literal = "[" + ",".join(map(str, query_vec)) + "]"
        params: List[Any] = [vec_literal, int(top_k)]
        param_i = 3
        filters: List[str] = []

        # --- Security Hardening: Validate metadata keys ---
        ALLOWED_META_KEYS = ["topics", "source", "file_name"]
        
        if where_meta:
            for k, v in where_meta.items():
                if k not in ALLOWED_META_KEYS:
                    logger.warning(f"Disallowed metadata filter key used: '{k}'. Skipping.")
                    continue
                
                key_ptr = f"{d.col('chunks','metadata')}->'{k}'"
                filters.append(
                    f"(({d.col('chunks','metadata')}->>'{k}') = ${param_i} OR "
                    f"EXISTS (SELECT 1 FROM jsonb_array_elements_text(COALESCE({key_ptr}, '[]'::jsonb)) AS t(value) WHERE t.value = ${param_i}))"
                )
                params.append(str(v))
                param_i += 1
        
        where_sql = ("WHERE " + " AND ".join(filters)) if filters else ""

        q = f"""
        SELECT
            {d.col('chunks','id')} AS cid,
            {d.col('chunks','doc_id')} AS did,
            {d.col('chunks','content')} AS content,
            {d.col('chunks','metadata')} AS meta,
            {d.col('chunks','created_at')} AS created_at,
            (1.0 - ({d.col('chunks','embedding')} <=> $1::vector)) AS score
        FROM {tbl}
        {where_sql}
        ORDER BY {d.col('chunks','embedding')} <=> $1::vector
        LIMIT $2
        """
        
        try:
            async with self.pool.acquire() as conn:
                rows = await conn.fetch(q, *params)
            
            return [
                {
                    "chunk_id": str(r["cid"]), "doc_id": str(r["did"]),
                    "text": r["content"], "score": float(r["score"]),
                    "metadata": _normalize_meta(r["meta"]), "created_at": r["created_at"],
                } for r in rows
            ]
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []


class RedisStore:
    """Manages interactions with the Redis cache and session store."""
    def __init__(self, url: str):
        self.url = url
        self.client: Optional[aioredis.Redis] = None

    async def start(self):
        if not self.client:
            self.client = aioredis.from_url(self.url, encoding="utf-8", decode_responses=True)
            logger.info("Redis client started.")

    async def close(self):
        if self.client:
            await self.client.aclose()
            logger.info("Redis client closed.")

    async def get_json(self, key: str) -> Optional[Dict]:
        try:
            raw = await self.client.get(key)
            return json.loads(raw) if raw else None
        except Exception as e:
            logger.error(f"Redis GET failed for key '{key}': {e}")
            return None

    async def set_json(self, key: str, value: dict, ttl_sec: int = 3600):
        try:
            await self.client.set(key, json.dumps(value), ex=ttl_sec)
        except Exception as e:
            logger.error(f"Redis SET failed for key '{key}': {e}")

#... Other Redis methods (lpush, lrange, etc.) would be here...

# ==============================================================================
#  5. Utility Functions
# ==============================================================================

def _token_estimate(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))

def _pack(chunks: List[dict], max_tokens: int) -> Tuple[str, List[dict]]:
    out, used = [], 0
    for c in chunks:
        t = _token_estimate(c["text"])
        if used + t > max_tokens:
            break
        out.append(c)
        used += t
    ctx = "\n\n".join([f"[{i+1}] {c['text']}" for i, c in enumerate(out)])
    return ctx, out

def _normalize_meta(meta: Any) -> Dict[str, Any]:
    if meta is None: return {}
    if isinstance(meta, dict):
        if "topics" in meta and isinstance(meta["topics"], str):
            meta["topics"] = [meta["topics"]]
        return meta
    if isinstance(meta, str):
        try:
            return _normalize_meta(json.loads(meta))
        except json.JSONDecodeError:
            return {"raw": meta}
    if isinstance(meta, list) and all(isinstance(x, str) for x in meta):
        return {"topics": meta}
    return {}

# ==============================================================================
#  6. Core RAG Service Orchestrator
# ==============================================================================

class RAGService:
    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        redis_store: RedisStore,
        embedder: EmbeddingProviderBase,
        reranker: RerankerBase,
        llm_generator: LLMGeneratorBase,
    ):
        self.settings = settings
        self.vs = vector_store
        self.rs = redis_store
        self.embedder = embedder
        self.reranker = reranker
        self.llm_generator = llm_generator
        logger.info("RAGService initialized with production-grade components.")

    async def start_services(self):
        await self.vs.start()
        await self.rs.start()

    async def close_services(self):
        await self.vs.close()
        await self.rs.close()

    async def query_contexts(
        self,
        query_text: str,
        top_k: int = 10,
        user_id: Optional[str] = None,
        where_meta: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        log_extra = {"user_id": user_id, "session_id": session_id}
        logger.info(f"Starting context query for: '{query_text[:50]}...'", extra=log_extra)

        # 1. Generate Query Embedding (with caching)
        cache_key = f"emb:{abs(hash(query_text))}"
        cached = await self.rs.get_json(cache_key)
        vec = cached.get("vec") if cached else None
        if vec is None:
            logger.info("Embedding cache miss. Generating new embedding.", extra=log_extra)
            vec = await self.embedder.embed(query_text)
            await self.rs.set_json(cache_key, {"vec": vec}, ttl_sec=6 * 3600)
        else:
            logger.info("Embedding cache hit.", extra=log_extra)

        # 2. Initial Retrieval from Vector Store
        initial_results = await self.vs.vector_search(vec, top_k * 5, owner_id=user_id, where_meta=where_meta)
        logger.info(f"Retrieved {len(initial_results)} initial candidates from vector store.", extra=log_extra)

        # 3. Apply Personalization (placeholder)
        personalized_results = initial_results

        # 4. Rerank for Precision
        reranked_results = await self.reranker.rerank(query_text, personalized_results, top_n=25)
        if reranked_results:
            top_score = reranked_results[0].get('rerank_score', 'N/A')
            logger.info(f"Reranked candidates. Top score after rerank: {top_score:.4f}", extra=log_extra)
        else:
            logger.info("No results after reranking.", extra=log_extra)

        # 5. Pack Context for LLM
        ctx_str, packed = _pack(reranked_results, self.settings.MAX_CONTEXT_TOKENS)
        citations = [
            {
                "id": i + 1, "chunk_id": it["chunk_id"], "doc_id": it["doc_id"],
                "score": round(it.get("score", 0.0), 3), "rerank_score": round(it.get("rerank_score", 0.0), 3),
                "source": (it.get("metadata") or {}).get("source"),
                "title": (it.get("metadata") or {}).get("title"),
            } for i, it in enumerate(packed)
        ]

        return {
            "query": query_text, "prompt_context": ctx_str,
            "contexts": packed, "citations": citations,
        }

    def build_llm_prompt(self, user_query: str, retrieval: Dict[str, Any], history: Optional[List[Dict[str, str]]] = None) -> str:
        """
        Builds a robust, production-ready prompt for the LLM.
        """
        system_prompt = (
            "You are Synapse, an expert AI assistant. Your task is to synthesize the provided context "
            "passages to answer the user's question. You must base your answer exclusively on the "
            "information found in the numbered context passages provided below. Do not use any of your "
            "own prior knowledge. For each piece of information you use, you must cite the corresponding "
            "passage number, like this [1], [6, 7]. If the answer cannot be found in the provided context, "
            "you must state that you do not have enough information to answer."
        )
        
        context_section = f"CONTEXT:\n{retrieval['prompt_context']}"
        
        history_section = ""
        if history:
            hist_str = "\n".join(f"{m['role'].title()}: {m['content']}" for m in history)
            history_section = f"CONVERSATION HISTORY:\n{hist_str}\n"

        final_prompt = (
            f"{system_prompt}\n\n"
            f"{history_section}"
            f"{context_section}\n\n"
            f"USER QUESTION: {user_query}\n\n"
            "ANSWER:"
        )
        return final_prompt

    async def answer(
        self,
        user_query: str,
        top_k: int = 10,
        user_id: Optional[str] = None,
        where_meta: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        End-to-end RAG pipeline: retrieves, prompts, and generates an answer.
        """
        # 1. Retrieve relevant context
        retrieval = await self.query_contexts(
            query_text=user_query, top_k=top_k, user_id=user_id,
            where_meta=where_meta, session_id=session_id
        )

        # 2. Get chat history (placeholder)
        history = []

        # 3. Build the prompt
        prompt = self.build_llm_prompt(user_query, retrieval, history)

        # 4. Generate the answer
        answer_text = await self.llm_generator.generate(prompt, session_id)

        # 5. Append to history (placeholder)
        # if session_id:
        #     await self.rs.append_history(session_id, "user", user_query)
        #     await self.rs.append_history(session_id, "assistant", answer_text)

        return {
            "answer": answer_text,
            "citations": retrieval.get("citations", []),
            "retrieval": {
                "prompt_context": retrieval.get("prompt_context", ""),
                "contexts": retrieval.get("contexts", []),
            },
        }

# ==============================================================================
#  7. Factory & Main Execution Block
# ==============================================================================

def create_rag_service(settings_obj: Settings) -> RAGService:
    """Factory function to assemble the RAGService with its dependencies."""
    
    # --- Initialize Data Stores ---
    mapping_path = os.path.join(os.path.dirname(__file__), "core", "mapping.yaml")
    vector_store = VectorStore(
        dsn=str(settings_obj.DATABASE_URL),
        mapping_path=mapping_path,
        pool_min=settings_obj.DB_POOL_MIN_SIZE,
        pool_max=settings_obj.DB_POOL_MAX_SIZE,
    )
    redis_store = RedisStore(url=str(settings_obj.REDIS_URL))

    # --- Select and Initialize Embedding Provider ---
    if settings_obj.EMBEDDING_BACKEND.lower() == "gemini":
        if not settings_obj.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY must be set for Gemini embedding backend.")
        embedder = GeminiEmbeddingProvider(
            api_key=settings_obj.GEMINI_API_KEY,
            model=settings_obj.GEMINI_EMBEDDING_MODEL
        )
    else:
        embedder = LocalEmbeddingProvider(model_name=settings_obj.LOCAL_EMBEDDING_MODEL)

    # --- Initialize Reranker and LLM Generator ---
    reranker = CrossEncoderReranker(model_name=settings_obj.LOCAL_RERANKER_MODEL)
    llm_generator = OpenAILikeGenerator(
        base_url=settings_obj.LLM_API_BASE_URL,
        api_key=settings_obj.LLM_API_KEY,
        model=settings_obj.LLM_MODEL,
        timeout=settings_obj.LLM_TIMEOUT_SECONDS,
    )

    # --- Assemble the RAG Service ---
    return RAGService(
        settings=settings_obj,
        vector_store=vector_store,
        redis_store=redis_store,
        embedder=embedder,
        reranker=reranker,
        llm_generator=llm_generator,
    )

async def main():
    """Example usage of the RAG service."""
    if not settings:
        logger.error("Settings could not be loaded. Exiting.")
        return

    logger.info("--- Starting Production RAG Service Example ---")
    rag_service = create_rag_service(settings)
    
    try:
        await rag_service.start_services()
        
        # Example query
        query = "What is the impact of the Llama 3.1 model on open-source AI?"
        logger.info(f"\nExecuting query: {query}\n")
        
        result = await rag_service.answer(
            user_query=query,
            session_id="session_12345",
            user_id="user_abc"
        )
        
        print("\n" + "="*50)
        print("Final Answer:")
        print(result.get("answer"))
        print("\nCitations:")
        for cit in result.get("citations", []):
            print(f"  - ID: {cit['id']}, Source: {cit['source']}, Rerank Score: {cit['rerank_score']:.3f}")
        print("="*50 + "\n")

    except Exception as e:
        logger.critical(f"An error occurred during the main execution: {e}", exc_info=True)
    finally:
        await rag_service.close_services()
        logger.info("--- RAG Service Example Finished ---")


if __name__ == "__main__":
    # This requires a running Postgres/pgvector, Redis, and an LLM server.
    # You also need a .env file with your configuration.
    
    # The SQLMapping class and mapping.yaml are assumed to exist.
    # For this example to run, a placeholder class is needed.
    class SQLMapping:
        def __init__(self, _): pass
        def tbl(self, _): return "chunks"
        def col(self, _, col): return col

    # Create a dummy mapping.yaml if it doesn't exist
    if not os.path.exists("core"): os.makedirs("core")
    if not os.path.exists("core/mapping.yaml"):
        with open("core/mapping.yaml", "w") as f: f.write("placeholder: true")

    asyncio.run(main())