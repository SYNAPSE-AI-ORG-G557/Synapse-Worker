"""
Result cache with TTL and deduplication for deterministic calls
"""
import time
import hashlib
import json
from typing import Any, Dict, Optional, Tuple
from dataclasses import dataclass
from threading import Lock
import structlog

log = structlog.get_logger(__name__)

@dataclass
class CacheEntry:
    """Cache entry with TTL"""
    value: Any
    timestamp: float
    ttl: float
    
    def is_expired(self) -> bool:
        """Check if cache entry is expired"""
        return time.time() - self.timestamp > self.ttl

class MCPResultCache:
    """Result cache with TTL and deduplication"""
    
    def __init__(self, default_ttl: float = 300):  # 5 minutes default
        self.cache: Dict[str, CacheEntry] = {}
        self.lock = Lock()
        self.default_ttl = default_ttl
        
        # TTL settings for different tool types
        self.ttl_settings = {
            "get_weather": 300,      # 5 minutes
            "web_search": 600,       # 10 minutes
            "open_url": 0,           # No cache for browser operations
            "send_email": 0,         # No cache for email operations
            "create_event": 0,       # No cache for calendar operations
            "set_reminder": 0,       # No cache for reminder operations
            "file_operation": 60,    # 1 minute for file operations
            "shell_command": 0,      # No cache for shell commands
        }
    
    def _generate_key(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Generate cache key from tool name and arguments"""
        # Sort arguments for consistent key generation
        sorted_args = json.dumps(arguments, sort_keys=True)
        key_data = f"{tool_name}:{sorted_args}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def get(self, tool_name: str, arguments: Dict[str, Any]) -> Optional[Any]:
        """Get cached result if available and not expired"""
        cache_key = self._generate_key(tool_name, arguments)
        
        with self.lock:
            entry = self.cache.get(cache_key)
            if entry is None:
                return None
            
            if entry.is_expired():
                # Remove expired entry
                del self.cache[cache_key]
                log.debug("Cache entry expired", tool_name=tool_name, cache_key=cache_key)
                return None
            
            log.debug("Cache hit", tool_name=tool_name, cache_key=cache_key)
            return entry.value
    
    def set(self, tool_name: str, arguments: Dict[str, Any], value: Any) -> None:
        """Set cached result with appropriate TTL"""
        # Skip caching for tools that shouldn't be cached
        ttl = self.ttl_settings.get(tool_name, self.default_ttl)
        if ttl <= 0:
            return
        
        cache_key = self._generate_key(tool_name, arguments)
        
        with self.lock:
            self.cache[cache_key] = CacheEntry(
                value=value,
                timestamp=time.time(),
                ttl=ttl
            )
            log.debug("Cache set", tool_name=tool_name, cache_key=cache_key, ttl=ttl)
    
    def clear(self, tool_name: Optional[str] = None) -> None:
        """Clear cache entries, optionally for a specific tool"""
        with self.lock:
            if tool_name is None:
                self.cache.clear()
                log.info("Cache cleared completely")
            else:
                # Remove entries for specific tool
                keys_to_remove = [
                    key for key, entry in self.cache.items()
                    if key.startswith(f"{tool_name}:")
                ]
                for key in keys_to_remove:
                    del self.cache[key]
                log.info("Cache cleared for tool", tool_name=tool_name, entries_removed=len(keys_to_remove))
    
    async def get_stats_async(self) -> Dict[str, Any]:
        """Get cache statistics (async version for FastAPI compatibility)"""
        return self.get_stats()
    
    def cleanup_expired(self) -> int:
        """Remove expired entries and return count of removed entries"""
        with self.lock:
            expired_keys = [
                key for key, entry in self.cache.items()
                if entry.is_expired()
            ]
            
            for key in expired_keys:
                del self.cache[key]
            
            if expired_keys:
                log.debug("Cleaned up expired cache entries", count=len(expired_keys))
            
            return len(expired_keys)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self.lock:
            total_entries = len(self.cache)
            expired_entries = sum(1 for entry in self.cache.values() if entry.is_expired())
            
            return {
                "total_entries": total_entries,
                "active_entries": total_entries - expired_entries,
                "expired_entries": expired_entries,
                "cache_size_mb": sum(len(str(entry.value)) for entry in self.cache.values()) / (1024 * 1024)
            }

# Global cache instance
result_cache = MCPResultCache()
