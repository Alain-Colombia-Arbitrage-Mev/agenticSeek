"""
High-performance caching system for AgenticSeek.
Uses Redis for distributed caching and in-memory LRU for fast access.
"""

import os
import hashlib
import time
import asyncio
from typing import Any, Optional, Dict, Callable
from functools import wraps
from collections import OrderedDict
import threading
import msgpack

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False


class LRUCache:
    """Thread-safe LRU cache for in-memory caching."""

    def __init__(self, maxsize: int = 1000, ttl: int = 300):
        self.maxsize = maxsize
        self.ttl = ttl  # Time to live in seconds
        self.cache: OrderedDict = OrderedDict()
        self.timestamps: Dict[str, float] = {}
        self.lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def _is_expired(self, key: str) -> bool:
        if key not in self.timestamps:
            return True
        return time.time() - self.timestamps[key] > self.ttl

    def get(self, key: str) -> Optional[Any]:
        with self.lock:
            if key in self.cache and not self._is_expired(key):
                self.cache.move_to_end(key)
                self.hits += 1
                return self.cache[key]
            elif key in self.cache:
                # Expired, remove it
                del self.cache[key]
                del self.timestamps[key]
            self.misses += 1
            return None

    def set(self, key: str, value: Any) -> None:
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
            else:
                if len(self.cache) >= self.maxsize:
                    oldest = next(iter(self.cache))
                    del self.cache[oldest]
                    del self.timestamps[oldest]
            self.cache[key] = value
            self.timestamps[key] = time.time()

    def delete(self, key: str) -> None:
        with self.lock:
            if key in self.cache:
                del self.cache[key]
                del self.timestamps[key]

    def clear(self) -> None:
        with self.lock:
            self.cache.clear()
            self.timestamps.clear()

    def stats(self) -> Dict:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hits / total if total > 0 else 0,
            "size": len(self.cache),
            "maxsize": self.maxsize
        }


class RedisCache:
    """Redis-based distributed cache."""

    def __init__(self, url: str = None, prefix: str = "agenticseek"):
        self.prefix = prefix
        self.client = None
        if REDIS_AVAILABLE:
            try:
                url = url or os.getenv("REDIS_URL", "redis://localhost:6379/0")
                self.client = redis.from_url(url, decode_responses=False)
                self.client.ping()
            except Exception as e:
                print(f"Redis connection failed: {e}")
                self.client = None

    def _make_key(self, key: str) -> str:
        return f"{self.prefix}:{key}"

    def get(self, key: str) -> Optional[Any]:
        if not self.client:
            return None
        try:
            data = self.client.get(self._make_key(key))
            if data:
                return msgpack.unpackb(data, raw=False)
        except Exception:
            pass
        return None

    def set(self, key: str, value: Any, ttl: int = 300) -> None:
        if not self.client:
            return
        try:
            data = msgpack.packb(value, use_bin_type=True)
            self.client.setex(self._make_key(key), ttl, data)
        except Exception:
            pass

    def delete(self, key: str) -> None:
        if not self.client:
            return
        try:
            self.client.delete(self._make_key(key))
        except Exception:
            pass


class HybridCache:
    """
    Two-tier caching: fast in-memory LRU + persistent Redis.
    Provides the best of both worlds.
    """

    def __init__(self, memory_size: int = 500, memory_ttl: int = 120, redis_ttl: int = 600):
        self.memory = LRUCache(maxsize=memory_size, ttl=memory_ttl)
        self.redis = RedisCache()
        self.redis_ttl = redis_ttl

    def get(self, key: str) -> Optional[Any]:
        # Try memory first (fastest)
        value = self.memory.get(key)
        if value is not None:
            return value

        # Try Redis (slower but persistent)
        value = self.redis.get(key)
        if value is not None:
            # Promote to memory cache
            self.memory.set(key, value)
            return value

        return None

    def set(self, key: str, value: Any) -> None:
        self.memory.set(key, value)
        self.redis.set(key, value, self.redis_ttl)

    def delete(self, key: str) -> None:
        self.memory.delete(key)
        self.redis.delete(key)

    def stats(self) -> Dict:
        return {
            "memory": self.memory.stats(),
            "redis_available": self.redis.client is not None
        }


# Global cache instance
_cache = None


def get_cache() -> HybridCache:
    """Get or create the global cache instance."""
    global _cache
    if _cache is None:
        _cache = HybridCache()
    return _cache


def cache_key(*args, **kwargs) -> str:
    """Generate a cache key from arguments."""
    key_data = str(args) + str(sorted(kwargs.items()))
    return hashlib.md5(key_data.encode()).hexdigest()


def cached(ttl: int = 300, key_prefix: str = ""):
    """
    Decorator for caching function results.

    Usage:
        @cached(ttl=60, key_prefix="search")
        def expensive_search(query):
            ...
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            cache = get_cache()
            key = f"{key_prefix}:{func.__name__}:{cache_key(*args, **kwargs)}"

            result = cache.get(key)
            if result is not None:
                return result

            result = func(*args, **kwargs)
            cache.set(key, result)
            return result
        return wrapper
    return decorator


def async_cached(ttl: int = 300, key_prefix: str = ""):
    """
    Decorator for caching async function results.

    Usage:
        @async_cached(ttl=60, key_prefix="llm")
        async def llm_request(prompt):
            ...
    """
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            cache = get_cache()
            key = f"{key_prefix}:{func.__name__}:{cache_key(*args, **kwargs)}"

            result = cache.get(key)
            if result is not None:
                return result

            result = await func(*args, **kwargs)
            cache.set(key, result)
            return result
        return wrapper
    return decorator


class SearchResultCache:
    """Specialized cache for search results with smart invalidation."""

    def __init__(self):
        self.cache = get_cache()
        self.search_ttl = 1800  # 30 minutes for search results

    def get_search(self, query: str) -> Optional[Dict]:
        key = f"search:{hashlib.md5(query.lower().encode()).hexdigest()}"
        return self.cache.get(key)

    def set_search(self, query: str, results: Dict) -> None:
        key = f"search:{hashlib.md5(query.lower().encode()).hexdigest()}"
        self.cache.set(key, results)

    def invalidate_search(self, query: str) -> None:
        key = f"search:{hashlib.md5(query.lower().encode()).hexdigest()}"
        self.cache.delete(key)


class PromptCache:
    """Cache for optimized prompts to avoid re-optimization."""

    def __init__(self):
        self.cache = get_cache()

    def get_optimized(self, original_prompt: str) -> Optional[str]:
        key = f"prompt:{hashlib.md5(original_prompt.encode()).hexdigest()}"
        return self.cache.get(key)

    def set_optimized(self, original_prompt: str, optimized_prompt: str) -> None:
        key = f"prompt:{hashlib.md5(original_prompt.encode()).hexdigest()}"
        self.cache.set(key, optimized_prompt)
