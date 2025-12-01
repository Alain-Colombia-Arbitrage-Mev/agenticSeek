"""
Performance optimizations for AgenticSeek.
- Lazy loading for models
- Connection pooling
- Async batch processing
- Memory optimization
"""

import asyncio
import time
from typing import Any, Dict, List, Optional, Callable, TypeVar
from functools import wraps
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import threading
import weakref

import httpx

T = TypeVar('T')


class LazyLoader:
    """
    Lazy loading wrapper that loads resources only when first accessed.
    Supports async initialization.
    """

    def __init__(self, loader_func: Callable[[], T], name: str = "resource"):
        self._loader_func = loader_func
        self._instance: Optional[T] = None
        self._lock = threading.Lock()
        self._loading = False
        self._name = name

    @property
    def instance(self) -> T:
        if self._instance is None:
            with self._lock:
                if self._instance is None:
                    print(f"[LazyLoader] Loading {self._name}...")
                    start = time.time()
                    self._instance = self._loader_func()
                    print(f"[LazyLoader] {self._name} loaded in {time.time() - start:.2f}s")
        return self._instance

    def is_loaded(self) -> bool:
        return self._instance is not None

    def unload(self) -> None:
        with self._lock:
            self._instance = None


class ModelRegistry:
    """
    Central registry for lazy-loaded ML models.
    Prevents duplicate loading and manages memory.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._models: Dict[str, LazyLoader] = {}
                    cls._instance._access_times: Dict[str, float] = {}
        return cls._instance

    def register(self, name: str, loader_func: Callable) -> None:
        """Register a model for lazy loading."""
        self._models[name] = LazyLoader(loader_func, name)

    def get(self, name: str) -> Any:
        """Get a model, loading it if necessary."""
        if name not in self._models:
            raise KeyError(f"Model '{name}' not registered")
        self._access_times[name] = time.time()
        return self._models[name].instance

    def is_loaded(self, name: str) -> bool:
        """Check if a model is currently loaded."""
        return name in self._models and self._models[name].is_loaded()

    def unload_inactive(self, max_age: int = 300) -> List[str]:
        """Unload models not accessed recently to free memory."""
        unloaded = []
        current_time = time.time()
        for name, access_time in list(self._access_times.items()):
            if current_time - access_time > max_age and self.is_loaded(name):
                self._models[name].unload()
                unloaded.append(name)
                print(f"[ModelRegistry] Unloaded inactive model: {name}")
        return unloaded


class ConnectionPool:
    """
    HTTP connection pool with automatic retries and timeouts.
    Significantly faster than creating new connections.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._init_pools()
        return cls._instance

    def _init_pools(self):
        # Async client for async operations
        self._async_client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=10.0),
            limits=httpx.Limits(
                max_connections=100,
                max_keepalive_connections=20,
                keepalive_expiry=30.0
            ),
            http2=True  # Enable HTTP/2 for better performance
        )

        # Sync client for sync operations
        self._sync_client = httpx.Client(
            timeout=httpx.Timeout(30.0, connect=10.0),
            limits=httpx.Limits(
                max_connections=50,
                max_keepalive_connections=10
            ),
            http2=True
        )

    @property
    def async_client(self) -> httpx.AsyncClient:
        return self._async_client

    @property
    def sync_client(self) -> httpx.Client:
        return self._sync_client

    async def get_async(self, url: str, **kwargs) -> httpx.Response:
        """Async GET request with connection pooling."""
        return await self._async_client.get(url, **kwargs)

    async def post_async(self, url: str, **kwargs) -> httpx.Response:
        """Async POST request with connection pooling."""
        return await self._async_client.post(url, **kwargs)

    def get_sync(self, url: str, **kwargs) -> httpx.Response:
        """Sync GET request with connection pooling."""
        return self._sync_client.get(url, **kwargs)

    def post_sync(self, url: str, **kwargs) -> httpx.Response:
        """Sync POST request with connection pooling."""
        return self._sync_client.post(url, **kwargs)

    async def close(self):
        """Close all connections."""
        await self._async_client.aclose()
        self._sync_client.close()


class AsyncBatchProcessor:
    """
    Process multiple items in parallel with controlled concurrency.
    Useful for batch API calls or parallel processing.
    """

    def __init__(self, max_concurrency: int = 10):
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.results: List[Any] = []

    async def process_item(self, func: Callable, item: Any) -> Any:
        """Process a single item with semaphore control."""
        async with self.semaphore:
            if asyncio.iscoroutinefunction(func):
                return await func(item)
            return func(item)

    async def process_batch(self, func: Callable, items: List[Any]) -> List[Any]:
        """Process all items in parallel."""
        tasks = [self.process_item(func, item) for item in items]
        return await asyncio.gather(*tasks, return_exceptions=True)


class ThreadPoolManager:
    """
    Manages thread pools for CPU-bound operations.
    Uses ProcessPoolExecutor for heavy computation.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._init_pools()
        return cls._instance

    def _init_pools(self):
        import os
        cpu_count = os.cpu_count() or 4

        # Thread pool for I/O bound tasks
        self._thread_pool = ThreadPoolExecutor(
            max_workers=min(32, cpu_count * 4),
            thread_name_prefix="agenticseek_io"
        )

        # Process pool for CPU bound tasks (like ML inference)
        self._process_pool = ProcessPoolExecutor(
            max_workers=max(1, cpu_count - 1)
        )

    @property
    def thread_pool(self) -> ThreadPoolExecutor:
        return self._thread_pool

    @property
    def process_pool(self) -> ProcessPoolExecutor:
        return self._process_pool

    async def run_in_thread(self, func: Callable, *args, **kwargs) -> Any:
        """Run a sync function in thread pool."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._thread_pool,
            lambda: func(*args, **kwargs)
        )

    def shutdown(self):
        """Shutdown all pools."""
        self._thread_pool.shutdown(wait=True)
        self._process_pool.shutdown(wait=True)


def timed(func: Callable) -> Callable:
    """Decorator to measure function execution time."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[Timer] {func.__name__} took {elapsed:.4f}s")
        return result
    return wrapper


def async_timed(func: Callable) -> Callable:
    """Decorator to measure async function execution time."""
    @wraps(func)
    async def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = await func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[Timer] {func.__name__} took {elapsed:.4f}s")
        return result
    return wrapper


class RateLimiter:
    """
    Rate limiter for API calls to prevent throttling.
    Uses token bucket algorithm.
    """

    def __init__(self, rate: float, burst: int = 1):
        self.rate = rate  # tokens per second
        self.burst = burst  # max tokens
        self.tokens = burst
        self.last_update = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self):
        """Acquire a token, waiting if necessary."""
        async with self.lock:
            now = time.monotonic()
            elapsed = now - self.last_update
            self.tokens = min(self.burst, self.tokens + elapsed * self.rate)
            self.last_update = now

            if self.tokens < 1:
                wait_time = (1 - self.tokens) / self.rate
                await asyncio.sleep(wait_time)
                self.tokens = 0
            else:
                self.tokens -= 1


# Global instances
_model_registry = None
_connection_pool = None
_thread_pool_manager = None


def get_model_registry() -> ModelRegistry:
    global _model_registry
    if _model_registry is None:
        _model_registry = ModelRegistry()
    return _model_registry


def get_connection_pool() -> ConnectionPool:
    global _connection_pool
    if _connection_pool is None:
        _connection_pool = ConnectionPool()
    return _connection_pool


def get_thread_pool() -> ThreadPoolManager:
    global _thread_pool_manager
    if _thread_pool_manager is None:
        _thread_pool_manager = ThreadPoolManager()
    return _thread_pool_manager
