import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import os
import sys

if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sources.tools.tools import Tools
from sources.cache import SearchResultCache


class SerpApiSearch(Tools):
    """
    SerpAPI-based search tool that bypasses captcha and rate limiting.
    Provides reliable Google search results without captcha issues.
    """
    _session = None
    _cache = None

    def __init__(self):
        super().__init__()
        self.tag = "web_search"
        self.name = "serpApiSearch"
        self.description = "A tool for searching the web using SerpAPI (Google Search API) - bypasses captcha"
        self.api_key = os.getenv("SERPAPI_API_KEY")
        self.base_url = "https://serpapi.com/search"

        if not self.api_key:
            raise ValueError("SERPAPI_API_KEY environment variable must be set.")

        # Initialize session with connection pooling
        if SerpApiSearch._session is None:
            SerpApiSearch._session = self._create_session()

        # Initialize cache
        if SerpApiSearch._cache is None:
            SerpApiSearch._cache = SearchResultCache()

    def _create_session(self) -> requests.Session:
        """Create a session with connection pooling and retries."""
        session = requests.Session()

        retry_strategy = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
        )

        adapter = HTTPAdapter(
            max_retries=retry_strategy,
            pool_connections=10,
            pool_maxsize=20,
            pool_block=False
        )

        session.mount("http://", adapter)
        session.mount("https://", adapter)

        return session

    def execute(self, blocks: list, safety: bool = False) -> str:
        """
        Executes a search query using SerpAPI.
        Uses caching and connection pooling for performance.
        """
        if not blocks:
            return "Error: No search query provided."

        query = blocks[0].strip()
        if not query:
            return "Error: Empty search query provided."

        # Check cache first
        cache_key = f"serpapi_{query}"
        cached_result = SerpApiSearch._cache.get_search(cache_key)
        if cached_result is not None:
            return cached_result.get("results", "No search results")

        params = {
            "q": query,
            "api_key": self.api_key,
            "engine": "google",
            "num": 10,
            "hl": "es",  # Spanish results
            "gl": "co",  # Colombia location
        }

        try:
            response = SerpApiSearch._session.get(
                self.base_url,
                params=params,
                timeout=30
            )
            response.raise_for_status()
            data = response.json()

            results = []

            # Parse organic results
            organic_results = data.get("organic_results", [])
            for result in organic_results[:10]:
                title = result.get("title", "No Title")
                snippet = result.get("snippet", "No Description")
                link = result.get("link", "")
                if link:
                    results.append(f"Title:{title}\nSnippet:{snippet}\nLink:{link}")

            # Also include knowledge graph if available
            knowledge_graph = data.get("knowledge_graph", {})
            if knowledge_graph:
                kg_title = knowledge_graph.get("title", "")
                kg_description = knowledge_graph.get("description", "")
                if kg_title and kg_description:
                    results.insert(0, f"Title:{kg_title}\nSnippet:{kg_description}\nLink:Knowledge Graph")

            if len(results) == 0:
                # Check for error messages
                error_msg = data.get("error")
                if error_msg:
                    return f"Error: SerpAPI error - {error_msg}"
                return "No search results found."

            result_str = "\n\n".join(results)

            # Cache the results
            SerpApiSearch._cache.set_search(cache_key, {"results": result_str})

            return result_str

        except requests.exceptions.RequestException as e:
            return f"Error: SerpAPI search failed - {str(e)}"
        except Exception as e:
            return f"Error: Unexpected error in SerpAPI search - {str(e)}"

    def execution_failure_check(self, output: str) -> bool:
        """Check if the execution failed based on the output."""
        return "Error" in output

    def interpreter_feedback(self, output: str) -> str:
        """Feedback of web search to agent."""
        if self.execution_failure_check(output):
            return f"Web search failed: {output}"
        return f"Web search result:\n{output}"


class HybridSearch(Tools):
    """
    Hybrid search tool that tries SerpAPI first, then falls back to SearxNG.
    Provides the most reliable search experience.
    """

    def __init__(self):
        super().__init__()
        self.tag = "web_search"
        self.name = "hybridSearch"
        self.description = "Hybrid web search - uses SerpAPI (no captcha) with SearxNG fallback"

        self.serpapi = None
        self.searxng = None

        # Try to initialize SerpAPI
        try:
            self.serpapi = SerpApiSearch()
        except ValueError:
            pass  # No API key, will use SearxNG only

        # Try to initialize SearxNG
        try:
            from sources.tools.searxSearch import searxSearch
            self.searxng = searxSearch()
        except (ValueError, Exception):
            pass  # No SearxNG configured

        if not self.serpapi and not self.searxng:
            raise ValueError("At least one search backend (SerpAPI or SearxNG) must be configured.")

    def execute(self, blocks: list, safety: bool = False) -> str:
        """
        Execute search using SerpAPI first, fall back to SearxNG if needed.
        """
        # Try SerpAPI first (more reliable, no captcha)
        if self.serpapi:
            result = self.serpapi.execute(blocks, safety)
            if not self.serpapi.execution_failure_check(result):
                return result

        # Fall back to SearxNG
        if self.searxng:
            result = self.searxng.execute(blocks, safety)
            return result

        return "Error: All search backends failed."

    def execution_failure_check(self, output: str) -> bool:
        """Check if the execution failed."""
        return "Error" in output

    def interpreter_feedback(self, output: str) -> str:
        """Feedback of web search to agent."""
        if self.execution_failure_check(output):
            return f"Web search failed: {output}"
        return f"Web search result:\n{output}"


if __name__ == "__main__":
    # Test SerpAPI
    try:
        search_tool = SerpApiSearch()
        result = search_tool.execute(["best AI SaaS apps 2024"])
        print("SerpAPI Results:")
        print(result)
    except ValueError as e:
        print(f"SerpAPI not configured: {e}")
