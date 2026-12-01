import ast
import logging
import operator
import time
from typing import Callable
from urllib.parse import urlparse

from tavily import TavilyClient


LOGGER = logging.getLogger(__name__)
MAX_SEARCH_RESULTS = 3
MAX_RESULT_CONTENT_CHARS = 700
MIN_RESULT_SCORE = 0.2


class ToolError(RuntimeError):
    pass


class SimulatedTimeoutError(ToolError):
    pass


class CalculatorError(ToolError):
    pass


class SafeCalculator:
    """Evaluates a limited arithmetic AST without eval or exec."""

    OPERATORS: dict[type, Callable[[float, float], float]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    def calculate(self, expression: str) -> float:
        if not isinstance(expression, str) or not expression.strip():
            raise CalculatorError("Calculator input is empty.")
        if len(expression) > 500:
            raise CalculatorError("Calculator expression is too long.")

        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise CalculatorError("Invalid calculator expression.") from exc
        return self._evaluate(tree.body)

    def _evaluate(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in self.OPERATORS:
            left = self._evaluate(node.left)
            right = self._evaluate(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise CalculatorError("Division by zero is not allowed.")
            return self.OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = self._evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        raise CalculatorError(
            "Unsupported calculator expression. Use numbers, +, -, *, /, and parentheses."
        )


class WebSearchTool:
    """Tavily-backed web search with controlled retries."""

    def __init__(
        self,
        api_key: str | None = None,
        simulate_failure: bool = False,
        sleep_seconds: float = 0.0,
    ):
        import os

        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        self.simulate_failure = simulate_failure
        self.simulation_used = False
        self.sleep_seconds = sleep_seconds
        self.client = TavilyClient(api_key=self.api_key) if self.api_key else None

    def search(self, query: str, max_attempts: int = 2) -> dict:
        if not query or not query.strip():
            raise ToolError("Search query cannot be empty.")
        if not self.api_key:
            raise ToolError(
                "Missing TAVILY_API_KEY. Copy .env.example to .env and add your API key."
            )
        if not self.client:
            raise ToolError("The Tavily search client was not initialized.")

        last_error: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                if (
                    self.simulate_failure
                    and not self.simulation_used
                    and attempt == 1
                ):
                    self.simulation_used = True
                    LOGGER.warning(
                        "SIMULATED FAILURE: first Tavily request timed out"
                    )
                    raise SimulatedTimeoutError("SIMULATED FAILURE: Tavily timeout")

                if self.sleep_seconds:
                    time.sleep(self.sleep_seconds)
                response = self.client.search(
                    query=query,
                    search_depth="advanced",
                    max_results=MAX_SEARCH_RESULTS,
                )
                if not isinstance(response, dict):
                    raise ToolError("Tavily returned an invalid response.")
                results = response.get("results")
                if not isinstance(results, list):
                    raise ToolError("Tavily response did not contain a results list.")
                if not results:
                    raise ToolError("Tavily returned no search results.")

                ranked_items = []
                for item in results:
                    if not isinstance(item, dict):
                        continue
                    score = item.get("score")
                    try:
                        numeric_score = float(score) if score is not None else None
                    except (TypeError, ValueError):
                        numeric_score = None
                    if numeric_score is not None and numeric_score < MIN_RESULT_SCORE:
                        continue
                    ranked_items.append((numeric_score, item))

                ranked_items.sort(
                    key=lambda entry: (
                        entry[0] is not None,
                        entry[0] if entry[0] is not None else 0,
                    ),
                    reverse=True,
                )
                clean_results = []
                seen_urls = set()
                seen_content = set()
                for numeric_score, item in ranked_items:
                    content = " ".join(str(item.get("content", "")).split())
                    url = str(item.get("url", "")).strip()
                    parsed_url = urlparse(url)
                    normalized_url = url.rstrip("/").lower()
                    normalized_content = content.casefold()
                    if (
                        (normalized_url and normalized_url in seen_urls)
                        or (normalized_content and normalized_content in seen_content)
                    ):
                        continue
                    if normalized_url:
                        seen_urls.add(normalized_url)
                    if normalized_content:
                        seen_content.add(normalized_content)
                    publisher = item.get("publisher") or item.get("site")
                    if not isinstance(publisher, str) or not publisher.strip():
                        publisher = parsed_url.hostname or ""
                    clean_results.append(
                        {
                            "title": str(item.get("title", "Untitled")),
                            "publisher": publisher.strip(),
                            "url": url,
                            "content": content[:MAX_RESULT_CONTENT_CHARS],
                            "published_date": str(
                                item.get("published_date", "")
                                or item.get("published_at", "")
                            )[:40],
                            "score": numeric_score,
                        }
                    )
                    if len(clean_results) >= MAX_SEARCH_RESULTS:
                        break
                if not clean_results:
                    raise ToolError("Tavily returned invalid search result items.")
                return {"query": query, "results": clean_results}

            except Exception as exc:
                last_error = exc
                LOGGER.warning(
                    "Search attempt %s/%s failed: %s",
                    attempt,
                    max_attempts,
                    exc,
                )
                if attempt < max_attempts:
                    time.sleep(0.5)

        if isinstance(last_error, ToolError):
            raise last_error
        raise ToolError(f"Web search failed after {max_attempts} attempts: {last_error}")
