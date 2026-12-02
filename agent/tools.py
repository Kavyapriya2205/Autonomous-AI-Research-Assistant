import ast
import logging
import operator
import re
import time
from typing import Callable
from urllib.parse import urlparse

from tavily import TavilyClient


LOGGER = logging.getLogger(__name__)
MAX_SEARCH_RESULTS = 3
MAX_RESULT_CONTENT_CHARS = 4000
MAX_EVIDENCE_QUOTE_CHARS = 240
MIN_RESULT_SCORE = 0.2
MIN_RAW_CONTENT_CHARS = 200
YEAR_RANGE_PATTERN = re.compile(
    r"\b((?:19|20)\d{2})\s*(?:-|–|—|to|through|and)\s*((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
DATE_CONTEXT_PATTERN = re.compile(
    r"\b(?:announc\w*|publish\w*|releas\w*|launch\w*|introduc\w*|"
    r"posted|publication date|release date)\b",
    re.IGNORECASE,
)
LANDING_PAGE_TITLE_PATTERN = re.compile(
    r"\b(?:latest headlines|latest news|all news|ai news|news \||"
    r"research \|\s*publication|publications index|research publications)\b",
    re.IGNORECASE,
)
SITE_FILTER_PATTERN = re.compile(r"(?:^|\s)site:([a-z0-9.-]+)", re.IGNORECASE)
COMMUNITY_SUBDOMAIN_LABELS = (
    "community",
    "communities",
    "discuss",
    "discussion",
    "discussions",
    "forum",
    "forums",
    "discourse",
)
COMMUNITY_SOURCE_DOMAINS = {
    "reddit.com",
    "redd.it",
    "news.ycombinator.com",
    "stackoverflow.com",
    "stackexchange.com",
    "quora.com",
    "discourse.org",
    "discourse.group",
}
COMMUNITY_PATH_PATTERN = re.compile(
    r"(?:^|/)(?:community|communities|discuss|discussion|discussions|forum|forums)(?:/|$)",
    re.IGNORECASE,
)
QUOTE_GENERIC_TERMS = {
    "ai",
    "artificial",
    "intelligence",
    "recent",
    "latest",
    "current",
    "top",
    "development",
    "developments",
    "research",
}
QUERY_STOP_WORDS = {
    "site",
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "for",
    "on",
    "in",
    "of",
    "from",
    "with",
    "by",
    "latest",
    "recent",
    "current",
    "top",
    "new",
    "development",
    "developments",
    "find",
    "2025",
    "2026",
}
SOURCE_TYPE_PATTERNS = (
    (re.compile(r"\bmodel[- ](?:card|documentation)\b", re.IGNORECASE), 3),
    (re.compile(r"\b(?:research paper|preprint|arxiv|doi|proceedings)\b", re.IGNORECASE), 2),
    (re.compile(r"\b(?:release notes|changelog|change log)\b", re.IGNORECASE), 2),
    (
        re.compile(
            r"\b(?:announcement|announcing|introducing|launch(?:ed|ing)?)\b",
            re.IGNORECASE,
        ),
        1,
    ),
)
UNRELATED_RESULT_PATTERNS = (
    re.compile(r"\b(?:deprecat(?:ed|ion|ions|ing)|sunset|retirement)\b", re.IGNORECASE),
)
QUOTE_ASSERTION_PATTERN = re.compile(
    r"\b(?:is|are|was|were|has|have|had|can|could|will|would|"
    r"shows?|demonstrates?|achieves?|enables?|provides?|improves?|"
    r"launched?|released?|introduc(?:ed|ing)|announced?|published?|reports?)\b",
    re.IGNORECASE,
)


def extract_evidence_quote(
    content: str,
    query: str,
    title: str = "",
) -> str | None:
    """Return a short, substantive exact sentence from retrieved page text."""
    if not isinstance(content, str) or not content.strip():
        return None

    def relevant_terms(value: str) -> set[str]:
        return {
            term
            for term in WebSearchTool._query_terms(value)
            if not term.isdigit() and term not in QUOTE_GENERIC_TERMS
        }

    query_terms = relevant_terms(query)
    title_terms = relevant_terms(title)
    relevance_terms = query_terms | title_terms
    if not relevance_terms:
        return None

    sentences = re.split(r"(?<=[.!?])(?=\s)|[\r\n]+", content)
    candidates = []
    for index, sentence in enumerate(sentences):
        candidate = sentence.strip()
        if candidate.startswith(("#", "|", "![")):
            continue
        candidate = candidate.lstrip("-* ").strip()
        if not candidate or len(candidate) > MAX_EVIDENCE_QUOTE_CHARS:
            continue
        if len(candidate.split()) < 6 or not QUOTE_ASSERTION_PATTERN.search(candidate):
            continue
        if not re.search(r"[.!?][\"”’)]?$", candidate):
            continue
        if any(mark in candidate for mark in ('"', "“", "”")):
            continue
        if is_title_only_quote(candidate, title):
            continue
        candidate_terms = WebSearchTool._query_terms(candidate)
        overlap = relevance_terms.intersection(candidate_terms)
        if not overlap:
            continue
        title_overlap = title_terms.intersection(candidate_terms)
        query_overlap = query_terms.intersection(candidate_terms)
        numeric_detail = bool(re.search(r"\b\d+(?:\.\d+)?%?\b", candidate))
        candidates.append(
            (
                len(title_overlap),
                len(query_overlap),
                len(overlap),
                numeric_detail,
                -index,
                len(candidate),
                candidate,
            )
        )
    if candidates:
        return max(candidates)[-1]
    return None


def is_title_only_quote(quote: str, title: str) -> bool:
    if not quote or not title:
        return False
    normalize = lambda value: " ".join(re.findall(r"[a-z0-9]+", value.casefold()))
    return normalize(quote) == normalize(title)


def _query_years(query: str) -> set[int]:
    range_match = YEAR_RANGE_PATTERN.search(query)
    if range_match:
        start, end = (int(year) for year in range_match.groups())
        if end >= start and end - start <= 10:
            return set(range(start, end + 1))
        return {start, end}
    years = [int(year) for year in YEAR_PATTERN.findall(query)]
    return {years[-1]} if years else set()


def _publication_context_years(text: str) -> set[int]:
    years = set()
    for sentence in re.split(r"(?<=[.!?])\s+|[\r\n]+", text):
        if DATE_CONTEXT_PATTERN.search(sentence):
            years.update(int(year) for year in YEAR_PATTERN.findall(sentence))
    return years


def is_outside_requested_year_scope(
    query: str,
    url: str,
    title: str,
    content: str,
    published_date: str = "",
) -> bool:
    """Reject clearly out-of-scope publication years without verifying dates."""
    requested_years = _query_years(query)
    if not requested_years:
        return False

    path = urlparse(url).path
    path_years = {int(year) for year in YEAR_PATTERN.findall(path)}
    if path_years and not path_years.intersection(requested_years):
        return True

    metadata_years = {int(year) for year in YEAR_PATTERN.findall(published_date)}
    content_years = _publication_context_years(content)
    title_years = {int(year) for year in YEAR_PATTERN.findall(title)}
    if metadata_years and not metadata_years.intersection(requested_years):
        if not content_years.intersection(requested_years):
            return True
    if content_years and not content_years.intersection(requested_years):
        return True
    if title_years and not title_years.intersection(requested_years):
        return True
    return False


def is_search_landing_page(title: str, url: str) -> bool:
    """Detect broad index/category results that do not identify a development."""
    path = urlparse(url).path.casefold().rstrip("/") or "/"
    path_segments = [segment for segment in path.split("/") if segment]
    return (
        not path_segments
        or bool(LANDING_PAGE_TITLE_PATTERN.search(title))
        or path
        in {
            "/research",
            "/news",
            "/blog",
            "/publications",
            "/research/publications",
            "/research/index/publication",
            "/technology/artificial-intelligence",
        }
    )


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

        domains = list(dict.fromkeys(SITE_FILTER_PATTERN.findall(query)))
        search_query = SITE_FILTER_PATTERN.sub(" ", query).strip()
        if not search_query:
            raise ToolError("Search query must contain terms in addition to site filters.")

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
                search_options = {}
                if domains:
                    community_domains = [
                        f"{label}.{domain}"
                        for domain in domains
                        if not set(domain.split(".")).intersection(
                            COMMUNITY_SUBDOMAIN_LABELS
                        )
                        for label in COMMUNITY_SUBDOMAIN_LABELS
                    ]
                    search_options = {
                        "include_domains": domains,
                        "exclude_domains": community_domains,
                    }
                response = self.client.search(
                    query=search_query,
                    search_depth="advanced",
                    max_results=MAX_SEARCH_RESULTS,
                    include_raw_content="text",
                    **search_options,
                )
                if not isinstance(response, dict):
                    raise ToolError("Tavily returned an invalid response.")
                results = response.get("results")
                if not isinstance(results, list):
                    raise ToolError("Tavily response did not contain a results list.")
                if not results:
                    raise ToolError("Tavily returned no search results.")
                LOGGER.info(
                    "Tavily retrieved %d result(s)",
                    len(results),
                )

                ranked_items = []
                filtered_counts = {
                    "irrelevant": 0,
                    "landing_pages": 0,
                    "outside_year_scope": 0,
                }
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
                    url = str(item.get("url", "")).strip()
                    parsed_url = urlparse(url)
                    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
                        continue
                    title_value = item.get("title")
                    title = title_value.strip() if isinstance(title_value, str) else ""
                    if not title:
                        title = "Untitled"
                    raw_value = item.get("raw_content")
                    raw_content = raw_value.strip() if isinstance(raw_value, str) else ""
                    snippet_value = item.get("content")
                    snippet = snippet_value.strip() if isinstance(snippet_value, str) else ""
                    page_text = raw_content or snippet
                    if not self._is_relevant_result(
                        search_query,
                        title,
                        page_text,
                    ):
                        filtered_counts["irrelevant"] += 1
                        LOGGER.info("Filtering irrelevant Tavily result: %s", url)
                        continue
                    published_date = str(
                        item.get("published_date") or item.get("published_at") or ""
                    )
                    if is_search_landing_page(title, url):
                        filtered_counts["landing_pages"] += 1
                        LOGGER.info("Filtering Tavily landing page: %s", url)
                        continue
                    if is_outside_requested_year_scope(
                        query,
                        url,
                        title,
                        page_text,
                        published_date,
                    ):
                        filtered_counts["outside_year_scope"] += 1
                        LOGGER.info(
                            "Filtering Tavily result outside requested date scope: %s",
                            url,
                        )
                        continue
                    type_priority = (
                        -1
                        if self._is_community_result(url)
                        else self._source_type_priority(
                            f"{title} {url}"
                        )
                    )
                    ranked_items.append(
                        (
                            type_priority,
                            numeric_score,
                            item,
                            title,
                            url,
                            raw_content,
                            snippet,
                            parsed_url.hostname,
                        )
                    )

                ranked_items.sort(
                    key=lambda entry: (
                        entry[0],
                        entry[1] is not None,
                        entry[1] if entry[1] is not None else 0,
                    ),
                    reverse=True,
                )
                extraction_candidates = [
                    entry
                    for entry in ranked_items[:MAX_SEARCH_RESULTS]
                    if len(entry[5]) < MIN_RAW_CONTENT_CHARS
                ]
                extracted_content = self._extract_page_content(
                    [entry[4] for entry in extraction_candidates],
                    search_query,
                )
                clean_results = []
                seen_urls = set()
                for (
                    _,
                    numeric_score,
                    item,
                    title,
                    url,
                    raw_content,
                    snippet,
                    hostname,
                ) in ranked_items:
                    normalized_url = self._url_key(url)
                    if normalized_url in seen_urls:
                        continue
                    seen_urls.add(normalized_url)
                    published_date = str(
                        item.get("published_date") or item.get("published_at") or ""
                    )
                    extracted = extracted_content.get(normalized_url, "")
                    if extracted:
                        content = extracted
                        content_source = "extracted page"
                    elif raw_content:
                        content = raw_content
                        content_source = "retrieved page"
                    else:
                        content = snippet
                        content_source = "search excerpt"
                    publisher = item.get("publisher") or item.get("site")
                    if not isinstance(publisher, str) or not publisher.strip():
                        publisher = hostname or ""
                    retained_content = content[:MAX_RESULT_CONTENT_CHARS]
                    evidence_quote = (
                        extract_evidence_quote(
                            retained_content,
                            search_query,
                            title,
                        )
                        if content_source in {"extracted page", "retrieved page"}
                        else None
                    )
                    clean_results.append(
                        {
                            "query": query,
                            "title": title,
                            "publisher": publisher.strip(),
                            "url": url,
                            "content": retained_content,
                            "content_source": content_source,
                            "evidence_quote": evidence_quote,
                            "published_date": published_date[:40],
                            "score": numeric_score,
                        }
                    )
                    if len(clean_results) >= MAX_SEARCH_RESULTS:
                        break
                LOGGER.info(
                    "Tavily source diagnostics: retrieved=%d retained=%d rejected=%d "
                    "filtered=%s",
                    len(results),
                    len(clean_results),
                    max(0, len(results) - len(clean_results)),
                    filtered_counts,
                )
                if not clean_results:
                    if any(filtered_counts.values()):
                        return {
                            "query": query,
                            "results": [],
                            "filter_summary": filtered_counts,
                        }
                    raise ToolError("Tavily returned invalid search result items.")
                return {
                    "query": query,
                    "results": clean_results,
                    "filter_summary": filtered_counts,
                }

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

    @staticmethod
    def _query_terms(text: str) -> set[str]:
        terms = set(re.findall(r"[a-z0-9]+", text.casefold()))
        terms -= QUERY_STOP_WORDS
        if terms.intersection({"ai", "artificial", "intelligence"}):
            terms.update({"ai", "artificial", "intelligence"})
        return terms

    @classmethod
    def _is_relevant_result(
        cls,
        query: str,
        title: str,
        content: str,
    ) -> bool:
        query_terms = cls._query_terms(query)
        if not query_terms:
            return True
        result_terms = cls._query_terms(f"{title} {content}")
        if query_terms.intersection(result_terms):
            return True
        query_text = query.casefold()
        return not any(
            pattern.search(f"{title} {content}")
            and not pattern.search(query_text)
            for pattern in UNRELATED_RESULT_PATTERNS
        )

    @staticmethod
    def _source_type_priority(text: str) -> int:
        return max(
            (
                priority
                for pattern, priority in SOURCE_TYPE_PATTERNS
                if pattern.search(text)
            ),
            default=0,
        )

    @staticmethod
    def _is_community_result(url: str) -> bool:
        parsed_url = urlparse(url)
        hostname = (parsed_url.hostname or "").casefold().rstrip(".")
        known_community_domain = any(
            hostname == domain or hostname.endswith(f".{domain}")
            for domain in COMMUNITY_SOURCE_DOMAINS
        )
        has_community_label = bool(
            set(hostname.split(".")).intersection(COMMUNITY_SUBDOMAIN_LABELS)
        )
        return (
            known_community_domain
            or has_community_label
            or bool(COMMUNITY_PATH_PATTERN.search(parsed_url.path))
        )

    @staticmethod
    def _url_key(url: str) -> str:
        parsed = urlparse(url)
        return parsed._replace(fragment="").geturl().rstrip("/").casefold()

    def _extract_page_content(
        self,
        urls: list[str],
        query: str,
    ) -> dict[str, str]:
        if not urls:
            return {}
        try:
            response = self.client.extract(
                urls=urls,
                extract_depth="advanced",
                format="text",
                query=query,
                chunks_per_source=3,
            )
        except Exception as exc:
            LOGGER.warning(
                "Tavily page extraction failed for %s URL(s); retaining search "
                "content: %s",
                len(urls),
                exc,
            )
            return {}

        if not isinstance(response, dict) or not isinstance(response.get("results"), list):
            LOGGER.warning(
                "Tavily page extraction returned an invalid response; "
                "retaining search content"
            )
            return {}

        extracted = {}
        for item in response["results"]:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url", "")).strip()
            raw_content = item.get("raw_content")
            if not url or not isinstance(raw_content, str):
                continue
            content = raw_content.strip()
            if content:
                extracted[self._url_key(url)] = content
        if not extracted:
            LOGGER.warning(
                "Tavily page extraction returned no page text; retaining search content"
            )
        return extracted
