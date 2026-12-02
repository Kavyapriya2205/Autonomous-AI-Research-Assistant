import argparse
import logging
import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from agent.executor import AgentExecutor
from agent.planner import GroqPlanner, PlannerError, display_plan
from agent.report_generator import ReportGenerator, ReportGeneratorError
from agent.tools import (
    extract_evidence_quote,
    is_outside_requested_year_scope,
    is_search_landing_page,
    is_title_only_quote,
)


def configure_logging() -> None:
    Path("outputs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler("outputs/execution.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def missing_api_key_message() -> str | None:
    missing = []
    if not os.getenv("GROQ_API_KEY"):
        missing.append("GROQ_API_KEY")
    if not os.getenv("TAVILY_API_KEY"):
        missing.append("TAVILY_API_KEY")
    if not missing:
        return None
    return (
        "Missing API configuration: "
        + ", ".join(missing)
        + ". Copy .env.example to .env and enter the required values."
    )


def write_fallback_report(goal: str, plan: dict, history: list) -> str:
    sources = []
    sources_by_url = {}
    omitted_source_count = 0
    filtered_search_result_count = 0
    for item in history:
        result = item.get("result")
        if item.get("tool") != "web_search" or not isinstance(result, dict):
            continue
        filter_summary = result.get("filter_summary")
        if isinstance(filter_summary, dict):
            filtered_search_result_count += sum(
                value
                for value in filter_summary.values()
                if isinstance(value, int) and not isinstance(value, bool)
            )
        results = result.get("results", [])
        if not isinstance(results, list):
            continue
        for source in results:
            if not isinstance(source, dict):
                continue
            url = str(source.get("url", "")).strip()
            try:
                parsed = urlparse(url)
                hostname = parsed.hostname
            except ValueError:
                continue
            if parsed.scheme not in {"http", "https"} or not hostname:
                continue
            canonical_url = ReportGenerator._canonical_source_url(url)
            title = " ".join(str(source.get("title", "Untitled")).split())
            content = str(source.get("content", "")).strip()
            source_id = source.get("source_id")
            if not isinstance(source_id, str) or not source_id:
                source_id = f"S{sum(len(item['source_ids']) for item in sources) + 1}"
            query = str(source.get("query") or result.get("query", ""))
            content_source = str(
                source.get("content_source", "search excerpt")
            )
            published_date = str(
                source.get("published_date", "")
            ).strip()
            if is_search_landing_page(title, url) or is_outside_requested_year_scope(
                query,
                url,
                title,
                content,
                published_date,
            ):
                omitted_source_count += 1
                continue
            evidence_quote = source.get("evidence_quote")
            if (
                "evidence_quote" not in source
                and content_source in {"retrieved page", "extracted page"}
            ):
                evidence_quote = extract_evidence_quote(content, query, title)
            if (
                content_source not in {"retrieved page", "extracted page"}
                or not isinstance(evidence_quote, str)
                or not evidence_quote
                or evidence_quote not in content
                or is_title_only_quote(evidence_quote, title)
            ):
                evidence_quote = None
            is_primary_domain = ReportGenerator.is_primary_source_url(url)
            source_data = {
                "source_id": source_id,
                "source_ids": [source_id],
                "title": title,
                "url": url,
                "publisher": " ".join(
                    str(source.get("publisher", "")).split()
                ),
                "content": content,
                "evidence_quote": evidence_quote,
                "source_text_publication_date": (
                    ReportGenerator._verified_publication_date(
                        ReportGenerator.classify_source_url(url, title, content),
                        content,
                    )
                    or "Not verified"
                ),
                "content_source": content_source,
                "tavily_published_date_metadata": published_date,
                "queries": [query] if query else [],
                "score": source.get("score"),
                "source_classification": ReportGenerator.classify_source_url(
                    url,
                    title,
                    content,
                ),
                "primary_source_domain": is_primary_domain,
                "primary_evidence_eligible": (
                    ReportGenerator.is_primary_evidence_eligible(
                        {
                            "primary_source_domain": is_primary_domain,
                            "content_source": content_source,
                            "content": content,
                        }
                    )
                ),
            }
            if canonical_url in sources_by_url:
                existing = sources_by_url[canonical_url]
                existing["source_ids"] = list(
                    dict.fromkeys(existing["source_ids"] + [source_id])
                )
                existing["queries"] = list(
                    dict.fromkeys(existing["queries"] + ([query] if query else []))
                )
                if not existing["evidence_quote"] and evidence_quote:
                    existing["evidence_quote"] = evidence_quote
                continue
            sources_by_url[canonical_url] = source_data
            sources.append(source_data)

    lines = [
        "# Final Research Report",
        "",
        "## Generation method",
        "Factual fallback report (Groq report generation did not complete).",
        "",
        "## Goal",
        goal,
        "",
        "## Key Findings",
        "**Verified developments:** 0",
        "**Coverage:** 0 verified development(s); fewer than three could be verified because Groq report generation did not complete.",
        "No findings are promoted to verified in this fallback. The search evidence below is provided for review, not presented as a verified development summary.",
        "",
        "## Sources",
    ]
    omitted_count = omitted_source_count + filtered_search_result_count
    if omitted_count:
        lines.insert(
            lines.index("## Sources"),
            f"**Retrieval coverage:** {omitted_count} broad, irrelevant, or "
            "clearly out-of-scope search result(s) were omitted.",
        )
        lines.insert(lines.index("## Sources"), "")
    if sources:
        for source in sources:
            evidence_status = (
                "eligible primary-source text"
                if ReportGenerator.is_primary_evidence_eligible(source)
                else "not primary evidence"
            )
            publisher = source["publisher"] or "not provided"
            lines.append(
                f"- **[{', '.join(source['source_ids'])}] {source['title']}** — "
                f"Publisher/site: {publisher}; "
                f"source classification: {source['source_classification']}; "
                f"primary evidence: {evidence_status}; "
                f"search query: {' | '.join(source['queries']) or 'not recorded'}; "
                f"page text: {source['content_source']}; "
                f"source publication date: {source['source_text_publication_date']}; "
                "Tavily date metadata (unverified): "
                f"{source['tavily_published_date_metadata'] or 'not provided'}; "
                f"Tavily score (ranking only): {source['score']}; "
                f"[Source URL](<{source['url']}>)"
            )
            if source["evidence_quote"]:
                lines.append(
                    f'  - Exact evidence quote: "{source["evidence_quote"]}"'
                )
            else:
                lines.append("  - Exact evidence quote: unavailable")
            if source["content"]:
                lines.append(f"  - Search evidence: {source['content'][:500]}")
    else:
        lines.append("- No valid source URLs were returned by web search.")
    lines.extend(
        [
            "",
            "## Comparison of Importance",
            "| Verified developments | Importance assessment |",
            "|---|---|",
            "| 0 | Not assessed because no findings were summarized and validated. |",
        ]
    )
    lines.extend(["", "## Actions Performed"])
    for item in history:
        lines.append(f"- [{item['status']}] {item['task']} using {item['tool']}.")
        result = item.get("result")
        if item.get("tool") != "web_search" and result is not None:
            lines.append(f"  - Result: {str(result)[:300]}")
        elif item.get("error"):
            lines.append(f"  - Error: {item['error']}")
    lines.extend(["", "## Failures and Recovery"])
    failures = []
    for item in history:
        for attempt in item.get("attempts", []):
            if attempt["status"] == "error":
                label = "SIMULATED" if attempt.get("simulated_failure") else "Actual"
                failures.append(f"- {label} failure: {attempt['error']}")
    lines.extend(failures or ["- No failures were recorded."])
    lines.extend(
        [
            "",
            "## Conclusion",
            "Report generation did not complete, so no developments were "
            "presented as verified. Review the search evidence above for "
            "follow-up research.",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the Autonomous AI Research Assistant"
    )
    parser.add_argument(
        "--simulate-failure",
        action="store_true",
        help="Simulate a timeout on the first web search, then retry",
    )
    args = parser.parse_args()

    load_dotenv()
    configure_logging()

    print("AUTONOMOUS AI RESEARCH ASSISTANT")
    print("=" * 34)
    goal = input("\nEnter your research goal:\n> ").strip()
    if not goal:
        print("Error: a research goal cannot be empty.")
        return 1

    print(f"\n1. User goal:\n{goal}")

    key_error = missing_api_key_message()
    if key_error:
        print(f"\nError: {key_error}")
        return 1

    if not args.simulate_failure:
        choice = input(
            "\nEnable deliberate failure simulation? (y/N): "
        ).strip().lower()
        simulate_failure = choice == "y"
    else:
        simulate_failure = True

    if simulate_failure:
        print("Failure simulation enabled: the first web search will time out once.")

    try:
        planner = GroqPlanner()
        plan = planner.create_plan(goal)
    except PlannerError as exc:
        print(f"\nPlanning error: {exc}")
        logging.getLogger(__name__).error("Planning failed: %s", exc)
        return 1

    print("\n2. Generated execution plan:")
    display_plan(plan)

    executor = AgentExecutor(
        tavily_api_key=os.getenv("TAVILY_API_KEY"),
        simulate_failure=simulate_failure,
    )
    print("\n3. Executing plan...")
    history = executor.execute(plan)

    try:
        generator = ReportGenerator()
        report = generator.generate(goal, plan, history)
    except ReportGeneratorError as exc:
        print(f"\nReport generation error: {exc}")
        print("Saving a factual fallback report from the execution history.")
        logging.getLogger(__name__).error("Report generation failed: %s", exc)
        logging.getLogger(__name__).warning(
            "Final report generation method: factual fallback"
        )
        report = write_fallback_report(goal, plan, history)

    try:
        generator = ReportGenerator()
    except ReportGeneratorError:
        generator = None

    if generator is not None:
        path = generator.save(report)
    else:
        Path("outputs").mkdir(parents=True, exist_ok=True)
        path = str((Path("outputs") / "final_report.md").resolve())
        (Path("outputs") / "final_report.md").write_text(report, encoding="utf-8")

    print(f"\nFinal report location: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
