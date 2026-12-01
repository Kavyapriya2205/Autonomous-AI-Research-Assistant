import argparse
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from agent.executor import AgentExecutor
from agent.planner import GroqPlanner, PlannerError, display_plan
from agent.report_generator import ReportGenerator, ReportGeneratorError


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
        "The Groq report service was unavailable, so no AI-generated findings summary was produced.",
        "",
        "## Sources",
        "No Groq-generated source summary was available.",
    ]
    lines.extend(["", "## Actions Performed"])
    for item in history:
        lines.append(f"- [{item['status']}] {item['task']} using {item['tool']}.")
        result = item.get("result")
        if item.get("tool") == "web_search" and isinstance(result, dict):
            for source in result.get("results", [])[:3]:
                lines.append(
                    f"  - {source.get('title', 'Untitled')}: "
                    f"{source.get('url', '')} - "
                    f"{str(source.get('content', ''))[:250]}"
                )
                if source.get("published_date"):
                    lines.append(f"    Published: {source['published_date']}")
        elif result is not None:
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
    lines.extend(["", "## Conclusion", "Execution completed with the available tool results."])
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
