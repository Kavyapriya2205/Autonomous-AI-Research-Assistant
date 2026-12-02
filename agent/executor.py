import logging
import time
from typing import Any

from agent.tools import CalculatorError, SafeCalculator, ToolError, WebSearchTool


LOGGER = logging.getLogger(__name__)


class AgentExecutor:
    def __init__(self, tavily_api_key: str | None = None, simulate_failure: bool = False):
        self.search_tool = WebSearchTool(
            api_key=tavily_api_key,
            simulate_failure=simulate_failure,
        )
        self.calculator = SafeCalculator()
        self.history: list[dict[str, Any]] = []
        self._next_source_id = 1

    def execute(self, plan: dict[str, Any]) -> list[dict[str, Any]]:
        for task in plan["tasks"]:
            print(f"\nExecuting: {task['description']}")
            print(f"Tool: {task['tool']}")
            result = self._execute_task(task)
            self.history.append(result)
        return self.history

    def _execute_task(self, task: dict[str, Any]) -> dict[str, Any]:
        task_id = task["task_id"]
        tool_name = task["tool"]
        task_input = task["input"]
        attempts = []

        if tool_name == "none":
            result = {
                "task_id": task_id,
                "task": task["description"],
                "tool": "none",
                "status": "completed",
                "result": "No external tool action was required.",
                "attempts": attempts,
            }
            print("Result: no external tool action was required.")
            return result

        if tool_name == "calculator":
            try:
                value = self.calculator.calculate(task_input)
                attempts.append({"attempt": 1, "status": "success", "error": None})
                print(f"Result: {value:g}")
                LOGGER.info("Task %s calculator result: %s", task_id, value)
                return {
                    "task_id": task_id,
                    "task": task["description"],
                    "tool": "calculator",
                    "status": "success",
                    "result": f"{value:g}",
                    "attempts": attempts,
                }
            except CalculatorError as exc:
                attempts.append({"attempt": 1, "status": "error", "error": str(exc)})
                LOGGER.error("Task %s calculator failed: %s", task_id, exc)
                print(f"Error: {exc}")
                return {
                    "task_id": task_id,
                    "task": task["description"],
                    "tool": "calculator",
                    "status": "error",
                    "result": None,
                    "error": str(exc),
                    "attempts": attempts,
                }

        if tool_name == "web_search":
            last_error: Exception | None = None
            for attempt in range(1, 3):
                try:
                    response = self.search_tool.search(task_input, max_attempts=1)
                    for source in response.get("results", []):
                        if not isinstance(source, dict):
                            continue
                        source.setdefault(
                            "query",
                            str(response.get("query") or task_input),
                        )
                        source["source_id"] = f"S{self._next_source_id}"
                        self._next_source_id += 1
                    attempts.append(
                        {
                            "attempt": attempt,
                            "status": "success",
                            "error": None,
                            "simulated_failure": (
                                attempt == 1
                                and self.search_tool.simulation_used
                                and not hasattr(self.search_tool, "_counted")
                            ),
                        }
                    )
                    # Mark the first simulated failure separately on the attempt history.
                    if attempt == 1 and not response:
                        raise ToolError("Empty search response.")
                    print(f"Result: found {len(response['results'])} search results.")
                    LOGGER.info("Task %s returned %s search results", task_id, len(response["results"]))
                    return {
                        "task_id": task_id,
                        "task": task["description"],
                        "tool": "web_search",
                        "status": "success",
                        "result": response,
                        "attempts": attempts,
                    }
                except Exception as exc:
                    is_simulated = (
                        "SIMULATED FAILURE" in str(exc)
                        and self.search_tool.simulate_failure
                        and not getattr(self, "_simulation_recorded", False)
                    )
                    if is_simulated:
                        setattr(self, "_simulation_recorded", True)
                    attempts.append(
                        {
                            "attempt": attempt,
                            "status": "error",
                            "error": str(exc),
                            "simulated_failure": is_simulated,
                        }
                    )
                    LOGGER.error("Task %s web search attempt %s failed: %s", task_id, attempt, exc)
                    print(f"Error: {exc}")
                    last_error = exc
                    if attempt < 2:
                        print("Retrying web search...")
                        time.sleep(0.25)

            return {
                "task_id": task_id,
                "task": task["description"],
                "tool": "web_search",
                "status": "error",
                "result": None,
                "error": str(last_error),
                "attempts": attempts,
            }

        error = f"Unsupported tool selected by planner: {tool_name}"
        LOGGER.error("Task %s: %s", task_id, error)
        print(f"Error: {error}")
        return {
            "task_id": task_id,
            "task": task["description"],
            "tool": tool_name,
            "status": "error",
            "result": None,
            "error": error,
            "attempts": attempts,
        }
