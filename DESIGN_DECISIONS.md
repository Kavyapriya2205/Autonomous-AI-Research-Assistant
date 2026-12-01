# Design Decisions

## Why this project was selected

This project demonstrates practical agentic AI concepts: planning, tool use, step-by-step execution, recovery, logging, and reporting. It is also small enough for a fresher Python developer to understand.

## Main design decisions

The CLI is the main interface because it is direct and requires no frontend. The official Groq Python SDK generates the plan and report using the Groq Chat Completions API. Tavily is used for live web search, while the calculator uses a restricted Python AST for safety. The output is Markdown and the log is plain text.

## Planning

The planner asks Groq for JSON tasks with descriptions, tool names, and exact tool inputs. It includes the current date and requests publication-date verification for recent developments. The code validates the JSON structure and allowed tool names. The planner never returns a predefined answer.

## Tool orchestration

The executor follows the plan task by task rather than using a fixed research sequence. The task's `tool` field selects web search, calculator, or no tool.

## Failure handling

The system checks missing keys, malformed LLM JSON, network and API errors, empty search results, invalid calculator expressions, and division by zero. Optional simulated failure uses a clearly labeled timeout before a retry. Search evidence is deduplicated and bounded; report generation gets one smaller-context retry after token/payload-limit errors before the factual fallback is used.

## Limitations and improvements

The planner may need retries for malformed JSON, reports depend on Groq model quality, and tool tasks run sequentially. More time could add stronger JSON repair, concurrent independent tasks, and source ranking.
