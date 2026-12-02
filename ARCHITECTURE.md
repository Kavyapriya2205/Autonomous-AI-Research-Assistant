# Architecture

## System architecture

```mermaid
flowchart LR
    User[User goal] --> Main[main.py CLI]
    Main --> Planner[Groq Planner]
    Planner --> Plan[JSON execution plan]
    Plan --> Display[Visible plan]
    Display --> Executor[Agent Executor]
    Executor --> Search[Tavily Web Search]
    Executor --> Calculator[Safe AST Calculator]
    Search --> Results[Tool results]
    Calculator --> Results
    Results --> Validation[Status and error validation]
    Validation --> Retry[Controlled retry]
    Retry --> History[Execution history]
    History --> Report[Groq Report Generator]
    Report --> Markdown[outputs/final_report.md]
    Executor --> Log[outputs/execution.log]
```

## Components

- `main.py` handles CLI input, configuration checks, workflow order, and report saving.
- `agent/planner.py` asks Groq for a dynamic JSON plan, validates the returned tasks, and adds official-domain searches for AI research.
- `agent/groq_client.py` calls the Groq Chat Completions API and handles transient errors.
- `agent/tools.py` contains the Tavily client, retrieves page text when available, and provides the safe AST calculator.
- `agent/executor.py` executes each planned task and records tool attempts and results.
- `agent/report_generator.py` removes duplicate/low-value evidence, bounds the prompt, retries once with less evidence after a token/payload-limit error, then saves Markdown.

## Workflow

1. The user enters a goal.
2. Groq decomposes the goal into ordered tasks using the current date. AI research also searches official OpenAI, Google DeepMind, Anthropic, and Meta domains independently.
3. The CLI prints the complete plan.
4. The executor checks each task's tool name.
5. Web or calculation results are validated and added to execution history.
6. Groq uses retrieved page text when available, along with clearly labeled search excerpts, to generate a report. Findings require recognized primary-source citations, exact verified-count reporting, and fields for source type, title, summary, quoted evidence, source URL, date status, importance, and potential future impact. A token/payload-limit failure triggers one smaller-context retry; if report generation fails, the CLI saves a fallback with zero findings marked verified and includes the search evidence for review.

## Tool orchestration

Tool selection comes from the LLM-generated `tool` field. Unknown tools become visible errors. The calculator does not use `eval`; it walks a restricted AST. The web tool returns only structured Tavily response items.

## Error recovery

Missing keys stop with a clear message. Search, timeout, invalid response, and empty-result errors are logged. Optional simulation makes the first search fail once. The executor then performs a retry. Calculator errors are returned as task failures instead of crashing the program.
