# Autonomous AI Research Assistant

An autonomous command-line research agent for the Xiarch Bharat Agentic AI Engineer Intern assessment. It accepts a natural-language goal, asks Groq to create a plan, executes Tavily web searches and a safe AST-based calculator, retries failures, and saves a Markdown report.

## Problem statement

Users often need a goal to be broken into researched sub-tasks. This project demonstrates a beginner-friendly agent loop that plans, acts, records errors, recovers, and reports.

## Features

- Dynamic Groq-generated task plans
- Visible planning trace and step-by-step execution
- Tavily live web search
- Recent-development searches use the current date and request publication-date verification
- Search results are relevance-ranked, deduplicated, and clipped before report generation
- Report findings cite source IDs tied to Tavily results; the generated source list preserves titles, publishers/sites, Tavily-reported dates, and actual URLs
- Reports separate source-backed facts from importance assessments and mark missing or unverified dates and unsupported claims as unverified
- Reports distinguish announcement dates, model-card publication dates, and source publication dates; the latter remains labeled as Tavily metadata
- Tracking variants and duplicate article URLs are deduplicated so one article is not counted as independent evidence twice
- Each reported development must cite a recognized primary-source domain; when none are returned, the report says it could not verify developments instead of inventing claims
- AI selections are explicitly scoped to the retrieved evidence and are not presented as definitive global top-three rankings
- Report prompts and completion output are bounded; token/payload-limit errors trigger one smaller retry
- Logs identify whether the final report came from Groq or the factual fallback
- Safe AST calculator
- Controlled retry and deliberate failure simulation
- Execution logs and Markdown report output
- Unit tests that do not require real API calls

## Technology stack

- Python 3.11+
- Groq API using the official Python SDK
- Tavily API
- python-dotenv
- Standard Python logging
- pytest

## Folder structure

```text
autonomous-ai-research-agent/
  agent/
    groq_client.py
    planner.py
    tools.py
    executor.py
    report_generator.py
  tests/
  outputs/
  main.py
  requirements.txt
  .env.example
  README.md
  ARCHITECTURE.md
  DESIGN_DECISIONS.md
```

## Installation

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

## API key configuration

Get a Groq API key from the [Groq Console](https://console.groq.com/keys) and a Tavily key from the Tavily dashboard. Open `.env` and set:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

The `.env` file is ignored by Git. Never commit real keys.

## Run the application

```powershell
.\.venv\Scripts\python.exe main.py
```

Example goal:

```text
Research the top 3 recent developments in Artificial Intelligence and summarize them.
```

Enable failure simulation from the prompt or directly:

```powershell
.\.venv\Scripts\python.exe main.py --simulate-failure
```

The program labels a simulated first web-search timeout, then performs a retry.

## Output

The final report is saved at `outputs/final_report.md`. Detailed execution events are saved at `outputs/execution.log`.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The test suite uses mocks and does not require real API keys.

## Illustrative execution transcripts

These are illustrative logs only, not actual live API output.

### 1. Successful research execution

```text
AUTONOMOUS AI RESEARCH ASSISTANT
Enter your research goal:
> Research two recent developments in renewable energy.
Generated execution plan:
  1. [web_search] Find two recent renewable-energy developments
Executing: Find two recent renewable-energy developments
Tool: web_search
Result: found up to 3 search results.
Final report location: C:\...\outputs\final_report.md
```

### 2. Simulated failure and successful retry

```text
Failure simulation enabled: the first web search will time out once.
Executing: Search for current AI research
Tool: web_search
Error: SIMULATED FAILURE: Tavily timeout
Retrying web search...
Result: found up to 3 search results.
Final report location: C:\...\outputs\final_report.md
```

### 3. Web search and calculator

```text
Enter your research goal:
> Compare 240 and 300 as a percentage.
Generated execution plan:
  1. [calculator] Calculate 240 / 300 * 100
  2. [web_search] Find recent examples of that metric
Executing: Calculate 240 / 300 * 100
Tool: calculator
Result: 80
Executing: Find recent examples of that metric
Tool: web_search
Result: found up to 3 search results.
Final report location: C:\...\outputs\final_report.md
```

## Limitations

- Live execution requires valid network access and API keys.
- Search quality depends on Tavily.
- Reports can include only information returned by tools.
- Tavily metadata and excerpts may be incomplete; citations connect claims to returned evidence but do not independently prove the source's accuracy. Dates returned by Tavily are labeled as metadata, not independent verification.
- Primary-source recognition uses known publisher domains; other domains are treated as unverified rather than automatically trusted.
- The calculator intentionally supports only basic arithmetic.
- Groq model availability and response quality can vary.
- Publication dates depend on the date metadata and content returned by Tavily; unsupported dates are not inferred.

## Future improvements

Add more tools, richer task dependencies, a Streamlit interface, persistent sessions, and more detailed source scoring.
