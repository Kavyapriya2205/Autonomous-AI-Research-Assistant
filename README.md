# Autonomous AI Research Assistant

An autonomous command-line research agent for the Xiarch Bharat Agentic AI Engineer Intern assessment. It accepts a natural-language goal, asks Groq to create a plan, executes Tavily web searches and a safe AST-based calculator, retries failures, and saves a Markdown report.

## Problem statement

Users often need a goal to be broken into researched sub-tasks. This project demonstrates a beginner-friendly agent loop that plans, acts, records errors, recovers, and reports.

## Features

- Dynamic Groq-generated task plans
- Visible planning trace and step-by-step execution
- Tavily live web search
- AI research preserves planner-generated candidate searches and adds searches for current-year official pages across OpenAI, Google DeepMind, Anthropic, and Meta, plus two independent-reporting searches
- Tavily requests retrieved page text when available; search excerpts remain labeled as excerpts when page retrieval is unavailable
- Each search result retains its title, URL, publisher/domain, query, execution source ID, retrieved text, and an exact evidence quote when one can be extracted; quotes are unavailable for search-excerpt-only results
- Search results are relevance-ranked, clearly stale year-scoped results and broad landing pages are filtered, and remaining results are deduplicated by canonical URL; duplicate results retain their source IDs and queries
- Report findings cite source IDs tied to Tavily results, and each verified finding requires a primary-source fact with an exact quote from retrieved page text
- Relevant independent coverage may be included in a separately labeled context bullet with its own quote; it never substitutes for primary evidence or increases the verified count
- Reports separate source-backed facts from importance assessments and mark missing or unverified dates and unsupported claims as unverified
- Reports distinguish announcement, paper, release-note, and model-card dates; dates are only presented as verified when supported by the cited source text, while Tavily date metadata remains explicitly unverified
- Tracking variants and duplicate article URLs are deduplicated so one article is not counted as independent evidence twice
- Official announcements, research papers, release notes, documentation, recognized independent reporting, community discussion, and unclassified secondary sources are distinguished; only primary-source evidence can verify findings
- Reports state the exact number of verified developments and disclose when fewer than three could be verified rather than filling missing entries
- If Groq report generation fails, the fallback labels zero findings as verified and includes retrieved search evidence for review
- AI selections are explicitly scoped to the retrieved evidence and are not presented as definitive global top-three rankings
- Groq prompt input is conservatively estimated and bounded by `GROQ_MAX_INPUT_TOKENS` (default 12,000); oversized corrections use a compact prompt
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
GROQ_MAX_INPUT_TOKENS=12000
```

The `.env` file is ignored by Git. Never commit real keys.
The default input budget is well below the 131,072-token context window for
`openai/gpt-oss-120b`; lower it when using a model with a smaller context.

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
