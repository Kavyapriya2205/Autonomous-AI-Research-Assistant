import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import httpx
import pytest
from groq import APIStatusError, AuthenticationError

from agent.executor import AgentExecutor
from agent.groq_client import GroqConfigurationError, GroqLLM, GroqRequestError
from agent.planner import GroqPlanner, PlannerError
from agent.report_generator import ReportGenerator, ReportGeneratorError
from agent.tools import ToolError, WebSearchTool
from main import missing_api_key_message, write_fallback_report


def make_api_error(status_code, error_type=APIStatusError, body=None):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    return error_type(
        "test API error",
        response=response,
        body=body or {"error": {"message": "test API error"}},
    )


def make_completion(
    content,
    finish_reason="stop",
    completion_tokens=23,
    reasoning=None,
):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content, reasoning=reasoning),
            )
        ],
        usage=SimpleNamespace(completion_tokens=completion_tokens),
    )


def valid_plan():
    return {
        "tasks": [
            {
                "task_id": "task_1",
                "description": "Search for recent AI developments",
                "tool": "web_search",
                "input": "recent AI developments",
            },
            {
                "task_id": "task_2",
                "description": "Verify source publication dates",
                "tool": "web_search",
                "input": "publication dates for recent AI developments",
            },
        ]
    }


def valid_report():
    return """# Research Report

## Goal
Research recent AI developments.

## Key Findings
### 1. Example AI development
**Verified facts:**
- The source confirms this development was announced on November 18, 2026. [S1]
**Announcement date:** November 18, 2026 [S1]
**Model-card publication date:** Unverified in the supplied source.
**Importance assessment:** Its stated capabilities may make it relevant to its intended users.

## Comparison of Importance
| Development | Importance assessment |
|---|---|
| Example AI development | Potentially relevant to its intended users. |

## Conclusion
The evidence supports one example finding; broader claims are unverified.
"""


def no_primary_source_report():
    return """# Research Report

## Goal
Research recent AI developments.

## Key Findings
No developments could be confirmed from recognized primary sources in the returned evidence.

## Comparison of Importance
| Candidate | Importance assessment |
|---|---|
| None verified | Not assessed because primary-source evidence was unavailable. |

## Conclusion
No developments are presented as verified without primary-source evidence.
"""


def valid_multi_finding_report():
    return """# Research Report

## Goal
Research three recent AI developments.

## Key Findings
### 1. Development Alpha
**Verified facts:**
- The source describes Development Alpha. [S1]
**Announcement date:** November 11, 2026 [S1]
**Model-card publication date:** Not found in the supplied evidence.
**Importance assessment:** It may be important for its stated use case.

### 2. Development Beta
**Verified facts:**
- The source describes Development Beta. [S2]
**Announcement date:** November 12, 2026 [S2]
**Model-card publication date:** Not found in the supplied evidence.
**Importance assessment:** It may be important for its stated use case.

### 3. Development Gamma
**Verified facts:**
- The source describes Development Gamma. [S3]
**Announcement date:** November 13, 2026 [S3]
**Model-card publication date:** Not found in the supplied evidence.
**Importance assessment:** It may be important for its stated use case.

## Comparison of Importance
| Development | Importance assessment |
|---|---|
| Development Alpha | Potentially relevant to its stated use case. |
| Development Beta | Potentially relevant to its stated use case. |
| Development Gamma | Potentially relevant to its stated use case. |

## Conclusion
The sources describe three developments; comparative importance is qualitative.
"""


def report_history(
    results=None,
):
    if results is None:
        results = [
            {
                "title": "Official AI Announcement",
                "publisher": "Example Publisher",
                "url": "https://openai.com/example-announcement",
                "published_date": "2026-11-20",
                "content": "The AI development was announced November 18, 2026.",
                "score": 0.9,
            }
        ]
    return [
        {
            "task": "Search for a recent AI development",
            "tool": "web_search",
            "status": "success",
            "result": {"query": "recent AI development", "results": results},
        }
    ]


def test_missing_api_key_message(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    message = missing_api_key_message()
    assert "GROQ_API_KEY" in message
    assert "TAVILY_API_KEY" in message


def test_missing_groq_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    with pytest.raises(GroqConfigurationError, match="Missing GROQ_API_KEY"):
        GroqLLM()


def test_planner_builds_tasks_from_groq_response():
    response_json = valid_plan()
    llm = Mock()
    llm.generate_text.return_value = f" \n {json.dumps(response_json)} \n "
    planner = GroqPlanner(llm=llm)

    plan = planner.create_plan("Research recent AI developments")

    assert plan["tasks"][0]["tool"] == "web_search"
    assert plan["tasks"][0]["input"] == "recent AI developments"
    prompt = llm.generate_text.call_args.args[0]
    assert "Research recent AI developments" in prompt
    assert datetime.now(timezone.utc).date().isoformat() in prompt
    assert "verify each candidate development's publication" in prompt
    assert "single JSON object only" in prompt
    assert '"task_id": "task_1"' in prompt
    assert '"tool": "web_search"' in prompt
    assert '"input": "A focused query derived from the goal"' in prompt
    assert llm.generate_text.call_args.kwargs == {"max_completion_tokens": 2000}


def test_planner_retries_markdown_fenced_json_as_invalid():
    llm = Mock()
    fenced_json = f"```json\n{json.dumps(valid_plan())}\n```"
    llm.generate_text.side_effect = [fenced_json, json.dumps(valid_plan())]
    planner = GroqPlanner(llm=llm)

    plan = planner.create_plan("Research recent AI developments")

    assert len(plan["tasks"]) == 2
    assert plan["tasks"][0]["tool"] == "web_search"
    assert llm.generate_text.call_count == 2
    assert "invalid JSON" in llm.generate_text.call_args_list[1].args[0]


def test_planner_retries_malformed_json_with_correction_prompt():
    llm = Mock()
    llm.generate_text.side_effect = [
        '{"tasks": [',
        json.dumps(valid_plan()),
    ]
    planner = GroqPlanner(llm=llm)

    plan = planner.create_plan("Research recent AI developments")

    assert len(plan["tasks"]) == 2
    assert llm.generate_text.call_count == 2
    correction_prompt = llm.generate_text.call_args_list[1].args[0]
    assert "failed validation" in correction_prompt
    assert '{"tasks": [' in correction_prompt


def test_planner_retries_when_required_field_is_missing():
    invalid_plan = valid_plan()
    del invalid_plan["tasks"][0]["input"]
    llm = Mock()
    llm.generate_text.side_effect = [
        json.dumps(invalid_plan),
        json.dumps(valid_plan()),
    ]
    planner = GroqPlanner(llm=llm)

    plan = planner.create_plan("Research recent AI developments")

    assert len(plan["tasks"]) == 2
    assert llm.generate_text.call_count == 2
    assert "missing required fields: input" in llm.generate_text.call_args_list[1].args[0]


def test_planner_retries_when_tool_name_is_unsupported():
    invalid_plan = valid_plan()
    invalid_plan["tasks"][0]["tool"] = "browser"
    llm = Mock()
    llm.generate_text.side_effect = [
        json.dumps(invalid_plan),
        json.dumps(valid_plan()),
    ]
    planner = GroqPlanner(llm=llm)

    plan = planner.create_plan("Research recent AI developments")

    assert len(plan["tasks"]) == 2
    assert llm.generate_text.call_count == 2
    assert "unsupported tool name" in llm.generate_text.call_args_list[1].args[0]


def test_planner_fails_after_one_invalid_json_retry_without_logging_response(caplog):
    sensitive_looking_response = "not-json-GROQ_API_KEY=do-not-log"
    llm = Mock()
    llm.generate_text.side_effect = [
        sensitive_looking_response,
        sensitive_looking_response,
    ]
    planner = GroqPlanner(llm=llm)

    with pytest.raises(PlannerError, match="after one correction attempt"):
        planner.create_plan("Research recent AI developments")

    assert llm.generate_text.call_count == 2
    assert "response_bytes=" in caplog.text
    assert sensitive_looking_response not in caplog.text


def test_groq_client_sends_oss_settings_and_returns_json_text():
    api_client = Mock()
    api_client.chat.completions.create.return_value = make_completion(
        '{"tasks": []}',
        completion_tokens=5,
    )
    llm = GroqLLM(api_key="unit-test-key", model="test-model", client=api_client)

    result = llm.generate_text("Create a plan", max_completion_tokens=2000)

    assert result == '{"tasks": []}'
    assert api_client.chat.completions.create.call_args.kwargs == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Create a plan"}],
        "max_completion_tokens": 2000,
        "reasoning_effort": "low",
        "include_reasoning": False,
    }


def test_groq_client_empty_content_has_safe_response_diagnostics(caplog):
    api_client = Mock()
    api_client.chat.completions.create.return_value = make_completion(
        "",
        finish_reason="length",
        completion_tokens=2000,
        reasoning="private reasoning must not be logged",
    )
    llm = GroqLLM(api_key="unit-test-key", model="test-model", client=api_client)

    with pytest.raises(
        GroqRequestError,
        match=r"empty or non-text message.content.*finish_reason=length.*completion_tokens=2000",
    ):
        llm.generate_text("Create a plan", max_completion_tokens=2000)

    assert "finish_reason=length" in caplog.text
    assert "completion_tokens=2000" in caplog.text
    assert "content_chars=0" in caplog.text
    assert "private reasoning" not in caplog.text


def test_groq_api_error_logs_safe_request_config_without_response_content(caplog):
    api_client = Mock()
    api_client.chat.completions.create.side_effect = make_api_error(
        400,
        body={
            "error": {
                "message": "Failed to validate JSON.",
                "type": "invalid_request_error",
                "code": "json_validate_failed",
                "failed_generation": "gsk_test_do_not_log",
            }
        },
    )
    llm = GroqLLM(api_key="gsk_test_do_not_log", model="test-model", client=api_client)
    caplog.set_level("INFO")

    with pytest.raises(GroqRequestError, match="json_validate_failed"):
        llm.generate_text("Create a plan")

    assert "http_status=400" in caplog.text
    assert "error_code=json_validate_failed" in caplog.text
    assert "gsk_test_do_not_log" not in caplog.text
    assert "failed_generation" not in caplog.text


def test_groq_planning_retries_temporary_error_then_succeeds():
    api_client = Mock()
    api_client.chat.completions.create.side_effect = [
        make_api_error(503),
        make_completion('{"tasks": []}'),
    ]
    llm = GroqLLM(api_key="unit-test-key", model="test-model", client=api_client)

    with patch("agent.groq_client.time.sleep") as mock_sleep:
        result = llm.generate_text("Create a plan")

    assert result == '{"tasks": []}'
    assert api_client.chat.completions.create.call_count == 2
    mock_sleep.assert_called_once_with(1)


def test_groq_rate_limit_stops_after_three_attempts():
    api_client = Mock()
    api_client.chat.completions.create.side_effect = [
        make_api_error(429),
        make_api_error(429),
        make_api_error(429),
    ]
    llm = GroqLLM(api_key="unit-test-key", model="test-model", client=api_client)

    with patch("agent.groq_client.time.sleep") as mock_sleep:
        with pytest.raises(GroqRequestError, match="rate limit persisted after 3 attempts"):
            llm.generate_text("Create a plan")

    assert api_client.chat.completions.create.call_count == 3
    assert mock_sleep.call_args_list == [call(1), call(2)]


def test_invalid_groq_api_key_has_clear_error():
    api_client = Mock()
    api_client.chat.completions.create.side_effect = make_api_error(
        401, AuthenticationError
    )
    llm = GroqLLM(api_key="unit-test-key", model="test-model", client=api_client)

    with pytest.raises(GroqRequestError, match="rejected GROQ_API_KEY"):
        llm.generate_text("Create a plan")

    api_client.chat.completions.create.assert_called_once()


def test_invalid_groq_response_is_rejected():
    api_client = Mock()
    api_client.chat.completions.create.return_value = SimpleNamespace(choices=[])
    llm = GroqLLM(api_key="unit-test-key", model="test-model", client=api_client)

    with pytest.raises(GroqRequestError, match="no choices"):
        llm.generate_text("Create a plan")


def test_report_generator_uses_groq_text():
    llm = Mock()
    llm.generate_text.return_value = valid_report() + """

## Sources
- [S1] Invented title — https://fake.example/invented
"""
    report_generator = ReportGenerator(llm=llm)

    report = report_generator.generate(
        "Research AI",
        {"tasks": []},
        report_history(),
    )

    assert report.startswith("# Research Report")
    assert "Research AI" in llm.generate_text.call_args.args[0]
    assert llm.generate_text.call_args.kwargs["max_completion_tokens"] == 800
    assert "[S1] Official AI Announcement" in report
    assert "Publisher/site: Example Publisher" in report
    assert "Source publication date: Tavily reports 2026-11-20" in report
    assert "**Announcement date:** November 18, 2026" in report
    assert "**Model-card publication date:** Unverified" in report
    assert "https://openai.com/example-announcement" in report
    assert "https://fake.example/invented" not in report
    assert "[S1](<https://openai.com/example-announcement>)" in report
    assert "Announcement date" in report
    assert "Model-card publication date" in report
    assert "not a comprehensive global comparison" in report
    assert "published_date as an announcement or model-card date" in (
        llm.generate_text.call_args.args[0]
    )


def test_report_generator_prioritizes_primary_sources_and_preserves_metadata():
    llm = Mock()
    llm.generate_text.return_value = valid_report()
    report_generator = ReportGenerator(llm=llm)
    history = report_history(
        [
            {
                "title": "Secondary article",
                "publisher": "Example Blog",
                "url": "https://example.net/secondary",
                "published_date": "2026-11-17",
                "content": "Secondary summary.",
                "score": 0.99,
            },
            {
                "title": "OpenAI primary announcement title",
                "publisher": "OpenAI",
                "url": "https://openai.com/primary",
                "published_date": "2026-11-18",
                "content": "Official announcement details.",
                "score": 0.2,
            },
        ]
    )

    report = report_generator.generate("Research AI", {"tasks": []}, history)
    prompt = llm.generate_text.call_args.args[0]

    assert prompt.index("https://openai.com/primary") < prompt.index(
        "https://example.net/secondary"
    )
    assert "OpenAI primary announcement title" in report
    assert "Publisher/site: OpenAI" in report
    assert "Source publication date: Tavily reports 2026-11-18" in report


def test_report_generator_requires_a_real_source_for_each_finding():
    llm = Mock()
    llm.generate_text.return_value = valid_multi_finding_report()
    report_generator = ReportGenerator(llm=llm)
    history = report_history(
        [
            {
                "title": f"Primary source {index}",
                "publisher": f"Publisher {index}",
                "url": f"https://openai.com/source-{index}",
                "published_date": f"2026-11-{index + 10:02d}",
                "content": (
                    f"Development {index} was announced November "
                    f"{index + 10}, 2026."
                ),
                "score": 0.9 - index / 10,
            }
            for index in range(1, 4)
        ]
    )

    report = report_generator.generate("Research three AI developments", {}, history)

    for source_id in ("S1", "S2", "S3"):
        assert f"[{source_id}] Primary source" in report
    for source_url in (
        "https://openai.com/source-1",
        "https://openai.com/source-2",
        "https://openai.com/source-3",
    ):
        assert source_url in report


def test_report_generator_deduplicates_tracking_urls_for_same_article():
    history = report_history(
        [
            {
                "title": "Same official article",
                "publisher": "OpenAI",
                "url": "https://openai.com/news/same-article/?hs_amp=true&utm_source=feed#top",
                "published_date": "2026-11-18",
                "content": "The announcement says the same thing.",
                "score": 0.99,
            },
            {
                "title": "Same official article",
                "publisher": "OpenAI",
                "url": "https://openai.com/news/same-article",
                "published_date": "2026-11-18",
                "content": "The announcement says the same thing.",
                "score": 0.9,
            },
        ]
    )

    prompt, sources = ReportGenerator._build_prompt(
        "Research AI",
        {},
        history,
        max_prompt_bytes=5000,
        max_sources=4,
        source_content_chars=450,
    )

    assert len(sources) == 1
    assert sources[0]["url"] == "https://openai.com/news/same-article"
    assert sources[0]["source_id"] == "S1"
    assert "https://openai.com/news/same-article/?hs_amp=true" not in prompt


def test_report_generator_refuses_unverified_development_without_primary_source():
    llm = Mock()
    llm.generate_text.return_value = no_primary_source_report()
    report_generator = ReportGenerator(llm=llm)
    history = report_history(
        [
            {
                "title": "Secondary AI roundup",
                "publisher": "Example Blog",
                "url": "https://example.net/roundup",
                "published_date": "",
                "content": "The article makes claims about several AI models.",
                "score": 0.9,
            }
        ]
    )

    report = report_generator.generate("Research recent AI developments", {}, history)

    assert "No developments could be confirmed from recognized primary sources" in report
    assert "### 1." not in report
    assert "Source type: primary-source status unverified" in report
    assert "https://example.net/roundup" in report
    assert "recognized primary-source URLs were" in llm.generate_text.call_args.args[0]


def test_report_generator_corrects_unreturned_urls_and_marks_missing_dates():
    invalid_report = valid_report().replace(
        "- The source confirms this development was announced on November 18, 2026. [S1]",
        "- The source confirms this development was announced at https://fake.example/news. [S1]",
    )
    llm = Mock()
    llm.generate_text.side_effect = [invalid_report, valid_report()]
    report_generator = ReportGenerator(llm=llm)
    history = report_history()
    del history[0]["result"]["results"][0]["published_date"]

    report = report_generator.generate("Research AI", {}, history)

    assert llm.generate_text.call_count == 2
    assert "not provided by Tavily (unverified)" in report
    assert "https://fake.example/news" not in report
    assert "URL that was not returned" in llm.generate_text.call_args_list[1].args[0]


def test_report_generator_corrects_uncited_findings_once():
    llm = Mock()
    llm.generate_text.side_effect = [
        valid_report().replace(
            "- The source confirms this development was announced on November 18, 2026. [S1]",
            "- The source confirms this development was announced on November 18, 2026.",
        ),
        valid_report(),
    ]
    report_generator = ReportGenerator(llm=llm)

    report = report_generator.generate(
        "Research AI",
        {"tasks": []},
        report_history(),
    )

    assert llm.generate_text.call_count == 2
    correction_prompt = llm.generate_text.call_args_list[1].args[0]
    assert "failed report validation" in correction_prompt
    assert "without a source citation" in correction_prompt
    assert "untrusted text" in correction_prompt
    assert "[S1] Official AI Announcement" in report


def test_report_generator_fails_after_one_invalid_correction():
    invalid_report = valid_report().replace("[S1]", "[S9]")
    llm = Mock(generate_text=Mock(side_effect=[invalid_report, invalid_report]))
    report_generator = ReportGenerator(llm=llm)

    with pytest.raises(
        ReportGeneratorError,
        match="did not meet source and citation requirements",
    ):
        report_generator.generate(
            "Research AI",
            {"tasks": []},
            report_history(),
        )

    assert llm.generate_text.call_count == 2


def test_report_generator_retries_once_with_reduced_context_on_413():
    llm = Mock()
    llm.generate_text.side_effect = [
        GroqRequestError("HTTP 413 token limit", status_code=413),
        valid_report(),
    ]
    report_generator = ReportGenerator(llm=llm)
    history = [
        {
            "task": "Search recent AI research",
            "tool": "web_search",
            "status": "success",
            "result": {
                "query": "recent AI research",
                "results": [
                    {
                        "title": f"Source {index}",
                        "url": f"https://openai.com/{index}",
                        "content": "evidence " * 120,
                        "published_date": "2026-11-01",
                        "score": 0.9 - index / 10,
                    }
                    for index in range(6)
                ],
            },
        }
    ]

    report = report_generator.generate("Research current AI", {"tasks": []}, history)

    assert report.startswith("# Research Report")
    assert "https://openai.com/0" in report
    assert llm.generate_text.call_count == 2
    first_prompt, second_prompt = (
        invocation.args[0] for invocation in llm.generate_text.call_args_list
    )
    assert len(first_prompt.encode("utf-8")) <= 5000
    assert len(second_prompt.encode("utf-8")) <= 3000
    assert len(second_prompt) < len(first_prompt)


def test_report_generator_gives_up_after_one_reduced_context_retry():
    llm = Mock(
        generate_text=Mock(
            side_effect=[
                GroqRequestError("HTTP 413 token limit", status_code=413),
                GroqRequestError("HTTP 413 token limit", status_code=413),
            ]
        )
    )
    report_generator = ReportGenerator(llm=llm)

    with pytest.raises(ReportGeneratorError, match="after one reduced-context retry"):
        report_generator.generate("Research AI", {"tasks": []}, [])

    assert llm.generate_text.call_count == 2


def test_fallback_report_is_labeled_and_keeps_source_url():
    report = write_fallback_report(
        "Research AI",
        {"tasks": []},
        [
            {
                "task": "Search recent AI developments",
                "tool": "web_search",
                "status": "success",
                "result": {
                    "results": [
                        {
                            "title": "Source",
                            "url": "https://example.com/research",
                            "content": "Verified source excerpt",
                        }
                    ]
                },
            }
        ],
    )

    assert "Factual fallback report" in report
    assert "https://example.com/research" in report


def test_missing_tavily_api_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    tool = WebSearchTool(api_key=None)
    with pytest.raises(ToolError, match="Missing TAVILY_API_KEY"):
        tool.search("recent AI news")


def test_simulated_failure_is_observed_and_retry_recovers(monkeypatch):
    executor = AgentExecutor(tavily_api_key="test-key", simulate_failure=True)
    fake_response = {
        "results": [
            {"title": "Test source", "url": "https://example.com", "content": "Found"}
        ]
    }
    with patch.object(executor.search_tool, "client") as mock_client:
        mock_client.search.return_value = fake_response
        history = executor.execute(
            {
                "tasks": [
                    {
                        "task_id": "task_1",
                        "description": "Calculate a value",
                        "tool": "calculator",
                        "input": "6 * 7",
                    },
                    {
                        "task_id": "task_2",
                        "description": "Search for supporting information",
                        "tool": "web_search",
                        "input": "AI research",
                    },
                ]
            }
        )

    assert history[0]["result"] == "42"
    assert history[1]["status"] == "success"
    assert history[1]["attempts"][0]["simulated_failure"] is True
    assert history[1]["attempts"][1]["status"] == "success"
    mock_client.search.assert_called_once()


def test_invalid_tavily_response():
    tool = WebSearchTool(api_key="test-key")
    with patch.object(tool, "client") as mock_client:
        mock_client.search.return_value = {"unexpected": "shape"}
        with pytest.raises(ToolError, match="did not contain a results list"):
            tool.search("AI", max_attempts=1)


def test_empty_tavily_results():
    tool = WebSearchTool(api_key="test-key")
    with patch.object(tool, "client") as mock_client:
        mock_client.search.return_value = {"results": []}
        with pytest.raises(ToolError, match="no search results"):
            tool.search("AI", max_attempts=1)


def test_tavily_results_are_limited_ranked_deduplicated_and_truncated():
    tool = WebSearchTool(api_key="test-key")
    results = [
        {
            "title": "High relevance",
            "publisher": "High Publisher",
            "url": "https://example.com/high",
            "content": "high " * 300,
            "score": 0.9,
            "published_date": "2026-11-01",
        },
        {
            "title": "Duplicate URL",
            "url": "https://example.com/high/",
            "content": "duplicate content",
            "score": 0.8,
        },
        {
            "title": "Medium relevance",
            "url": "https://example.com/medium",
            "content": "medium content",
            "score": 0.7,
        },
        {
            "title": "Low relevance",
            "url": "https://example.com/low",
            "content": "low content",
            "score": 0.1,
        },
        {
            "title": "Other relevant",
            "url": "https://example.com/other",
            "content": "other content",
            "score": 0.6,
        },
    ]
    with patch.object(tool, "client") as mock_client:
        mock_client.search.return_value = {"results": results}
        response = tool.search("AI research")

    assert len(response["results"]) == 3
    assert response["results"][0]["title"] == "High relevance"
    assert response["results"][0]["publisher"] == "High Publisher"
    assert response["results"][1]["publisher"] == "example.com"
    assert len(response["results"][0]["content"]) == 700
    assert response["results"][0]["published_date"] == "2026-11-01"
    assert all(item["title"] != "Low relevance" for item in response["results"])
    mock_client.search.assert_called_once_with(
        query="AI research",
        search_depth="advanced",
        max_results=3,
    )
