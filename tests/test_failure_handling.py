import json
import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import httpx
import pytest
from groq import APIStatusError, AuthenticationError

from agent.executor import AgentExecutor
from agent.groq_client import (
    GroqConfigurationError,
    GroqLLM,
    GroqRequestError,
    estimate_prompt_tokens,
)
from agent.planner import GroqPlanner, PlannerError
from agent.report_generator import (
    MAX_CORRECTION_PROMPT_BYTES,
    MAX_REPORT_PROMPT_BYTES,
    MAX_RETRY_PROMPT_BYTES,
    ReportGenerator,
    ReportGeneratorError,
)
from agent.tools import (
    ToolError,
    WebSearchTool,
    extract_evidence_quote,
    is_outside_requested_year_scope,
    is_search_landing_page,
)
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


def valid_report(
    source_title="Official AI Announcement",
    source_url="https://openai.com/example-announcement",
):
    return f"""# Research Report

## Goal
Research recent AI developments.

## Key Findings
**Verified developments:** 1
**Coverage:** 1 verified development(s); fewer than three could be verified from the returned primary-source evidence.

### 1. Example AI development
**Source type:** Official announcement [S1]
**Title:** {source_title} [S1]
**Summary:** The AI development was announced on November 18, 2026 [S1]
**Evidence:**
- The source confirms this development was announced on November 18, 2026: "The AI development was announced November 18, 2026." [S1]
**Source URL:** {source_url} [S1]
**Date status:** Verified [S1]
**Announcement date:** November 18, 2026 [S1]
**Importance assessment:** Its stated capabilities may make it relevant to its intended users.
**Future impact:** This announcement could influence future work in this area [S1]

## Comparison of Importance
| Development | Importance assessment |
|---|---|
| Example AI development | Potentially relevant to its intended users. |

## Future Impact
- This announcement could influence future work in this area [S1]

## Conclusion
The evidence supports one example finding; broader claims are unverified.
"""


def no_primary_source_report():
    return """# Research Report

## Goal
Research recent AI developments.

## Key Findings
**Verified developments:** 0
**Coverage:** 0 verified development(s); fewer than three could be verified from the returned primary-source evidence.

No developments could be confirmed from recognized primary sources in the returned evidence.

## Comparison of Importance
| Candidate | Importance assessment |
|---|---|
| None verified | Not assessed because primary-source evidence was unavailable. |

## Future Impact
No future impact is assessed because no findings are verified.

## Conclusion
No developments are presented as verified without primary-source evidence.
"""


def valid_multi_finding_report():
    return """# Research Report

## Goal
Research three recent AI developments.

## Key Findings
**Verified developments:** 3

### 1. Development Alpha
**Source type:** Official announcement [S1]
**Title:** Primary source 1 official announcement [S1]
**Summary:** Development Alpha was announced November 11, 2026 [S1]
**Evidence:**
- The source describes Development Alpha: "Development Alpha was announced November 11, 2026." [S1]
**Source URL:** https://openai.com/source-1 [S1]
**Date status:** Verified [S1]
**Announcement date:** November 11, 2026 [S1]
**Importance assessment:** It may be important for its stated use case.
**Future impact:** It could affect future use of this capability [S1]

### 2. Development Beta
**Source type:** Official announcement [S2]
**Title:** Primary source 2 official announcement [S2]
**Summary:** Development Beta was announced November 12, 2026 [S2]
**Evidence:**
- The source describes Development Beta: "Development Beta was announced November 12, 2026." [S2]
**Source URL:** https://openai.com/source-2 [S2]
**Date status:** Verified [S2]
**Announcement date:** November 12, 2026 [S2]
**Importance assessment:** It may be important for its stated use case.
**Future impact:** It could affect future use of this capability [S2]

### 3. Development Gamma
**Source type:** Official announcement [S3]
**Title:** Primary source 3 official announcement [S3]
**Summary:** Development Gamma was announced November 13, 2026 [S3]
**Evidence:**
- The source describes Development Gamma: "Development Gamma was announced November 13, 2026." [S3]
**Source URL:** https://openai.com/source-3 [S3]
**Date status:** Verified [S3]
**Announcement date:** November 13, 2026 [S3]
**Importance assessment:** It may be important for its stated use case.
**Future impact:** It could affect future use of this capability [S3]

## Comparison of Importance
| Development | Importance assessment |
|---|---|
| Development Alpha | Potentially relevant to its stated use case. |
| Development Beta | Potentially relevant to its stated use case. |
| Development Gamma | Potentially relevant to its stated use case. |

## Future Impact
- It could affect future use of this capability [S1]
- It could affect future use of this capability [S2]
- It could affect future use of this capability [S3]

## Conclusion
The sources describe three developments; comparative importance is qualitative.
"""


def report_with_verified_findings(
    count,
    source_type="official announcement",
    date_verified=True,
):
    date_fields = {
        "official announcement": "Announcement date",
        "research paper": "Paper publication date",
        "release notes": "Release date",
        "model card": "Model-card publication date",
    }
    sources = []
    findings = []
    comparison_rows = []
    future_impact_rows = []
    for index in range(1, count + 1):
        source_id = f"S{index}"
        title = f"Development {index}"
        date_text = "November 18, 2026" if date_verified else None
        evidence_prefixes = {
            "official announcement": "Official announcement",
            "research paper": "Research paper",
            "release notes": "Release notes",
            "model card": "Model card",
        }
        date_wording = {
            "official announcement": "was announced on",
            "research paper": "was published on",
            "release notes": "are dated",
            "model card": "was published on",
        }[source_type]
        source_text = f"{evidence_prefixes[source_type]} for Development {index}"
        source_text += (
            f" {date_wording} {date_text}."
            if date_text
            else " is available."
        )
        quote = source_text
        source_title = f"{source_type.title()} {index}"
        sources.append(
            {
                "source_id": source_id,
                "title": source_title,
                "publisher": "OpenAI",
                "url": f"https://openai.com/{source_type.replace(' ', '-')}-{index}",
                "published_date": "",
                "primary_source_domain": True,
                "content_source": "retrieved page",
                "content": source_text,
            }
        )
        date_value = date_text or "Date not verified"
        date_citation = f" [{source_id}]" if date_text else ""
        findings.append(
            f"""### {index}. {title}
**Source type:** {source_type} [{source_id}]
**Title:** {source_title} [{source_id}]
**Summary:** {quote} [{source_id}]
**Evidence:**
- {title} is confirmed by the cited source: "{quote}" [{source_id}]
**Source URL:** https://openai.com/{source_type.replace(' ', '-')}-{index} [{source_id}]
**Date status:** {"Verified [" + source_id + "]" if date_text else "Not verified"}
**{date_fields[source_type]}:** {date_value}{date_citation}
**Importance assessment:** Its documented release may matter to its users.
**Future impact:** It could affect future use of the documented release [{source_id}]"""
        )
        comparison_rows.append(
            f"| {title} | Its documented release may matter to its users. |"
        )
        future_impact_rows.append(
            f"- It could affect future use of the documented release [{source_id}]"
        )

    coverage = (
        f"**Coverage:** {count} of 3 requested developments are supported by "
        "the cited primary-source text."
        if count < 3
        else ""
    )
    findings_text = "\n\n".join(findings)
    if not findings_text:
        findings_text = "No development is presented as verified."
    report = f"""# Research Report

## Goal
Research three AI developments.

## Key Findings
**Verified developments:** {count}
{coverage}

{findings_text}

## Comparison of Importance
| Development | Importance assessment |
|---|---|
{chr(10).join(comparison_rows) if comparison_rows else "| None verified | Not assessed. |"}

## Future Impact
{chr(10).join(future_impact_rows) if future_impact_rows else "No future impact is assessed because no findings are verified."}

## Conclusion
The verified count reflects findings supported by cited primary-source text.
"""
    return report, sources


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
                "content_source": "retrieved page",
                "score": 0.9,
            }
        ]
    return [
        {
            "task": "Search for a recent AI development",
            "tool": "web_search",
            "status": "success",
            "result": {                        "query": "AI development announced", "results": results},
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
    assert plan["tasks"][0]["task_id"] == "official_openai"
    prompt = llm.generate_text.call_args.args[0]
    assert "Research recent AI developments" in prompt
    assert datetime.now(timezone.utc).date().isoformat() in prompt
    assert "verify each candidate development's publication" in prompt
    assert "single JSON object only" in prompt
    assert '"task_id": "task_1"' in prompt
    assert '"tool": "web_search"' in prompt
    assert '"input": "A focused query derived from the goal"' in prompt
    assert len(plan["tasks"]) == 6
    official_searches = [
        task["input"]
        for task in plan["tasks"]
        if task["task_id"].startswith("official_")
    ]
    independent_searches = [
        task["input"]
        for task in plan["tasks"]
        if task["task_id"].startswith("independent_reporting_")
    ]
    assert len(official_searches) == 2
    assert len(independent_searches) == 2
    assert all(
        domain in " ".join(official_searches)
        for domain in (
            "site:openai.com",
            "site:deepmind.google",
            "site:anthropic.com",
            "site:about.fb.com",
        )
    )
    assert all(
        phrase in " ".join(official_searches)
        for phrase in (
            "announcement",
            "research paper",
            "release notes",
            "model card",
        )
    )
    assert str(datetime.now(timezone.utc).year) in " ".join(official_searches)
    assert "site:reuters.com" in independent_searches[0]
    assert "site:apnews.com" in independent_searches[0]
    assert "independent reporting" in " ".join(independent_searches)
    assert "independent secondary reporting" in prompt
    assert llm.generate_text.call_args.kwargs == {"max_completion_tokens": 2000}


def test_planner_keeps_explicit_year_range_consistent_across_searches():
    response = valid_plan()
    response["tasks"][0]["input"] = "recent AI announcements 2024-2025"
    response["tasks"][1]["input"] = "verify publication dates for AI 2026"
    llm = Mock()
    llm.generate_text.return_value = json.dumps(response)
    planner = GroqPlanner(llm=llm)

    plan = planner.create_plan(
        "Research recent AI developments from 2024–2025"
    )

    search_queries = [
        task["input"]
        for task in plan["tasks"]
        if task["tool"] == "web_search"
    ]
    assert len(search_queries) == 6
    assert all("2024-2025" in query for query in search_queries)
    assert all("2026" not in query for query in search_queries)
    normalized_prompt = " ".join(llm.generate_text.call_args.args[0].split())
    assert "explicit scope takes precedence" in normalized_prompt


def test_planner_normalizes_recent_search_years_to_current_year():
    response = valid_plan()
    response["tasks"][0]["input"] = "AI announcements from 2024"
    response["tasks"][1]["input"] = "AI publication dates from 2025"
    llm = Mock()
    llm.generate_text.return_value = json.dumps(response)

    plan = GroqPlanner(llm=llm).create_plan("Research the latest AI developments")

    current_year = str(datetime.now(timezone.utc).year)
    search_queries = [
        task["input"]
        for task in plan["tasks"]
        if task["tool"] == "web_search"
    ]
    assert len(search_queries) == 6
    assert all(current_year in query for query in search_queries)
    assert all("2024" not in query and "2025" not in query for query in search_queries)


def test_planner_retries_markdown_fenced_json_as_invalid():
    llm = Mock()
    fenced_json = f"```json\n{json.dumps(valid_plan())}\n```"
    llm.generate_text.side_effect = [fenced_json, json.dumps(valid_plan())]
    planner = GroqPlanner(llm=llm)

    plan = planner.create_plan("Research recent AI developments")

    assert len(plan["tasks"]) == 6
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

    assert len(plan["tasks"]) == 6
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

    assert len(plan["tasks"]) == 6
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

    assert len(plan["tasks"]) == 6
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


def test_groq_client_enforces_configurable_input_token_budget(monkeypatch):
    api_client = Mock()
    monkeypatch.setenv("GROQ_MAX_INPUT_TOKENS", "128")
    llm = GroqLLM(
        api_key="unit-test-key",
        model="test-model",
        client=api_client,
    )

    with pytest.raises(GroqRequestError, match="exceeds the configured budget") as exc:
        llm.generate_text("x" * 1000)

    assert llm.max_input_tokens == 128
    assert exc.value.status_code == 413
    api_client.chat.completions.create.assert_not_called()


def test_groq_client_does_not_retry_payload_too_large():
    api_client = Mock()
    api_client.chat.completions.create.side_effect = make_api_error(
        413,
        body={
            "error": {
                "message": "Payload Too Large",
                "code": "rate_limit_exceeded",
            }
        },
    )
    llm = GroqLLM(
        api_key="unit-test-key",
        model="test-model",
        client=api_client,
    )

    with pytest.raises(GroqRequestError, match="HTTP 413"):
        llm.generate_text("A small prompt")

    api_client.chat.completions.create.assert_called_once()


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
    assert llm.generate_text.call_args.kwargs["max_completion_tokens"] == 2000
    assert "[S1] Official AI Announcement" in report
    assert "Publisher/site: Example Publisher" in report
    assert "Source publication date: November 18, 2026" in report
    assert "Tavily date metadata (unverified): 2026-11-20" in report
    assert "**Announcement date:** November 18, 2026" in report
    assert "**Source type:** Official announcement" in report
    assert "**Model-card publication date:**" not in report
    assert "https://openai.com/example-announcement" in report
    assert "https://fake.example/invented" not in report
    assert "[S1](<https://openai.com/example-announcement>)" in report
    assert "Announcement date" in report
    assert "not a comprehensive global comparison" in report
    prompt = llm.generate_text.call_args.args[0]
    assert "Tavily date metadata is" in prompt
    assert "**Verified developments:** N" in prompt
    assert "verbatim quote" in prompt
    assert "Paper publication date" in prompt
    assert "Release date" in prompt
    assert "Model-card publication date" in prompt
    assert "Date not verified" in prompt
    normalized_prompt = " ".join(prompt.split())
    for required_section in (
        "## Comparison of Importance",
        "## Future Impact",
        "## Conclusion",
    ):
        assert required_section in normalized_prompt
    assert (
        "never omit ## Comparison of Importance, ## Future Impact, or "
        "## Conclusion, even at zero"
        in normalized_prompt
    )
    assert (
        "Include exactly three only when three distinct developments have "
        "supporting primary quotes"
    ) in normalized_prompt
    assert (
        "Every factual claim in every section must have a valid source ID"
        in normalized_prompt
    )
    assert "For every numbered finding, include every field below in this order" in prompt
    assert (
        "official announcement, research paper, release notes, or model card"
        in prompt
    )
    assert "| Development | Importance assessment |" in prompt


@pytest.mark.parametrize(
    ("source_type", "date_field"),
    [
        ("official announcement", "Announcement date"),
        ("research paper", "Paper publication date"),
        ("release notes", "Release date"),
        ("model card", "Model-card publication date"),
    ],
)
def test_report_uses_date_field_for_cited_source_type(source_type, date_field):
    report, sources = report_with_verified_findings(1, source_type=source_type)

    validated = ReportGenerator._validate_and_attach_sources(report, sources)

    assert f"**Source type:** {source_type}" in validated
    assert f"**{date_field}:** November 18, 2026" in validated
    assert "Date not verified" not in validated


@pytest.mark.parametrize(
    ("source_type", "date_field"),
    [
        ("official announcement", "Announcement date"),
        ("research paper", "Paper publication date"),
        ("release notes", "Release date"),
        ("model card", "Model-card publication date"),
    ],
)
def test_report_marks_missing_source_date_as_not_verified(source_type, date_field):
    report, sources = report_with_verified_findings(
        1,
        source_type=source_type,
        date_verified=False,
    )

    validated = ReportGenerator._validate_and_attach_sources(report, sources)

    assert f"**{date_field}:** Date not verified" in validated


def test_report_rejects_date_absent_from_cited_primary_source():
    report, sources = report_with_verified_findings(1)
    report = report.replace(
        "**Announcement date:** November 18, 2026 [S1]",
        "**Announcement date:** November 19, 2026 [S1]",
    )

    with pytest.raises(ValueError, match="not present in the cited primary-source text"):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_report_rejects_source_type_not_supported_by_cited_text():
    report, sources = report_with_verified_findings(1)
    report = report.replace(
        "**Source type:** official announcement [S1]",
        "**Source type:** model card [S1]",
    ).replace(
        "**Announcement date:** November 18, 2026 [S1]",
        "**Model-card publication date:** November 18, 2026 [S1]",
    )

    with pytest.raises(ValueError, match="source type is not supported by its cited source"):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_report_rejects_finding_missing_source_type():
    report, sources = report_with_verified_findings(1)
    report = report.replace(
        "**Source type:** official announcement [S1]\n",
        "",
    )

    with pytest.raises(ValueError, match="finding 1 is missing the source type field"):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_report_rejects_invalid_source_type_value():
    report, sources = report_with_verified_findings(1)
    report = report.replace(
        "**Source type:** official announcement [S1]",
        "**Source type:** technical blog [S1]",
    )

    with pytest.raises(ValueError, match="finding 1 has an unsupported source type"):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_report_rejects_comparison_table_without_importance_assessment_heading():
    report, sources = report_with_verified_findings(1)
    report = report.replace(
        "| Development | Importance assessment |",
        "| Development | Importance |",
    )

    with pytest.raises(
        ValueError,
        match="comparison table must label the importance assessment",
    ):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_report_accepts_complete_finding_schema_and_comparison_heading():
    report, sources = report_with_verified_findings(1)

    validated = ReportGenerator._validate_and_attach_sources(report, sources)

    assert "**Source type:** official announcement [S1]" in validated
    assert "**Title:** Official Announcement 1 [S1]" in validated
    assert "**Summary:** Official announcement for Development 1" in validated
    assert "**Evidence:**" in validated
    assert "**Source URL:** https://openai.com/official-announcement-1 [S1]" in validated
    assert "**Date status:** Verified [S1]" in validated
    assert "**Announcement date:** November 18, 2026 [S1]" in validated
    assert "**Importance assessment:**" in validated
    assert "**Future impact:**" in validated
    assert "| Development | Importance assessment |" in validated


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("**Title:**", "missing the title field"),
        ("**Summary:**", "missing the summary field"),
        ("**Source URL:**", "missing the source url field"),
        ("**Date status:**", "missing the date status field"),
        ("**Future impact:**", "missing the future impact field"),
        ("**Evidence:**", "missing the evidence field"),
    ],
)
def test_report_rejects_missing_required_finding_field(field, message):
    report, sources = report_with_verified_findings(1)
    report = "\n".join(
        line for line in report.splitlines() if not line.startswith(field)
    )

    with pytest.raises(ValueError, match=message):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_report_rejects_summary_not_supported_by_cited_primary_evidence():
    report, sources = report_with_verified_findings(1)
    report = report.replace(
        "**Summary:** Official announcement for Development 1 "
        "was announced on November 18, 2026. [S1]",
        "**Summary:** Development 1 achieved a 99% benchmark score [S1]",
    )

    with pytest.raises(
        ValueError,
        match="summary is not supported by its cited primary-source evidence",
    ):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_report_requires_date_status_to_match_the_verified_date_field():
    report, sources = report_with_verified_findings(1)
    report = report.replace(
        "**Date status:** Verified [S1]",
        "**Date status:** Not verified",
    )

    with pytest.raises(
        ValueError,
        match="date status does not match its source-specific date field",
    ):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_report_requires_cited_potential_future_impact():
    report, sources = report_with_verified_findings(1)
    report = report.replace(
        "**Future impact:** It could affect future use of the documented release [S1]",
        "**Future impact:** It will transform every industry",
    )

    with pytest.raises(
        ValueError,
        match="future impact must cite a primary source",
    ):
        ReportGenerator._validate_and_attach_sources(report, sources)


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_report_validator_counts_findings_grounded_in_primary_evidence(count):
    report, sources = report_with_verified_findings(count)

    validated = ReportGenerator._validate_and_attach_sources(report, sources)

    assert f"**Verified developments:** {count}" in validated
    assert validated.count("### ") == count
    if count < 3:
        assert f"**Coverage:** {count} of 3 requested developments" in validated


def test_report_validator_rejects_fact_without_matching_primary_source_quote():
    report, sources = report_with_verified_findings(1)
    report = report.replace(
        '"Official announcement for Development 1 was announced on November 18, 2026."',
        '"This unsupported claim does not appear in the source."',
    )

    with pytest.raises(
        ValueError,
        match="no exact verbatim quote",
    ):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_report_validator_rejects_unsupported_claim_with_unrelated_exact_quote():
    report, sources = report_with_verified_findings(1)
    report = report.replace(
        '- Development 1 is confirmed by the cited source: '
        '"Official announcement for Development 1 was announced on November 18, 2026." [S1]',
        '- Development 1 achieved 99% accuracy: '
        '"Official announcement for Development 1 was announced on November 18, 2026." [S1]',
    )

    with pytest.raises(
        ValueError,
        match="no exact verbatim quote",
    ):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_report_generation_does_not_promote_unsupported_findings():
    unsupported_report = valid_report().replace(
        "**Summary:** The AI development was announced on November 18, 2026 [S1]",
        "**Summary:** The AI development achieved 99% accuracy [S1]",
    )
    llm = Mock()
    llm.generate_text.side_effect = [unsupported_report, valid_report()]
    generator = ReportGenerator(llm=llm)

    report = generator.generate("Research AI", {}, report_history())

    assert llm.generate_text.call_count == 2
    assert llm.generate_text.call_args_list[1].kwargs == {
        "max_completion_tokens": 2000
    }
    correction_prompt = llm.generate_text.call_args_list[1].args[0]
    assert "summary is not supported by its cited primary-source evidence" in (
        correction_prompt
    )
    assert "**Summary:** The AI development achieved 99% accuracy" not in report
    assert "**Verified developments:** 1" in report


def test_report_validator_rejects_finding_when_quote_extraction_is_unavailable():
    report, sources = report_with_verified_findings(1)
    sources[0]["evidence_quote"] = None

    with pytest.raises(
        ValueError,
        match="no exact verbatim quote",
    ):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_report_validator_rejects_date_without_source_publication_context():
    report, sources = report_with_verified_findings(1)
    sources[0]["content"] = (
        "Official announcement for Development 1. "
        "An unrelated example date was November 18, 2026."
    )

    with pytest.raises(
        ValueError,
        match="with publication context",
    ):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_secondary_reporting_cannot_support_a_verified_finding():
    report, sources = report_with_verified_findings(1)
    sources.append(
        {
            "source_id": "S2",
            "title": "Independent reporting",
            "publisher": "Reuters",
            "url": "https://reuters.com/technology/ai",
            "content": sources[0]["content"],
            "evidence_quote": (
                "Official announcement for Development 1 was announced "
                "on November 18, 2026."
            ),
            "primary_source_domain": False,
            "content_source": "retrieved page",
            "source_classification": "independent reporting",
        }
    )
    report = report.replace(
        '"Official announcement for Development 1 was announced on November 18, 2026." [S1]',
        '"Official announcement for Development 1 was announced on November 18, 2026." [S2]',
    )

    with pytest.raises(
        ValueError,
        match="no eligible recognized primary-source source ID",
    ):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_independent_reporting_adds_context_without_replacing_primary_evidence():
    report, sources = report_with_verified_findings(1)
    independent_quote = (
        "Reuters reported that Development 1 attracted new users."
    )
    sources.append(
        {
            "source_id": "S2",
            "title": "Reuters analysis of Development 1",
            "publisher": "Reuters",
            "url": "https://reuters.com/technology/ai/development-1",
            "content": independent_quote,
            "evidence_quote": independent_quote,
            "primary_source_domain": False,
            "content_source": "retrieved page",
            "source_classification": "independent reporting",
        }
    )
    report = report.replace(
        '**Evidence:**\n',
        '**Evidence:**\n'
        '- Independent context: Reuters reported new user interest in '
        f'Development 1: "{independent_quote}" [S2]\n',
    )

    validated = ReportGenerator._validate_and_attach_sources(report, sources)

    assert "**Verified developments:** 1" in validated
    assert f'"{independent_quote}" [S2](<https://reuters.com/technology/ai/development-1>)' in validated


def test_independent_context_cannot_be_the_only_verified_fact():
    report, sources = report_with_verified_findings(1)
    report = report.replace(
        '- Development 1 is confirmed by the cited source: '
        '"Official announcement for Development 1 was announced on November 18, 2026." [S1]',
        '- Independent context: Reuters discussed Development 1: '
        '"Reuters discussed Development 1." [S2]',
    )
    sources.append(
        {
            "source_id": "S2",
            "title": "Reuters analysis of Development 1",
            "publisher": "Reuters",
            "url": "https://reuters.com/technology/ai/development-1",
            "content": "Reuters discussed Development 1.",
            "evidence_quote": "Reuters discussed Development 1.",
            "primary_source_domain": False,
            "content_source": "retrieved page",
            "source_classification": "independent reporting",
        }
    )

    with pytest.raises(
        ValueError,
        match="no primary-source fact bullet",
    ):
        ReportGenerator._validate_and_attach_sources(report, sources)


def test_evidence_quote_extraction_returns_exact_text_or_unavailable():
    source_text = (
        "The AI system launched on November 18, 2026. "
        "Its release includes a verified evaluation."
    )

    assert extract_evidence_quote(source_text, "AI system release") == (
        "The AI system launched on November 18, 2026."
    )
    assert extract_evidence_quote("", "AI system release") is None
    assert extract_evidence_quote("x" * 300, "AI system release") is None


def test_evidence_quote_is_an_exact_page_text_substring_not_the_title():
    title = "Gemini 3.1 Pro: A smarter model for your most complex tasks"
    page_text = (
        f"{title}.\n"
        "Gemini 3.1 Pro launched on November 18, 2026."
    )

    quote = extract_evidence_quote(page_text, "Gemini Pro launched", title)

    assert quote == "Gemini 3.1 Pro launched on November 18, 2026."
    assert quote in page_text
    assert quote != title
    assert extract_evidence_quote(title, "Gemini model", title) is None


def test_weather_next_quote_skips_page_title_and_selects_exact_body_claim():
    title = (
        "WeatherNext: AI model achieves breakthrough in forecasting cyclones"
    )
    page_text = """August 6, 2026 Science
# WeatherNext: AI model achieves breakthrough in forecasting cyclones
WeatherNext enables accurate cyclone forecasts that can give an extra day of warning. Now we are open sourcing the model.
Predicting how dangerous cyclones develop is a longstanding challenge where every hour counts."""

    quote = extract_evidence_quote(
        page_text,
        "2026 WeatherNext AI cyclone forecast development",
        title,
    )

    assert quote == (
        "WeatherNext enables accurate cyclone forecasts that can give an "
        "extra day of warning."
    )
    assert quote in page_text
    assert quote != title


@pytest.mark.parametrize(
    ("title", "url", "query", "page_text", "expected_quote"),
    [
        (
            "When AI builds itself",
            "https://www.anthropic.com/institute/recursive-self-improvement",
            "Anthropic recursive self-improvement AI code development 2026",
            """# When AI builds itself
Our progress toward recursive self-improvement, and its implications.
Using public benchmarks and previously unreported data from within Anthropic, The Anthropic Institute is showing that AI is already accelerating the development of AI systems.
As of May 2026, more than 80% of the code we merge into Anthropic’s codebase was authored by Claude.""",
            "As of May 2026, more than 80% of the code we merge into Anthropic’s codebase was authored by Claude.",
        ),
        (
            "Introducing Gemini 4 Hydrogen",
            "https://deepmind.google/blog/introducing-gemini-4-hydrogen",
            "2026 Gemini 4 Hydrogen AI model announcement",
            """# Introducing Gemini 4 Hydrogen
In this article
Unlocking efficiencies in multi-model workloads
Today, we’re introducing Gemini 4 Hydrogen, bringing cutting-edge intelligence to everyone — with speed and efficiency for everyday coding and agentic workflows.""",
            "Today, we’re introducing Gemini 4 Hydrogen, bringing cutting-edge intelligence to everyone — with speed and efficiency for everyday coding and agentic workflows.",
        ),
        (
            "Introducing GPT-6.2 Astra and Sol",
            "https://openai.com/index/introducing-gpt-6-2-astra-sol",
            "2026 AI model announcement GPT-6.2 release",
            """# Introducing GPT-6.2 Astra and Sol
We’re introducing GPT-6.2 Astra, our new frontier model for your hardest projects, and GPT-6.2 Sol, our efficient, versatile model for everyday work.
On Agents’ Last Exam, which tests multistep professional work, GPT-6.2 Astra sets a new high.""",
            "We’re introducing GPT-6.2 Astra, our new frontier model for your hardest projects, and GPT-6.2 Sol, our efficient, versatile model for everyday work.",
        ),
    ],
)
def test_realistic_source_quotes_are_substantive_exact_page_substrings(
    title,
    url,
    query,
    page_text,
    expected_quote,
):
    quote = extract_evidence_quote(page_text, query, title)

    assert quote == expected_quote
    assert quote in page_text
    assert ReportGenerator.classify_source_url(url, title, page_text) == (
        "official announcement"
    )


def test_official_source_type_classification_uses_page_type_not_domain_alone():
    assert ReportGenerator.is_primary_source_url(
        "https://deepmind.com/blog/weathernext-ai-model-achieves-breakthrough-in-forecasting-cyclones"
    )
    assert ReportGenerator.classify_source_url(
        "https://deepmind.com/blog/weathernext-ai-model-achieves-breakthrough-in-forecasting-cyclones",
        "WeatherNext: AI model achieves breakthrough in forecasting cyclones",
    ) == "official announcement"
    assert ReportGenerator.classify_source_url(
        "https://www.anthropic.com/institute/recursive-self-improvement",
        "When AI builds itself",
    ) == "official announcement"
    assert ReportGenerator.classify_source_url(
        "https://help.openai.com/en/articles/9624314-model-release-notes",
        "Model Release Notes | OpenAI Help Center",
    ) == "release notes"
    assert ReportGenerator.classify_source_url(
        "https://arxiv.org/abs/2601.01234",
        "A model research paper",
    ) == "research paper"


def test_official_page_header_supports_abbreviated_publication_month():
    page_text = (
        "# Introducing Gemini 4 Hydrogen\n"
        "Nov 12, 2026\n"
        "Today, we’re introducing Gemini 4 Hydrogen for everyday coding."
    )

    assert ReportGenerator._verified_publication_date(
        "official announcement",
        page_text,
    ) == "Nov 12, 2026"


def test_weather_next_report_accepts_exact_evidence_and_page_header_date():
    title = "WeatherNext: AI model achieves breakthrough in forecasting cyclones"
    url = (
        "https://deepmind.com/blog/"
        "weathernext-ai-model-achieves-breakthrough-in-forecasting-cyclones"
    )
    quote = (
        "WeatherNext enables accurate cyclone forecasts that can give an extra "
        "day of warning."
    )
    page_text = (
        "August 6, 2026 Science\n"
        f"# {title}\n"
        f"{quote} Now we are open sourcing the model."
    )
    report = f"""# Research Report

## Goal
Research recent AI developments.

## Key Findings
**Verified developments:** 1

### 1. WeatherNext cyclone forecasting
**Source type:** official announcement [S1]
**Title:** {title} [S1]
**Summary:** {quote} [S1]
**Evidence:**
- "{quote}" [S1]
**Source URL:** {url} [S1]
**Date status:** Verified [S1]
**Announcement date:** August 6, 2026 [S1]
**Importance assessment:** The forecast lead time is relevant to preparedness.
**Future impact:** The additional warning time could help forecasters prepare [S1]

## Comparison of Importance
| Development | Importance assessment |
| --- | --- |
| WeatherNext cyclone forecasting | It offers additional warning time. |

## Future Impact
- The additional warning time could help forecasters prepare [S1]

## Conclusion
One development is supported by a primary-source page quote.
"""
    sources = [
        {
            "source_id": "S1",
            "title": title,
            "publisher": "Google DeepMind",
            "url": url,
            "primary_source_domain": True,
            "source_classification": "official announcement",
            "content_source": "retrieved page",
            "content": page_text,
            "evidence_quote": quote,
        }
    ]

    validated = ReportGenerator._validate_and_attach_sources(report, sources)

    assert "**Verified developments:** 1" in validated
    assert "**Date status:** Verified [S1]" in validated
    assert "**Announcement date:** August 6, 2026 [S1]" in validated


def test_weather_next_evidence_and_date_survive_report_prompt_compaction():
    title = "WeatherNext: AI model achieves breakthrough in forecasting cyclones"
    url = (
        "https://deepmind.com/blog/"
        "weathernext-ai-model-achieves-breakthrough-in-forecasting-cyclones"
    )
    quote = (
        "WeatherNext enables accurate cyclone forecasts that can give an extra "
        "day of warning."
    )
    page_text = (
        "August 6, 2026 Science\n"
        f"# {title}\n"
        f"{quote} Now we are open sourcing the model."
    )
    history = report_history(
        [
            {
                "title": title,
                "publisher": "Google DeepMind",
                "url": url,
                "content": page_text,
                "content_source": "retrieved page",
                "query": "2026 WeatherNext AI cyclone forecast development",
                "score": 0.9,
            }
        ]
    )

    prompt, sources = ReportGenerator._build_prompt(
        "Research 2026 AI developments",
        {"tasks": []},
        history,
        max_prompt_bytes=9000,
        max_sources=3,
        source_content_chars=500,
    )

    assert len(sources) == 1
    assert sources[0]["primary_source_domain"] is True
    assert sources[0]["source_classification"] == "official announcement"
    assert sources[0]["source_text_publication_date"] == "August 6, 2026"
    assert sources[0]["evidence_quote"] == quote
    assert quote in sources[0]["content"]
    assert quote in prompt
    assert "August 6, 2026" in prompt


def test_official_primary_sources_keep_ids_and_eligibility_through_validation(caplog):
    caplog.set_level(logging.INFO)
    weather_title = (
        "WeatherNext: AI model achieves breakthrough in forecasting cyclones"
    )
    weather_url = (
        "https://deepmind.com/blog/"
        "weathernext-ai-model-achieves-breakthrough-in-forecasting-cyclones"
    )
    weather_quote = (
        "WeatherNext enables accurate cyclone forecasts that can give an extra "
        "day of warning."
    )
    official_title = "Introducing the Example Reasoning Model"
    official_url = "https://openai.com/index/introducing-example-reasoning-model"
    official_quote = (
        "The model can reason through complex tasks and use tools to complete them."
    )
    history = report_history(
        [
            {
                "title": weather_title,
                "publisher": "Google DeepMind",
                "url": weather_url,
                "content": f"# {weather_title}\n{weather_quote}",
                "content_source": "retrieved page",
                "evidence_quote": weather_quote,
                "query": "WeatherNext AI cyclone forecast 2026",
                "score": 0.99,
            },
            {
                "title": official_title,
                "publisher": "OpenAI",
                "url": official_url,
                "content": f"# {official_title}\n{official_quote}",
                "content_source": "retrieved page",
                "evidence_quote": official_quote,
                "query": "OpenAI reasoning model 2026 announcement",
                "score": 0.98,
            },
        ]
    )

    prompt, sources = ReportGenerator._build_prompt(
        "Research 2026 AI developments",
        {"tasks": []},
        history,
        max_prompt_bytes=9000,
        max_sources=4,
        source_content_chars=500,
    )
    evidence_json = prompt.split("Evidence JSON:\n", 1)[1].split(
        "\n\nSource groups", 1
    )[0]
    prompt_sources = json.loads(evidence_json)["sources"]

    assert len(sources) == 2
    assert all(source["primary_source_domain"] for source in sources)
    assert all(source["primary_evidence_eligible"] for source in sources)
    assert {
        source["source_id"]: source["primary_evidence_eligible"]
        for source in prompt_sources
    } == {
        source["source_id"]: source["primary_evidence_eligible"]
        for source in sources
    }

    finding_blocks = []
    comparison_rows = []
    for index, source in enumerate(sources, start=1):
        source_id = source["source_id"]
        quote = source["evidence_quote"]
        title = source["title"]
        finding_blocks.append(
            f"""### {index}. {title}
**Source type:** {source["source_classification"]} [{source_id}]
**Title:** {title} [{source_id}]
**Summary:** {quote} [{source_id}]
**Evidence:**
- "{quote}" [{source_id}]
**Source URL:** {source["url"]} [{source_id}]
**Date status:** Not verified [{source_id}]
**Announcement date:** Date not verified
**Importance assessment:** The documented capability is relevant to its stated use.
**Future impact:** This capability could support future work in this area [{source_id}]"""
        )
        comparison_rows.append(
            f"| {title} | Its documented capability is relevant to its stated use. |"
        )
    report = f"""# Research Report

## Goal
Research 2026 AI developments.

## Key Findings
**Verified developments:** 2
**Coverage:** Two supported developments are described.

{chr(10).join(finding_blocks)}

## Comparison of Importance
| Development | Importance assessment |
|---|---|
{chr(10).join(comparison_rows)}

## Future Impact
{chr(10).join(
    f"- This capability could support future work in this area [{source['source_id']}]"
    for source in sources
)}

## Conclusion
Both findings are supported by exact primary-source page quotations.
"""

    validated = ReportGenerator._validate_and_attach_sources(report, sources)

    assert "**Verified developments:** 2" in validated
    assert weather_url in validated
    assert official_url in validated
    assert "Report source diagnostics: retrieved=2 retained=2 primary_eligible=2 evidence_supported=2" in caplog.text
    assert "Report validation source diagnostics: retained=2 primary_eligible=2 evidence_supported=2 rejected=0" in caplog.text


def test_official_domain_snippet_is_not_primary_evidence():
    history = report_history(
        [
            {
                "title": "Official AI announcement",
                "publisher": "OpenAI",
                "url": "https://openai.com/news/example-announcement",
                "content": "Search snippet mentions an AI announcement.",
                "content_source": "search excerpt",
                "query": "AI announcement",
            }
        ]
    )

    prompt, sources = ReportGenerator._build_prompt(
        "Research recent AI developments",
        {"tasks": []},
        history,
        max_prompt_bytes=9000,
        max_sources=3,
        source_content_chars=500,
    )
    evidence_json = prompt.split("Evidence JSON:\n", 1)[1].split(
        "\n\nSource groups", 1
    )[0]
    prompt_source = json.loads(evidence_json)["sources"][0]

    assert sources[0]["primary_source_domain"] is True
    assert sources[0]["primary_evidence_eligible"] is False
    assert prompt_source["primary_evidence_eligible"] is False
    assert "No recognized primary-source URLs were returned with retrieved page text" in prompt
    with pytest.raises(
        ValueError,
        match="no recognized primary-source text evidence",
    ):
        ReportGenerator._validate_and_attach_sources(
            valid_report(
                source_title=sources[0]["title"],
                source_url=sources[0]["url"],
            ),
            sources,
        )


def test_report_correction_receives_the_nonempty_latest_source_index(caplog):
    caplog.set_level(logging.INFO)
    results = []
    for index in range(11):
        title = f"Official announcement about AI development {index}"
        quote = f"The organization announced AI development number {index}."
        results.append(
            {
                "title": title,
                "publisher": "OpenAI",
                "url": f"https://openai.com/news/2026/ai-development-{index}",
                "content": quote,
                "evidence_quote": quote,
                "content_source": "retrieved page",
                "query": "recent AI developments 2026",
                "score": 0.99 - index / 100,
            }
        )
    for index in range(3):
        title = f"Independent AI coverage {index}"
        quote = f"Independent outlet reported AI development {index}."
        results.append(
            {
                "title": title,
                "publisher": "Reuters",
                "url": f"https://reuters.com/technology/ai-development-{index}",
                "content": quote,
                "evidence_quote": quote,
                "content_source": "retrieved page",
                "query": "recent AI developments 2026",
                "score": 0.8 - index / 100,
            }
        )
    history = report_history(results)
    initial_prompt, initial_sources = ReportGenerator._build_prompt(
        "Research 2026 AI developments",
        {"tasks": []},
        history,
        max_prompt_bytes=MAX_REPORT_PROMPT_BYTES,
        max_sources=18,
        source_content_chars=360,
    )
    source = next(
        record
        for record in initial_sources
        if record["primary_evidence_eligible"]
    )
    source_id = source["source_id"]
    quote = source["evidence_quote"]
    valid_correction = f"""# Research Report

## Goal
Research 2026 AI developments.

## Key Findings
**Verified developments:** 1

### 1. {source["title"]}
**Source type:** official announcement [{source_id}]
**Title:** {source["title"]} [{source_id}]
**Summary:** {quote} [{source_id}]
**Evidence:**
- "{quote}" [{source_id}]
**Source URL:** {source["url"]} [{source_id}]
**Date status:** Not verified [{source_id}]
**Announcement date:** Date not verified
**Importance assessment:** The announcement documents a specific AI development.
**Future impact:** This development could inform future work in this area [{source_id}]

## Comparison of Importance
| Development | Importance assessment |
|---|---|
| {source["title"]} | The documented development is relevant to its stated use. |

## Future Impact
- This development could inform future work in this area [{source_id}]

## Conclusion
One development is supported by a primary-source page quotation.
"""
    empty_index_report = """# Research Report

## Goal
Research 2026 AI developments.

## Key Findings
**Verified developments:** 0
The supplied source index contains no entries; therefore no primary-source quotes are available.

## Comparison of Importance
| Development | Importance assessment |
|---|---|
| None verified | Not assessed. |

## Future Impact
No future impact is assessed because no findings are verified.

## Conclusion
No finding can be verified without source evidence.
"""
    llm = Mock()
    llm.generate_text.side_effect = [empty_index_report, valid_correction]
    generator = ReportGenerator(llm=llm)

    report = generator.generate("Research 2026 AI developments", {}, history)

    initial_evidence = json.loads(
        initial_prompt.split("Evidence JSON:\n", 1)[1].split(
            "\n\nSource groups", 1
        )[0]
    )
    correction_prompt = llm.generate_text.call_args_list[1].args[0]
    correction_json = correction_prompt.split(
        "Correction source index JSON:\n",
        1,
    )[1]
    correction_index, _ = json.JSONDecoder().raw_decode(correction_json.lstrip())
    eligible_initial = [
        item
        for item in initial_evidence["sources"]
        if item["primary_evidence_eligible"]
    ]
    eligible_correction = [
        item
        for item in correction_index["sources"]
        if item["primary_evidence_eligible"]
    ]

    assert len(initial_evidence["sources"]) == 14
    assert len(eligible_initial) == 11
    assert len(eligible_correction) == 11
    assert "Source index: Evidence JSON.sources has 14 records" in initial_prompt
    assert "11 exact-quote-supported" in " ".join(initial_prompt.split())
    assert {
        item["source_id"] for item in eligible_correction
    } == {
        item["source_id"] for item in eligible_initial
    }
    for item in eligible_initial:
        assert item["source_id"]
        assert item["title"]
        assert item["url"]
        assert item["classification"] == "official announcement"
        assert item["evidence_quote"] in item["content"]
        assert item["primary_evidence_eligible"] is True
    for item in eligible_correction:
        assert item["source_id"]
        assert item["title"]
        assert item["url"]
        assert item["classification"] == "official announcement"
        assert item["evidence_quote"] in item["content"]
        assert item["primary_evidence_eligible"] is True
    normalized_correction = " ".join(correction_prompt.split())
    assert (
        "13 record(s), 11 primary-eligible, 11 exact-quote-supported."
    ) in normalized_correction
    assert any(
        "1 of 14 source record(s) were omitted" in limitation
        for limitation in correction_index["coverage_limitations"]
    )
    assert "claims that no source index entries" in caplog.text
    assert "11 exact-quote-supported source record(s)" in caplog.text
    assert "**Verified developments:** 1" in report


def test_missing_sections_correction_packs_all_eligible_source_records(caplog):
    caplog.set_level(logging.INFO)
    results = []
    for index in range(10):
        title = f"Official announcement for AI development {index}"
        quote = (
            f"The organization announced AI development {index}, describing "
            "a capability supported by its published research and documentation."
        )
        results.append(
            {
                "title": title,
                "publisher": "OpenAI",
                "url": f"https://openai.com/news/2026/development-{index}",
                "content": (
                    f"{quote} The page also explains the intended use and "
                    "availability of the announcement."
                ),
                "evidence_quote": quote,
                "content_source": "retrieved page",
                "query": "AI developments 2026",
                "score": 0.99 - index / 100,
            }
        )
    for index in range(3):
        title = f"Independent coverage of AI development {index}"
        quote = f"Independent reporting discussed development {index}."
        results.append(
            {
                "title": title,
                "publisher": "Reuters",
                "url": f"https://reuters.com/technology/ai-development-{index}",
                "content": f"{quote} Further context from the outlet.",
                "evidence_quote": quote,
                "content_source": "retrieved page",
                "query": "AI developments 2026",
                "score": 0.7 - index / 100,
            }
        )
    history = report_history(results)
    _, initial_sources = ReportGenerator._build_prompt(
        "Research 2026 AI developments",
        {},
        history,
        max_prompt_bytes=MAX_REPORT_PROMPT_BYTES,
        max_sources=18,
        source_content_chars=360,
    )
    source = next(
        item for item in initial_sources if item["primary_evidence_eligible"]
    )
    source_id = source["source_id"]
    quote = source["evidence_quote"]
    impact = f"This capability could inform future work [{source_id}]"
    finding = f"""### 1. {source["title"]}
**Source type:** official announcement [{source_id}]
**Title:** {source["title"]} [{source_id}]
**Summary:** {quote} [{source_id}]
**Evidence:**
- "{quote}" [{source_id}]
**Source URL:** {source["url"]} [{source_id}]
**Date status:** Not verified [{source_id}]
**Announcement date:** Date not verified
**Importance assessment:** The announcement documents a specific capability.
**Future impact:** {impact}"""
    invalid_report = f"""# Research Report

## Goal
Research 2026 AI developments.

## Key Findings
**Verified developments:** 1

{finding}

## Future Impact
- {impact}
"""
    corrected_report = f"""# Research Report

## Goal
Research 2026 AI developments.

## Key Findings
**Verified developments:** 1

{finding}

## Comparison of Importance
| Development | Importance assessment |
|---|---|
| {source["title"]} | The documented capability is relevant to its stated use. |

## Future Impact
- {impact}

## Conclusion
One finding is supported by primary-source evidence.

## Sources
Replaced by the validated source list.
"""
    llm = Mock()
    llm.generate_text.side_effect = [invalid_report, corrected_report]
    generator = ReportGenerator(llm=llm)

    report = generator.generate("Research 2026 AI developments", {}, history)

    correction_prompt = llm.generate_text.call_args_list[1].args[0]
    correction_json = correction_prompt.split(
        "Correction source index JSON:\n",
        1,
    )[1]
    correction_index, _ = json.JSONDecoder().raw_decode(correction_json.lstrip())
    eligible_sources = [
        item
        for item in correction_index["sources"]
        if item["primary_evidence_eligible"]
    ]

    assert "missing required sections: comparison of importance, conclusion" in (
        correction_prompt
    )
    assert (
        "Add these missing headings: ## Comparison of Importance, ## Conclusion"
        in correction_prompt
    )
    assert all(
        heading in correction_prompt
        for heading in (
            "## Goal",
            "## Key Findings",
            "## Comparison of Importance",
            "## Future Impact",
            "## Conclusion",
            "## Sources",
        )
    )
    assert len(eligible_sources) == 10
    assert all(
        item["source_id"]
        and item["title"]
        and item["url"]
        and item["classification"] == "official announcement"
        and item["evidence_quote"]
        and item["content"]
        for item in eligible_sources
    )
    assert len(correction_prompt.encode("utf-8")) <= MAX_CORRECTION_PROMPT_BYTES
    assert "omitted=3" in caplog.text
    assert "## Future Impact" in report
    assert "## Sources" in report


def test_report_saving_preserves_utf8_punctuation(tmp_path):
    report = "Research\u202f— O’Neil’s notes (2024\u20112025): it’s verified."
    generator = ReportGenerator(llm=Mock())

    path = generator.save(report, output_dir=str(tmp_path))

    with open(path, "rb") as saved_report:
        decoded = saved_report.read().decode("utf-8")
    assert decoded == report
    assert "â€¯" not in decoded
    assert "â€‘" not in decoded


def test_report_prompt_keeps_evidence_from_distinct_searches_with_same_text():
    history = []
    for index in range(6):
        history.append(
            {
                "task": f"Search candidate {index}",
                "tool": "web_search",
                "status": "success",
                "result": {
                    "query": f"AI research candidate {index}",
                    "results": [
                        {
                            "title": f"Official announcement {index}",
                            "publisher": "OpenAI",
                            "url": f"https://openai.com/research/{index}",
                            "content": "Shared official evidence text " * 12,
                            "content_source": "retrieved page",
                            "published_date": "",
                            "score": 0.9 - index / 100,
                        }
                    ],
                },
            }
        )

    prompt, sources = ReportGenerator._build_prompt(
        "Research AI candidates",
        {"tasks": []},
        history,
        max_prompt_bytes=9000,
        max_sources=8,
        source_content_chars=700,
    )

    assert len(sources) == 6
    assert {source["query"] for source in sources} == {
        f"AI research candidate {index}" for index in range(6)
    }
    expected_content = ("Shared official evidence text " * 12).strip()
    assert all(source["content"] == expected_content for source in sources)
    assert all(f"candidate {index}" in prompt for index in range(6))


def test_report_prompt_groups_related_primary_and_independent_sources():
    history = report_history(
        [
            {
                "title": "Introducing Muse Spark",
                "publisher": "Meta",
                "url": "https://about.fb.com/news/2026/muse-spark",
                "content": "Muse Spark launched in November 2026.",
                "content_source": "retrieved page",
                "query": "Muse Spark 2026",
            },
            {
                "title": "Reuters analysis of Muse Spark",
                "publisher": "Reuters",
                "url": "https://reuters.com/technology/ai/muse-spark",
                "content": "Muse Spark has drawn attention from independent analysts.",
                "content_source": "retrieved page",
                "query": "Muse Spark 2026",
            },
        ]
    )

    prompt, sources = ReportGenerator._build_prompt(
        "Research Muse Spark",
        {"tasks": []},
        history,
        max_prompt_bytes=9000,
        max_sources=8,
        source_content_chars=500,
    )
    evidence_json = prompt.split("Evidence JSON:\n", 1)[1].split(
        "\n\nSource groups", 1
    )[0]
    evidence = json.loads(evidence_json)

    assert len(sources) == 2
    assert evidence["source_groups"] == [
        {
            "candidate_id": "C1",
            "subject": "Introducing Muse Spark",
            "primary_source_ids": ["S1"],
            "independent_source_ids": ["S2"],
        }
    ]


@pytest.mark.parametrize(
    ("query", "url", "title", "content", "published_date", "is_out_of_scope"),
    [
        (
            "AI announcement 2026",
            "https://openai.com/news/2024/older-model",
            "Older model",
            "An older announcement.",
            "",
            True,
        ),
        (
            "AI announcement 2026",
            "https://openai.com/news/2026/new-model",
            "New model",
            "An announcement from 2026.",
            "",
            False,
        ),
        (
            "AI announcement 2024-2025",
            "https://openai.com/news/2025/model",
            "Model",
            "An announcement from 2025.",
            "",
            False,
        ),
        (
            "AI announcement 2026",
            "https://openai.com/news/model",
            "Model",
            "Date not verified.",
            "",
            False,
        ),
    ],
)
def test_requested_year_filter_excludes_only_clearly_outdated_sources(
    query,
    url,
    title,
    content,
    published_date,
    is_out_of_scope,
):
    assert (
        is_outside_requested_year_scope(
            query,
            url,
            title,
            content,
            published_date,
        )
        is is_out_of_scope
    )


def test_search_landing_pages_are_separated_from_specific_articles():
    assert is_search_landing_page(
        "AI News | Latest Headlines and Developments",
        "https://reuters.com/technology/artificial-intelligence",
    )
    assert not is_search_landing_page(
        "A named AI system was announced",
        "https://reuters.com/technology/2026/named-ai-system",
    )


def test_report_generator_retains_all_sources_from_five_search_tasks():
    executor = AgentExecutor(tavily_api_key="test-key")
    search_tasks = []
    search_responses = []
    urls = []
    for task_index in range(5):
        query = f"AI development announced search task {task_index} 2026"
        results = []
        for result_index in range(3):
            url = (
                "https://openai.com/research/"
                f"task-{task_index}-result-{result_index}"
            )
            urls.append(url)
            results.append(
                {
                    "title": (
                        f"Official announcement task {task_index} "
                        f"result {result_index}"
                    ),
                    "publisher": "OpenAI",
                    "url": url,
                    "content": (
                        "The AI development was announced November 18, 2026. "
                        f"WHOLE_EVIDENCE_PAYLOAD_{task_index}_{result_index} "
                        * 80
                    ),
                    "content_source": "extracted page",
                    "published_date": "2026-11-18",
                    "score": 0.99 - (task_index * 3 + result_index) / 100,
                }
            )
        search_tasks.append(
            {
                "task_id": f"search_{task_index}",
                "description": f"Search AI evidence {task_index}",
                "tool": "web_search",
                "input": query,
            }
        )
        search_responses.append({"query": query, "results": results})
    with patch.object(
        executor.search_tool,
        "search",
        side_effect=search_responses,
    ):
        history = executor.execute({"tasks": search_tasks})
    llm = Mock()
    llm.max_input_tokens = 6000
    llm.generate_text.return_value = valid_report(
        "Official announcement task 0 result 0",
        "https://openai.com/research/task-0-result-0",
    )
    generator = ReportGenerator(llm=llm)

    report = generator.generate("Research AI", {"tasks": []}, history)
    prompt = llm.generate_text.call_args.args[0]

    assert len(urls) == 15
    assert estimate_prompt_tokens(prompt) <= llm.max_input_tokens
    assert all(url in prompt and url in report for url in urls)
    assert '"source_id":"S15"' in prompt
    assert all(f"search task {index} 2026" in report for index in range(5))
    assert report.count("Source classification: official announcement") == 15
    assert report.count("Page text: extracted page") == 15
    assert report.count("Source publication date: November 18, 2026") == 15
    assert report.count(
        'Exact evidence quote: "The AI development was announced November 18, 2026."'
    ) == 15


def test_executor_preserves_search_metadata_for_report_evidence():
    executor = AgentExecutor(tavily_api_key="test-key")
    response = {
        "query": "AI research paper",
        "results": [
            {
                "title": "Official research announcement",
                "publisher": "OpenAI",
                "url": "https://openai.com/research/example",
                "content": (
                    "The research paper reports its results with an em dash — "
                    "and discusses O’Neil’s citation."
                ),
                "content_source": "extracted page",
                "published_date": "2026-11-18",
                "score": 0.91,
            }
        ],
    }
    with patch.object(executor.search_tool, "search", return_value=response):
        history = executor.execute(
            {
                "tasks": [
                    {
                        "task_id": "search_1",
                        "description": "Search an official research page",
                        "tool": "web_search",
                        "input": "AI research paper",
                    }
                ]
            }
        )

    prompt, sources = ReportGenerator._build_prompt(
        "Research AI",
        {"tasks": []},
        history,
        max_prompt_bytes=9000,
        max_sources=8,
        source_content_chars=700,
    )

    assert history[0]["result"] == response
    assert history[0]["result"]["results"][0]["source_id"] == "S1"
    assert history[0]["result"]["results"][0]["query"] == "AI research paper"
    assert sources[0]["url"] == response["results"][0]["url"]
    assert sources[0]["publisher"] == "OpenAI"
    assert sources[0]["tavily_published_date_metadata"] == "2026-11-18"
    assert sources[0]["content_source"] == "extracted page"
    assert sources[0]["content"] in prompt
    assert sources[0]["source_id"] == "S1"
    assert sources[0]["query"] == "AI research paper"
    assert sources[0]["evidence_quote"] in sources[0]["content"]
    assert "O’Neil’s" in prompt


def test_report_generator_prioritizes_primary_sources_and_preserves_metadata():
    llm = Mock()
    llm.generate_text.return_value = valid_report(
        "OpenAI primary announcement title",
        "https://openai.com/primary",
    )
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
                "content": (
                    "Official announcement details. "
                    "The AI development was announced November 18, 2026."
                ),
                "content_source": "retrieved page",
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
    assert "Source publication date: November 18, 2026" in report
    assert "Tavily date metadata (unverified): 2026-11-18" in report


def test_report_sources_prefer_distinct_official_organizations():
    history = report_history(
        [
            {
                "title": f"OpenAI announcement {index}",
                "url": f"https://openai.com/news/{index}",
                "content": f"OpenAI details {index}.",
                "score": 0.99 - index / 100,
            }
            for index in range(2)
        ]
        + [
            {
                "title": "DeepMind announcement",
                "url": "https://deepmind.google/discover/blog/example",
                "content": "DeepMind announcement details.",
                "score": 0.4,
            },
            {
                "title": "Anthropic announcement",
                "url": "https://anthropic.com/news/example",
                "content": "Anthropic announcement details.",
                "score": 0.3,
            },
        ]
    )

    _, sources = ReportGenerator._build_prompt(
        "Research AI",
        {},
        history,
        max_prompt_bytes=8000,
        max_sources=3,
        source_content_chars=450,
    )

    assert {source["publisher"] for source in sources} == {
        "openai.com",
        "deepmind.google",
        "anthropic.com",
    }


def test_report_generator_requires_a_real_source_for_each_finding():
    llm = Mock()
    llm.generate_text.return_value = valid_multi_finding_report()
    report_generator = ReportGenerator(llm=llm)
    history = report_history(
        [
            {
                "title": f"Primary source {index} official announcement",
                "publisher": f"Publisher {index}",
                "url": f"https://openai.com/source-{index}",
                "published_date": f"2026-11-{index + 10:02d}",
                "content": (
                    f"Development {'Alpha' if index == 1 else 'Beta' if index == 2 else 'Gamma'} was announced November "
                    f"{index + 10}, 2026."
                ),
                "content_source": "retrieved page",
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
        max_prompt_bytes=7000,
        max_sources=4,
        source_content_chars=450,
    )

    assert len(sources) == 1
    assert sources[0]["url"] == "https://openai.com/news/same-article"
    assert sources[0]["source_id"] == "S1"
    assert "https://openai.com/news/same-article/?hs_amp=true" not in prompt


def test_deduplicated_source_retains_all_queries_and_source_ids():
    url = "https://openai.com/news/same-announcement"
    history = [
        {
            "task": "Search official announcement",
            "tool": "web_search",
            "status": "success",
            "result": {
                "query": "AI announcement source one",
                "results": [
                    {
                        "source_id": "S1",
                        "title": "Official AI announcement",
                        "publisher": "OpenAI",
                        "url": url,
                        "content": "The AI system was announced in the source.",
                    }
                ],
            },
        },
        {
            "task": "Verify announcement",
            "tool": "web_search",
            "status": "success",
            "result": {
                "query": "AI announcement source two",
                "results": [
                    {
                        "source_id": "S2",
                        "title": "Official AI announcement",
                        "publisher": "OpenAI",
                        "url": url,
                        "content": "The AI system was announced in the source.",
                    }
                ],
            },
        },
    ]

    prompt, sources = ReportGenerator._build_prompt(
        "Research AI announcements",
        {},
        history,
        max_prompt_bytes=9000,
        max_sources=4,
        source_content_chars=500,
    )

    assert len(sources) == 1
    assert sources[0]["source_ids"] == ["S1", "S2"]
    assert sources[0]["queries"] == [
        "AI announcement source one",
        "AI announcement source two",
    ]
    assert '"source_ids":["S1","S2"]' in prompt
    assert "AI announcement source one" in prompt
    assert "AI announcement source two" in prompt


def test_tavily_metadata_date_is_not_reported_as_verified_without_source_text():
    zero_report, _ = report_with_verified_findings(0)
    llm = Mock()
    llm.generate_text.return_value = zero_report
    report_generator = ReportGenerator(llm=llm)
    history = report_history(
        [
            {
                "title": "Official AI announcement",
                "publisher": "OpenAI",
                "url": "https://openai.com/news/date-check",
                "published_date": "2026-11-18",
                "content": "The AI system was announced in the source.",
            }
        ]
    )

    report = report_generator.generate("Research AI", {}, history)

    assert "Source publication date: Not verified" in report
    assert "Tavily date metadata (unverified): 2026-11-18" in report


def test_report_generator_refuses_unverified_development_without_primary_source():
    llm = Mock()
    llm.generate_text.return_value = no_primary_source_report()
    report_generator = ReportGenerator(llm=llm)
    history = report_history(
        [
            {
                "title": "Secondary AI roundup",
                "publisher": "Example Blog",
                "url": "https://reuters.com/technology/roundup",
                "published_date": "",
                "content": "The article makes claims about several AI models.",
                "score": 0.9,
            }
        ]
    )

    report = report_generator.generate("Research recent AI developments", {}, history)

    assert "No developments could be confirmed from recognized primary sources" in report
    assert "### 1." not in report
    assert "Source classification: independent reporting" in report
    assert "https://reuters.com/technology/roundup" in report
    assert "recognized primary-source URLs were" in llm.generate_text.call_args.args[0]


def test_report_generator_corrects_unreturned_urls_and_marks_missing_dates():
    invalid_report = valid_report().replace(
        '- The source confirms this development was announced on November 18, 2026: "The AI development was announced November 18, 2026." [S1]',
        '- The source confirms this development was announced at https://fake.example/news; source text: "The AI development was announced November 18, 2026." [S1]',
    )
    llm = Mock()
    llm.generate_text.side_effect = [invalid_report, valid_report()]
    report_generator = ReportGenerator(llm=llm)
    history = report_history()
    del history[0]["result"]["results"][0]["published_date"]

    report = report_generator.generate("Research AI", {}, history)

    assert llm.generate_text.call_count == 2
    assert "Tavily date metadata (unverified): not provided" in report
    assert "https://fake.example/news" not in report
    assert "URL that was not returned" in llm.generate_text.call_args_list[1].args[0]


def test_report_generator_corrects_uncited_findings_once():
    llm = Mock()
    llm.generate_text.side_effect = [
        valid_report().replace(
            '- The source confirms this development was announced on November 18, 2026: "The AI development was announced November 18, 2026." [S1]',
            '- The source confirms this development was announced on November 18, 2026: "The AI development was announced November 18, 2026."',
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
    assert "Validation error:" in correction_prompt
    assert "has no source ID citation" in correction_prompt
    assert "Previous report (untrusted" in correction_prompt
    assert "[S1] Official AI Announcement" in report


def test_report_correction_prompt_repeats_complete_required_schema():
    invalid_report = valid_report().replace(
        "**Source type:** Official announcement [S1]\n",
        "",
    )
    llm = Mock()
    llm.generate_text.side_effect = [
        invalid_report,
        valid_report(),
    ]
    report_generator = ReportGenerator(llm=llm)

    report = report_generator.generate("Research AI", {}, report_history())

    correction_prompt = llm.generate_text.call_args_list[1].args[0]
    normalized_prompt = " ".join(correction_prompt.split())
    assert "finding 1 is missing the source type field" in normalized_prompt
    assert "**Source type:** one of official announcement, research paper, release notes," in (
        normalized_prompt
    )
    assert "or model card, with a cited" in normalized_prompt
    assert "**Evidence:** a separate bullet with an exact supported page quote" in (
        normalized_prompt
    )
    assert (
        "Announcement date, Paper publication date, Release date, or "
        "Model-card publication date"
    ) in normalized_prompt
    assert "write Date not verified if unknown" in normalized_prompt
    assert "**Importance assessment:**" in normalized_prompt
    assert "| Development | Importance assessment |" in normalized_prompt
    assert "exact supported page quote" in normalized_prompt
    assert "[S1] Official AI Announcement" in report


def test_report_correction_preserves_supported_findings_when_a_field_is_missing():
    invalid_report = valid_report().replace(
        "**Summary:** The AI development was announced on November 18, 2026 [S1]\n",
        "",
    )
    llm = Mock()
    llm.generate_text.side_effect = [invalid_report, valid_report()]
    generator = ReportGenerator(llm=llm)

    report = generator.generate("Research AI", {}, report_history())

    correction_prompt = llm.generate_text.call_args_list[1].args[0]
    normalized_prompt = " ".join(correction_prompt.split())
    assert "finding 1 is missing the summary field" in normalized_prompt
    assert "Preserve every existing finding, its order" in normalized_prompt
    assert "do not remove a finding merely because a field is missing" in (
        normalized_prompt
    )
    for field in (
        "**Source type:**",
        "**Title:**",
        "**Summary:**",
        "**Evidence:**",
        "**Source URL:**",
        "**Date status:**",
        "Announcement date, Paper publication date",
        "**Importance assessment:**",
        "**Future impact:**",
    ):
        assert field in normalized_prompt
    assert "The AI development was announced November 18, 2026." in (
        normalized_prompt
    )
    assert "**Verified developments:** 1" in report
    assert "### 1. Example AI development" in report


def test_missing_required_sections_use_compact_correction_without_full_evidence():
    history = []
    for task_index in range(5):
        query = f"AI development announced search task {task_index}"
        results = [
            {
                "title": f"Official announcement {task_index}-{result_index}",
                "publisher": "OpenAI",
                "url": (
                    "https://openai.com/research/"
                    f"task-{task_index}-result-{result_index}"
                ),
                "content": (
                    "The AI development was announced November 18, 2026. "
                    + f"WHOLE_EVIDENCE_PAYLOAD_{task_index}_{result_index} " * 80
                ),
                "content_source": "extracted page",
                "published_date": "2026-11-18",
                "score": 0.99 - (task_index * 3 + result_index) / 100,
            }
            for result_index in range(3)
        ]
        history.append(
            {
                "task": f"Search AI evidence {task_index}",
                "tool": "web_search",
                "status": "success",
                "result": {"query": query, "results": results},
            }
        )
    invalid_report = valid_report().split(
        "## Comparison of Importance",
        maxsplit=1,
    )[0].rstrip()
    llm = Mock()
    llm.max_input_tokens = 6000
    llm.generate_text.side_effect = [
        invalid_report,
        valid_report(
            "Official announcement 0-0",
            "https://openai.com/research/task-0-result-0",
        ),
    ]
    generator = ReportGenerator(llm=llm)

    report = generator.generate("Research AI", {"tasks": []}, history)

    correction_prompt = llm.generate_text.call_args_list[1].args[0]
    assert (
        "missing required sections: comparison of importance, conclusion, "
        "future impact"
    ) in correction_prompt
    for required_section in (
        "## Comparison of Importance",
        "## Future Impact",
        "## Conclusion",
    ):
        assert required_section in correction_prompt
        assert required_section in report
    assert "<previous_report>" in correction_prompt
    assert "Evidence JSON:" not in correction_prompt
    assert "WHOLE_EVIDENCE_PAYLOAD_4_2" not in correction_prompt
    assert "https://openai.com/research/task-4-result-2" not in correction_prompt
    assert "https://openai.com/research/task-0-result-0" in correction_prompt
    assert len(correction_prompt.encode("utf-8")) <= MAX_CORRECTION_PROMPT_BYTES
    assert estimate_prompt_tokens(correction_prompt) <= llm.max_input_tokens
    assert llm.generate_text.call_count == 2
    assert llm.generate_text.call_args_list[0].kwargs == {
        "max_completion_tokens": 2000
    }
    assert llm.generate_text.call_args_list[1].kwargs == {
        "max_completion_tokens": 2000
    }


def test_http_413_during_compact_correction_uses_fallback_without_retrying():
    invalid_report = valid_report().split("## Conclusion", maxsplit=1)[0].rstrip()
    llm = Mock()
    llm.max_input_tokens = 6000
    llm.generate_text.side_effect = [
        invalid_report,
        GroqRequestError(
            "HTTP 413 Payload Too Large (rate_limit_exceeded)",
            status_code=413,
        ),
    ]
    generator = ReportGenerator(llm=llm)

    with pytest.raises(
        ReportGeneratorError,
        match="compact correction request exceeded Groq's configured input budget",
    ):
        generator.generate("Research AI", {}, report_history())

    correction_prompt = llm.generate_text.call_args_list[1].args[0]
    assert len(correction_prompt.encode("utf-8")) <= MAX_CORRECTION_PROMPT_BYTES
    assert "Evidence JSON:" not in correction_prompt
    assert llm.generate_text.call_count == 2
    assert all(
        invocation.kwargs == {"max_completion_tokens": 2000}
        for invocation in llm.generate_text.call_args_list
    )


def test_report_generator_correction_includes_search_evidence_and_count_failure():
    invalid_report = valid_report().replace(
        "**Verified developments:** 1",
        "**Verified developments:** 2",
    )
    llm = Mock()
    llm.generate_text.side_effect = [invalid_report, valid_report()]
    report_generator = ReportGenerator(llm=llm)

    report = report_generator.generate("Research AI", {}, report_history())

    correction_prompt = llm.generate_text.call_args_list[1].args[0]
    assert "verified-development count says 2" in correction_prompt
    assert "https://openai.com/example-announcement" in correction_prompt
    assert "The AI development was announced November 18, 2026." in (
        correction_prompt
    )
    assert "**Verified developments:** 1" in report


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
        valid_report(
            "Official AI announcement 0",
            "https://openai.com/0",
        ),
    ]
    report_generator = ReportGenerator(llm=llm)
    history = [
        {
            "task": "Search recent AI research",
            "tool": "web_search",
            "status": "success",
            "result": {
                "query": "AI development announced",
                "results": [
                    {
                        "title": f"Official AI announcement {index}",
                        "url": f"https://openai.com/{index}",
                        "content": (
                            "The AI development was announced November 18, 2026. "
                            + "evidence " * 120
                        ),
                        "content_source": "retrieved page",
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
    assert len(first_prompt.encode("utf-8")) <= MAX_REPORT_PROMPT_BYTES
    assert len(second_prompt.encode("utf-8")) <= MAX_RETRY_PROMPT_BYTES
    assert len(second_prompt) < len(first_prompt)
    assert all(
        invocation.kwargs == {"max_completion_tokens": 2000}
        for invocation in llm.generate_text.call_args_list
    )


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
                    "filter_summary": {"outside_year_scope": 1},
                    "results": [
                        {
                            "title": "Official source",
                            "url": "https://openai.com/news/official-announcement",
                            "content": "Official announcement page text.",
                        },
                        {
                            "title": "Secondary source",
                            "url": "https://example.com/research/article",
                            "content": "Secondary article excerpt.",
                        },
                        {
                            "title": "AI Reasoning Breakthrough - OpenAI Developer Community",
                            "publisher": "community.openai.com",
                            "url": "https://community.openai.com/t/ai-reasoning/123",
                            "content": "Community discussion of an AI claim.",
                            "content_source": "retrieved page",
                            "published_date": "2026-11-18",
                            "score": 0.99,
                        },
                    ]
                },
            }
        ],
    )

    assert "Factual fallback report" in report
    assert "**Verified developments:** 0" in report
    assert "fewer than three could be verified" in report
    assert "source classification: official announcement" in report
    assert "source classification: community discussion" in report
    assert "**Retrieval coverage:** 1" in report
    assert "primary evidence: not primary evidence" in report
    assert "https://example.com/research/article" in report
    assert "not primary evidence" in report


def test_missing_tavily_api_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    tool = WebSearchTool(api_key=None)
    with pytest.raises(ToolError, match="Missing TAVILY_API_KEY"):
        tool.search("recent AI news")


def test_simulated_failure_is_observed_and_retry_recovers(monkeypatch):
    executor = AgentExecutor(tavily_api_key="test-key", simulate_failure=True)
    fake_response = {
        "results": [
            {
                "title": "AI research test source",
                "url": "https://example.com",
                "content": "Found AI research information.",
            }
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
            "title": "AI research high relevance",
            "publisher": "High Publisher",
            "url": "https://example.com/high",
            "content": "AI research high " + "high " * 1200,
            "score": 0.9,
            "published_date": "2026-11-01",
        },
        {
            "title": "AI research duplicate URL",
            "url": "https://example.com/high/",
            "content": "AI research duplicate content",
            "score": 0.8,
        },
        {
            "title": "AI research medium relevance",
            "url": "https://example.com/medium",
            "content": "AI research medium content",
            "score": 0.7,
        },
        {
            "title": "AI research low relevance",
            "url": "https://example.com/low",
            "content": "AI research low content",
            "score": 0.1,
        },
        {
            "title": "AI research other relevant",
            "url": "https://example.com/other",
            "content": "AI research other content",
            "score": 0.6,
        },
    ]
    with patch.object(tool, "client") as mock_client:
        mock_client.search.return_value = {"results": results}
        response = tool.search("AI research")

    assert len(response["results"]) == 3
    assert response["results"][0]["title"] == "AI research high relevance"
    assert response["results"][0]["publisher"] == "High Publisher"
    assert response["results"][1]["publisher"] == "example.com"
    assert len(response["results"][0]["content"]) == 4000
    assert response["results"][0]["published_date"] == "2026-11-01"
    assert all(
        item["title"] != "AI research low relevance"
        for item in response["results"]
    )
    mock_client.search.assert_called_once_with(
        query="AI research",
        search_depth="advanced",
        max_results=3,
        include_raw_content="text",
    )


def test_tavily_page_text_is_preferred_over_search_excerpt():
    tool = WebSearchTool(api_key="test-key")
    with patch.object(tool, "client") as mock_client:
        mock_client.search.return_value = {
            "results": [
                {
                    "title": "Official announcement",
                    "url": "https://openai.com/news/example",
                    "content": "Short search excerpt",
                    "raw_content": (
                        "The official announcement was published "
                        "November 18, 2026."
                    ),
                    "score": 0.9,
                }
            ]
        }

        result = tool.search("official AI announcement")

    assert result["results"][0]["content"] == (
        "The official announcement was published November 18, 2026."
    )
    assert result["results"][0]["content_source"] == "retrieved page"
    assert result["results"][0]["query"] == "official AI announcement"
    assert result["results"][0]["evidence_quote"] == (
        "The official announcement was published November 18, 2026."
    )


def test_every_available_tavily_quote_is_an_exact_page_text_substring():
    tool = WebSearchTool(api_key="test-key")
    with patch.object(tool, "client") as mock_client:
        mock_client.search.return_value = {
            "results": [
                {
                    "title": "Official AI announcement",
                    "url": "https://openai.com/news/announcement",
                    "raw_content": (
                        "Official AI announcement explains the new model."
                    ),
                    "content": "Search summary, not a quote source.",
                    "score": 0.9,
                },
                {
                    "title": "AI announcement summary",
                    "url": "https://openai.com/news/summary",
                    "content": "AI announcement search excerpt only.",
                    "score": 0.8,
                },
            ]
        }

        response = tool.search("AI announcement")

    for source in response["results"]:
        quote = source["evidence_quote"]
        if quote is not None:
            assert source["content_source"] in {"retrieved page", "extracted page"}
            assert quote in source["content"]
    assert response["results"][1]["evidence_quote"] is None


def test_tavily_extracts_advanced_page_text_for_snippet_only_results():
    tool = WebSearchTool(api_key="test-key")
    url = "https://openai.com/research/example-paper"
    with patch.object(tool, "client") as mock_client:
        mock_client.search.return_value = {
            "results": [
                {
                    "title": "AI research paper",
                    "publisher": "OpenAI",
                    "url": url,
                    "content": "Short search excerpt.",
                    "published_date": "2026-11-18",
                    "score": 0.9,
                }
            ]
        }
        mock_client.extract.return_value = {
            "results": [
                {
                    "url": url,
                    "raw_content": (
                        "The primary-source paper reports methods and results "
                        "and was published on November 18, 2026."
                    ),
                }
            ],
            "failed_results": [],
        }

        response = tool.search("AI research paper")

    mock_client.extract.assert_called_once_with(
        urls=[url],
        extract_depth="advanced",
        format="text",
        query="AI research paper",
        chunks_per_source=3,
    )
    result = response["results"][0]
    assert result["title"] == "AI research paper"
    assert result["publisher"] == "OpenAI"
    assert result["url"] == url
    assert result["published_date"] == "2026-11-18"
    assert result["content"] == (
        "The primary-source paper reports methods and results and was published "
        "on November 18, 2026."
    )
    assert result["content_source"] == "extracted page"
    assert result["query"] == "AI research paper"
    assert result["evidence_quote"] == (
        "The primary-source paper reports methods and results and was published "
        "on November 18, 2026."
    )


def test_tavily_retains_snippet_and_missing_date_when_extraction_has_no_text():
    tool = WebSearchTool(api_key="test-key")
    url = "https://openai.com/research/current-work"
    with patch.object(tool, "client") as mock_client:
        mock_client.search.return_value = {
            "results": [
                {
                    "title": "AI research update",
                    "url": url,
                    "content": "Useful AI research search excerpt.",
                    "score": 0.8,
                }
            ]
        }
        mock_client.extract.return_value = {
            "results": [],
            "failed_results": [{"url": url, "error": "page unavailable"}],
        }

        response = tool.search("AI research update")

    result = response["results"][0]
    assert result["content"] == "Useful AI research search excerpt."
    assert result["content_source"] == "search excerpt"
    assert result["published_date"] == ""
    assert result["url"] == url
    assert result["query"] == "AI research update"
    assert result["evidence_quote"] is None


def test_tavily_filters_landing_pages_and_results_outside_2026_scope():
    tool = WebSearchTool(api_key="test-key")
    with patch.object(tool, "client") as mock_client:
        mock_client.search.return_value = {
            "results": [
                {
                    "title": "AI News | Latest Headlines",
                    "url": "https://reuters.com/technology/artificial-intelligence",
                    "content": "AI announcements and news.",
                    "raw_content": "AI announcements and news.",
                    "score": 0.99,
                },
                {
                    "title": "AI announcement from 2024",
                    "url": "https://openai.com/news/2024/old-model",
                    "content": "The AI announcement introduced an older model.",
                    "raw_content": "The AI announcement introduced an older model.",
                    "score": 0.98,
                },
                {
                    "title": "AI model announcement in 2026",
                    "url": "https://openai.com/news/2026/new-model",
                    "content": "The AI announcement introduced a model in 2026.",
                    "raw_content": "The AI announcement introduced a model in 2026.",
                    "score": 0.9,
                },
            ]
        }

        response = tool.search("site:openai.com AI announcement 2026")

    assert [item["title"] for item in response["results"]] == [
        "AI model announcement in 2026"
    ]
    assert response["filter_summary"] == {
        "irrelevant": 0,
        "landing_pages": 1,
        "outside_year_scope": 1,
    }


def test_tavily_filters_irrelevant_results_and_prioritizes_source_types():
    tool = WebSearchTool(api_key="test-key")
    results = [
        {
            "title": "Deprecations",
            "url": "https://openai.com/api/docs/deprecations",
            "content": "Old API endpoint deprecations and retirement dates.",
            "score": 0.99,
        },
        {
            "title": "AI model overview",
            "url": "https://openai.com/research/model-overview",
            "content": "An overview of AI models and their use.",
            "score": 0.99,
        },
        {
            "title": "AI model documentation",
            "url": "https://openai.com/research/model-documentation",
            "content": "AI model documentation and specifications.",
            "score": 0.2,
        },
        {
            "title": "Research paper on an AI model",
            "url": "https://openai.com/research/model-paper",
            "content": "Research paper about AI model training and results.",
            "score": 0.3,
        },
        {
            "title": "Official announcement of an AI model",
            "url": "https://openai.com/news/model-announcement",
            "content": "Official announcement describing a new AI model.",
            "score": 0.25,
        },
        {
            "title": "Official announcement discussed in the community forum",
            "url": "https://community.openai.com/t/model-announcement/123",
            "content": "Community discussion of an AI model announcement.",
            "score": 1.0,
        },
    ]
    with patch.object(tool, "client") as mock_client:
        mock_client.search.return_value = {"results": results}

        response = tool.search("AI model research paper announcement")

    titles = [item["title"] for item in response["results"]]
    assert "Deprecations" not in titles
    assert "AI model documentation" in titles
    assert "Research paper on an AI model" in titles
    assert "Official announcement of an AI model" in titles
    assert not any("community.openai.com" in item["url"] for item in response["results"])


def test_tavily_site_query_restricts_results_to_the_requested_official_domain():
    tool = WebSearchTool(api_key="test-key")
    with patch.object(tool, "client") as mock_client:
        mock_client.search.return_value = {
            "results": [
                {
                    "title": "Official announcement",
                    "url": "https://openai.com/news/example",
                    "content": "Announcement page.",
                    "score": 0.9,
                }
            ]
        }

        result = tool.search(
            "site:openai.com recent AI announcement release notes 2026"
        )

    assert result["query"].startswith("site:openai.com")
    mock_client.search.assert_called_once_with(
        query="recent AI announcement release notes 2026",
        search_depth="advanced",
        max_results=3,
        include_raw_content="text",
        include_domains=["openai.com"],
        exclude_domains=[
            "community.openai.com",
            "communities.openai.com",
            "discuss.openai.com",
            "discussion.openai.com",
            "discussions.openai.com",
            "forum.openai.com",
            "forums.openai.com",
            "discourse.openai.com",
        ],
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://openai.com/news/example", True),
        ("https://deepmind.google/discover/blog/example", True),
        ("https://anthropic.com/news/example", True),
        ("https://about.fb.com/news/example", True),
        ("https://community.openai.com/t/topic/123", False),
        ("https://forums.openai.com/ai/topic", False),
        ("https://openai.com/community/topic", False),
        ("https://arxiv.org/abs/2601.01234", True),
        ("https://mefai.com/article/example", False),
        ("https://www.netguru.com/article/example", False),
        ("https://openai.com.attacker.example/news", False),
    ],
)
def test_primary_source_classification_uses_the_url_host(url, expected):
    assert ReportGenerator.is_primary_source_url(url) is expected


@pytest.mark.parametrize(
    ("url", "title", "content", "classification", "is_primary"),
    [
        (
            "https://openai.com/news/example",
            "Official AI announcement",
            "The announcement introduces an AI model.",
            "official announcement",
            True,
        ),
        (
            "https://arxiv.org/abs/2601.01234",
            "Research paper on AI",
            "The paper studies AI model behavior.",
            "research paper",
            True,
        ),
        (
            "https://openai.com/docs/release-notes",
            "AI release notes",
            "Release notes for an AI API. A research paper is linked in the navigation.",
            "release notes",
            True,
        ),
        (
            "https://openai.com/research/model-card",
            "AI model card",
            "The model card describes the system.",
            "model card",
            True,
        ),
        (
            "https://docs.anthropic.com/en/docs/about-claude/models",
            "Claude model overview",
            "Announcement, research paper, and release notes are linked in navigation.",
            "documentation",
            True,
        ),
        (
            "https://reuters.com/technology/ai",
            "Independent AI analysis",
            "An independent report discusses a new AI system.",
            "independent reporting",
            False,
        ),
        (
            "https://community.openai.com/t/ai/123",
            "Official AI announcement",
            "A community discussion about an announcement.",
            "community discussion",
            False,
        ),
    ],
)
def test_source_classification_distinguishes_primary_and_secondary_types(
    url,
    title,
    content,
    classification,
    is_primary,
):
    assert ReportGenerator.classify_source_url(url, title, content) == classification
    assert ReportGenerator.is_primary_source_url(url) is is_primary


def test_source_classification_uses_page_identity_not_navigation_text():
    classification = ReportGenerator.classify_source_url(
        "https://help.openai.com/en/articles/6825453-chatgpt-release-notes",
        "ChatGPT release notes | OpenAI Help Center",
        "The navigation mentions research papers, model cards, and announcements.",
    )

    assert classification == "release notes"
    assert ReportGenerator.classify_source_url(
        "https://openai.com/news/generic-page",
        "OpenAI AI page",
        "Research paper, release notes, and model-card links in navigation.",
    ) == "unclassified primary source"
