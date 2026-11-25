"""`LLM.run_tools`: termination, tool errors and what goes back to the model, on scripted
Converse turns (`tests/llm_fakes.tool_turn`)."""

from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from app.llm import (
    CostCapExceeded,
    LLMLoopExhausted,
    LLMRefusal,
    LLMTruncated,
    Prompt,
    Tool,
    ToolError,
    ToolOutput,
)
from app.llm import client as llm_client
from app.llm.client import NO_TOOL_CALL_REMINDER, TOOL_NAME
from tests.llm_fakes import (
    FakeConverseClient,
    client_error,
    make_llm,
    tool_results,
    tool_turn,
)

PROMPT = Prompt(version="loop.v1", system="Evaluate.", user="<answer>x</answer>")


class Verdict(BaseModel):
    score: int = Field(ge=1, le=5)
    note: str


class SearchArgs(BaseModel):
    # Extra keys fail validation and the schema says `additionalProperties: false`.
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=3)


SEARCH = Tool("search", "Search the evidence.", SearchArgs)
GOOD = {"score": 4, "note": "fine"}


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(llm_client, "record_call", lambda _factory, **row: captured.append(row))
    monkeypatch.setattr(llm_client, "check_cost_cap", lambda _factory, _cap, **_: None)
    return captured


def _no_db() -> Any:
    raise AssertionError("unit tests must not open a session")


class Executor:
    def __init__(self, fail: Exception | None = None) -> None:
        self.calls: list[tuple[str, BaseModel]] = []
        self.fail = fail

    def __call__(self, name: str, args: BaseModel) -> ToolOutput:
        self.calls.append((name, args))
        if self.fail:
            raise self.fail
        return ToolOutput(f"[C7] result for {args.query}", data={"chunk_ids": [7]})  # type: ignore[attr-defined]


def _run(fake: FakeConverseClient, execute: Executor | None = None, **kwargs: Any):
    llm, _ = make_llm(fake, _no_db)
    return llm.run_tools(
        Verdict,
        tools=[SEARCH],
        execute=execute or Executor(),
        route="test_loop",
        prompt=PROMPT,
        user_id=None,
        **kwargs,
    )


def test_submits_on_the_first_turn(rows) -> None:
    fake = FakeConverseClient(tool_turn((TOOL_NAME, GOOD)))

    run = _run(fake)

    assert run.value == Verdict(**GOOD)
    assert (run.iterations, run.attempts, run.forced) == (1, 1, False)
    assert [r["status"] for r in rows] == ["ok"]
    assert rows[0]["route"] == "test_loop" and rows[0]["prompt_version"] == "loop.v1"
    request = fake.requests[0]
    assert request["toolConfig"]["toolChoice"] == {"auto": {}}
    names = [t["toolSpec"]["name"] for t in request["toolConfig"]["tools"]]
    assert names == ["search", TOOL_NAME]
    schema = request["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert schema["additionalProperties"] is False
    assert "strict" not in request["toolConfig"]["tools"][0]["toolSpec"]


def test_tool_result_goes_back_and_the_assistant_turn_is_echoed(rows) -> None:
    first = tool_turn(("search", {"query": "kubernetes"}), text="Let me check.")
    fake = FakeConverseClient(first, tool_turn((TOOL_NAME, GOOD)))
    execute = Executor()

    run = _run(fake, execute)

    assert run.iterations == 2 and len(rows) == 2
    assert execute.calls == [("search", SearchArgs(query="kubernetes"))]
    second = fake.requests[1]["messages"]
    assert second[0] == {"role": "user", "content": [{"text": PROMPT.user}]}
    assert second[1] == first["output"]["message"]
    assert tool_results(fake.requests[1]) == [
        {
            "toolUseId": "tooluse_0",
            "content": [{"text": "[C7] result for kubernetes"}],
            "status": "success",
        }
    ]
    assert [(s.tool, s.ok, s.data) for s in run.steps] == [
        ("search", True, {"chunk_ids": [7]}),
        (TOOL_NAME, True, None),
    ]


def test_parallel_calls_answered_in_one_message_in_order(rows) -> None:
    fake = FakeConverseClient(
        tool_turn(("search", {"query": "first"}), ("search", {"query": "second"})),
        tool_turn((TOOL_NAME, GOOD)),
    )

    _run(fake)

    last = fake.requests[1]["messages"][-1]
    assert last["role"] == "user" and len(last["content"]) == 2
    results = tool_results(fake.requests[1])
    assert [r["toolUseId"] for r in results] == ["tooluse_0", "tooluse_1"]
    assert "second" in results[1]["content"][0]["text"]


@pytest.mark.parametrize(
    ("call", "fail", "expected"),
    [
        (("lookup", {"query": "abc"}), None, "Unknown tool 'lookup'"),
        (("search", {"query": "x"}), None, "Invalid arguments: query:"),
        (("search", {"query": "abc"}), ToolError("No requirement R9."), "No requirement R9."),
        (("search", {"query": "abc"}), RuntimeError("db password=hunter2"), "internal error"),
    ],
)
def test_tool_failures_become_error_results_and_the_loop_goes_on(
    rows, call: tuple[str, Any], fail: Exception | None, expected: str
) -> None:
    fake = FakeConverseClient(tool_turn(call), tool_turn((TOOL_NAME, GOOD)))

    run = _run(fake, Executor(fail))

    [result] = tool_results(fake.requests[1])
    assert result["status"] == "error"
    assert expected in result["content"][0]["text"]
    assert "hunter2" not in result["content"][0]["text"]
    assert run.value.score == 4
    assert run.steps[0].ok is False and expected in (run.steps[0].error or "")


def test_invalid_result_is_fed_back_without_values(rows) -> None:
    fake = FakeConverseClient(
        tool_turn((TOOL_NAME, {"score": 9, "note": "secret résumé text"})),
        tool_turn((TOOL_NAME, GOOD)),
    )

    run = _run(fake)

    [result] = tool_results(fake.requests[1])
    text = result["content"][0]["text"]
    assert result["status"] == "error" and "score" in text and "secret" not in text
    assert run.iterations == 2
    assert [r["status"] for r in rows] == ["schema_error", "ok"]
    assert [(s.tool, s.ok) for s in run.steps] == [(TOOL_NAME, False), (TOOL_NAME, True)]


def test_text_only_turn_gets_a_reminder(rows) -> None:
    fake = FakeConverseClient(tool_turn(text="I think it's fine."), tool_turn((TOOL_NAME, GOOD)))

    run = _run(fake)

    assert fake.requests[1]["messages"][-1] == {
        "role": "user",
        "content": [{"text": NO_TOOL_CALL_REMINDER}],
    }
    assert run.iterations == 2


def test_last_turn_forces_the_result_tool_alone(rows) -> None:
    search = tool_turn(("search", {"query": "again"}))
    fake = FakeConverseClient(search, search, tool_turn((TOOL_NAME, GOOD)))

    run = _run(fake, max_iterations=3)

    assert run.forced and run.iterations == 3
    for request in fake.requests[:2]:
        assert request["toolConfig"]["toolChoice"] == {"auto": {}}
    last = fake.requests[2]["toolConfig"]
    assert last["toolChoice"] == {"tool": {"name": TOOL_NAME}}
    assert [t["toolSpec"]["name"] for t in last["tools"]] == [TOOL_NAME]


def test_never_submitting_exhausts_after_exactly_max_iterations(rows) -> None:
    search = tool_turn(("search", {"query": "again"}))
    fake = FakeConverseClient(*[search] * 7)

    with pytest.raises(LLMLoopExhausted):
        _run(fake)

    assert len(fake.requests) == 6
    assert len(rows) == 6 and rows[-1]["status"] == "loop_exhausted"


def test_result_wins_over_calls_in_the_same_turn(rows) -> None:
    fake = FakeConverseClient(tool_turn(("search", {"query": "late"}), (TOOL_NAME, GOOD)))
    execute = Executor()

    run = _run(fake, execute)

    assert run.value.score == 4 and execute.calls == []


def test_split_result_calls_are_merged(rows) -> None:
    fake = FakeConverseClient(tool_turn((TOOL_NAME, GOOD), (TOOL_NAME, GOOD)))

    assert _run(fake).value == Verdict(**GOOD)


def test_transient_errors_are_retried_within_a_turn(rows) -> None:
    fake = FakeConverseClient(
        client_error("ThrottlingException", 429),
        tool_turn(("search", {"query": "abc"})),
        tool_turn((TOOL_NAME, GOOD)),
    )

    run = _run(fake)

    assert run.iterations == 2 and run.attempts == 3
    assert [r["status"] for r in rows] == ["unavailable", "ok", "ok"]


@pytest.mark.parametrize(
    ("stop", "error"), [("content_filtered", LLMRefusal), ("max_tokens", LLMTruncated)]
)
def test_refusal_and_truncation_mid_loop_raise(rows, stop: str, error: type[Exception]) -> None:
    fake = FakeConverseClient(
        tool_turn(("search", {"query": "abc"})),
        tool_turn(("search", {"query": "abc"}), stop_reason=stop),
    )

    with pytest.raises(error):
        _run(fake)
    assert len(rows) == 2


def test_cost_cap_is_checked_before_every_turn(monkeypatch: pytest.MonkeyPatch, rows) -> None:
    checks: list[int] = []

    def cap(_factory: Any, _cap: float, **_: Any) -> None:
        checks.append(1)
        if len(checks) == 2:
            raise CostCapExceeded("cap")

    monkeypatch.setattr(llm_client, "check_cost_cap", cap)
    fake = FakeConverseClient(tool_turn(("search", {"query": "abc"})), tool_turn((TOOL_NAME, GOOD)))

    with pytest.raises(CostCapExceeded):
        _run(fake)
    assert len(fake.requests) == 1


def test_reserved_tool_name_is_rejected(rows) -> None:
    llm, _ = make_llm(FakeConverseClient(), _no_db)
    with pytest.raises(ValueError, match="reserved"):
        llm.run_tools(
            Verdict,
            tools=[Tool(TOOL_NAME, "x", SearchArgs)],
            execute=Executor(),
            route="r",
            prompt=PROMPT,
            user_id=None,
        )


def test_coach_model_falls_back_to_the_interview_model() -> None:
    llm, _ = make_llm(FakeConverseClient(), _no_db, model_interview="kimi")
    assert llm.coach_model == "kimi"
    llm, _ = make_llm(FakeConverseClient(), _no_db, model_interview="kimi", model_coach="haiku")
    assert llm.coach_model == "haiku"
    llm, _ = make_llm(FakeConverseClient(), _no_db)
    assert llm.coach_model is None
