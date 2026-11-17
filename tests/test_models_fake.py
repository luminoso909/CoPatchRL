import pytest

from copatch_rl.contracts import (
    Action,
    ErrorCode,
    Message,
    ModelResponse,
    Role,
    RunConfig,
    TokenUsage,
    ToolName,
    TraceContext,
)
from copatch_rl.models import FakeClient, ModelCallError, parse_action

RUN = RunConfig(mode="local", policy_version="fake-policy", seed=0)
TRACE = TraceContext(episode_id="e", session_id="s", main_step=5, policy_version="fake-policy")


def test_scripted_main_step_is_host_owned_and_requests_are_copied():
    action = Action(tool_name=ToolName.SUBMIT, arguments={"reason": "done"}, main_step=900)
    message = Message(role="user", content="public")
    client = FakeClient({Role.MAIN: [action]})
    result = client.generate(Role.MAIN, [message], [ToolName.SUBMIT], RUN, TRACE)
    assert result.action.main_step == 5
    assert action.main_step == 900
    assert result.usage is None
    assert client.synthetic is True
    message.content = "changed"
    assert client.requests[0].messages[0].content == "public"
    with pytest.raises(ModelCallError):
        client.generate(Role.MAIN, [], [ToolName.SUBMIT], RUN, TRACE)


def test_role_queues_are_independent():
    client = FakeClient({Role.PLANNER: ["plan"], Role.CODER: ["code"]})
    assert client.generate(Role.CODER, [], [], RUN, TRACE).text == "code"
    assert client.generate(Role.PLANNER, [], [], RUN, TRACE).text == "plan"


def test_budget_rejects_over_limit_script():
    response = ModelResponse(
        requested_model="synthetic",
        returned_model="synthetic",
        text="code",
        stop_reason="synthetic",
        elapsed_ms=0,
        usage=TokenUsage(input_tokens=10, output_tokens=5),
    )
    client = FakeClient({Role.CODER: [response]})
    with pytest.raises(ModelCallError) as error:
        client.generate_limited(Role.CODER, [], [], RUN, TRACE, max_output_tokens=4, timeout=1)
    assert error.value.code == ErrorCode.BUDGET_EXHAUSTED


def test_invalid_main_action_returns_recordable_response():
    client = FakeClient({Role.MAIN: ["not JSON"]})
    result = client.generate(Role.MAIN, [], [ToolName.SUBMIT], RUN, TRACE)
    assert result.action is None
    assert result.text == "not JSON"


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        '{"tool_name":"unknown","arguments":{}}',
        '{"tool_name":"submit","arguments":{"reason":"done","extra":1}}',
        '{"tool_name":"submit","arguments":{"reason":"done"},"extra":1}',
    ],
)
def test_parser_rejects_unregistered_and_extra_fields(raw):
    with pytest.raises(ModelCallError) as error:
        parse_action(raw, [ToolName.SUBMIT], TRACE)
    assert error.value.code == ErrorCode.INVALID_ACTION
