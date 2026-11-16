import json
import socket
import threading
import time
import urllib.error
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from copatch_rl.contracts import ErrorCode, Message, Role, RunConfig, ToolName, TraceContext
from copatch_rl.models import (
    HTTPConfig,
    HTTPResponse,
    ModelCallError,
    OpenAICompatibleClient,
)
from copatch_rl.models.api_client import urllib_transport

RUN = RunConfig(mode="hybrid", policy_version="fixture-policy", seed=8)
TRACE = TraceContext(episode_id="e", session_id="s", main_step=3, policy_version="fixture-policy")
SETTINGS = HTTPConfig(endpoint="https://example.test/v1/chat/completions", model="requested")


def reply(*, content="hello", calls=None, usage=None, model="returned", status=200):
    return HTTPResponse(
        status,
        json.dumps(
            {
                "model": model,
                "choices": [
                    {"message": {"content": content, "tool_calls": calls}, "finish_reason": "stop"}
                ],
                **({"usage": usage} if usage is not None else {}),
            }
        ).encode(),
    )


@pytest.fixture(autouse=True)
def fake_credential(monkeypatch):
    monkeypatch.setenv("COPATCH_API_KEY", "synthetic-secret-do-not-log")


def test_native_tool_schema_and_host_step():
    requests = []

    def transport(request):
        requests.append(request)
        return reply(
            content=None,
            calls=[{"function": {"name": "read_file", "arguments": '{"path":"solution.py"}'}}],
            usage={"prompt_tokens": 12, "completion_tokens": 5},
        )

    client = OpenAICompatibleClient(SETTINGS, transport=transport)
    response = client.generate_limited(
        Role.MAIN,
        [Message(role="tool", content="public result")],
        [ToolName.READ_FILE],
        RUN,
        TRACE,
        max_output_tokens=7,
        timeout=5,
    )
    payload = json.loads(requests[0].body)
    assert payload["max_tokens"] == 7
    assert payload["parallel_tool_calls"] is False
    assert payload["tools"][0]["function"]["parameters"]["properties"] == {
        "path": {"minLength": 1, "title": "Path", "type": "string"}
    }
    assert payload["messages"] == [
        {"role": "user", "content": "[Public tool observation]\npublic result"}
    ]
    assert response.action.main_step == TRACE.main_step
    assert response.requested_model == "requested"
    assert response.returned_model == "returned"
    assert response.usage.output_tokens == 5
    assert response.main_generation is None
    assert client.synthetic is False
    assert "synthetic-secret" not in repr(requests[0])


def test_json_action_does_not_trust_model_step():
    client = OpenAICompatibleClient(
        SETTINGS,
        transport=lambda _: reply(
            content='{"tool_name":"submit","arguments":{"reason":"done"},"main_step":999}'
        ),
    )
    response = client.generate(Role.MAIN, [], [ToolName.SUBMIT], RUN, TRACE)
    assert response.action.main_step == 3
    assert response.usage is None


@pytest.mark.parametrize(
    "calls",
    [
        [{"function": {"name": "unknown", "arguments": "{}"}}],
        [{"function": {"name": "read_file", "arguments": "not json"}}],
        [{"function": {"name": "read_file", "arguments": "{}"}}],
        [{"function": {"name": "submit", "arguments": '{"reason":"done"}'}}] * 2,
    ],
)
def test_invalid_actions_remain_visible(calls):
    client = OpenAICompatibleClient(SETTINGS, transport=lambda _: reply(calls=calls))
    response = client.generate(Role.MAIN, [], [ToolName.READ_FILE], RUN, TRACE)
    assert response.action is None
    assert response.raw_tool_call == calls


def test_sub_does_not_receive_or_issue_tools():
    client = OpenAICompatibleClient(
        SETTINGS,
        transport=lambda _: reply(calls=[{"function": {"name": "submit", "arguments": "{}"}}]),
    )
    with pytest.raises(ModelCallError) as received:
        client.generate(Role.PLANNER, [], [ToolName.SUBMIT], RUN, TRACE)
    assert received.value.code == ErrorCode.PERMISSION_DENIED
    with pytest.raises(ModelCallError) as issued:
        client.generate(Role.CODER, [], [], RUN, TRACE)
    assert issued.value.code == ErrorCode.PERMISSION_DENIED


@pytest.mark.parametrize(
    "status,code", [(401, ErrorCode.MODEL_ERROR), (403, ErrorCode.MODEL_ERROR)]
)
def test_auth_failure_not_retried_or_echoed(status, code):
    requests = []

    def transport(request):
        requests.append(request)
        return HTTPResponse(status, b"synthetic-secret-do-not-log")

    with pytest.raises(ModelCallError) as error:
        OpenAICompatibleClient(SETTINGS, transport=transport).generate(
            Role.CODER, [], [], RUN, TRACE
        )
    assert error.value.code == code
    assert "synthetic-secret" not in str(error.value)
    assert len(requests) == 1


@pytest.mark.parametrize(
    "failure,code",
    [
        (HTTPResponse(429, b"secret"), ErrorCode.API_RATE_LIMIT),
        (HTTPResponse(503, b"secret"), ErrorCode.MODEL_ERROR),
        (TimeoutError("secret"), ErrorCode.TIMEOUT),
        (urllib.error.URLError("secret"), ErrorCode.MODEL_ERROR),
    ],
)
def test_retries_are_bounded_and_safe(failure, code):
    calls, delays = [], []

    def transport(request):
        calls.append(request)
        if isinstance(failure, Exception):
            raise failure
        return failure

    with pytest.raises(ModelCallError) as error:
        OpenAICompatibleClient(SETTINGS, transport=transport, sleep=delays.append).generate(
            Role.CODER, [], [], RUN, TRACE
        )
    assert len(calls) == 3
    assert delays == [0.5, 1.0]
    assert error.value.code == code
    assert "secret" not in str(error.value)


def test_deadline_bounds_retry_and_per_attempt_timeout():
    now = [10.0]
    requests = []

    def transport(request):
        requests.append(request)
        now[0] += 0.3
        return HTTPResponse(429, b"", {"Retry-After": "1.0"})

    client = OpenAICompatibleClient(
        SETTINGS,
        transport=transport,
        clock=lambda: now[0],
        sleep=lambda delay: now.__setitem__(0, now[0] + delay),
    )
    with pytest.raises(ModelCallError) as error:
        client.generate_limited(Role.CODER, [], [], RUN, TRACE, max_output_tokens=3, timeout=1)
    assert error.value.code == ErrorCode.TIMEOUT
    assert len(requests) == 1
    assert requests[0].timeout == 1.0


def test_success_after_retry_and_actual_usage():
    responses = iter(
        [HTTPResponse(502, b""), reply(usage={"prompt_tokens": 2, "completion_tokens": 1})]
    )
    client = OpenAICompatibleClient(
        SETTINGS, transport=lambda _: next(responses), sleep=lambda _: None
    )
    response = client.generate(Role.REVIEWER, [], [], RUN, TRACE)
    assert response.usage.input_tokens == 2


@pytest.mark.parametrize(
    "body",
    [b"not-json", b"{}", b"[]", b'{"choices":[]}', b"x" * (4 * 1024 * 1024 + 1)],
)
def test_malformed_response_does_not_become_success(body):
    client = OpenAICompatibleClient(SETTINGS, transport=lambda _: HTTPResponse(200, body))
    with pytest.raises(ModelCallError) as error:
        client.generate(Role.CODER, [], [], RUN, TRACE)
    assert error.value.code == ErrorCode.MODEL_ERROR


def test_missing_usage_not_zero_and_partial_usage_rejected():
    response = OpenAICompatibleClient(SETTINGS, transport=lambda _: reply()).generate(
        Role.CODER, [], [], RUN, TRACE
    )
    assert response.usage is None
    with pytest.raises(ModelCallError):
        OpenAICompatibleClient(
            SETTINGS, transport=lambda _: reply(usage={"prompt_tokens": 2})
        ).generate(Role.CODER, [], [], RUN, TRACE)


def test_missing_credentials_make_no_request(monkeypatch):
    monkeypatch.delenv("COPATCH_API_KEY")
    calls = []
    with pytest.raises(ModelCallError):
        OpenAICompatibleClient(SETTINGS, transport=calls.append).generate(
            Role.CODER, [], [], RUN, TRACE
        )
    assert calls == []


def test_accidentally_echoed_credential_is_redacted():
    client = OpenAICompatibleClient(
        SETTINGS, transport=lambda _: reply(content="echo synthetic-secret-do-not-log")
    )
    response = client.generate(Role.CODER, [], [], RUN, TRACE)
    assert response.text == "echo [REDACTED]"
    assert "synthetic-secret" not in response.model_dump_json()


def test_provider_excess_tokens_rejected():
    client = OpenAICompatibleClient(
        SETTINGS, transport=lambda _: reply(usage={"prompt_tokens": 3, "completion_tokens": 6})
    )
    with pytest.raises(ModelCallError) as error:
        client.generate_limited(Role.CODER, [], [], RUN, TRACE, max_output_tokens=5, timeout=2)
    assert error.value.code == ErrorCode.BUDGET_EXHAUSTED


@pytest.mark.parametrize(
    "endpoint",
    ["http://provider.test/api", "https://secret@provider.test/api", "https://a.test/?key=x"],
)
def test_unsafe_endpoints_rejected(endpoint):
    with pytest.raises(ValueError):
        replace(SETTINGS, endpoint=endpoint)


def test_provider_metadata_is_bounded_safe_and_trace_scoped():
    body = json.loads(reply().body)
    body["id"] = "completion-001"
    replies = iter(
        [
            HTTPResponse(429, b"", {"x-request-id": "req-failed"}),
            HTTPResponse(200, json.dumps(body).encode(), {"x-request-id": "req-ok"}),
        ]
    )
    client = OpenAICompatibleClient(
        SETTINGS, transport=lambda _: next(replies), sleep=lambda _: None
    )
    client.generate(Role.CODER, [], [], RUN, TRACE)
    assert client.metadata_for(TRACE) == {
        "request_id": "req-ok",
        "attempt_count": 2,
        "usage_unknown": True,
        "uncertain_prior_attempts": 1,
    }
    assert client.metadata_for(TRACE.model_copy(update={"session_id": "other"})) == {}


def test_single_coder_action_without_main_generation():
    client = OpenAICompatibleClient(
        SETTINGS,
        transport=lambda _: reply(content='{"tool_name":"submit","arguments":{"reason":"done"}}'),
    )
    response = client.generate(Role.CODER, [], [ToolName.SUBMIT], RUN, TRACE)
    assert response.action.tool_name == ToolName.SUBMIT
    assert response.main_generation is None


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("lost response"), urllib.error.URLError("network"), HTTPResponse(503, b"")],
)
def test_successful_retry_keeps_unknown_prior_usage(failure):
    responses = iter([failure, reply(usage={"prompt_tokens": 12, "completion_tokens": 5})])

    def transport(request):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    client = OpenAICompatibleClient(SETTINGS, transport=transport, sleep=lambda _: None)
    response = client.generate(Role.CODER, [], [], RUN, TRACE)
    assert response.usage.output_tokens == 5  # Last visible usage is a lower bound only.
    assert client.metadata_for(TRACE)["usage_unknown"] is True
    assert client.metadata_for(TRACE)["uncertain_prior_attempts"] == 1


def test_usage_metadata_resets_on_trace_reuse_and_failed_preflight(monkeypatch):
    responses = iter(
        [TimeoutError("lost"), reply(), reply(usage={"prompt_tokens": 2, "completion_tokens": 1})]
    )

    def transport(request):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    client = OpenAICompatibleClient(SETTINGS, transport=transport, sleep=lambda _: None)
    client.generate(Role.CODER, [], [], RUN, TRACE)
    assert client.metadata_for(TRACE)["usage_unknown"] is True
    client.generate(Role.CODER, [], [], RUN, TRACE)
    assert client.metadata_for(TRACE) == {
        "request_id": None,
        "attempt_count": 1,
        "usage_unknown": False,
        "uncertain_prior_attempts": 0,
    }
    monkeypatch.delenv("COPATCH_API_KEY")
    with pytest.raises(ModelCallError):
        client.generate(Role.CODER, [], [], RUN, TRACE)
    assert client.metadata_for(TRACE) == {
        "request_id": None,
        "attempt_count": 0,
        "usage_unknown": True,
        "uncertain_prior_attempts": 0,
    }


@pytest.mark.parametrize("status", [200, 401, 302])
def test_actual_urllib_transport_on_loopback(status):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, self.headers["Authorization"]))
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.send_header("x-request-id", "loopback-request")
            if status == 302:
                self.send_header("Location", "/must-not-follow")
            self.end_headers()
            self.wfile.write(reply().body if status == 200 else b"synthetic-secret-do-not-log")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        settings = replace(SETTINGS, endpoint=f"http://127.0.0.1:{server.server_port}/chat")
        client = OpenAICompatibleClient(settings, transport=urllib_transport)
        if status == 200:
            assert client.generate(Role.CODER, [], [], RUN, TRACE).text == "hello"
            assert client.metadata_for(TRACE)["request_id"] == "loopback-request"
        else:
            with pytest.raises(ModelCallError) as error:
                client.generate(Role.CODER, [], [], RUN, TRACE)
            assert "synthetic-secret" not in str(error.value)
        assert len(requests) == 1
        assert requests[0][0] == "/chat"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


@pytest.mark.parametrize("slow_part", ["headers", "body"])
def test_total_deadline_stops_slow_trickle_and_cleans_timer(slow_part):
    timers_before = {
        thread.ident for thread in threading.enumerate() if isinstance(thread, threading.Timer)
    }
    body = reply(usage={"prompt_tokens": 1, "completion_tokens": 1}).body

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            headers = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode()
            try:
                if slow_part == "body":
                    self.connection.sendall(headers)
                    stream = body
                else:
                    stream = headers + body
                for index in range(0, len(stream), 2):
                    self.connection.sendall(stream[index : index + 2])
                    time.sleep(0.02)  # Each socket read is timely; the total response is not.
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OpenAICompatibleClient(
            replace(SETTINGS, endpoint=f"http://127.0.0.1:{server.server_port}/chat", max_retries=0)
        )
        start = time.monotonic()
        with pytest.raises(ModelCallError) as error:
            client.generate_limited(
                Role.CODER, [], [], RUN, TRACE, max_output_tokens=3, timeout=0.15
            )
        elapsed = time.monotonic() - start
        assert error.value.code == ErrorCode.TIMEOUT
        assert elapsed < 0.6  # Full trickled response would take more than 1.5 seconds.
        assert {
            t.ident for t in threading.enumerate() if isinstance(t, threading.Timer)
        } == timers_before
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_tls_handshake_obeys_total_deadline_and_closes_connection():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    peer_closed = threading.Event()

    def stall_tls():
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(2)
            try:
                while connection.recv(4096):
                    pass  # Read ClientHello but never send ServerHello.
                peer_closed.set()
            except (ConnectionResetError, OSError):
                peer_closed.set()

    thread = Thread(target=stall_tls)
    thread.start()
    try:
        client = OpenAICompatibleClient(
            replace(SETTINGS, endpoint=f"https://127.0.0.1:{port}/chat", max_retries=0)
        )
        start = time.monotonic()
        with pytest.raises(ModelCallError) as error:
            client.generate_limited(
                Role.CODER, [], [], RUN, TRACE, max_output_tokens=3, timeout=0.15
            )
        assert error.value.code == ErrorCode.TIMEOUT
        assert time.monotonic() - start < 0.6
        assert peer_closed.wait(0.5)
    finally:
        listener.close()
        thread.join(timeout=2)
        assert not thread.is_alive()
