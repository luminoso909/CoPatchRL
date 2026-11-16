"""OpenAI-compatible chat transport using only the standard library.

Hybrid uses this for frozen Sub calls. An injected transport is a test seam,
not an implicit fallback to another provider or a declaration of real evidence.
"""

import http.client
import json
import math
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from threading import Lock, Timer
from typing import Any

from pydantic import ValidationError

from copatch_rl.contracts import (
    ErrorCode,
    Message,
    ModelResponse,
    Role,
    RunConfig,
    TokenUsage,
    ToolName,
    TraceContext,
)
from copatch_rl.models.base import (
    ModelCallError,
    check_limits,
    optional_action,
    public_messages,
    tool_schemas,
)

MAX_RESPONSE_BYTES = 4 * 1024 * 1024


def _redact(value: Any, secret: str) -> Any:
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]")
    if isinstance(value, list):
        return [_redact(item, secret) for item in value]
    if isinstance(value, dict):
        return {_redact(key, secret): _redact(item, secret) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class HTTPConfig:
    endpoint: str
    model: str
    api_key_env: str = "COPATCH_API_KEY"
    timeout: float = 60
    max_retries: int = 2
    retry_delay: float = 0.5
    max_new_tokens: int = 1024
    temperature: float = 0.0
    top_p: float = 1.0

    def __post_init__(self) -> None:
        url = urllib.parse.urlsplit(self.endpoint)
        if (
            not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or not (
                url.scheme == "https"
                or (url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"})
            )
        ):
            raise ValueError("Use an HTTPS endpoint or loopback HTTP, without credentials or query")
        if not self.model or not self.api_key_env:
            raise ValueError("Model and API key environment variable are required")
        check_limits(self.max_new_tokens, self.timeout)
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= 5:
            raise ValueError("max_retries must be between zero and five")
        if not math.isfinite(self.retry_delay) or self.retry_delay < 0:
            raise ValueError("retry_delay must be finite and nonnegative")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")


@dataclass(frozen=True)
class HTTPRequest:
    url: str
    headers: Mapping[str, str] = field(repr=False)
    body: bytes = field(repr=False)
    timeout: float


@dataclass(frozen=True)
class HTTPResponse:
    status: int
    body: bytes = field(repr=False)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # Never forward Authorization to an endpoint selected by a provider redirect.
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str):
        return None


class _Deadline:
    """Close this request's sockets at its total deadline, including slow headers/body."""

    def __init__(self, timeout: float) -> None:
        self.expired = False
        self._lock = Lock()
        self._sockets: list[socket.socket] = []
        self._timer = Timer(timeout, self._expire)
        self._timer.start()

    @staticmethod
    def _close(sock: socket.socket) -> None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sock.close()

    def _expire(self) -> None:
        with self._lock:
            self.expired = True
            sockets = tuple(self._sockets)
        for sock in sockets:
            self._close(sock)

    def attach(self, sock: socket.socket) -> None:
        with self._lock:
            expired = self.expired
            if not expired:
                self._sockets.append(sock)
        if expired:
            self._close(sock)
            raise TimeoutError("HTTP request deadline exceeded")

    def connect_socket(
        self, address: tuple[str, int], timeout: float, source_address: Any
    ) -> socket.socket:
        # socket.create_connection owns DNS/TCP setup; attach immediately when a
        # socket exists so proxy CONNECT and TLS reads also share the deadline.
        sock = socket.create_connection(address, timeout, source_address)
        self.attach(sock)
        return sock

    def close(self) -> None:
        self._timer.cancel()
        self._timer.join()
        for sock in self._sockets:
            self._close(sock)


class _HTTPConnection(http.client.HTTPConnection):
    def __init__(self, *args: Any, deadline: _Deadline, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = deadline.connect_socket


class _HTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args: Any, deadline: _Deadline, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._deadline = deadline
        self._create_connection = deadline.connect_socket
        self._tls_context = kwargs["context"]

    def connect(self) -> None:
        http.client.HTTPConnection.connect(self)
        self.sock = self._tls_context.wrap_socket(
            self.sock,
            server_hostname=self._tunnel_host or self.host,
            do_handshake_on_connect=False,
        )
        self._deadline.attach(self.sock)
        self.sock.do_handshake()


class _HTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, deadline: _Deadline) -> None:
        super().__init__()
        self._deadline = deadline

    def http_open(self, request: Any) -> Any:
        return self.do_open(_HTTPConnection, request, deadline=self._deadline)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, deadline: _Deadline) -> None:
        super().__init__()
        self._deadline = deadline
        self._tls_context = ssl.create_default_context()
        self._tls_context.set_alpn_protocols(["http/1.1"])

    def https_open(self, request: Any) -> Any:
        return self.do_open(
            _HTTPSConnection, request, deadline=self._deadline, context=self._tls_context
        )


def urllib_transport(request: HTTPRequest) -> HTTPResponse:
    outgoing = urllib.request.Request(
        request.url, data=request.body, headers=dict(request.headers), method="POST"
    )
    deadline = _Deadline(request.timeout)
    try:
        opener = urllib.request.build_opener(
            _NoRedirect(), _HTTPHandler(deadline), _HTTPSHandler(deadline)
        )
        with opener.open(outgoing, timeout=request.timeout) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
            if deadline.expired:
                raise TimeoutError("HTTP request deadline exceeded")
            return HTTPResponse(response.status, body, dict(response.headers))
    except urllib.error.HTTPError as exc:
        # Read no error body: it can contain echoed prompts, credentials or private context.
        with exc:
            if deadline.expired:
                raise TimeoutError("HTTP request deadline exceeded") from None
            return HTTPResponse(exc.code, b"", dict(exc.headers or {}))
    except (OSError, urllib.error.URLError, http.client.HTTPException):
        if deadline.expired:
            raise TimeoutError("HTTP request deadline exceeded") from None
        raise urllib.error.URLError("HTTP transport failed") from None
    finally:
        # No background request or deadline thread survives this synchronous transport.
        deadline.close()


class OpenAICompatibleClient:
    synthetic = False

    def __init__(
        self,
        settings: HTTPConfig,
        *,
        transport: Callable[[HTTPRequest], HTTPResponse] = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self._transport = transport
        self._sleep = sleep
        self._clock = clock
        self._metadata: OrderedDict[tuple[str, str, int], dict[str, Any]] = OrderedDict()
        self._metadata_lock = Lock()

    def metadata_for(self, trace_ctx: TraceContext) -> dict[str, Any]:
        """Safe provider facts, outside the unchanged public response contract."""
        key = (trace_ctx.episode_id, trace_ctx.session_id, trace_ctx.main_step)
        with self._metadata_lock:
            return dict(self._metadata.get(key, {}))

    def _record_metadata(
        self,
        trace_ctx: TraceContext,
        attempts: int,
        reply: HTTPResponse | None,
        secret: str,
        *,
        usage_unknown: bool = True,
        uncertain_prior_attempts: int = 0,
    ) -> None:
        request_id = None
        if reply is not None:
            candidates = [
                value
                for name, value in reply.headers.items()
                if name.lower() in {"x-request-id", "request-id", "x-ms-request-id"}
            ]
            if reply.status == 200 and len(reply.body) <= MAX_RESPONSE_BYTES:
                try:
                    candidates.append(json.loads(reply.body).get("id"))
                except (ValueError, TypeError, AttributeError):
                    pass
            request_id = next(
                (
                    value
                    for value in candidates
                    if isinstance(value, str)
                    and re.fullmatch(r"[A-Za-z0-9_.:/-]{1,200}", value)
                    and secret not in value
                ),
                None,
            )
        key = (trace_ctx.episode_id, trace_ctx.session_id, trace_ctx.main_step)
        with self._metadata_lock:
            self._metadata[key] = {
                "request_id": request_id,
                "attempt_count": attempts,
                "usage_unknown": usage_unknown,
                "uncertain_prior_attempts": uncertain_prior_attempts,
            }
            self._metadata.move_to_end(key)
            while len(self._metadata) > 256:
                self._metadata.popitem(last=False)

    def generate(
        self,
        role: Role,
        messages: Sequence[Message],
        tools: Sequence[ToolName],
        config: RunConfig,
        trace_ctx: TraceContext,
    ) -> ModelResponse:
        return self.generate_limited(
            role,
            messages,
            tools,
            config,
            trace_ctx,
            max_output_tokens=self.settings.max_new_tokens,
            timeout=self.settings.timeout,
        )

    def generate_limited(
        self,
        role: Role,
        messages: Sequence[Message],
        tools: Sequence[ToolName],
        config: RunConfig,
        trace_ctx: TraceContext,
        *,
        max_output_tokens: int,
        timeout: float,
    ) -> ModelResponse:
        # Reusing a host trace never inherits usage certainty or IDs from an older call.
        self._record_metadata(trace_ctx, 0, None, "")
        check_limits(max_output_tokens, timeout)
        if role not in {Role.MAIN, Role.CODER} and tools:
            raise ModelCallError(ErrorCode.PERMISSION_DENIED, "Role cannot use host tools")
        key = os.environ.get(self.settings.api_key_env, "")
        if not key or "\r" in key or "\n" in key:
            raise ModelCallError(ErrorCode.MODEL_ERROR, "API credential is missing or invalid")
        start = self._clock()
        deadline = start + min(timeout, self.settings.timeout)
        body: dict[str, Any] = {
            "model": self.settings.model,
            "messages": public_messages(messages),
            "max_tokens": min(max_output_tokens, self.settings.max_new_tokens),
            "temperature": self.settings.temperature,
            "top_p": self.settings.top_p,
            "stream": False,
            "seed": config.seed,
        }
        if tools:
            body.update(
                tools=tool_schemas(tools), tool_choice="required", parallel_tool_calls=False
            )
        encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        last_code = ErrorCode.MODEL_ERROR
        uncertain_attempts = 0
        for attempt in range(self.settings.max_retries + 1):
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise ModelCallError(ErrorCode.TIMEOUT, "Model call deadline exceeded")
            request = HTTPRequest(
                self.settings.endpoint,
                {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                encoded,
                remaining,
            )
            retry_after = None
            reply = None
            self._record_metadata(
                trace_ctx,
                attempt + 1,
                reply,
                key,
                uncertain_prior_attempts=uncertain_attempts,
            )
            try:
                reply = self._transport(request)
            except (TimeoutError, socket.timeout):
                last_code = ErrorCode.TIMEOUT
            except urllib.error.URLError as exc:
                last_code = (
                    ErrorCode.TIMEOUT
                    if isinstance(exc.reason, (TimeoutError, socket.timeout))
                    else ErrorCode.MODEL_ERROR
                )
            except OSError:
                last_code = ErrorCode.MODEL_ERROR
            else:
                self._record_metadata(
                    trace_ctx,
                    attempt + 1,
                    reply,
                    key,
                    uncertain_prior_attempts=uncertain_attempts,
                )
                if self._clock() >= deadline:
                    raise ModelCallError(ErrorCode.TIMEOUT, "Model call deadline exceeded")
                if 200 <= reply.status < 300:
                    result = self._parse(reply.body, role, tools, trace_ctx, start, key)
                    if result.usage and result.usage.output_tokens > body["max_tokens"]:
                        raise ModelCallError(
                            ErrorCode.BUDGET_EXHAUSTED, "Provider exceeded the output token limit"
                        )
                    self._record_metadata(
                        trace_ctx,
                        attempt + 1,
                        reply,
                        key,
                        usage_unknown=uncertain_attempts > 0 or result.usage is None,
                        uncertain_prior_attempts=uncertain_attempts,
                    )
                    return result
                last_code = (
                    ErrorCode.API_RATE_LIMIT if reply.status == 429 else ErrorCode.MODEL_ERROR
                )
                if reply.status != 429 and not 500 <= reply.status < 600:
                    raise ModelCallError(
                        last_code, f"Model endpoint rejected request ({reply.status})"
                    )
                retry_after = next(
                    (
                        value
                        for name, value in reply.headers.items()
                        if name.lower() == "retry-after"
                    ),
                    None,
                )
            # No failed attempt supplies authoritative usage. It may have reached
            # generation before its response was lost (including 5xx/network errors).
            # Even a later success cannot reconstruct that earlier billed usage.
            uncertain_attempts += 1
            self._record_metadata(
                trace_ctx,
                attempt + 1,
                reply,
                key,
                uncertain_prior_attempts=uncertain_attempts,
            )
            if attempt == self.settings.max_retries:
                break
            delay = self.settings.retry_delay * 2**attempt
            if retry_after is not None:
                try:
                    value = float(retry_after)
                    if math.isfinite(value) and value >= 0:
                        delay = max(delay, value)
                except ValueError:
                    pass  # A nonnumeric Retry-After leaves the configured backoff in force.
            if self._clock() + delay >= deadline:
                raise ModelCallError(ErrorCode.TIMEOUT, "Retry would exceed model call deadline")
            self._sleep(delay)
        raise ModelCallError(last_code, "Model request failed after bounded retries") from None

    def _parse(
        self,
        body: bytes,
        role: Role,
        tools: Sequence[ToolName],
        trace_ctx: TraceContext,
        started: float,
        secret: str,
    ) -> ModelResponse:
        if len(body) > MAX_RESPONSE_BYTES:
            raise ModelCallError(ErrorCode.MODEL_ERROR, "Model response exceeds size limit")
        try:
            data = _redact(json.loads(body), secret)
            choices = data["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("exactly one choice required")
            choice = choices[0]
            message = choice["message"]
            text = message.get("content") or ""
            if not isinstance(text, str):
                raise ValueError("unsupported content")
            calls = message.get("tool_calls")
            action = None
            if calls:
                if not tools:
                    raise ModelCallError(
                        ErrorCode.PERMISSION_DENIED, "Sub response attempted a host tool call"
                    )
                if isinstance(calls, list) and len(calls) == 1:
                    function = calls[0].get("function", {})
                    try:
                        arguments = json.loads(function.get("arguments", ""))
                    except (ValueError, TypeError):
                        arguments = None
                    action = optional_action(
                        {"tool_name": function.get("name"), "arguments": arguments},
                        tools,
                        trace_ctx,
                    )
            elif role == Role.MAIN or tools:
                action = optional_action(text, tools, trace_ctx)
            if not text and not calls:
                raise ValueError("empty response")
            usage = data.get("usage")
            token_usage = None
            if usage is not None:
                if any(
                    type(usage.get(name)) is not int
                    for name in ("prompt_tokens", "completion_tokens")
                ):
                    raise ValueError("incomplete token usage")
                token_usage = TokenUsage(
                    input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"]
                )
            return ModelResponse(
                requested_model=self.settings.model,
                returned_model=data["model"],
                text=text,
                raw_tool_call=calls,
                action=action,
                stop_reason=choice["finish_reason"],
                usage=token_usage,
                elapsed_ms=max(0, int((self._clock() - started) * 1000)),
            )
        except (ValueError, TypeError, KeyError, AttributeError, ValidationError):
            raise ModelCallError(
                ErrorCode.MODEL_ERROR, "Malformed model endpoint response"
            ) from None
