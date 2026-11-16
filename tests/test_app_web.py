import http.client
import json
import re
import threading
import time
from pathlib import Path

import pytest

from copatch_rl.app.service import RunService
from copatch_rl.app.web import make_server
from copatch_rl.harness.events import EventStore


@pytest.fixture
def server(tmp_path: Path):
    service = RunService(tmp_path)
    server = make_server(service, port=0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield server, service, tmp_path
    finally:
        server.shutdown()
        worker.join(timeout=5)
        server.server_close()
        service.close()


def request(server, method, path, value=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        connection.request(
            method, path, json.dumps(value) if value is not None else None, headers or {}
        )
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def credentials(server):
    status, headers, body = request(server, "GET", "/")
    assert status == 200
    token = re.search(rb'const token="([^"]+)"', body)[1].decode()
    return {
        "Content-Type": "application/json",
        "X-CSRF-Token": token,
        "Origin": f"http://127.0.0.1:{server.server_port}",
    }


def test_get_refresh_is_read_only_and_page_uses_safe_text(server) -> None:
    http, service, root = server
    for _ in range(2):
        status, headers, body = request(http, "GET", "/")
        assert status == 200
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
        assert b"textContent" in body and b"innerHTML" not in body
        assert b"sessionStorage" in body
    assert EventStore(root).list_episode_ids() == []
    assert request(http, "GET", "/api/runs/missing")[0] == 404


def test_repeated_post_creates_only_one_episode(server) -> None:
    http, service, root = server
    headers = credentials(http)
    body = {"request_id": "web", "request": {"path": "repair"}}
    assert request(http, "POST", "/api/runs", body, headers)[0] == 202
    deadline = time.monotonic() + 10
    while service.db.get_run("web")["status"] == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert service.db.get_run("web")["result"]["ended_by"] == "SUBMITTED"
    before = EventStore(root).read("web")
    assert request(http, "POST", "/api/runs", body, headers)[0] == 202
    status, _, payload = request(http, "GET", "/api/runs/web")
    assert status == 200
    assert json.loads(payload)["record"]["ended_by"] == "SUBMITTED"
    assert EventStore(root).read("web") == before


@pytest.mark.parametrize("failure", ["missing_token", "bad_token", "origin", "host"])
def test_cross_origin_and_forged_requests_are_denied(server, failure) -> None:
    http, service, root = server
    headers = credentials(http)
    if failure == "missing_token":
        del headers["X-CSRF-Token"]
    elif failure == "bad_token":
        headers["X-CSRF-Token"] = "wrong"
    elif failure == "origin":
        headers["Origin"] = "https://evil.example"
    else:
        headers["Host"] = "evil.example"
    body = {"request_id": "forged", "request": {}}
    assert request(http, "POST", "/api/runs", body, headers)[0] == 403
    assert service.db.get_run("forged") is None


def test_web_cannot_bind_public_interface(tmp_path: Path) -> None:
    service = RunService(tmp_path)
    try:
        with pytest.raises(ValueError, match="loopback"):
            make_server(service, "0.0.0.0", 0)
    finally:
        service.close()
