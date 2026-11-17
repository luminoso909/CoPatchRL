"""Loopback-only web UI. GET is read-only; explicit POST uses durable request claims."""

import hashlib
import hmac
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from copatch_rl.app.service import RunService

_PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CoPatch-RL</title><style>
body{font:16px system-ui;margin:2rem auto;max-width:960px;padding:0 1rem;line-height:1.5}
button,select{font:inherit;padding:.5rem;margin:.25rem}
pre{white-space:pre-wrap;overflow-wrap:anywhere;
background:#eee;padding:1rem;border-radius:6px}label{display:inline-block}#status{font-weight:600}
@media(prefers-color-scheme:dark){body{background:#171717;color:#eee}pre{background:#292929}}
</style><h1>CoPatch-RL</h1><p id="scope"></p><div id="selection">
<label>路径 <select id="path"><option value="direct">直接修复</option>
<option value="repair">失败后审查修复</option></select></label>
<label>流程 <select id="workflow"><option value="dynamic">动态</option>
<option value="fixed">固定</option><option value="single">单体</option></select></label></div>
<button id="start">运行 / 查看当前任务</button><button id="fresh">新建任务</button>
<p id="status">尚未运行</p><h2>结果</h2><pre id="result"></pre><h2>源码（最近检查点）</h2>
<pre id="sources"></pre><h2>事件回放</h2><pre id="events"></pre>
<script>
const token="TOKEN";const configured=CONFIGURED;const key="copatch-current-run";
const el=id=>document.getElementById(id);let timer;
el("scope").textContent=configured?"运行宿主预先登记的任务和配置。":
"手写合成演示；模型和测试结果均为 Mock，候选代码不会在宿主执行。";
el("selection").hidden=configured;
function current(){const raw=sessionStorage.getItem(key);return raw?JSON.parse(raw):null;}
function selection(run){for(const name of ["path","workflow"]){
el(name).disabled=!!run;if(run?.request[name])el(name).value=run.request[name];}}
function fresh(){clearTimeout(timer);sessionStorage.removeItem(key);selection(null);
el("status").textContent="新任务尚未运行";
for(const name of ["result","sources","events"])el(name).textContent="";}
async function poll(){const run=current();if(!run)return;
const r=await fetch("/api/runs/"+encodeURIComponent(run.id));
if(r.status===404){el("status").textContent="请求尚未提交；点击运行继续";return;}
if(!r.ok)throw Error("读取失败");const d=await r.json();const s=d.request?.status||"unknown";
el("status").textContent=run.id+" · "+s;
el("result").textContent=JSON.stringify(d.record||d.request?.result||{error:d.request?.error},null,2);
el("sources").textContent=JSON.stringify(d.checkpoint_sources,null,2);el("events").textContent=JSON.stringify(d.events,null,2);
if(s==="running")timer=setTimeout(()=>poll().catch(showError),800);}
function showError(){el("status").textContent="请求失败，请查看服务端状态后重试。";}
el("fresh").onclick=fresh;
el("start").onclick=async()=>{try{clearTimeout(timer);let run=current();
if(!run){run={id:crypto.randomUUID(),request:configured?{}:
{path:el("path").value,workflow:el("workflow").value}};
sessionStorage.setItem(key,JSON.stringify(run));}selection(run);
const r=await fetch("/api/runs",{method:"POST",
headers:{"Content-Type":"application/json","X-CSRF-Token":token},
body:JSON.stringify({request_id:run.id,request:run.request})});
if(!r.ok)throw Error("启动失败");await poll();}catch(e){showError();}};
selection(current());if(current())poll().catch(showError);
</script></html>"""


def make_server(
    service: RunService, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("web application must bind to loopback")
    csrf = secrets.token_urlsafe(32)
    page = (
        _PAGE.replace("TOKEN", csrf)
        .replace("CONFIGURED", "true" if service.descriptor["source"] != "demo" else "false")
        .encode("utf-8")
    )
    script = page.split(b"<script>", 1)[1].split(b"</script>", 1)[0]
    import base64

    script_hash = base64.b64encode(hashlib.sha256(script).digest()).decode("ascii")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args) -> None:
            # Request paths and payloads are not written into public logs.
            return

        def _host_ok(self) -> bool:
            authority = self.headers.get("Host", "")
            return authority in {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }

        def _send(self, status: int, value, *, html: bool = False) -> None:
            body = (
                value if html else json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            )
            self.send_response(status)
            self.send_header(
                "Content-Type", "text/html; charset=utf-8" if html else "application/json"
            )
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; connect-src 'self'; "
                f"script-src 'sha256-{script_hash}'; style-src 'unsafe-inline'; "
                "frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            )
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not self._host_ok():
                self._send(403, {"error": "host denied"})
                return
            path = urlsplit(self.path).path
            if path == "/":
                self._send(200, page, html=True)
            elif path.startswith("/api/runs/"):
                try:
                    self._send(200, service.inspect(unquote(path.removeprefix("/api/runs/"))))
                except KeyError:
                    self._send(404, {"error": "unknown run"})
                except (ValueError, OSError):
                    self._send(400, {"error": "run cannot be read"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            origin = self.headers.get("Origin", "")
            expected_origin = "http://" + self.headers.get("Host", "")
            if (
                not self._host_ok()
                or origin != expected_origin
                or not hmac.compare_digest(self.headers.get("X-CSRF-Token", ""), csrf)
            ):
                self._send(403, {"error": "request origin or token denied"})
                return
            if self.path != "/api/runs":
                self._send(404, {"error": "not found"})
                return
            try:
                if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/json":
                    raise ValueError("JSON required")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ValueError("invalid request size")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict) or set(body) != {"request_id", "request"}:
                    raise ValueError("invalid envelope")
                result = service.submit(body["request_id"], body["request"])
                self._send(202, result)
            except (ValueError, TypeError, KeyError, UnicodeError):
                self._send(400, {"error": "invalid or conflicting request"})
            except (OSError, RuntimeError):
                self._send(503, {"error": "request store unavailable"})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server
