"""Internal listener for the proxy sidecar (spec §7.5): /v1/internal/reserve, /reconcile, /log.

A separate port from the public API, with its own token (`X-PEC-Internal-Token`) and its own Host
allowlist. Only this host process opens SQLite; the sidecar goes through here. On Docker Desktop (Mac)
the sidecar reaches it as `host.docker.internal`; on Linux bind `host` to the bridge gateway address.
Standard library only.
"""

from __future__ import annotations

import hmac
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pec.budget import Budget
from pec.store import connect

DEFAULT_ALLOWED_HOSTS = frozenset({"host.docker.internal"})


class InternalServer:
    def __init__(self, db_path: str, token: str, *, host: str = "127.0.0.1", port: int = 0,
                 allowed_hosts: frozenset[str] | set[str] = DEFAULT_ALLOWED_HOSTS, budget: Budget | None = None):
        self.db_path, self.token = str(db_path), token
        self.allowed_hosts = set(allowed_hosts)
        self.budget = budget or Budget(db_path)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, status: int, obj: dict) -> None:
                body = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                host = (self.headers.get("Host") or "").split(":")[0]
                if host not in outer.allowed_hosts:
                    return self._reply(403, {"error": {"code": "bad_host"}})
                given = self.headers.get("X-PEC-Internal-Token") or ""
                if not hmac.compare_digest(given.encode(), outer.token.encode()):
                    return self._reply(401, {"error": {"code": "bad_token"}})
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    req = json.loads(self.rfile.read(n) or b"{}")
                    if not isinstance(req, dict):
                        raise ValueError("body must be an object")
                except ValueError:
                    return self._reply(400, {"error": {"code": "bad_json"}})
                try:
                    if self.path == "/v1/internal/reserve":
                        r = outer.budget.reserve(req["run_id"], req.get("role", "unknown"), req["provider"],
                                                 req["model"], int(req.get("input_tokens", 0)), req.get("max_tokens"))
                        return self._reply(r.status, r.to_json() if r.ok else
                                           {"error": {"code": r.code, "reason": r.reason}, **r.to_json()})
                    if self.path == "/v1/internal/reconcile":
                        return self._reply(200, outer.budget.reconcile(
                            req["reservation_id"], req.get("input_tokens"), req.get("output_tokens"),
                            bool(req.get("failed", False))))
                    if self.path == "/v1/internal/log":
                        outer.log(req)
                        return self._reply(200, {"ok": True})
                except (KeyError, TypeError, ValueError) as e:
                    return self._reply(400, {"error": {"code": "bad_request", "reason": str(e)}})
                self._reply(404, {"error": {"code": "unknown_path"}})

            def log_message(self, *a) -> None:
                pass

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.port = self.httpd.server_address[1]
        self.thread: threading.Thread | None = None

    def log(self, req: dict) -> None:
        """Proxy-side decisions (R4, R7, ...) go to guard_log under node='proxy'."""
        db = connect(self.db_path)
        try:
            db.execute("BEGIN IMMEDIATE")
            idx = db.execute("SELECT COALESCE(MAX(tool_call_index),-1)+1 FROM guard_log WHERE run_id=? AND node='proxy'",
                             (req["run_id"],)).fetchone()[0]
            db.execute("INSERT INTO guard_log (run_id, node, attempt, tool_call_index, agent, tool, args_hash, url,"
                       " rule_id, decision, reason, latency_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                       (req["run_id"], "proxy", 0, idx, req.get("role", "proxy"), req.get("tool", "model_call"),
                        req.get("args_hash"), req.get("url"), req.get("rule_id", ""), req.get("decision", "allow"),
                        req.get("reason", ""), req.get("latency_ms")))
            db.execute("COMMIT")
        finally:
            db.close()

    def start(self) -> InternalServer:
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
