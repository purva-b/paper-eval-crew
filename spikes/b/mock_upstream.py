"""A fake OpenAI-compatible provider on the host, bound to 127.0.0.1 only.

Stands in for a free hosted provider until a real free-tier key exists.
It records the Authorization header it received, so the test can prove the
proxy swapped the placeholder secret for the real key.
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

SEEN = []


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(self.headers.get("Authorization"))
        reply = {
            "id": "mock-1",
            "object": "chat.completion",
            "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            "auth_seen": self.headers.get("Authorization"),
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    bind = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"
    HTTPServer((bind, int(sys.argv[1])), H).serve_forever()
