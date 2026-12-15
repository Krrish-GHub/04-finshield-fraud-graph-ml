"""HTTP server for FinShield Fraud & Mule-Ring Detector."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from ml_engine import (
    SAMPLE_GRAPH_EDGES,
    SAMPLE_SEED_RISKS,
    FraudLogisticModel,
    propagate_graph_risk,
)

ROOT = Path(__file__).resolve().parent
MODEL = FraudLogisticModel()


class FinShieldHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: object, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            html = (ROOT / "web" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if parsed.path == "/api/graph":
            risks = propagate_graph_risk(SAMPLE_GRAPH_EDGES, SAMPLE_SEED_RISKS)
            self._send_json({"edges": SAMPLE_GRAPH_EDGES, "node_risks": risks})
            return
        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if parsed.path == "/api/score":
            self._send_json(MODEL.score(data))
            return
        self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    port = int(os.environ.get("PORT", "8004"))
    server = ThreadingHTTPServer(("127.0.0.1", port), FinShieldHandler)
    print(f"FinShield running at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
