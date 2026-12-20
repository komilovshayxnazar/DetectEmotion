"""Local server for the web app with cross-origin isolation headers.

onnxruntime-web runs the model on several CPU threads only when the page is cross-origin isolated,
which a plain `python3 -m http.server` does not provide. Usage: python3 serve.py [port]  (default 8000; the PORT environment variable wins)
"""
import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


port = int(os.environ.get("PORT") or (sys.argv[1] if len(sys.argv) > 1 else 8000))
handler = partial(Handler, directory=str(Path(__file__).resolve().parent))
print(f"http://localhost:{port}")
ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()
