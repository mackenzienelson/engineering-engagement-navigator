"""HTTP server for the web app, the chat widget, and the answer API. Standard library only.

Run: python -m navigator.server                (then open http://localhost:8008)
     python -m navigator.server --host 0.0.0.0 --port 9000

GET  /                   web/index.html (full-page app)
GET  /widget.html        web/widget.html (floating chat widget demo)
GET  /api/health         {"status": "ok"}
POST /ask       {"question": "..."}  -> the full answer (see navigator.answer) plus "reply" and "seconds"
POST /api/chat  {"message": "..."}   -> {"reply", "sources", "passages"}, the shape chatbot.js consumes

Only the files listed in STATIC_FILES are served; every other path is a 404,
so .env, logs, and source files can never be fetched.

Every answered question is appended to query_log.jsonl (question, answer,
citations, latency) to feed future evaluation sets.
"""
import argparse
import json
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from navigator import config
from navigator.answer import REFUSAL_MESSAGE, answer, render, warm_up

STATIC_FILES = {"/index.html", "/widget.html", "/chatbot.js", "/chatbot.css"}
MAX_BODY_BYTES = 16 * 1024
MAX_QUESTION_CHARS = 500
LOG_FIELDS = ("question", "answer", "refused", "citations", "seconds")

_log_lock = threading.Lock()


def chat_reply(out):
    """navigator.answer output -> the {"reply", "sources", "passages"} shape the widget uses."""
    if out["refused"]:
        text = REFUSAL_MESSAGE
        sources = [out["fallback"]] if out.get("fallback") else []
    else:
        text = out["answer"]
        sources = [{"title": c["title"], "url": c["url"]} for c in out["citations"]]
    passages = [{"title": e["title"], "text": e["text"], "sources": [{"title": e["title"], "url": e["url"]}]}
                for e in out["evidence"]]
    return {"reply": text, "sources": sources, "passages": passages}


def log_query(out, path=config.QUERY_LOG):
    line = json.dumps({k: out[k] for k in LOG_FIELDS}, ensure_ascii=False) + "\n"
    with _log_lock, path.open("a", encoding="utf8") as f:
        f.write(line)


class Handler(SimpleHTTPRequestHandler):
    def _static_path(self):
        """The whitelisted file this request maps to, or None."""
        path = self.path.split("?", 1)[0]
        path = "/index.html" if path == "/" else path
        return path if path in STATIC_FILES else None

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/api/health":
            return self._send_json(200, {"status": "ok"})
        path = self._static_path()
        if path is None:
            return self.send_error(404)
        self.path = path
        return super().do_GET()

    def do_HEAD(self):
        path = self._static_path()
        if path is None:
            return self.send_error(404)
        self.path = path
        return super().do_HEAD()

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path not in ("/ask", "/api/chat"):
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                return self._send_json(413, {"reply": "That message is too long."})
            body = json.loads(self.rfile.read(length) or b"{}")
            question = str(body.get("question") or body.get("message") or "").strip()[:MAX_QUESTION_CHARS]
            if not question:
                return self._send_json(400, {"reply": "Please enter a question."})

            started = time.perf_counter()
            out = answer(question)
            out["reply"] = render(out)
            out["seconds"] = round(time.perf_counter() - started, 2)
            log_query(out)
            self._send_json(200, chat_reply(out) if path == "/api/chat" else out)
        except Exception as error:  # never leak a stack trace to the browser; log it here instead
            print(f"ERROR {path}: {type(error).__name__}: {str(error)[:300]}", file=sys.stderr, flush=True)
            self._send_json(500, {"reply": "Sorry, something went wrong on the server."})

    def _send_json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):  # only log API calls, not every static file
        if "POST" in fmt % args:
            super().log_message(fmt, *args)


def make_server(host="127.0.0.1", port=8008):
    return ThreadingHTTPServer((host, port), partial(Handler, directory=str(config.WEB)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8008)
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 inside Docker or to allow other machines")
    args = parser.parse_args()
    warm_up()
    server = make_server(args.host, args.port)
    print(f"Navigator running at http://localhost:{args.port}  (widget: /widget.html, Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
