"""Offline tests for the HTTP layer: response shapes, the static-file whitelist, and input limits."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from navigator import server
from navigator.server import chat_reply, make_server


def _out(refused, **kw):
    base = {"question": "q", "answer": "", "refused": refused, "citations": [],
            "evidence": [{"n": 1, "title": "T1", "url": "https://x.psu.edu/1", "text": "t1"}]}
    base.update(kw)
    return base


def test_answer_maps_citations_to_sources():
    out = _out(False, answer="Post jobs here [1].", citations=[{"n": 1, "title": "T1", "url": "https://x.psu.edu/1"}])
    reply = chat_reply(out)
    assert reply["reply"] == "Post jobs here [1]."
    assert reply["sources"] == [{"title": "T1", "url": "https://x.psu.edu/1"}]
    assert reply["passages"][0]["sources"][0]["url"] == "https://x.psu.edu/1"


def test_refusal_uses_fallback_as_only_source():
    out = _out(True, fallback={"title": "Connect", "url": "https://career.engr.psu.edu/connect.aspx"})
    reply = chat_reply(out)
    assert "couldn't verify" in reply["reply"]
    assert reply["sources"] == [{"title": "Connect", "url": "https://career.engr.psu.edu/connect.aspx"}]


@pytest.fixture(scope="module")
def base_url():
    srv = make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _status(url, method="GET", body=None):
    try:
        request = urllib.request.Request(url, method=method, data=body,
                                         headers={"Content-Type": "application/json"} if body else {})
        return urllib.request.urlopen(request, timeout=5).status
    except urllib.error.HTTPError as error:
        return error.code


def test_only_the_ui_files_are_served(base_url):
    for ok in ("/api/health", "/", "/index.html", "/widget.html", "/chatbot.js", "/chatbot.css"):
        assert _status(base_url + ok) == 200, ok
    for leak in ("/.env", "/.env.example", "/.git/config", "/query_log.jsonl", "/navigator/answer.py",
                 "/../.env", "/eval/queries.jsonl", "/data/chunks.json"):
        assert _status(base_url + leak) == 404, leak


def test_head_follows_the_same_whitelist(base_url):
    assert _status(base_url + "/", "HEAD") == 200
    assert _status(base_url + "/.env", "HEAD") == 404


def test_empty_question_is_a_400(base_url):
    assert _status(base_url + "/ask", "POST", json.dumps({"question": "  "}).encode()) == 400


def test_oversized_body_is_rejected(base_url):
    big = json.dumps({"question": "x" * (server.MAX_BODY_BYTES + 1)}).encode()
    assert _status(base_url + "/ask", "POST", big) == 413


def test_unknown_post_path_is_a_404(base_url):
    assert _status(base_url + "/admin", "POST", b"{}") == 404
