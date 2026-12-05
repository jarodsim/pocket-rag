"""Offline ETAPI contract tests; no production Trilium or project data touched."""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from app.trilium_client import TriliumClient


NOTE_ID = "note_1234"
LABEL = {"type": "label", "name": "ragSource", "noteId": NOTE_ID}


def note(note_id=NOTE_ID, **overrides):
    data = {"noteId": note_id, "title": "Example", "type": "text", "mime": "text/html",
            "isProtected": False, "attributes": [dict(LABEL, noteId=note_id)], "blobId": "blob1"}
    data.update(overrides)
    return data


@contextmanager
def server(searches, contents=None, *, search_status=200):
    """Local fixture emulates only GETs, recording every incoming request."""
    records = []
    count = 0
    contents = contents or {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal count
            parsed = urlsplit(self.path)
            records.append((parsed.path, parse_qs(parsed.query), self.headers.get("Authorization")))
            if parsed.path == "/etapi/notes":
                body = searches[min(count, len(searches) - 1)]
                count += 1
                status = search_status
                kind = "application/json"
                payload = json.dumps(body).encode() if not isinstance(body, bytes) else body
            else:
                status, kind, payload = contents.get(parsed.path, (404, "text/plain", b"not found"))
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", records
    finally:
        httpd.shutdown()
        thread.join()
        httpd.server_close()


def test_html_snapshot_is_deterministic_and_uses_get_and_etapi_token():
    content = b"<h2>Section</h2><p>Hello <strong>world</strong></p><ul><li>One</li></ul>"
    with server([{"results": [note()]}], {f"/etapi/notes/{NOTE_ID}/content": (200, "text/html", content)}) as (url, records):
        client = TriliumClient(url, "secret123")
        first = client.snapshot()
        second = client.snapshot()
    assert first == second
    assert list(first) == [NOTE_ID]
    assert "# Example" in first[NOTE_ID]
    assert f"noteId: {NOTE_ID}" in first[NOTE_ID]
    assert "## Section" in first[NOTE_ID]
    assert "**world**" in first[NOTE_ID]
    assert "- One" in first[NOTE_ID]
    assert [path for path, _, _ in records] == [
        "/etapi/notes", f"/etapi/notes/{NOTE_ID}/content", "/etapi/notes"
    ] * 2
    assert all(auth == "secret123" for _, _, auth in records)
    assert all(query == {"search": ["#ragSource"], "limit": ["10001"]}
               for path, query, _ in records if path == "/etapi/notes")


def test_markdownify_is_declared_as_a_direct_runtime_dependency():
    requirements = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text()
    assert any(line.strip().split("#", 1)[0].startswith("markdownify")
               for line in requirements.splitlines())


def test_missing_content_revision_fails_closed_before_fetching_content():
    with server([{"results": [note(blobId=None)]}]) as (url, records):
        with pytest.raises(RuntimeError, match="metadata"):
            TriliumClient(url, "secret123").snapshot()
    assert [path for path, _, _ in records] == ["/etapi/notes"]


def test_unrecognized_pagination_flag_is_not_assumed_complete():
    with server([{"results": [], "hasMore": "false"}]) as (url, records):
        with pytest.raises(RuntimeError, match="search"):
            TriliumClient(url, "secret123").snapshot()
    assert len(records) == 1


def test_malformed_attribute_owner_aborts_even_if_note_would_be_excluded():
    candidate = note("excluded1", mime="image/png", type="image",
                     attributes=[{"type": "label", "name": "other", "noteId": "../bad"}])
    with server([{"results": [candidate]}]) as (url, records):
        with pytest.raises(RuntimeError, match="attribute"):
            TriliumClient(url, "secret123").snapshot()
    assert len(records) == 1


def test_malformed_label_type_is_rejected_instead_of_treating_note_as_unlabeled():
    candidate = note(attributes=[{"type": 1, "name": "ragSource", "noteId": NOTE_ID}])
    with server([{"results": [candidate]}]) as (url, records):
        with pytest.raises(RuntimeError, match="attribute"):
            TriliumClient(url, "secret123").snapshot()
    assert len(records) == 1


@pytest.mark.parametrize("attribute", [
    {"type": "label", "noteId": NOTE_ID},
    {"type": "label", "name": 7, "noteId": NOTE_ID},
    {"type": "unknown", "name": "ragSource", "noteId": NOTE_ID},
])
def test_malformed_attribute_fields_fail_closed(attribute):
    with server([{"results": [note(attributes=[attribute])]}]) as (url, records):
        with pytest.raises(RuntimeError, match="attribute"):
            TriliumClient(url, "secret123").snapshot()
    assert len(records) == 1


@pytest.mark.parametrize("flag", [True, None, 1, "true"])
def test_pagination_indicator_other_than_explicit_false_aborts(flag):
    with server([{"results": [], "hasMore": flag}]) as (url, records):
        with pytest.raises(RuntimeError, match="limit"):
            TriliumClient(url, "secret123").snapshot()
    assert len(records) == 1


def test_explicit_false_pagination_flag_allows_complete_empty_snapshot():
    with server([{"results": [], "hasMore": False, "truncated": False}]) as (url, records):
        assert TriliumClient(url, "secret123").snapshot() == {}
    assert len(records) == 2


def test_request_exception_does_not_retain_token_bearing_cause(monkeypatch):
    secret = "secret123"

    def broken_get(*_args, **_kwargs):
        raise requests.Timeout(f"request failed: Authorization={secret}")

    monkeypatch.setattr(requests, "get", broken_get)
    with pytest.raises(RuntimeError) as caught:
        TriliumClient("http://127.0.0.1", secret).snapshot()
    assert secret not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


def test_base_url_with_path_is_rejected_instead_of_building_wrong_endpoint():
    for path in ("/", "/etapi", "/trilium", "/trilium/"):
        with pytest.raises(ValueError, match="URL"):
            TriliumClient("http://localhost" + path, "secret123")


def test_invalid_inheritable_flag_aborts_before_reconciliation():
    candidate = note("child_1234", attributes=[
        {"type": "label", "name": "ragSource", "noteId": NOTE_ID,
         "isInheritable": "true"}
    ])
    with server([{"results": [candidate]}]) as (url, records):
        with pytest.raises(RuntimeError, match="attribute"):
            TriliumClient(url, "secret123").snapshot()
    assert len(records) == 1


def test_inherited_label_on_child_selects_its_own_content():
    child_id = "child_1234"
    inherited = note(child_id, title="Child", attributes=[
        {"type": "label", "name": "ragSource", "noteId": NOTE_ID, "isInheritable": True}
    ])
    content = {f"/etapi/notes/{child_id}/content":
               (200, "text/html", b"<p>Child content</p>")}
    with server([{"results": [inherited]}], content) as (url, records):
        result = TriliumClient(url, "secret123").snapshot()
    assert list(result) == [child_id]
    assert "Child content" in result[child_id]
    assert [path for path, _, _ in records] == [
        "/etapi/notes", f"/etapi/notes/{child_id}/content", "/etapi/notes"]


def test_non_inheritable_ancestor_label_does_not_select_child():
    child = note("child_1234", attributes=[
        {"type": "label", "name": "ragSource", "noteId": NOTE_ID,
         "isInheritable": False}
    ])
    with server([{"results": [child]}]) as (url, records):
        assert TriliumClient(url, "secret123").snapshot() == {}
    assert [path for path, _, _ in records] == ["/etapi/notes"] * 2


def test_protected_inherited_child_is_not_downloaded():
    child = note("child_1234", isProtected=True, attributes=[
        {"type": "label", "name": "ragSource", "noteId": NOTE_ID,
         "isInheritable": True}
    ])
    with server([{"results": [child]}]) as (url, records):
        assert TriliumClient(url, "secret123").snapshot() == {}
    assert [path for path, _, _ in records] == ["/etapi/notes"] * 2


def test_only_explicit_or_inherited_labels_on_supported_unprotected_notes():
    inherited = note("inherited1", attributes=[dict(LABEL)])
    protected = note("protected1", isProtected=True)
    archived = note("archived1", isArchived=True)
    unsupported = note("image_1234", type="image", mime="image/png")
    code_html = note("code_html1", type="code", mime="text/html")
    plain = note("plain_1234", title="Plain", mime="text/plain")
    code = note("code_1234", title="Code", type="code", mime="text/markdown")
    contents = {
        "/etapi/notes/plain_1234/content": (200, "text/plain", b"plain text"),
        "/etapi/notes/code_1234/content": (200, "text/markdown", b"```python\nprint(1)\n```"),
    }
    with server([{"results": [inherited, protected, archived, unsupported, code_html, plain, code]}], contents) as (url, records):
        result = TriliumClient(url, "secret123").snapshot()
    assert set(result) == {"plain_1234", "code_1234"}
    assert "plain text" in result["plain_1234"]
    assert "```python\nprint(1)\n```" in result["code_1234"]
    assert len([path for path, _, _ in records if path.endswith("/content")]) == 2


@pytest.mark.parametrize("searches, contents", [
    ([{"results": [note()]}, {"results": [note(blobId="changed")]}],
     {f"/etapi/notes/{NOTE_ID}/content": (200, "text/html", b"<p>text</p>")}),
    ([{"results": [note()]}, {"results": []}],
     {f"/etapi/notes/{NOTE_ID}/content": (200, "text/html", b"<p>text</p>")}),
])
def test_changing_metadata_or_selection_aborts_snapshot(searches, contents):
    with server(searches, contents) as (url, records):
        with pytest.raises(RuntimeError, match="changed"):
            TriliumClient(url, "secret123").snapshot()
    assert len(records) == 3


@pytest.mark.parametrize("metadata", [
    {"results": [note(), note()]},
    {"results": [note("bad/id")]},
    {"results": [note(attributes="not-a-list")]},
    {"results": [note(isProtected=None)]},
    {"results": [note(noteId="../bad")]},
    {"results": [note(), note("second123")]},
])
def test_invalid_or_over_limit_metadata_aborts_without_content(metadata):
    max_notes = 1 if len(metadata["results"]) > 1 else 10000
    with server([metadata]) as (url, records):
        with pytest.raises(RuntimeError):
            TriliumClient(url, "secret123", max_notes=max_notes).snapshot()
    assert len(records) == 1


@pytest.mark.parametrize("body, status", [
    (b"not-json", 200),
    (b"{}", 200),
    (b'{"results":[]}', 503),
    (b'{"results":[]}', 302),
])
def test_search_failure_never_returns_an_empty_snapshot(body, status):
    with server([body], search_status=status) as (url, records):
        with pytest.raises(RuntimeError):
            TriliumClient(url, "secret123").snapshot()
    assert len(records) == 1


def test_content_failure_aborts_instead_of_skipping_note():
    with server([{"results": [note()]}]) as (url, records):
        with pytest.raises(RuntimeError):
            TriliumClient(url, "secret123").snapshot()
    assert len(records) == 2


def test_explicit_truncation_flag_and_result_count_over_limit_abort():
    for payload in ({"results": [], "truncated": True},
                    {"results": [note(), note("note_5678")]}):
        with server([payload]) as (url, records):
            with pytest.raises(RuntimeError):
                TriliumClient(url, "secret123", max_notes=1).snapshot()
        assert len(records) == 1


@pytest.mark.parametrize("url", [
    "http://user:pass@localhost", "http://localhost?secret=1",
    "http://localhost#fragment", "file:///notes", "http://localhost:abc",
])
def test_invalid_base_urls_are_rejected(url):
    with pytest.raises(ValueError):
        TriliumClient(url, "secret123")


@pytest.mark.parametrize("label", ["bad label", "x #secret", "", "../x"])
def test_invalid_search_labels_are_rejected(label):
    with pytest.raises(ValueError):
        TriliumClient("http://127.0.0.1", "secret123", label=label)
