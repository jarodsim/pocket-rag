"""Fail-closed, read-only ETAPI snapshot for explicitly labeled notes."""

import json
import re
from urllib.parse import urlsplit

import requests
from bs4 import BeautifulSoup
from markdownify import markdownify


_ID = re.compile(r"[A-Za-z0-9_]{4,32}\Z")
_LABEL = re.compile(r"[A-Za-z][A-Za-z0-9_-]*\Z")
_MAX_SEARCH_BYTES = 8 * 1024 * 1024
_MAX_CONTENT_BYTES = 4 * 1024 * 1024
_MIMES = {"text/html", "text/markdown", "text/plain"}


class TriliumClientError(RuntimeError):
    """Remote data or configuration cannot be safely used as a complete snapshot."""


class TriliumClient:
    def __init__(self, url: str, token: str, label: str = "ragSource",
                 timeout: float = 30, max_notes: int = 10000):
        parsed = urlsplit(url)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or
                parsed.username is not None or parsed.password is not None or
                parsed.path or parsed.query or parsed.fragment or
                (parsed.port is not None and parsed.port < 1)):
            raise ValueError("invalid Trilium base URL")
        if not isinstance(token, str) or not token or "\n" in token or "\r" in token:
            raise ValueError("invalid Trilium token")
        if not isinstance(label, str) or not _LABEL.fullmatch(label):
            raise ValueError("invalid Trilium label")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout < float("inf"):
            raise ValueError("invalid Trilium timeout")
        if isinstance(max_notes, bool) or not isinstance(max_notes, int) or max_notes < 1:
            raise ValueError("invalid Trilium note limit")
        self.url = url.rstrip("/")
        self.token = token
        self.label = label
        self.timeout = timeout
        self.max_notes = max_notes

    def _get(self, path: str, *, params=None, max_bytes=_MAX_CONTENT_BYTES):
        try:
            with requests.get(self.url + "/etapi/" + path, params=params,
                              headers={"Authorization": self.token},
                              timeout=(self.timeout, self.timeout),
                              allow_redirects=False, stream=True) as response:
                if response.status_code != 200:
                    raise TriliumClientError("ETAPI returned a non-success status")
                data = bytearray()
                for chunk in response.iter_content(chunk_size=65536):
                    data.extend(chunk)
                    if len(data) > max_bytes:
                        raise TriliumClientError("ETAPI response too large")
                return bytes(data), response.headers.get("Content-Type", "")
        except requests.RequestException:
            pass
        # Raise outside the handler: even __context__ must not retain request headers.
        raise TriliumClientError("ETAPI request failed")

    def _search(self):
        data, content_type = self._get("notes", params={"search": "#" + self.label,
                                                   "limit": self.max_notes + 1},
                                       max_bytes=_MAX_SEARCH_BYTES)
        if content_type.split(";", 1)[0].strip().lower() != "application/json":
            raise TriliumClientError("invalid ETAPI search content type")
        try:
            payload = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            raise TriliumClientError("invalid ETAPI search JSON") from None
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise TriliumClientError("invalid ETAPI search results")
        results = payload["results"]
        if (len(results) > self.max_notes or
                any(key in payload and payload[key] is not False
                    for key in ("hasMore", "truncated"))):
            raise TriliumClientError("ETAPI search result limit reached")
        notes = {}
        for item in results:
            if not isinstance(item, dict):
                raise TriliumClientError("invalid ETAPI note metadata")
            note_id = item.get("noteId")
            if not isinstance(note_id, str) or not _ID.fullmatch(note_id) or note_id in notes:
                raise TriliumClientError("invalid or duplicate ETAPI note ID")
            if (not isinstance(item.get("title"), str) or
                    not isinstance(item.get("type"), str) or
                    not isinstance(item.get("mime"), str) or
                    not isinstance(item.get("isProtected"), bool) or
                    not isinstance(item.get("blobId"), str) or not item["blobId"] or
                    not isinstance(item.get("attributes"), list)):
                raise TriliumClientError("incomplete ETAPI note metadata")
            if "isArchived" in item and not isinstance(item["isArchived"], bool):
                raise TriliumClientError("invalid archive flag")
            for attr in item["attributes"]:
                if (not isinstance(attr, dict) or
                        not isinstance(attr.get("noteId"), str) or
                        not _ID.fullmatch(attr["noteId"]) or
                        attr.get("type") not in ("label", "relation") or
                        not isinstance(attr.get("name"), str) or
                        not attr["name"] or attr["name"][0].isspace() or
                        ("isInheritable" in attr and not isinstance(attr["isInheritable"], bool))):
                    raise TriliumClientError("invalid ETAPI attribute")
            notes[note_id] = item
        return notes

    def snapshot(self) -> dict[str, str]:
        before = self._search()
        output = {}
        for note_id in sorted(before):
            note = before[note_id]
            selected = any(
                attr["type"] == "label" and attr["name"] == self.label
                and (attr["noteId"] == note_id or attr.get("isInheritable") is True)
                for attr in note["attributes"]
            )
            mime = note["mime"].split(";", 1)[0].strip().lower()
            supported = (note["type"] == "text" and mime in _MIMES or
                         note["type"] == "code" and mime in {"text/markdown", "text/plain"})
            if not selected or note["isProtected"] or note.get("isArchived", False) or not supported:
                continue
            data, response_type = self._get(f"notes/{note_id}/content")
            if response_type.split(";", 1)[0].strip().lower() != mime:
                raise TriliumClientError("unexpected ETAPI content type")
            try:
                body = data.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                raise TriliumClientError("invalid ETAPI content encoding") from None
            if mime == "text/html":
                soup = BeautifulSoup(body, "html.parser")
                for element in soup(["script", "style", "img"]):
                    element.decompose()
                body = markdownify(str(soup), heading_style="ATX", bullets="-").strip()
            title = " ".join(note["title"].split())
            output[note_id] = f"# {title}\n\nnoteId: {note_id}\n\n{body.strip()}\n"
        after = self._search()
        if before != after:
            raise TriliumClientError("ETAPI metadata changed during snapshot")
        return output
