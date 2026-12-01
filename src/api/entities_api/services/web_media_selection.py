"""Resolve presentation references using trusted, Run-scoped tool records."""

import hashlib
import json
import re
from typing import Any, Callable, Dict, Iterable, List
from urllib.parse import urlsplit

# Standalone directives are placement anchors, not executable markup or URLs.
_MEDIA_MARKER = re.compile(
    r"^[ \t]*\[\[media:((?:image|video)_[0-9a-f]{64})\]\][ \t]*$"
)
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_PROTOCOL_BLOCK = re.compile(r"<(think|plan|decision|fc)>.*?(?:</\1>|\Z)", re.I | re.S)
MAX_SELECTED_MEDIA = 6


def selected_media_ids(content: str) -> List[str]:
    """Do not select references from hidden reasoning or legacy tool blocks."""
    if "[[media:" not in content:
        return []
    visible = _PROTOCOL_BLOCK.sub("", content)
    ids = []
    fence = None
    for line in visible.splitlines():
        match = _FENCE.match(line)
        if match:
            delimiter, rest = match.groups()
            if fence is None:
                fence = delimiter
            elif (
                delimiter[0] == fence[0]
                and len(delimiter) >= len(fence)
                and not rest.strip()
            ):
                fence = None
            continue
        if fence is None:
            marker = _MEDIA_MARKER.fullmatch(line)
            if marker and marker[1] not in ids:
                ids.append(marker[1])
                if len(ids) == MAX_SELECTED_MEDIA:
                    break
    return ids


def _valid_url(value: Any) -> bool:
    if (
        not isinstance(value, str)
        or len(value) > 2048
        or any(ord(c) <= 32 or ord(c) == 127 or c == "\\" for c in value)
    ):
        return False
    try:
        parts = urlsplit(value)
        _ = parts.port
        return bool(
            parts.scheme in {"http", "https"}
            and parts.hostname
            and parts.username is None
            and parts.password is None
        )
    except ValueError:
        return False


def _normalized_record(record: Any) -> Dict[str, Any] | None:
    if not isinstance(record, dict):
        return None
    kind = record.get("type")
    if kind not in ("image_result", "video_result"):
        return None
    prefix = kind.split("_")[0]
    target_key = prefix + "_url"
    target = record.get(target_key)
    source = record.get("source_url")
    if not _valid_url(target) or not _valid_url(source):
        return None
    digest = hashlib.sha256(f"{prefix}:{target}".encode("utf-8")).hexdigest()
    if record.get("id") != f"{prefix}_{digest}":
        return None
    clean = {
        "id": record["id"],
        "type": kind,
        "title": record.get("title") if isinstance(record.get("title"), str) else "",
        "engine": record.get("engine") if isinstance(record.get("engine"), str) else "",
        "source_url": source,
        target_key: target,
    }
    if _valid_url(record.get("thumbnail_url")):
        clean["thumbnail_url"] = record["thumbnail_url"]
    return clean


def resolve_media_records(
    ids: List[str],
    messages: Iterable[Any],
    *,
    run_id: str,
    thread_id: str,
    assistant_id: str,
    lookup_action: Callable[[str], Any],
) -> List[Dict[str, Any]]:
    """Only use successful native tool metadata, never URLs in model text.

    The caller supplies database rows from the authorized thread, not API input.
    Public message submission reserves the web_media metadata namespace.
    """
    wanted = set(ids)
    found: Dict[str, Dict[str, Any]] = {}
    for message in messages:
        if (
            message.role != "tool"
            or message.thread_id != thread_id
            or message.assistant_id != assistant_id
            or not message.tool_call_id
        ):
            continue
        metadata = message.meta_data
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except ValueError:
                continue
        if (
            not isinstance(metadata, dict)
            or metadata.get("is_error") is not False
            or not isinstance(metadata.get("action_id"), str)
            or not metadata["action_id"]
        ):
            continue
        media = metadata.get("web_media")
        if not isinstance(media, dict) or media.get("run_id") != run_id:
            continue
        records = media.get("results")
        if not isinstance(records, list):
            continue
        if not any(
            isinstance(raw, dict)
            and isinstance(raw.get("id"), str)
            and raw["id"] in wanted
            for raw in records
        ):
            continue
        action = lookup_action(metadata["action_id"])
        status = getattr(action, "status", None)
        if (
            action is None
            or getattr(action, "run_id", None) != run_id
            or getattr(action, "tool_name", None) != "perform_web_search"
            or getattr(action, "tool_call_id", None) != message.tool_call_id
            or getattr(status, "value", status) != "completed"
        ):
            continue
        for raw in records:
            record = _normalized_record(raw)
            if record is None or record["id"] not in wanted:
                continue
            if record["id"] in found:
                continue
            record["tool_call_id"] = message.tool_call_id
            record["action_id"] = metadata["action_id"]
            found[record["id"]] = record
        if wanted.issubset(found):
            break
    return [found[media_id] for media_id in ids if media_id in found]


class WebMediaFrame(dict):
    """Internal transport marker; cannot be constructed by model JSON parsing."""


def is_untrusted_media_frame(chunk: Any) -> bool:
    """Reject forged top-level media events, while preserving ordinary text."""
    if isinstance(chunk, WebMediaFrame):
        return False
    if isinstance(chunk, str):
        # Keep the ordinary Rust SSE hot path: parse only reserved-type candidates.
        if "web_media" not in chunk and "\\u" not in chunk:
            return False
        try:
            chunk = json.loads(chunk)
        except ValueError:
            return False
    return isinstance(chunk, dict) and chunk.get("type") == "web_media"


def media_events(run_id: str, metadata: Any) -> List[Dict[str, Any]]:
    """Project saved selections into the existing typed SDK event contract."""
    if not isinstance(metadata, dict):
        return []
    media = metadata.get("web_media")
    if not isinstance(media, dict) or media.get("run_id") != run_id:
        return []
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for record in media.get("results", []):
        grouped.setdefault(record["tool_call_id"], []).append(record)
    return [
        WebMediaFrame(
            type="web_media",
            run_id=run_id,
            origin_run_id=run_id,
            tool_call_id=call_id,
            results=results,
        )
        for call_id, results in grouped.items()
    ]
