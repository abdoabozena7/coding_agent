"""Model-facing bounded inspection of the active GA3BAD ChangeSet."""

from __future__ import annotations

import json
from pathlib import Path
from threading import RLock
from typing import Any

from ._security import MAX_PATH_CHARS, MAX_TOOL_OUTPUT_CHARS, get_tool_context


MAX_CHANGE_SET_ID_CHARS = 200
MAX_PAGE_SIZE = 20
DEFAULT_PAGE_SIZE = 8
REQUIRES_APPROVAL = False

_LOCK = RLock()
_SOURCES: dict[str, Any] = {}

SCHEMA = {
    "type": "function",
    "function": {
        "name": "inspect_changes",
        "description": (
            "Inspect the exact files attributed to the active GA3BAD ChangeSet using "
            "durable ChangeSet and mutation-ledger records, without consulting Git."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "change_set_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_CHANGE_SET_ID_CHARS,
                    "description": "Optional ChangeSet ID; defaults to the latest ChangeSet for the active goal.",
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_PATH_CHARS,
                    "description": "Optional exact workspace-relative changed path filter.",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 1000000,
                    "default": 0,
                    "description": "Zero-based changed-path offset for bounded continuation.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_PAGE_SIZE,
                    "default": DEFAULT_PAGE_SIZE,
                    "description": "Maximum changed paths to return in this page.",
                },
            },
            "additionalProperties": False,
        },
    },
}

RESULT_CONTRACT = {
    "format": "json",
    "bounded": True,
    "authoritative_source": "ChangeSet and mutation ledger; normal goal ChangeSet metadata when applicable",
}


def register_source(workspace: str | Path, source: Any) -> None:
    with _LOCK:
        _SOURCES[str(Path(workspace).resolve())] = source


def unregister_source(workspace: str | Path) -> None:
    with _LOCK:
        _SOURCES.pop(str(Path(workspace).resolve()), None)


def run(
    change_set_id: str | None = None,
    path: str | None = None,
    offset: int = 0,
    limit: int = DEFAULT_PAGE_SIZE,
) -> str:
    context = get_tool_context()
    with _LOCK:
        source = _SOURCES.get(str(context.workspace))
    if source is None:
        return "Error: ChangeSet inspection is unavailable in this runtime"
    try:
        payload = source.inspect(
            goal_id=context.goal_id,
            change_set_id=str(change_set_id).strip() if change_set_id is not None else None,
            path=str(path).strip() if path is not None else None,
            offset=int(offset),
            limit=int(limit),
        )
    except (LookupError, PermissionError, ValueError) as exc:
        return f"Error: {exc}"

    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if len(rendered) <= MAX_TOOL_OUTPUT_CHARS:
        return rendered
    payload["truncated"] = True
    for change in payload.get("changes", ()):
        change["diff"] = None
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    while payload.get("changes") and len(rendered) > MAX_TOOL_OUTPUT_CHARS:
        payload["changes"].pop()
        payload["changed_paths"].pop()
        payload["next_offset"] = payload["offset"] + len(payload["changes"])
        rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    return rendered


__all__ = [
    "DEFAULT_PAGE_SIZE",
    "MAX_PAGE_SIZE",
    "RESULT_CONTRACT",
    "SCHEMA",
    "register_source",
    "run",
    "unregister_source",
]
