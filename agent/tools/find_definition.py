"""Bounded Python symbol definition lookup using the active repository index."""

from __future__ import annotations

import json
from pathlib import Path
from threading import RLock
from typing import Any

from ._security import (
    MAX_PATH_CHARS,
    MAX_TOOL_OUTPUT_CHARS,
    get_workspace,
    reject_sensitive_path,
    reject_sensitive_spelling,
    resolve_workspace_path,
    sensitive_path_reason,
    sensitive_spelling_reason,
)

MAX_SYMBOL_CHARS = 500
MAX_MATCHES = 8
MAX_SIGNATURE_CHARS = 1_000
MAX_DOCSTRING_CHARS = 2_000
MAX_RESULT_CHARS = MAX_TOOL_OUTPUT_CHARS

REQUIRES_APPROVAL = False

_LOCK = RLock()
_INDEXES: dict[str, Any] = {}
_ALLOWED_KINDS = frozenset({"py_function", "py_method", "py_class"})

SCHEMA = {
    "type": "function",
    "function": {
        "name": "find_definition",
        "description": (
            "Locate definitions of a Python symbol (function, method, class) "
            "across the workspace using the repository AST index. Supports "
            "optional context path for local and import-alias resolution."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_SYMBOL_CHARS,
                    "description": (
                        "Symbol name or qualified name to look up (e.g. 'function_name', "
                        "'ClassName', or 'ClassName.method_name')."
                    ),
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_PATH_CHARS,
                    "description": (
                        "Optional workspace-relative file path for contextual "
                        "and import-alias resolution."
                    ),
                },
            },
            "required": ["symbol"],
            "additionalProperties": False,
        },
    },
}


def register_index(workspace: str | Path, index: Any) -> None:
    with _LOCK:
        _INDEXES[str(Path(workspace).resolve())] = index


def unregister_index(workspace: str | Path) -> None:
    with _LOCK:
        _INDEXES.pop(str(Path(workspace).resolve()), None)


def _clip_text(text: str | None, max_chars: int) -> tuple[str | None, bool]:
    if text is None:
        return None, False
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars], True


def _is_sensitive_path(workspace: Path, rel_path: str) -> bool:
    if sensitive_spelling_reason(rel_path) is not None:
        return True
    try:
        resolved = (workspace / rel_path).resolve(strict=False)
        if sensitive_path_reason(resolved) is not None:
            return True
        if not resolved.is_relative_to(workspace):
            return True
    except (OSError, ValueError):
        return True
    return False


def run(symbol: str, path: str | None = None) -> str:
    cleaned_symbol = str(symbol or "").strip()
    if not cleaned_symbol:
        return "Error: symbol must contain non-whitespace content"
    if len(symbol) > MAX_SYMBOL_CHARS:
        return f"Error: symbol exceeds the {MAX_SYMBOL_CHARS}-character limit"

    workspace = get_workspace()
    with _LOCK:
        index = _INDEXES.get(str(workspace))

    if index is None:
        return "Error: repository index is unavailable in this runtime"

    rel_context_path: str | None = None
    if path is not None:
        raw_path = str(path).strip()
        if not raw_path:
            return "Error: path must not be empty"
        reject_sensitive_spelling(raw_path)
        safe_path = resolve_workspace_path(raw_path, allow_workspace=False, must_exist=True)
        reject_sensitive_path(safe_path)
        rel_context_path = safe_path.relative_to(workspace).as_posix()

    # Query matches: contextual matches first if path provided
    contextual_matches: list[Any] = []
    if rel_context_path:
        for item in index.resolve_symbol(rel_context_path, cleaned_symbol):
            if item.kind in _ALLOWED_KINDS and not _is_sensitive_path(workspace, item.path):
                contextual_matches.append(item)

    # General symbol index matches
    all_symbol_matches: list[Any] = []
    symbol_index = index.symbol_index()

    # Direct match in symbol index
    direct = symbol_index.get(cleaned_symbol, ())
    for item in direct:
        if item.kind in _ALLOWED_KINDS and not _is_sensitive_path(workspace, item.path):
            if item not in all_symbol_matches:
                all_symbol_matches.append(item)

    # Suffix or prefix match in symbol index (e.g. for simple name or qualified name)
    suffix = f".{cleaned_symbol}"
    for key, entries in symbol_index.items():
        if key.endswith(suffix) or cleaned_symbol.endswith(f".{key}"):
            for item in entries:
                if item.kind in _ALLOWED_KINDS and not _is_sensitive_path(workspace, item.path):
                    if item not in all_symbol_matches:
                        all_symbol_matches.append(item)

    # Combine contextual matches (preferred) with fallback symbol matches
    combined: list[tuple[int, Any]] = []
    seen_entries: set[tuple[str, str, int]] = set()

    for item in contextual_matches:
        key = (item.path, item.name, item.start)
        if key not in seen_entries:
            seen_entries.add(key)
            combined.append((0, item))

    for item in all_symbol_matches:
        key = (item.path, item.name, item.start)
        if key not in seen_entries:
            seen_entries.add(key)
            combined.append((1 if rel_context_path else 0, item))

    # Deterministic secondary sorting: (priority, qualified_name, path, start_line)
    sorted_items = [
        item for _, item in sorted(
            combined,
            key=lambda entry: (
                entry[0],
                entry[1].name,
                entry[1].path.replace("\\", "/"),
                entry[1].start,
            ),
        )
    ]

    total_count = len(sorted_items)
    ambiguous = total_count > 1
    matches_to_render = sorted_items[:MAX_MATCHES]
    truncated = total_count > MAX_MATCHES

    rendered_matches: list[dict[str, Any]] = []
    for item in matches_to_render:
        sig, sig_clipped = _clip_text(getattr(item, "signature", None), MAX_SIGNATURE_CHARS)
        doc, doc_clipped = _clip_text(getattr(item, "docstring", None), MAX_DOCSTRING_CHARS)
        if sig_clipped or doc_clipped:
            truncated = True
        norm_path = item.path.replace("\\", "/")
        rendered_matches.append({
            "qualified_name": item.name,
            "kind": item.kind,
            "path": norm_path,
            "start_line": item.start,
            "end_line": item.end,
            "signature": sig,
            "docstring": doc,
        })

    payload = {
        "query": cleaned_symbol,
        "matches": rendered_matches,
        "ambiguous": ambiguous,
        "truncated": truncated,
    }
    rendered_json = json.dumps(payload, indent=2)

    # Strictly enforce MAX_RESULT_CHARS while preserving valid JSON and setting truncated=True
    if len(rendered_json) > MAX_RESULT_CHARS:
        payload["truncated"] = True
        while rendered_matches and len(json.dumps(payload, indent=2)) > MAX_RESULT_CHARS:
            rendered_matches.pop()
            payload["matches"] = rendered_matches
        rendered_json = json.dumps(payload, indent=2)

    if len(rendered_json) > MAX_RESULT_CHARS and rendered_matches:
        # If a single match still exceeds the limit, aggressively clip its docstring/signature
        first_match = rendered_matches[0]
        max_doc_len = max(50, MAX_RESULT_CHARS - 1000)
        first_match["docstring"] = (first_match.get("docstring") or "")[:max_doc_len]
        payload["matches"] = [first_match]
        payload["truncated"] = True
        rendered_json = json.dumps(payload, indent=2)

    return rendered_json
