"""Model-facing bounded inspection of installed Python package APIs."""

from __future__ import annotations

import json
from pathlib import Path
from threading import RLock

from ..package_inspection import PackageInspectionService
from ._security import MAX_TOOL_OUTPUT_CHARS, get_workspace


REQUIRES_APPROVAL = True
MAX_PACKAGE_CHARS = 200
MAX_SYMBOL_CHARS = 1_000
_LOCK = RLock()
_SERVICES: dict[str, PackageInspectionService] = {}

SCHEMA = {
    "type": "function",
    "function": {
        "name": "inspect_package",
        "description": (
            "Inspect the installed version and Python API of a package in the selected "
            "project environment without internet access or installation. Static metadata, "
            "stubs, and source are preferred; runtime imports occur only in an isolated subprocess."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "package": {
                    "type": "string", "minLength": 1, "maxLength": MAX_PACKAGE_CHARS,
                    "description": "Installed distribution or import name; filesystem paths are rejected.",
                },
                "symbol": {
                    "type": "string", "minLength": 1, "maxLength": MAX_SYMBOL_CHARS,
                    "description": "Optional qualified symbol such as Client.create or parse_obj.",
                },
            },
            "required": ["package"],
            "additionalProperties": False,
        },
    },
}

RESULT_CONTRACT = {
    "format": "json",
    "bounded": True,
    "resolution_order": ["distribution-metadata", "stub", "source", "runtime-subprocess"],
    "environment": "project-local Python interpreter only",
}


def _service(workspace: Path) -> PackageInspectionService:
    key = str(workspace.resolve())
    with _LOCK:
        service = _SERVICES.get(key)
        if service is None:
            service = PackageInspectionService(workspace)
            _SERVICES[key] = service
        return service


def invalidate_cache(workspace: str | Path) -> None:
    key = str(Path(workspace).resolve())
    with _LOCK:
        service = _SERVICES.get(key)
    if service is not None:
        service.invalidate()


def unregister_workspace(workspace: str | Path) -> None:
    with _LOCK:
        _SERVICES.pop(str(Path(workspace).resolve()), None)


def run(package: str, symbol: str | None = None) -> str:
    try:
        payload = _service(get_workspace()).inspect(package, symbol or "")
    except ValueError as exc:
        return f"Error: {exc}"
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if len(rendered) <= MAX_TOOL_OUTPUT_CHARS:
        return rendered
    payload["docstring"] = None
    payload["annotations"] = {}
    payload["truncated"] = True
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    return rendered[:MAX_TOOL_OUTPUT_CHARS]


__all__ = ["RESULT_CONTRACT", "SCHEMA", "invalidate_cache", "run", "unregister_workspace"]
