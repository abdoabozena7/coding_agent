"""Approval-gated pytest execution with compact typed results."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from threading import RLock
from typing import Any, Callable

from ..test_runs import TestFailureV1, TestRunReceiptV1, TestRunStatus
from . import run_bash
from ._security import (
    MAX_PATH_CHARS,
    get_tool_context,
    reject_sensitive_path,
    reject_sensitive_spelling,
    resolve_workspace_path,
)
from ._types import ToolExecutionResult


MIN_TIMEOUT_SECONDS = 1
MAX_TIMEOUT_SECONDS = 600
DEFAULT_TIMEOUT_SECONDS = 120
MAX_FAILURES = 10
MAX_FAILURE_RECORDS = 10
MAX_MESSAGE_CHARS = 1_000
MAX_FRAMES = 4
REQUIRES_APPROVAL = True

_LOCK = RLock()
_RAW_OUTPUT_RECORDERS: dict[str, Callable[..., str]] = {}
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_SUMMARY_RE = re.compile(
    r"(?P<count>\d+)\s+(?P<kind>passed|failed|error|errors|skipped|xfailed|xpassed|deselected|warnings?)\b",
    re.IGNORECASE,
)
_FAILED_NODE_RE = re.compile(r"^(?:FAILED|ERROR)\s+([^\s]+)", re.MULTILINE)
_LOCATION_RE = re.compile(r"(?m)^([^\s:][^:\r\n]*\.py):(\d+)(?::\s|:)")
_FRAME_RE = re.compile(r"(?m)^([^\s:][^:\r\n]*\.py):(\d+):\s+in\s+([^\r\n]+)")

SCHEMA = {
    "type": "function",
    "function": {
        "name": "run_tests",
        "description": (
            "Run pytest through GA3BAD's approval-gated, scrubbed command boundary "
            "and return compact structured test evidence. Arbitrary commands are not accepted."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string", "minLength": 1, "maxLength": MAX_PATH_CHARS,
                    "description": "Optional workspace-relative test file or directory.",
                },
                "node_id": {
                    "type": "string", "minLength": 1, "maxLength": 1_000,
                    "description": "Optional pytest node suffix such as TestClass::test_name, or a complete node ID.",
                },
                "timeout_seconds": {
                    "type": "integer", "minimum": MIN_TIMEOUT_SECONDS,
                    "maximum": MAX_TIMEOUT_SECONDS, "default": DEFAULT_TIMEOUT_SECONDS,
                },
                "max_failures": {
                    "type": "integer", "minimum": 1, "maximum": MAX_FAILURES, "default": 3,
                },
            },
            "additionalProperties": False,
        },
    },
}

RESULT_CONTRACT = {
    "format": "json",
    "type": "TestRunReceiptV1",
    "frameworks": ["pytest"],
    "raw_output": "durable redacted trace reference",
}


def register_raw_output_recorder(workspace: str | Path, recorder: Callable[..., str]) -> None:
    with _LOCK:
        _RAW_OUTPUT_RECORDERS[str(Path(workspace).resolve())] = recorder


def unregister_raw_output_recorder(workspace: str | Path) -> None:
    with _LOCK:
        _RAW_OUTPUT_RECORDERS.pop(str(Path(workspace).resolve()), None)


def _python_executable(workspace: Path) -> Path:
    candidates = (
        workspace / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"),
        workspace / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"),
    )
    return next((item.resolve() for item in candidates if item.is_file()), Path(sys.executable).resolve())


def _quote_argv(argv: list[str]) -> str:
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def _target(workspace: Path, path: str | None, node_id: str | None) -> str | None:
    path_text = str(path or "").strip()
    node_text = str(node_id or "").strip()
    if path_text:
        reject_sensitive_spelling(path_text)
        resolved = resolve_workspace_path(path_text, must_exist=True)
        reject_sensitive_path(resolved)
        relative = resolved.relative_to(workspace).as_posix()
        if node_text:
            if node_text.startswith(("/", "\\")) or re.search(r"[\r\n\x00]", node_text):
                raise ValueError("node_id contains an invalid path or control character")
            suffix = node_text[2:] if node_text.startswith("::") else node_text
            if any(token in suffix for token in ("/", "\\")):
                raise ValueError("node_id must be a node suffix when path is supplied")
            return relative + "::" + suffix
        return relative
    if not node_text:
        return None
    path_part = node_text.split("::", 1)[0]
    if not path_part or re.search(r"[\r\n\x00]", node_text):
        raise ValueError("node_id must contain a valid workspace-relative test path")
    reject_sensitive_spelling(path_part)
    resolved = resolve_workspace_path(path_part, must_exist=True)
    reject_sensitive_path(resolved)
    relative = resolved.relative_to(workspace).as_posix()
    suffix = node_text[len(path_part):]
    return relative + suffix


def _phase(output: str, exit_code: int | None) -> str:
    lowered = output.casefold()
    if "error collecting" in lowered or "interrupted:" in lowered and "collection" in lowered:
        return "collection"
    if "error at setup" in lowered or " setup " in lowered and "errors" in lowered:
        return "setup"
    if "error at teardown" in lowered:
        return "teardown"
    return "call" if exit_code is not None else "execution"


def _parse(capture: run_bash.CommandCapture) -> tuple[dict[str, int], tuple[TestFailureV1, ...], str, str]:
    output = _ANSI_RE.sub("", capture.raw_output).replace("\r\n", "\n")
    counts: dict[str, int] = {}
    for match in _SUMMARY_RE.finditer(output):
        kind = match.group("kind").casefold()
        key = "error" if kind == "errors" else "warning" if kind == "warnings" else kind
        counts[key] = max(counts.get(key, 0), int(match.group("count")))
    phase = _phase(output, capture.exit_code)
    nodes = list(dict.fromkeys(_FAILED_NODE_RE.findall(output)))[:MAX_FAILURE_RECORDS]
    locations = _LOCATION_RE.findall(output)
    frames = tuple(
        {"path": path.replace("\\", "/"), "line": int(line), "function": function[:200]}
        for path, line, function in _FRAME_RE.findall(output)[:MAX_FRAMES]
    )
    message_lines = [
        line.strip()[2:].strip()
        for line in output.splitlines()
        if line.lstrip().startswith("E ") and line.strip()[2:].strip()
    ]
    failures: list[TestFailureV1] = []
    for index, node in enumerate(nodes or ([""] if capture.exit_code not in {0, None} else [])):
        location = locations[min(index, len(locations) - 1)] if locations else ("", "")
        failures.append(TestFailureV1(
            node_id=node,
            phase=phase,
            path=location[0].replace("\\", "/") if location[0] else "",
            line=int(location[1]) if location[1] else None,
            message=(message_lines[min(index, len(message_lines) - 1)] if message_lines else "")[:MAX_MESSAGE_CHARS],
            frames=frames,
        ))
    parser_error = ""
    if not capture.timed_out and not capture.error and capture.exit_code is not None and not counts:
        parser_error = "pytest result summary could not be parsed"
    return counts, tuple(failures), phase, parser_error


def run(
    path: str | None = None,
    node_id: str | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    max_failures: int = 3,
) -> ToolExecutionResult:
    context = get_tool_context()
    try:
        target = _target(context.workspace, path, node_id)
    except (OSError, ValueError) as exc:
        return ToolExecutionResult(False, f"Error: invalid test target: {exc}", error_code="security")
    argv = [
        str(_python_executable(context.workspace)), "-m", "pytest", "-q", "--tb=short",
        "-r", "a", f"--maxfail={int(max_failures)}", "-p", "no:cacheprovider",
    ]
    if target:
        argv.append(target)
    command = _quote_argv(argv)
    capture = run_bash.capture_with_timeout(command, int(timeout_seconds), ".")
    counts, failures, phase, parser_error = _parse(capture)
    if capture.timed_out:
        status = TestRunStatus.TIMED_OUT
    elif capture.error:
        status = TestRunStatus.ERROR
    elif parser_error:
        status = TestRunStatus.PARSER_ERROR
    elif capture.exit_code == 0:
        status = TestRunStatus.PASSED
    elif phase == "call" and counts.get("failed", 0):
        status = TestRunStatus.FAILED
    else:
        status = TestRunStatus.ERROR
    raw_reference = ""
    with _LOCK:
        recorder = _RAW_OUTPUT_RECORDERS.get(str(context.workspace))
    provisional = TestRunReceiptV1(
        framework="pytest", normalized_command=command, status=status,
        exit_code=capture.exit_code, counts=counts, phase=phase, failures=failures,
        duration_seconds=capture.duration_seconds, timed_out=capture.timed_out,
        truncated=capture.truncated, parser_error=capture.error or parser_error,
    )
    if recorder is not None:
        try:
            raw_reference = str(recorder(provisional.to_dict(), capture.raw_output))
        except Exception:
            raw_reference = ""
    receipt = TestRunReceiptV1(
        framework=provisional.framework, normalized_command=command, status=status,
        exit_code=capture.exit_code, counts=counts, phase=phase, failures=failures,
        duration_seconds=capture.duration_seconds, timed_out=capture.timed_out,
        truncated=capture.truncated, raw_output_reference=raw_reference,
        parser_error=capture.error or parser_error,
    )
    payload = receipt.to_dict()
    return ToolExecutionResult(
        receipt.passed,
        json.dumps(payload, ensure_ascii=False, indent=2),
        data={"test_run_receipt": payload},
        error_code=None if receipt.passed else status.value,
    )


__all__ = [
    "RESULT_CONTRACT", "SCHEMA", "register_raw_output_recorder", "run",
    "unregister_raw_output_recorder",
]
