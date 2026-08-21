"""Approval-gated shell execution with bounded output and a scrubbed context."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from ._security import get_workspace, resolve_workspace_path, safe_os_error


TIMEOUT_SECONDS = 120
MAX_OUTPUT_CHARS = 10_000
MAX_CAPTURE_BYTES = 10_000
MAX_DURABLE_CAPTURE_BYTES = 2_000_000
MAX_COMMAND_CHARS = 32_768

REQUIRES_APPROVAL = True

# Shell children receive only operational values needed to locate executables,
# temporary storage, and the user's home.  API keys, auth tokens, cookies,
# dotenv configuration, Python injection variables, and application secrets are
# absent by construction rather than relying on an incomplete deny-list.
_ENV_ALLOWLIST = {
    "path", "pathext", "systemroot", "windir", "comspec",
    "temp", "tmp", "tmpdir",
    "home", "userprofile", "homedrive", "homepath",
    "lang", "language", "lc_all", "lc_ctype", "term", "colorterm",
    "os", "processor_architecture", "number_of_processors",
}


SCHEMA = {
    "type": "function",
    "function": {
        "name": "run_bash",
        "description": (
            "Run an approval-gated platform shell command in the active workspace "
            "(cmd.exe on Windows, /bin/sh on POSIX; despite the legacy tool name) and "
            "return its stdout, stderr, and exit code. Secret environment "
            "variables are not inherited."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_COMMAND_CHARS,
                    "description": "The shell command to run.",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}


def _is_safe(command: str) -> bool:
    """Shell text is never safe enough to bypass the human permission gate.

    Even commands marketed as read-only can execute code (test discovery and
    Python), dump secrets (``env``), invoke pager hooks (git), or read arbitrary
    file paths.  Dedicated file tools provide the genuinely safe read surface.
    """

    return False


def requires_approval(args: dict) -> bool:
    return True


def _scrubbed_environment(source: dict[str, str] | None = None) -> dict[str, str]:
    source = os.environ if source is None else source
    return {key: value for key, value in source.items() if key.casefold() in _ENV_ALLOWLIST}


def _execution_environment() -> dict[str, str]:
    """Expose the agent's selected runtime without inheriting secret state."""

    environment = _scrubbed_environment()
    # Verification must not silently mutate an exact-scope workspace with
    # interpreter caches.  This is a fixed harness value, never inherited from
    # the caller, so it cannot be used as a Python startup injection vector.
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    executable_directory = str(Path(sys.executable).resolve().parent)
    existing_path = next(
        (
            value
            for key, value in environment.items()
            if key.casefold() == "path"
        ),
        "",
    )
    environment["PATH"] = (
        executable_directory
        if not existing_path
        else executable_directory + os.pathsep + existing_path
    )
    return environment


def _normalize_python_entrypoint(command: str) -> str:
    """Keep Python verifier commands isolated and free of cache artifacts."""

    match = re.match(r"^(\s*)pytest(?=\s|$)(.*)$", command, re.IGNORECASE | re.DOTALL)
    if match is not None:
        executable = str(Path(sys.executable).resolve()).replace('"', r'\"')
        command = f'{match.group(1)}"{executable}" -m pytest{match.group(2)}'
    if (
        re.match(
            r'^\s*(?:"[^"]+"|[^\s&|<>]+)\s+-m\s+pytest(?=\s|$)',
            command,
            re.IGNORECASE,
        )
        and not re.search(r"[&|<>]", command)
        and not re.search(r"(?:^|\s)-p\s+no:cacheprovider(?:\s|$)", command)
    ):
        command = command.rstrip() + " -p no:cacheprovider"
    return command


def _normalize_platform_command(command: str) -> str:
    """Translate one common POSIX directory idiom without creating ``-p``.

    ``cmd.exe`` treats ``mkdir -p tests`` as two directory operands and leaves
    an unintended directory literally named ``-p``.  Restrict the translation
    to a single, unchained relative operand; more complex shell text remains
    approval-gated and unchanged.
    """

    if os.name != "nt":
        return command
    match = re.fullmatch(
        r'\s*mkdir\s+-p\s+("[^"]+"|[A-Za-z0-9_.\\/-]+)\s*',
        command,
        re.IGNORECASE,
    )
    if match is None:
        return command
    target = match.group(1).strip()
    if not target or target in {".", ".."}:
        return command
    return f"if not exist {target} mkdir {target}"


@dataclass
class _Capture:
    limit: int = MAX_CAPTURE_BYTES
    data: bytearray = field(default_factory=bytearray)
    truncated: bool = False


def _drain(stream: BinaryIO, capture: _Capture) -> None:
    try:
        while True:
            chunk = stream.read(8_192)
            if not chunk:
                return
            remaining = capture.limit - len(capture.data)
            if remaining > 0:
                capture.data.extend(chunk[:remaining])
            if len(chunk) > remaining:
                capture.truncated = True
    except (OSError, ValueError):
        return
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _terminate(process: subprocess.Popen[bytes]) -> None:
    try:
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            # CREATE_NEW_PROCESS_GROUP alone does not make Popen.kill terminate
            # grandchildren. taskkill /T closes the full approved command tree.
            terminated = subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=_scrubbed_environment(),
                timeout=5,
                check=False,
            )
            if terminated.returncode != 0:
                process.kill()
    except (OSError, ProcessLookupError, subprocess.TimeoutExpired):
        try:
            process.kill()
        except OSError:
            pass


def _decode(capture: _Capture) -> str:
    return bytes(capture.data).decode("utf-8", errors="replace")


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    marker = f"\n... (truncated at {MAX_OUTPUT_CHARS} characters)"
    if len(marker) >= MAX_OUTPUT_CHARS:
        return marker[:MAX_OUTPUT_CHARS]
    kept = max(0, MAX_OUTPUT_CHARS - len(marker))
    return text[:kept] + marker


def _format_result(returncode: int, stdout: _Capture, stderr: _Capture) -> str:
    parts = [f"exit code: {returncode}"]

    for label, capture in (("stdout", stdout), ("stderr", stderr)):
        text = _decode(capture)
        if not text and not capture.truncated:
            continue
        section = f"{label}:\n{text}"
        if capture.truncated:
            section += "\n... (output truncated)"
        parts.append(section)

    if len(parts) == 1:
        parts.append("(no output)")
    return _truncate("\n".join(parts))


@dataclass(frozen=True, slots=True)
class CommandCapture:
    """Structured result from the same governed process boundary as run_bash."""

    command: str
    exit_code: int | None
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool = False
    truncated: bool = False
    error: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False

    @property
    def raw_output(self) -> str:
        parts = []
        if self.stdout:
            parts.append(f"stdout:\n{self.stdout}")
        if self.stderr:
            parts.append(f"stderr:\n{self.stderr}")
        return "\n".join(parts) or "(no output)"


def capture_with_timeout(
    command: str,
    timeout_seconds: int = TIMEOUT_SECONDS,
    cwd: str = ".",
    *,
    max_capture_bytes: int = MAX_DURABLE_CAPTURE_BYTES,
) -> CommandCapture:
    """Execute one approved command and retain bounded structured output.

    Callers must still pass through the ordinary tool approval policy.  This
    function only centralizes the already-governed subprocess implementation
    so structured tools cannot create a second execution path.
    """

    started = time.monotonic()
    if not isinstance(command, str):
        return CommandCapture("", None, "", "", 0.0, error="command must be a string")
    if not command.strip():
        return CommandCapture(command, None, "", "", 0.0, error="command must not be empty")
    if "\x00" in command:
        return CommandCapture(command, None, "", "", 0.0, error="command must not contain NUL bytes")
    if len(command) > MAX_COMMAND_CHARS:
        return CommandCapture(command, None, "", "", 0.0, error=f"command exceeds the {MAX_COMMAND_CHARS}-character limit")
    if os.name == "nt" and re.search(
        r"(?:^|[\s;&|])<<-?\s*['\"]?[A-Za-z_]", command, re.MULTILINE
    ):
        return CommandCapture(command, None, "", "", 0.0, error="POSIX heredoc syntax is not supported by the Windows command shell")
    command = _normalize_platform_command(_normalize_python_entrypoint(command))
    workspace = get_workspace()
    try:
        working_directory = workspace if str(cwd).strip() in {"", "."} else resolve_workspace_path(cwd, must_exist=True)
        if not working_directory.is_dir():
            raise ValueError("command cwd must be a directory")
    except (OSError, ValueError) as exc:
        detail = safe_os_error(exc) if isinstance(exc, OSError) else str(exc)
        return CommandCapture(command, None, "", "", time.monotonic() - started, error=f"invalid command cwd: {detail}")
    process_options: dict[str, object] = {}
    if os.name == "nt":
        process_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        process_options["start_new_session"] = True
    try:
        process = subprocess.Popen(
            command,
            shell=True,
            cwd=str(working_directory),
            env=_execution_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **process_options,
        )
    except OSError as exc:
        return CommandCapture(command, None, "", "", time.monotonic() - started, error=f"command could not start: {safe_os_error(exc)}")
    assert process.stdout is not None
    assert process.stderr is not None
    limit = max(1_024, min(int(max_capture_bytes), MAX_DURABLE_CAPTURE_BYTES))
    stdout = _Capture(limit=limit)
    stderr = _Capture(limit=limit)
    readers = [
        threading.Thread(target=_drain, args=(process.stdout, stdout), daemon=True),
        threading.Thread(target=_drain, args=(process.stderr, stderr), daemon=True),
    ]
    for reader in readers:
        reader.start()
    timeout_seconds = max(1, min(int(timeout_seconds), 3_600))
    timed_out = False
    try:
        returncode = process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        returncode = None
        _terminate(process)
        try:
            process.wait(timeout=5)
        except (subprocess.TimeoutExpired, OSError):
            pass
    except KeyboardInterrupt:
        _terminate(process)
        raise
    finally:
        for reader in readers:
            reader.join(timeout=2)
    return CommandCapture(
        command=command,
        exit_code=returncode,
        stdout=_decode(stdout),
        stderr=_decode(stderr),
        duration_seconds=max(0.0, time.monotonic() - started),
        timed_out=timed_out,
        truncated=stdout.truncated or stderr.truncated,
        stdout_truncated=stdout.truncated,
        stderr_truncated=stderr.truncated,
    )


def run_with_timeout(command: str, timeout_seconds: int = TIMEOUT_SECONDS, cwd: str = ".") -> str:
    captured = capture_with_timeout(command, timeout_seconds, cwd, max_capture_bytes=MAX_CAPTURE_BYTES)
    if captured.error:
        return f"Error: {captured.error}"
    if captured.timed_out:
        return f"Error: command timed out after {max(1, min(int(timeout_seconds), 3_600))} seconds"
    stdout = _Capture(
        data=bytearray(captured.stdout.encode("utf-8", errors="replace")),
        truncated=captured.stdout_truncated or (captured.truncated and not captured.stderr),
    )
    stderr = _Capture(
        data=bytearray(captured.stderr.encode("utf-8", errors="replace")),
        truncated=captured.stderr_truncated,
    )
    return _format_result(int(captured.exit_code or 0), stdout, stderr)


def run(command: str) -> str:
    return run_with_timeout(command, TIMEOUT_SECONDS)
