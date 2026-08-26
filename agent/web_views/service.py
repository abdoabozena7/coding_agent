"""Adapter from HTTP views to GA3BAD's real runtime and state store."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, RLock, Thread
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import urlsplit

from ..models import (
    DelegationStatus,
    GoalStatus,
    Plan,
    PlanStatus,
    QueuedPromptStatus,
    RoleProfile,
    TaskStatus,
    validate_task_dag,
)
from ..model_catalog import ExecutionClass, ModelCatalog
from ..quality import ChangeSetStatus
from ..sandbox import AccessLevel, DockerSandbox, PermissionAdapter
from ..store import NotFoundError, StalePlanError
from ..ultra_models import AgentRunStatus, WorkNodeStatus
from ..version_control import GitProtectionManager, VersionControlError
from ..workflow import is_unambiguous_plan_approval
from ..advanced_tracing import AdvancedTraceProjection
from ..workspace_registry import list_recent_workspaces, record_workspace
from .schemas import (
    PlanDocumentPayload,
    PlanPayload,
    ReviewSubmissionPayload,
    WorkspaceActionRequest,
    WorkspaceActionReceipt,
    WorkspaceContextPayload,
    ProjectSelectionRequest,
    HistorySnapshotPayload,
    ThreadSnapshotPayload,
)


REVIEWABLE_CHANGE_SET_STATES = {
    ChangeSetStatus.OPEN,
    ChangeSetStatus.CLOSED,
    ChangeSetStatus.REVIEWING,
    ChangeSetStatus.BLOCKED,
}


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _role_name(role: Any) -> str:
    return str(getattr(role, "name", "") or "coder")


def _public_interaction_mode(value: Any) -> str:
    normalized = str(getattr(value, "value", value) or "").strip().casefold()
    return "ultra-plan" if normalized in {"plan", "ultra-plan", "ultra_plan"} else "execution"


_INTERNAL_REPAIR_SUFFIX = re.compile(
    r"\s*Accepted repair requirements:\s*"
    r"ULTRA foundation/phase\s+.+?failed after three targeted typed-return repairs:.*$",
    re.IGNORECASE | re.DOTALL,
)


_APP_ROOT = Path(__file__).resolve().parents[2]


def _projects_root() -> Path:
    configured = str(os.getenv("AGENT_PROJECTS_DIR") or "").strip()
    return Path(configured).expanduser() if configured else _APP_ROOT / "projects"


def _resolve_project(path: str | os.PathLike[str], *, create: bool = False) -> Path:
    candidate = Path(path).expanduser()
    if create:
        candidate.mkdir(parents=True, exist_ok=True)
    resolved = candidate.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError("selected project is not a directory")
    return resolved


def _next_project_name(root: Path) -> str:
    used: set[int] = set()
    for item in root.iterdir() if root.is_dir() else ():
        match = re.fullmatch(r"project-(\d+)", item.name, flags=re.IGNORECASE)
        if match and item.is_dir():
            used.add(int(match.group(1)))
    index = 1
    while index in used:
        index += 1
    return f"project-{index:03d}"


def _choose_existing_folder(initial: Path) -> Path | None:
    """Use the native local folder picker when the Web view is running on Windows."""

    dialog_root = None
    try:
        import tkinter as tk
        from tkinter import filedialog

        dialog_root = tk.Tk()
        dialog_root.withdraw()
        try:
            dialog_root.attributes("-topmost", True)
        except tk.TclError:
            pass
        dialog_root.update_idletasks()
        selected = filedialog.askdirectory(
            parent=dialog_root,
            title="Choose an existing project folder",
            initialdir=str(initial),
            mustexist=True,
        )
        return Path(selected) if selected else None
    except Exception:
        return None
    finally:
        if dialog_root is not None:
            try:
                dialog_root.destroy()
            except Exception:
                pass


def _owner_url(workspace: Path) -> str | None:
    """Return an existing local Web URL for a project, if one is alive."""

    owners = workspace / ".coding-agent"
    if not owners.is_dir():
        return None
    for path in owners.glob("*.owner.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            port = int(payload.get("web_port") or 0)
            token = str(payload.get("web_token") or "").strip()
            session_id = str(payload.get("session_id") or "").strip()
            pid = int(payload.get("pid") or 0)
            if not (1 <= port <= 65535 and token and session_id):
                continue
            if pid:
                try:
                    os.kill(pid, 0)
                except OSError:
                    continue
            from urllib.parse import quote

            return (
                f"http://127.0.0.1:{port}/sessions/{quote(session_id, safe='')}"
                f"/chat?token={quote(token, safe='')}"
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    return None


def _public_task_description(value: Any) -> str:
    """Keep transport/schema recovery diagnostics out of approval copy."""

    text = str(value or "").strip()
    return _INTERNAL_REPAIR_SUFFIX.sub("", text).strip()


def _public_workflow_reason(
    value: Any,
    *,
    failure_kind: str = "",
    local: bool = False,
) -> str:
    """Translate harness/provider diagnostics into stable operator copy.

    Internal contract names are useful in logs, but they are not actionable in
    the workspace.  Keep the durable error untouched in the store and expose
    one short recovery explanation to every Web projection instead.
    """

    text = str(value or "").strip()
    lower = text.casefold()
    kind = str(failure_kind or "").casefold()
    if (
        "submit_semantic_route" in lower
        or "submit_semantic_turn" in lower
        or "must be called exactly once" in lower
        or "only allowed call is" in lower
        or "semantic routing is saved but could not be validated" in lower
    ):
        return (
            "The model's routing response could not be validated. "
            "The saved request is ready for a targeted retry."
        )
    if kind in {"contract", "schema", "semantic"}:
        return (
            "The model response needs a small repair before the workflow can continue. "
            "The saved request is ready for a targeted retry."
        )
    if any(
        marker in lower
        for marker in (
            "http 429",
            "usage limit",
            "session limit",
            "quota exhausted",
            "quota exceeded",
            "rate limit",
            "too many requests",
        )
    ):
        return (
            "The provider limit was reached. The exact checkpoint is saved and "
            "will retry automatically after backoff."
        )
    if not text:
        if kind == "quota":
            return "The provider limit was reached. The saved request is ready to retry or switch models."
        if kind == "rate_limit":
            return "The provider asked us to wait. The saved request is ready to retry later."
        if kind == "transport" and local:
            return "The local model runner is unavailable. The saved request is preserved."
        return "The saved request is ready for recovery."
    return text


def _public_agent_problem(value: Any) -> dict[str, str]:
    """Translate one specialist failure into useful, non-harness copy."""

    text = " ".join(str(value or "").split())
    lower = text.casefold()
    if not text:
        return {
            "summary": "This attempt stopped without a result.",
            "detail": "The branch can be retried from its saved checkpoint.",
        }
    if "file path is required" in lower or "workspace root" in lower:
        return {
            "summary": "The agent tried to read the project folder as a file.",
            "detail": "The harness now converts that request to a safe folder listing before retrying.",
        }
    if "path does not exist" in lower:
        path = text.split(":", 1)[-1].strip()
        return {
            "summary": f"A requested file was not available yet: {path}",
            "detail": "This usually means another branch had not created it yet. A later attempt may recover automatically.",
        }
    if "unused token" in lower or "empty provider" in lower:
        return {
            "summary": "The model returned no usable specialist result.",
            "detail": "The saved task is retried with a smaller typed response packet.",
        }
    if "must be boolean" in lower or "structured" in lower or "typed-return" in lower:
        return {
            "summary": "The model result did not match the required response format.",
            "detail": "The harness keeps the task and requests a targeted format repair.",
        }
    if "governed mutation" in lower or "without" in lower and "mutation" in lower:
        return {
            "summary": "The agent described a change without applying it through an approved tool.",
            "detail": "No untracked change was accepted; the implementation step can retry safely.",
        }
    if "nonetype" in lower or "int() argument" in lower:
        return {
            "summary": "The test receipt contained a missing exit code.",
            "detail": "The harness now records an unknown exit code instead of crashing the branch.",
        }
    return {
        "summary": _public_workflow_reason(text),
        "detail": "The original diagnostic remains available in Advanced Tracing.",
    }


def _public_provider_recovery(
    value: Any,
    *,
    failure_kind: str = "",
    local: bool = False,
) -> dict[str, Any]:
    """Project provider recovery metadata without leaking internal errors."""

    if not isinstance(value, Mapping):
        return {}
    result = dict(value)
    if result.get("last_error") and not result.get("error"):
        result["error"] = _public_workflow_reason(
            result.get("last_error"),
            failure_kind=str(result.get("failure_kind") or failure_kind),
            local=local,
        )
    result.pop("last_error", None)
    if result.get("error"):
        result["error"] = _public_workflow_reason(
            result.get("error"),
            failure_kind=str(result.get("failure_kind") or failure_kind),
            local=local,
        )
    elif failure_kind:
        result["error"] = _public_workflow_reason(
            "",
            failure_kind=failure_kind,
            local=local,
        )
    return result


def _task_snapshot(task: Any) -> dict[str, Any]:
    metadata = dict(getattr(task, "metadata", {}) or {})
    retry = dict(metadata.get("retry_policy") or {})
    return {
        "id": task.id,
        "title": task.title,
        "description": _public_task_description(task.description),
        "status": task.status.value,
        "parent_id": task.parent_id,
        "dependencies": list(task.depends_on),
        "agent_role": _role_name(task.role),
        "inputs": list(metadata.get("inputs") or ()),
        "outputs": list(metadata.get("outputs") or ()),
        "expected_files": list(metadata.get("expected_files") or ()),
        "acceptance_criteria": list(task.acceptance_criteria),
        "requirement_refs": list(metadata.get("requirement_refs") or ()),
        "tests": list(task.verification),
        "risk_level": task.risk,
        "required_tools": list(metadata.get("required_tools") or ()),
        "memory_dependencies": list(metadata.get("memory_dependencies") or ()),
        "retry_policy": {
            "max_retries": int(retry.get("max_retries", 2)),
            "backoff_seconds": float(retry.get("backoff_seconds", 0)),
        },
        "approval_gate": bool(metadata.get("approval_gate", False)),
        "constraints": list(metadata.get("constraints") or ()),
        "parallel": bool(metadata.get("parallel", False)),
        "paused": bool(metadata.get("paused", False)),
        "disabled": bool(metadata.get("disabled", False)),
        "comments": list(metadata.get("comments") or ()),
    }


def _diff_files(diff: str, declared_paths: Iterable[str]) -> list[dict[str, Any]]:
    """Parse a unified diff into immutable file and hunk snapshots."""

    declared = list(dict.fromkeys(str(path) for path in declared_paths))
    sections = re.split(r"(?m)(?=^diff --git )", str(diff or ""))
    files: list[dict[str, Any]] = []
    for section in sections:
        if not section.strip():
            continue
        header = re.search(r"(?m)^diff --git a/(.*?) b/(.*?)$", section)
        old_path = header.group(1) if header else ""
        new_path = header.group(2) if header else ""
        path = new_path or old_path
        if not path:
            plus = re.search(r"(?m)^\+\+\+ (?:b/)?(.+)$", section)
            minus = re.search(r"(?m)^--- (?:a/)?(.+)$", section)
            path = (plus.group(1) if plus and plus.group(1) != "/dev/null" else "") or (
                minus.group(1) if minus and minus.group(1) != "/dev/null" else ""
            )
        if not path:
            continue
        hunks: list[dict[str, Any]] = []
        matches = list(re.finditer(r"(?m)^@@ ([^\n]+) @@[^\n]*$", section))
        for index, match in enumerate(matches, 1):
            end = matches[index].start() if index < len(matches) else len(section)
            content = section[match.start():end].rstrip()
            hunk_id = f"{path}:h{index}"
            line_number = 0
            old_match = re.search(r"-(\d+)", match.group(1))
            if old_match:
                line_number = int(old_match.group(1))
            lines = []
            current_line = line_number
            for raw in content.splitlines()[1:]:
                kind = "context"
                if raw.startswith("+") and not raw.startswith("+++"):
                    kind = "added"
                elif raw.startswith("-") and not raw.startswith("---"):
                    kind = "deleted"
                lines.append({"number": max(1, current_line), "kind": kind, "text": raw})
                if kind != "added":
                    current_line += 1
            hunks.append(
                {
                    "id": hunk_id,
                    "header": "@@ " + match.group(1) + " @@",
                    "content": content,
                    "lines": lines,
                }
            )
        additions = sum(1 for line in section.splitlines() if line.startswith("+") and not line.startswith("+++"))
        deletions = sum(1 for line in section.splitlines() if line.startswith("-") and not line.startswith("---"))
        status = "modified"
        if "--- /dev/null" in section:
            status = "added"
        elif "+++ /dev/null" in section:
            status = "deleted"
        files.append(
            {
                "path": path,
                "status": status,
                "additions": additions,
                "deletions": deletions,
                "diff": section.rstrip(),
                "hunks": hunks,
            }
        )
    seen = {item["path"] for item in files}
    for path in declared:
        if path not in seen:
            files.append(
                {
                    "path": path,
                    "status": "modified",
                    "additions": 0,
                    "deletions": 0,
                    "diff": "",
                    "hunks": [],
                    "patch_available": False,
                }
            )
    return files


class CoreWebAdapter:
    """One narrow, auditable boundary between browser actions and the core."""

    def __init__(
        self,
        runtime: Any,
        *,
        on_execution_requested: Callable[[], bool] | None = None,
    ) -> None:
        self.runtime = runtime
        self.store = runtime.store
        self.events = runtime.events
        self.session_id = runtime.session_id
        self._lock = RLock()
        self._chat_turn_lock = Lock()
        self._requested_view = "plan"
        self._on_execution_requested = on_execution_requested
        self._project_launches: dict[str, dict[str, Any]] = {}
        self._project_chat_cache: dict[
            str,
            tuple[tuple[int, int, int, int], float, tuple[dict[str, Any], ...]],
        ] = {}

    def project_options_snapshot(self) -> dict[str, Any]:
        """Return real project choices for the first deterministic setup step."""

        current = _resolve_project(self.runtime.workspace)
        entries: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in list_recent_workspaces(limit=None):
            if not item.get("available"):
                continue
            try:
                path = _resolve_project(str(item.get("path") or ""))
            except (OSError, RuntimeError, ValueError):
                continue
            key = os.path.normcase(str(path))
            if key in seen:
                continue
            seen.add(key)
            entries.append({
                "id": str(path),
                "name": str(item.get("name") or path.name),
                "path": str(path),
                "current": path == current,
                "last_opened": float(item.get("last_opened") or 0),
            })
        if os.path.normcase(str(current)) not in seen:
            entries.insert(0, {
                "id": str(current),
                "name": current.name,
                "path": str(current),
                "current": True,
                "last_opened": 0,
            })
        return {
            "current": {
                "id": str(current),
                "name": current.name,
                "path": str(current),
            },
            "projects_root": str(_projects_root()),
            "recent": entries,
        }

    def _set_project_launch(self, launch_id: str, **values: Any) -> dict[str, Any]:
        with self._lock:
            launch = self._project_launches.setdefault(launch_id, {})
            launch.update(values)
            return dict(launch)

    def project_launch_snapshot(self, launch_id: str) -> dict[str, Any]:
        with self._lock:
            launch = dict(self._project_launches.get(str(launch_id)) or {})
        if not launch:
            raise NotFoundError("project launch was not found")
        return launch

    def _watch_project_launch(self, launch_id: str, workspace: Path, started_at: float) -> None:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            url = _owner_url(workspace)
            if url:
                self._set_project_launch(
                    launch_id,
                    status="ready",
                    url=url,
                    project={"id": str(workspace), "name": workspace.name, "path": str(workspace)},
                )
                return
            time.sleep(0.25)
        self._set_project_launch(
            launch_id,
            status="error",
            error="The project runtime did not become ready. Try opening it again.",
        )

    def _open_project_runtime(self, workspace: Path) -> dict[str, Any]:
        current = _resolve_project(self.runtime.workspace)
        if workspace == current:
            return {
                "status": "selected",
                "current": True,
                "project": {"id": str(workspace), "name": workspace.name, "path": str(workspace)},
            }
        existing = _owner_url(workspace)
        if existing:
            return {
                "status": "ready",
                "url": existing,
                "project": {"id": str(workspace), "name": workspace.name, "path": str(workspace)},
            }
        provider = str(getattr(self.runtime, "provider_name", "") or "").strip().casefold()
        model = str(getattr(self.runtime, "model_name", "") or "").strip()
        command = [
            sys.executable,
            "-m",
            "agent",
            "--workspace",
            str(workspace),
            "--new-session",
            "--model",
            model,
            "--permissions",
            AccessLevel.NORMAL.value,
            "--mode",
            "execution",
            "--web-only",
            "--command",
            "/chat",
        ]
        if provider in {"openai", "gemini", "ollama"}:
            command[command.index("--model"):command.index("--model")] = ["--provider", provider]
        env = os.environ.copy()
        env["GA3BAD_PLAIN_UI"] = "1"
        env["GA3BAD_TERMINAL_ONLY"] = "0"
        flags = 0
        if os.name == "nt":
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
        try:
            subprocess.Popen(
                command,
                cwd=str(_APP_ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
                close_fds=os.name != "nt",
            )
        except OSError as exc:
            raise ValueError(f"could not open the selected project: {exc}") from exc
        launch_id = uuid.uuid4().hex
        self._set_project_launch(
            launch_id,
            status="opening",
            project={"id": str(workspace), "name": workspace.name, "path": str(workspace)},
        )
        Thread(
            target=self._watch_project_launch,
            args=(launch_id, workspace, time.monotonic()),
            name=f"project-launch-{launch_id[:8]}",
            daemon=True,
        ).start()
        return {"status": "opening", "launch_id": launch_id, "project": {"id": str(workspace), "name": workspace.name, "path": str(workspace)}}

    def select_project(self, request: ProjectSelectionRequest) -> dict[str, Any]:
        """Resolve Recent/New/Picker into an actual project runtime."""

        if request.source == "recent":
            if not request.path:
                raise ValueError("choose a recent project")
            workspace = _resolve_project(request.path)
        elif request.source == "new":
            root = _resolve_project(_projects_root(), create=True)
            workspace = _resolve_project(root / _next_project_name(root), create=True)
        else:
            root = _resolve_project(_projects_root(), create=True)
            selected = _choose_existing_folder(root)
            if selected is None:
                return {"status": "cancelled"}
            workspace = _resolve_project(selected)
        try:
            record_workspace(workspace)
        except (OSError, RuntimeError, ValueError):
            pass
        return self._open_project_runtime(workspace)

    def _goal(self) -> Any:
        goal = self.runtime.active_goal() or self.store.get_latest_goal(self.session_id)
        if goal is None:
            raise NotFoundError("this session does not have a plan yet")
        return goal

    def _advanced_trace(
        self,
        *,
        goal_id: str | None = None,
        run_id: str | None = None,
    ) -> AdvancedTraceProjection:
        return AdvancedTraceProjection(self, goal_id=goal_id, run_id=run_id)

    def _workspace_goal(self) -> Any | None:
        """Return completed history unless Plan explicitly starts a new request."""

        active = self.runtime.active_goal()
        if active is not None:
            return active
        # A route-neutral request is durable before its Goal row exists.  Do
        # not let the preceding terminal Goal leak its plan, workers, controls,
        # or status into that new request's preparation window.
        try:
            session = self.store.get_workflow_session(self.session_id)
            pending = dict((session.get("state") or {}).get("pending_semantic_turn") or {})
        except Exception:
            pending = {}
        if pending and str(pending.get("status") or "").casefold() != "completed":
            return None
        latest = self.store.get_latest_goal(self.session_id)
        if (
            latest is not None
            and latest.status in {GoalStatus.COMPLETED, GoalStatus.CANCELLED}
            and self.runtime.interaction_mode.value == "plan"
        ):
            return None
        return latest

    def _session_goal(self, goal_id: str) -> Any:
        """Resolve a goal only when it belongs to this authenticated session."""
        goal = self.store.get_goal(str(goal_id))
        if self.store.goal_session_id(goal.id) != self.session_id:
            # Do not reveal whether another session's goal exists.
            raise NotFoundError("goal not found in this session")
        return goal

    @staticmethod
    def _can_manage_queue(goal: Any) -> bool:
        return goal.status in {
            GoalStatus.RUNNING,
            GoalStatus.VERIFYING,
            GoalStatus.REVIEWING,
            GoalStatus.PAUSED,
            GoalStatus.RECOVERING,
            GoalStatus.BLOCKED,
            GoalStatus.COMPLETED,
        }

    def _pending_question(self) -> dict[str, Any] | None:
        """Project the current user question without exposing model internals."""
        sources = (
            ("intake", "intake_questions"),
            ("plan", "plan_questions"),
            ("ultra", "ultra_questions"),
        )
        for source, method_name in sources:
            getter = getattr(self.runtime, method_name, None)
            if not callable(getter):
                continue
            try:
                questions = getter()
            except Exception:
                continue
            for raw in questions or ():
                if not isinstance(raw, Mapping):
                    continue
                answer = str(raw.get("answer") or "").strip()
                if answer:
                    continue
                question_id = str(raw.get("id") or raw.get("question_id") or "").strip()
                question = str(raw.get("question") or raw.get("prompt") or "").strip()
                if not question_id or not question:
                    continue
                options = []
                for option in raw.get("options") or ():
                    if isinstance(option, Mapping):
                        options.append({
                            "label": str(option.get("label") or option.get("value") or "")[:240],
                            "value": str(option.get("value") or option.get("label") or "")[:240],
                        })
                return {
                    "source": source,
                    "id": question_id,
                    "question": question[:2_000],
                    "options": options[:6],
                    "allow_freeform": bool(raw.get("allow_freeform", True)),
                }
        return None

    def request_view(self, view_name: str) -> None:
        if view_name == "chat":
            view_name = "thread"
        if view_name == "live":
            view_name = "agents"
        if view_name in {"execution", "tree"}:
            view_name = "agents"
        elif view_name == "diff":
            view_name = "review"
        if view_name not in {"plan", "review", "agents", "history", "thread"}:
            raise ValueError(f"unknown workspace view: {view_name}")
        with self._lock:
            self._requested_view = view_name

    def vision_capability_snapshot(self) -> dict[str, Any]:
        return dict(self.runtime.selected_model_vision_capability())

    def _persist_chat_attachments(
        self,
        attachments: Iterable[Any],
    ) -> tuple[dict[str, Any], ...]:
        submitted = tuple(attachments)
        if not submitted:
            return ()
        capability = self.vision_capability_snapshot()
        if not bool(capability.get("supported")):
            raise ValueError(
                "Image input is unavailable for the selected model: "
                + str(capability.get("reason") or "vision probe did not pass")
            )
        mime_extensions = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/webp": ".webp",
            "image/gif": ".gif",
        }
        attachment_root = (
            self.runtime.workspace
            / ".coding-agent"
            / "chat-attachments"
            / hashlib.sha256(self.session_id.encode("utf-8")).hexdigest()[:16]
        )
        attachment_root.mkdir(parents=True, exist_ok=True)
        stored: list[dict[str, Any]] = []
        for raw in submitted:
            item = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
            mime_type = str(item.get("mime_type") or "")
            if mime_type not in mime_extensions:
                raise ValueError(f"Unsupported image type: {mime_type or 'unknown'}")
            try:
                payload = base64.b64decode(
                    str(item.get("data_base64") or ""),
                    validate=True,
                )
            except (binascii.Error, ValueError) as exc:
                raise ValueError("Image attachment is not valid base64 data.") from exc
            if not payload or len(payload) > 20 * 1024 * 1024:
                raise ValueError("Each image must be between 1 byte and 20 MB.")
            signature_valid = {
                "image/png": payload.startswith(b"\x89PNG\r\n\x1a\n"),
                "image/jpeg": payload.startswith(b"\xff\xd8\xff"),
                "image/gif": payload.startswith((b"GIF87a", b"GIF89a")),
                "image/webp": (
                    len(payload) >= 12
                    and payload.startswith(b"RIFF")
                    and payload[8:12] == b"WEBP"
                ),
            }[mime_type]
            if not signature_valid:
                raise ValueError(
                    f"{Path(str(item.get('filename') or 'image')).name} does not match {mime_type}."
                )
            digest = hashlib.sha256(payload).hexdigest()
            relative = (
                Path(".coding-agent")
                / "chat-attachments"
                / hashlib.sha256(self.session_id.encode("utf-8")).hexdigest()[:16]
                / f"{digest}{mime_extensions[mime_type]}"
            ).as_posix()
            target = (self.runtime.workspace / relative).resolve(strict=False)
            if not target.is_relative_to(self.runtime.workspace):
                raise ValueError("Attachment storage escaped the workspace.")
            if not target.exists():
                target.write_bytes(payload)
            row = self.store.save_chat_attachment(
                attachment_id=f"chat-image-{uuid.uuid4().hex}",
                session_id=self.session_id,
                filename=Path(str(item.get("filename") or target.name)).name,
                mime_type=mime_type,
                byte_size=len(payload),
                sha256=digest,
                storage_path=relative,
                model_fingerprint=str(capability.get("model_fingerprint") or ""),
            )
            stored.append(row)
        return tuple(stored)

    def submit_chat_message(
        self,
        text: str,
        attachments: Iterable[Any] = (),
    ) -> dict[str, Any]:
        """Accept one Web message through the route-neutral runtime path."""

        display_value = str(text or "").strip()
        stored_attachments = self._persist_chat_attachments(attachments)
        if not display_value and not stored_attachments:
            raise ValueError("Write a message before sending it.")
        attachment_manifest = [
            {
                "id": str(item["id"]),
                "filename": str(item["filename"]),
                "mime_type": str(item["mime_type"]),
                "byte_size": int(item["byte_size"]),
                "sha256": str(item["sha256"]),
                "path": str(item["storage_path"]),
            }
            for item in stored_attachments
        ]
        value = display_value
        if attachment_manifest:
            value = (
                (display_value + "\n\n" if display_value else "")
                + "USER IMAGE ATTACHMENTS (selected-model vision probe passed):\n"
                + "\n".join(
                    f"- {item['path']} ({item['mime_type']}, sha256={item['sha256']})"
                    for item in attachment_manifest
                )
                + "\nInspect these exact images with inspect_images before making visual claims."
            )
        chat_message = {
            "role": "user",
            "content": display_value or f"Attached {len(attachment_manifest)} image(s).",
            "attachments": attachment_manifest,
        }
        attachment_ids = tuple(item["id"] for item in attachment_manifest)

        def consume_accepted_attachments() -> None:
            self.store.consume_chat_attachments(self.session_id, attachment_ids)

        if not self._chat_turn_lock.acquire(blocking=False):
            raise ValueError("A message is already being handled. Wait for the current turn to finish.")
        try:
            question = self._pending_question()
            if question is not None:
                self.store.append_chat_message(
                    self.session_id,
                    chat_message,
                )
                source = str(question.get("source") or "plan")
                question_id = str(question.get("id") or "")
                if source == "intake":
                    result = self.runtime.answer_intake_question(question_id, value)
                elif source == "ultra":
                    result = self.runtime.answer_ultra_question(question_id, value)
                else:
                    result = self.runtime.answer_plan_question(question_id, value)
                consume_accepted_attachments()
                return {
                    "accepted": True,
                    "kind": "answer",
                    "status": str(getattr(result, "status", "answered")),
                    "message": str(getattr(result, "message", "Answer saved.")),
                }

            goal = self.runtime.active_goal()
            if goal is not None:
                self.store.append_chat_message(
                    self.session_id,
                    chat_message,
                )
                plan = self.runtime.latest_plan()
                if (
                    goal.status is GoalStatus.AWAITING_PLAN_APPROVAL
                    and plan is not None
                    and plan.status is PlanStatus.PENDING_APPROVAL
                    and is_unambiguous_plan_approval(value)
                ):
                    approved = self.approve_plan(plan.revision)
                    consume_accepted_attachments()
                    return {
                        "accepted": True,
                        "kind": "approve_plan",
                        "status": approved.get("goal_status", "running"),
                        "message": f"Plan r{plan.revision} approved. Work is starting.",
                    }
                was_paused = goal.status is GoalStatus.PAUSED
                resume_requested = self.runtime._guidance_requests_resume(value)
                evidence = self.runtime.add_guidance(value)
                current_goal = self.runtime.active_goal()
                consume_accepted_attachments()
                self.events.publish(
                    "guidance.received.local_web",
                    "Guidance was added from Chat.",
                    session_id=self.session_id,
                    goal_id=goal.id,
                    evidence_id=getattr(evidence, "id", ""),
                    source="local_web",
                    actor="user",
                )
                return {
                    "accepted": True,
                    "kind": "resume" if was_paused and resume_requested else "guidance",
                    "status": (
                        current_goal.status.value
                        if current_goal is not None
                        else goal.status.value
                    ),
                    "message": (
                        "Saved checkpoint resumed without restarting completed work."
                        if was_paused
                        and resume_requested
                        and current_goal is not None
                        and current_goal.status is not GoalStatus.PAUSED
                        else (
                            "Continue was understood, but this checkpoint still needs recovery attention."
                            if was_paused and resume_requested
                            else "Guidance added to the active task."
                        )
                    ),
                }

            decision, result = self.runtime.route_input(
                value,
                user_message=chat_message,
            )
            consume_accepted_attachments()
            return {
                "accepted": True,
                "kind": str(getattr(getattr(decision, "kind", None), "value", "chat")),
                "status": str(getattr(result, "status", "routed")),
                "message": str(getattr(result, "message", "Message handled.")),
            }
        finally:
            self._chat_turn_lock.release()

    @staticmethod
    def _history_item(event: Any) -> dict[str, Any]:
        """Project durable events into safe, human-readable milestones."""
        payload = dict(getattr(event, "payload", {}) or {})
        kind = str(getattr(event, "event_type", "event"))
        phase = str(payload.get("phase") or payload.get("stage") or "")
        actor = str(payload.get("actor") or payload.get("source") or getattr(event, "entity_type", "harness"))
        summary = str(
            payload.get("summary")
            or payload.get("message")
            or payload.get("reason")
            or kind.replace(".", " ")
        )
        why = str(payload.get("why") or payload.get("reason") or "")
        if kind.startswith("provider.") or kind.startswith("model_"):
            summary = "Model activity recorded"
            why = "The provider reported an operational signal; hidden reasoning is not shown."
        evidence = payload.get("evidence") or payload.get("evidence_ids") or []
        if not isinstance(evidence, list):
            evidence = [evidence]
        # Never leak arguments, prompts, secrets, or model reasoning into the
        # durable history surface.  Only small evidence identifiers/summaries
        # are useful for a user inspecting a milestone.
        safe_evidence: list[Any] = []
        for item in evidence[:20]:
            if isinstance(item, Mapping):
                safe_evidence.append({
                    key: str(value)[:500]
                    for key, value in item.items()
                    if key in {"id", "summary", "kind", "verified", "path"}
                })
            elif isinstance(item, (str, int, float, bool)):
                safe_evidence.append(str(item)[:500])
        return {
            "sequence": int(getattr(event, "sequence", 0)),
            "event_id": str(getattr(event, "id", "")),
            "event_type": kind,
            "phase": phase,
            "actor": actor,
            "summary": summary[:1000],
            "why": why[:1000],
            "evidence": safe_evidence,
            "workspace_mutated": bool(payload.get("workspace_mutated") or payload.get("mutation")),
            "retry_count": int(payload.get("retry_count") or payload.get("attempt") or 0),
            "next_state": str(payload.get("next_state") or payload.get("to") or ""),
            "goal_id": getattr(event, "goal_id", None),
            "entity_id": getattr(event, "entity_id", None),
            "created_at": getattr(event, "created_at").isoformat(),
        }

    def history_snapshot(
        self,
        *,
        goal_id: str | None = None,
        after_sequence: int = 0,
        limit: int = 100,
        phase: str | None = None,
        actor: str | None = None,
        failures_only: bool = False,
        entity_id: str | None = None,
    ) -> dict[str, Any]:
        if goal_id:
            selected_goal = self._session_goal(goal_id)
            goal = selected_goal.id
        else:
            current_goal = self._workspace_goal()
            goal = current_goal.id if current_goal is not None else None
        events = self.store.list_events(goal, after_sequence=max(0, int(after_sequence)), limit=min(max(int(limit), 1), 200) + 1)
        items = [self._history_item(item) for item in events]
        if phase:
            items = [item for item in items if item["phase"] == phase or phase in item["event_type"]]
        if actor:
            items = [item for item in items if item["actor"] == actor]
        if entity_id:
            items = [item for item in items if item.get("entity_id") == entity_id]
        if failures_only:
            items = [item for item in items if any(token in item["event_type"].casefold() for token in ("fail", "error", "blocked", "paused", "uncertain"))]
        page_limit = min(max(int(limit), 1), 200)
        has_more = len(items) > page_limit
        page = items[:page_limit]
        next_cursor = page[-1]["sequence"] if has_more and page else None
        payload = {
            "session_id": self.session_id,
            "goal_id": goal,
            "items": page,
            "next_cursor": next_cursor,
            "has_more": has_more,
            "filters": {"phase": phase, "actor": actor, "entity_id": entity_id, "failures_only": failures_only},
            "connection": "connected",
            "goals": [
                {
                    "id": item.id,
                    "objective": item.objective,
                    "status": item.status.value,
                    "plan_revision": item.active_plan_revision,
                    "created_at": item.created_at.isoformat(),
                    "updated_at": item.updated_at.isoformat(),
                }
                for item in self.store.list_goals(self.session_id, limit=50)
            ],
        }
        return HistorySnapshotPayload.model_validate(payload).model_dump()

    @staticmethod
    def _thread_item(
        item_type: str,
        item_id: str,
        sequence: int,
        content_revision: int,
        created_at: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build one stable thread item.

        The browser reconciles these objects by ``item_id``.  Keeping the
        identifier independent from polling timestamps is what lets a live
        heartbeat update a status row without replacing the whole thread.
        ``kind`` is retained as a friendly alias for clients that used the
        earlier presentation vocabulary.
        """

        return {
            "item_id": str(item_id),
            "type": str(item_type),
            "kind": str(item_type),
            # The public cursor is one-based.  Durable event sequences are
            # already positive; synthetic rows (initial prompt/status/plan)
            # are lifted from zero so a small page can always advance past a
            # complete sequence group on reconnect.
            "sequence": max(1, int(sequence or 0)),
            "content_revision": max(0, int(content_revision or 0)),
            # A thread projection must be idempotent. Using wall-clock time as
            # a fallback made identical polls differ and could make an old
            # synthetic message appear newer than a completion boundary.
            "created_at": str(created_at or "1970-01-01T00:00:00+00:00"),
            "payload": dict(payload or {}),
        }

    def thread_snapshot(
        self,
        *,
        after_sequence: int = 0,
        limit: int = 200,
    ) -> dict[str, Any]:
        """Project the durable transcript and workflow into one append-only feed.

        This is intentionally a projection, not another state machine.  Chat
        messages and durable events remain the sources of truth; the stable
        item IDs make reconnects and incremental rendering idempotent.
        """

        cursor = max(0, int(after_sequence))
        page_limit = min(max(int(limit), 1), 500)
        goal = self._workspace_goal()
        runtime_snapshot = self.runtime.workflow_runtime_snapshot()
        content_revision = int(runtime_snapshot.content_revision or 0)
        # ``list_events(None)`` means every event in the project database.  A
        # brand-new task used to take that path and consequently rendered tool
        # runs and planning steps from an unrelated, older session.  A thread
        # without a Goal has no durable workflow events by definition.
        events = (
            self.store.list_events(
                goal.id,
                after_sequence=0,
                limit=2_000,
            )
            if goal is not None
            else []
        )
        activity_sequence = int(
            max(
                int(runtime_snapshot.activity_sequence or 0),
                0,
                *(int(event.sequence or 0) for event in events),
            )
        )
        items: list[dict[str, Any]] = []
        try:
            session_record = self.store.get_workflow_session(self.session_id)
        except Exception:
            session_record = {}

        def stable_timestamp(value: Any, fallback: str) -> str:
            if hasattr(value, "isoformat"):
                return str(value.isoformat())
            text = str(value or "").strip()
            return text or fallback

        durable_created_at = stable_timestamp(
            goal.created_at if goal is not None else None,
            (
                min(event.created_at for event in events).isoformat()
                if events
                else "1970-01-01T00:00:00+00:00"
            ),
        )
        session_created_at = stable_timestamp(
            session_record.get("created_at"),
            durable_created_at,
        )
        session_updated_at = stable_timestamp(
            session_record.get("updated_at"),
            session_created_at,
        )

        timeline = self.store.list_timeline_entries(self.session_id, limit=500)
        if not timeline:
            objective = str(
                runtime_snapshot.objective
                or (goal.objective if goal is not None else "")
                or ""
            ).strip()
            if objective:
                items.append(
                    self._thread_item(
                        "user_message",
                        f"user:{self.session_id}:{hashlib.sha256(objective.encode('utf-8')).hexdigest()[:16]}",
                        0,
                        content_revision,
                        session_created_at,
                        {"role": "user", "content": objective},
                    )
                )
        for entry in timeline:
            message = dict(entry.get("message") or {})
            role = str(message.get("role") or "assistant").casefold()
            if role == "user":
                item_type = "user_message"
            elif role == "tool":
                item_type = "tool_run"
            else:
                item_type = "assistant_message"
            sequence = int(entry.get("sequence") or 0)
            event_key = str(entry.get("event_key") or "")
            item_id = f"message:{event_key or f'{self.session_id}:{sequence}'}"
            # Model/tool messages may contain rich provider metadata.  Keep the
            # user-facing feed bounded and omit hidden reasoning fields.
            payload: dict[str, Any] = {
                "role": role,
                "content": str(message.get("content") or "")[:20_000],
            }
            if isinstance(message.get("attachments"), list):
                payload["attachments"] = [
                    {
                        key: attachment.get(key)
                        for key in (
                            "id", "filename", "mime_type", "byte_size", "sha256", "path"
                        )
                    }
                    for attachment in message["attachments"][:8]
                    if isinstance(attachment, Mapping)
                ]
            for key in ("name", "id", "tool_call_id"):
                if message.get(key) is not None:
                    payload[key] = str(message[key])[:500]
            items.append(
                self._thread_item(
                    item_type,
                    item_id,
                    sequence,
                    content_revision,
                    stable_timestamp(entry.get("created_at"), session_created_at),
                    payload,
                )
            )

        plan_sequence = 0
        for event in events:
            event_type = str(event.event_type or "")
            payload = dict(event.payload or {})
            summary = str(
                payload.get("summary")
                or payload.get("message")
                or payload.get("reason")
                or event_type.replace(".", " ")
            )[:1_000]
            lower = event_type.casefold()
            if any(token in lower for token in ("plan", "goal", "semantic_turn")):
                plan_sequence = max(plan_sequence, int(event.sequence or 0))
            if any(token in lower for token in ("tool", "command", "process")):
                items.append(
                    self._thread_item(
                        "tool_run",
                        f"tool:{event.id or event.sequence}",
                        int(event.sequence or 0),
                        content_revision,
                        event.created_at.isoformat(),
                        {
                            "event_type": event_type,
                            "summary": summary,
                            "phase": str(payload.get("phase") or ""),
                            "status": str(payload.get("state") or payload.get("status") or "recorded"),
                            "tool": str(payload.get("tool") or payload.get("operation") or ""),
                            "entity_id": event.entity_id,
                        },
                    )
                )
            elif "approval" in lower:
                items.append(
                    self._thread_item(
                        "approval",
                        f"approval:{event.id or event.sequence}",
                        int(event.sequence or 0),
                        content_revision,
                        event.created_at.isoformat(),
                        {
                            "event_type": event_type,
                            "summary": summary,
                            "decision": str(payload.get("decision") or payload.get("resolution") or ""),
                            "action_fingerprint": str(payload.get("action_fingerprint") or ""),
                        },
                    )
                )

        if goal is not None:
            reasoning_event_sequences: dict[str, int] = {}
            for event in events:
                if str(event.entity_type or "") != "reasoning_cycle":
                    continue
                cycle_id = str(event.entity_id or "")
                if cycle_id:
                    reasoning_event_sequences[cycle_id] = max(
                        reasoning_event_sequences.get(cycle_id, 0),
                        int(event.sequence or 0),
                    )
            for cycle in self.store.list_reasoning_cycles(
                self.session_id,
                goal_id=goal.id,
                limit=500,
            ):
                links = self.store.list_reasoning_cycle_links(cycle.id)
                items.append(
                    self._thread_item(
                        "reasoning_cycle",
                        f"reasoning:{cycle.id}",
                        reasoning_event_sequences.get(cycle.id, activity_sequence),
                        int(cycle.version),
                        cycle.created_at.isoformat(),
                        {
                            "cycle_id": cycle.id,
                            "actor": cycle.actor_id,
                            "actor_kind": cycle.actor_kind,
                            "task_id": cycle.task_id,
                            "decision": cycle.intent,
                            "basis": cycle.basis,
                            "execution_mode": cycle.execution_mode,
                            "target": cycle.target,
                            "expected_evidence": cycle.expected_evidence,
                            "verification": cycle.verification_strategy,
                            "state": cycle.state.value,
                            "active": cycle.state.value
                            not in {"confirmed", "partial", "failed", "superseded"},
                            "action_count": cycle.action_count,
                            "actions": [dict(item) for item in links],
                            "observed_result": cycle.observed_result,
                            "evidence_refs": list(cycle.evidence_refs),
                            "verdict": cycle.verdict,
                            "next_decision": cycle.next_decision,
                            "completed_at": (
                                cycle.completed_at.isoformat()
                                if cycle.completed_at is not None
                                else None
                            ),
                        },
                    )
                )

        # Context is the shared recovery authority for both the plan and the
        # thread.  Read it before projecting either item so a saved provider
        # boundary cannot produce a second, empty "Plan" checkpoint.
        context = self.workspace_context()
        recovery_candidate = context.get("provider_recovery")
        recovery_required_action = context.get("required_action")
        recovery_attention = context.get("attention")
        recovery_runtime = context.get("runtime")
        recovery_is_current = bool(
            isinstance(recovery_candidate, Mapping)
            and recovery_candidate
            and (
                (
                    isinstance(recovery_attention, Mapping)
                    and str(recovery_attention.get("eyebrow") or "").casefold()
                    == "recovering"
                )
                or (
                    isinstance(recovery_runtime, Mapping)
                    and str(recovery_runtime.get("phase") or "").casefold()
                    == "recovering"
                )
                or (
                    isinstance(recovery_required_action, Mapping)
                    and str(recovery_required_action.get("kind") or "").casefold()
                    in {"retry", "switch_model"}
                )
            )
        )
        # Provider recovery metadata is durable history, so it can outlive the
        # boundary it described.  Do not project that old state as the newest
        # conversation item once a more recent approval/question owns the UI.
        # The record remains available in tracing and workspace diagnostics.
        recovery = recovery_candidate if recovery_is_current else None
        has_recovery = isinstance(recovery, Mapping) and bool(recovery)

        plan_payload: dict[str, Any] | None = None
        try:
            snapshot = self.plan_snapshot()
            if snapshot.get("goal_id") or snapshot.get("state") != "new_request":
                plan_payload = {
                    "goal_id": snapshot.get("goal_id"),
                    "revision": snapshot.get("revision"),
                    "status": snapshot.get("status"),
                    "goal_status": snapshot.get("goal_status"),
                    "summary": snapshot.get("summary") or snapshot.get("current_request") or "",
                    "tasks": list(snapshot.get("tasks") or []),
                    "expected_files": [
                        path
                        for task in snapshot.get("tasks") or []
                        for path in task.get("expected_files") or []
                    ],
                    "capability_envelope": dict(snapshot.get("capability_envelope") or {}),
                    "capabilities": dict(snapshot.get("capabilities") or {}),
                }
        except Exception:
            plan_payload = None
        plan_is_material = bool(
            plan_payload
            and (
                list(plan_payload.get("tasks") or [])
                or plan_payload.get("revision") not in {None, "", "pending"}
            )
        )
        # A pre-plan provider failure is represented by the recovery item
        # below.  Keeping the synthetic empty plan beside it made the same
        # checkpoint appear twice and invited users to reopen a dead surface.
        if plan_payload is not None and (not has_recovery or plan_is_material):
            required_action = context.get("required_action")
            plan_payload["actionable"] = bool(
                isinstance(required_action, Mapping)
                and required_action.get("kind") == "approve_plan"
                and plan_payload.get("capabilities", {}).get("can_approve")
            )
            revision = plan_payload.get("revision") or "pending"
            items.append(
                self._thread_item(
                    "plan",
                    f"plan:{plan_payload.get('goal_id') or self.session_id}:r{revision}",
                    plan_sequence or (activity_sequence if not timeline else 0),
                    content_revision,
                    stable_timestamp(
                        goal.created_at if goal is not None else None,
                        session_created_at,
                    ),
                    plan_payload,
                )
            )

        approval = context.get("tool_approval")
        if isinstance(approval, Mapping) and approval.get("action_fingerprint"):
            fingerprint = str(approval.get("action_fingerprint"))
            items.append(
                self._thread_item(
                    "approval",
                    f"approval:pending:{fingerprint}",
                    int(approval.get("requested_sequence") or activity_sequence),
                    content_revision,
                    session_updated_at,
                    {
                        "pending": True,
                        "tool": str(approval.get("tool") or ""),
                        "arguments": dict(approval.get("arguments") or {}),
                        "action_fingerprint": fingerprint,
                    },
                )
            )

        if isinstance(recovery, Mapping) and recovery:
            attempt = str(
                context.get("workflow_identity", {}).get("attempt_id")
                or recovery.get("attempt_id")
                or context.get("goal", {}).get("id")
                or self.session_id
            )
            items.append(
                self._thread_item(
                    "recovery",
                    f"recovery:{attempt}",
                    activity_sequence,
                    content_revision,
                    session_updated_at,
                    dict(recovery),
                )
            )

        review_payload: dict[str, Any] | None = None
        try:
            review = self.review_snapshot()
            if review.get("checkpoint_id"):
                review_payload = {
                    "checkpoint_id": review.get("checkpoint_id"),
                    "status": review.get("checkpoint_status"),
                    "plan_revision": review.get("plan_revision"),
                    "files": list(review.get("files") or []),
                }
        except Exception:
            review_payload = None
        if review_payload is not None:
            checkpoint = str(review_payload["checkpoint_id"])
            items.append(
                self._thread_item(
                    "change_set",
                    f"changes:{checkpoint}",
                    activity_sequence,
                    content_revision,
                    session_updated_at,
                    review_payload,
                )
            )
            items.append(
                self._thread_item(
                    "review",
                    f"review:{checkpoint}",
                    activity_sequence,
                    content_revision,
                    session_updated_at,
                    {
                        "checkpoint_id": checkpoint,
                        "status": review_payload.get("status"),
                        "file_count": len(review_payload.get("files") or []),
                    },
                )
            )

        recovery_state = str((recovery or {}).get("state") or "").casefold() if isinstance(recovery, Mapping) else ""
        automatic_recovery = bool(
            isinstance(recovery, Mapping)
            and (
                recovery.get("auto_resumable")
                or recovery_state in {"recovering", "retrying", "waiting"}
            )
        )
        raw_status_reason = str(runtime_snapshot.reason or "").strip()
        model_use_raw = (context.get("runtime") or {}).get("model_use")
        model_use = dict(model_use_raw) if isinstance(model_use_raw, Mapping) else {}
        status_reason = _public_workflow_reason(
            raw_status_reason,
            failure_kind=str(
                runtime_snapshot.failure_kind
                or (context.get("workflow_identity") or {}).get("failure_kind")
                or ""
            ),
            local=str((context.get("runtime") or {}).get("execution_class") or "").casefold() == "local",
        ) if raw_status_reason else ""
        if has_recovery:
            stage = str((recovery or {}).get("stage") or "saved stage").replace("_", " ")
            attempt = int(
                (recovery or {}).get("attempts")
                or (recovery or {}).get("attempt")
                or 1
            )
            selected_model = str((recovery or {}).get("model") or runtime_snapshot.model or "the selected model")
            status_reason = (
                f"Recovering {stage}, attempt {attempt}, with {selected_model}. "
                "The original request and accepted checkpoint are preserved."
                if automatic_recovery
                else "The original request is preserved at this genuine recovery boundary."
            )
        elif not status_reason:
            selected_identity = (
                f"{runtime_snapshot.provider or 'the selected provider'}/"
                f"{runtime_snapshot.model or 'model'}"
            )
            if runtime_snapshot.phase == "paused":
                status_reason = "No worker is active at the saved checkpoint."
            elif str(model_use.get("state") or "") == "request_started":
                status_reason = f"Execution sent a request to {selected_identity}."
            elif str(model_use.get("state") or "") == "request_failed":
                status_reason = (
                    f"{selected_identity} returned earlier responses, but its latest "
                    "provider request failed before a new usable response was received."
                    if bool(model_use.get("has_successful_response"))
                    else (
                        f"{selected_identity} remains selected, but its latest provider "
                        "request failed before a usable response was received."
                    )
                )
            elif bool(model_use.get("has_successful_response")):
                status_reason = (
                    f"Execution has received a response from {selected_identity}; "
                    "later contract validation is reported separately."
                )
            else:
                status_reason = (
                    f"{selected_identity} is selected; no successful provider response "
                    "has been recorded yet."
                )
        status_payload = {
            "phase": "recovering" if automatic_recovery else runtime_snapshot.phase,
            # The Goal row records control-plane intent; the runtime phase is
            # the evidence-backed liveness projection.  A stale RUNNING Goal
            # at a boundary must not make the Web feed claim work is active.
            "status": "recovering" if automatic_recovery else runtime_snapshot.phase,
            "liveness": runtime_snapshot.liveness,
            "model": runtime_snapshot.model,
            "provider": runtime_snapshot.provider,
            "waiting_on": runtime_snapshot.waiting_on,
            "reason": status_reason,
            "attempt": (
                int((recovery or {}).get("attempts") or (recovery or {}).get("attempt") or 0)
                if isinstance(recovery, Mapping)
                else 0
            ),
            "stage": (
                str((recovery or {}).get("stage") or "")
                if isinstance(recovery, Mapping)
                else ""
            ),
            "strategy": (
                str(
                    (recovery or {}).get("recovery_disposition")
                    or (recovery or {}).get("strategy")
                    or ""
                )
                if isinstance(recovery, Mapping)
                else ""
            ),
            "current_model": (
                str((recovery or {}).get("model") or runtime_snapshot.model or "")
                if isinstance(recovery, Mapping)
                else str(runtime_snapshot.model or "")
            ),
            "next_model": (
                str(
                    (recovery or {}).get("next_model")
                    or (recovery or {}).get("next_cloud_model")
                    or ""
                )
                if isinstance(recovery, Mapping)
                else ""
            ),
            "retry_not_before": (
                (recovery or {}).get("retry_not_before")
                if isinstance(recovery, Mapping)
                else None
            ),
            "activity_sequence": activity_sequence,
        }
        items.append(
            self._thread_item(
                "workflow_status",
                f"status:{self.session_id}:{content_revision}",
                activity_sequence,
                content_revision,
                session_updated_at,
                status_payload,
            )
        )
        if goal is not None and goal.status in {GoalStatus.COMPLETED, GoalStatus.CANCELLED}:
            items.append(
                self._thread_item(
                    "completion",
                    f"completion:{goal.id}",
                    plan_sequence or activity_sequence,
                    content_revision,
                    goal.updated_at.isoformat(),
                    {
                        "status": goal.status.value,
                        "summary": str(
                            goal.metadata.get("completion_summary")
                            or goal.metadata.get("outcome_summary")
                            or "Workflow finished."
                        ),
                    },
                )
            )

        # Stable ordering is part of the API contract.  Do not let a newly
        # projected status row reorder the conversation during a heartbeat.
        items.sort(key=lambda item: (int(item["sequence"]), str(item["item_id"])))
        filtered = [
            item
            for item in items
            if int(item["sequence"]) > cursor
            or (cursor == 0 and int(item["sequence"]) == 0)
        ]
        # Never cut a page through one activity sequence.  The cursor is a
        # sequence cursor (rather than an item offset), so doing so would
        # otherwise skip the remaining rows that share the boundary sequence
        # on the next reconnect.  A single large sequence is allowed to make
        # the page slightly larger than ``limit``; completeness is safer than
        # silently losing an approval or tool row.
        page_end = min(page_limit, len(filtered))
        if page_end and page_end < len(filtered):
            boundary_sequence = int(filtered[page_end - 1]["sequence"])
            while page_end < len(filtered) and int(filtered[page_end]["sequence"]) == boundary_sequence:
                page_end += 1
        page = filtered[:page_end]
        has_more = len(filtered) > len(page)
        next_sequence = max(
            [cursor, *(int(item["sequence"]) for item in page)]
        ) if page else cursor
        return ThreadSnapshotPayload.model_validate({
            "session_id": self.session_id,
            "items": page,
            "after_sequence": cursor,
            "next_sequence": next_sequence,
            "has_more": has_more,
            "activity_sequence": activity_sequence,
            "content_revision": content_revision,
            "connection": "connected",
        }).model_dump()

    def sessions_index_snapshot(self) -> dict[str, Any]:
        """Return the left-rail project/task list without exposing secrets."""

        session = self.store.get_workflow_session(self.session_id)
        workflow_sessions = self.store.list_workflow_sessions(limit=100)
        goals = self.store.list_goals(self.session_id, limit=100)
        current = self._workspace_goal()
        updated_at = session.get("updated_at")
        if hasattr(updated_at, "isoformat"):
            updated_at = updated_at.isoformat()
        updated_at = str(updated_at or "")
        if not updated_at:
            updated_at = max(
                (goal.updated_at for goal in goals),
                default=datetime.now(timezone.utc),
            ).isoformat()
        current_workspace = _resolve_project(self.runtime.workspace)
        project_options = self.project_options_snapshot()
        current_chats = self._current_project_chats(workflow_sessions, current)
        projects: list[dict[str, Any]] = []
        for item in project_options.get("recent", ()):
            try:
                project_path = _resolve_project(str(item.get("path") or ""))
            except (OSError, RuntimeError, ValueError):
                continue
            chats = (
                current_chats
                if project_path == current_workspace
                else self._saved_project_chats(project_path)
            )
            projects.append({
                "id": str(project_path),
                "name": str(item.get("name") or project_path.name),
                "path": str(project_path),
                "active": project_path == current_workspace,
                "running": bool(_owner_url(project_path)),
                "chats": chats,
                "chat_count": len(chats),
                "session_mode": (
                    _public_interaction_mode(session.get("session_mode") or "normal")
                    if project_path == current_workspace
                    else "execution"
                ),
                "updated_at": (
                    updated_at
                    if project_path == current_workspace
                    else str(item.get("last_opened") or "")
                ),
            })
        projects.sort(key=lambda item: (not item["active"], item["name"].casefold()))
        return {
            "session_id": self.session_id,
            "projects": projects,
            "sessions": [
                {
                    "id": str(item["id"]),
                    "title": (
                        " ".join(
                            str(dict(item.get("state") or {}).get("session_title") or "").split()
                        )
                        or " ".join(str(item.get("goal_objective") or "").split())
                        or "Previous project session"
                    ),
                    "active": str(item["id"]) == self.session_id,
                    "status": str(
                        item.get("goal_status")
                        or item.get("run_state")
                        or "idle"
                    ),
                    "updated_at": str(item.get("updated_at") or ""),
                    "session_mode": _public_interaction_mode(
                        item.get("session_mode") or "normal"
                    ),
                }
                for item in workflow_sessions
            ],
            "tasks": [
                {
                    "id": goal.id,
                    "title": goal.objective,
                    "status": goal.status.value,
                    "active": bool(current is not None and current.id == goal.id),
                    "plan_revision": goal.active_plan_revision,
                    "updated_at": goal.updated_at.isoformat(),
                }
                for goal in goals
            ],
            "pinned": [],
            "archived": [],
        }

    @staticmethod
    def _chat_title(state: Mapping[str, Any], objective: Any) -> str:
        return (
            " ".join(str(state.get("session_title") or "").split())
            or " ".join(str(objective or "").split())
        )[:240]

    def _current_project_chats(
        self,
        workflow_sessions: Iterable[Mapping[str, Any]],
        current_goal: Any | None,
    ) -> list[dict[str, Any]]:
        """Group real session titles under the current folder—not the folder name."""

        chats: list[dict[str, Any]] = []
        for item in workflow_sessions:
            chat_session_id = str(item.get("id") or "")
            state = dict(item.get("state") or {})
            objective = item.get("goal_objective")
            status = item.get("goal_status") or item.get("run_state") or "idle"
            if chat_session_id == self.session_id and current_goal is not None:
                objective = objective or getattr(current_goal, "objective", "")
                status = getattr(getattr(current_goal, "status", None), "value", status)
            title = self._chat_title(state, objective)
            # Starting the runtime creates a session envelope before the user
            # writes anything. Do not manufacture a chat named after the
            # project folder for that empty envelope.
            if not title:
                continue
            chats.append({
                "id": chat_session_id,
                "title": title,
                "status": str(status),
                "active": chat_session_id == self.session_id,
                "updated_at": str(item.get("goal_updated_at") or item.get("updated_at") or ""),
            })
        return chats[:20]

    def _saved_project_chats(self, workspace: Path) -> list[dict[str, Any]]:
        """Read compact chat history from another project without opening it.

        The other project's SQLite journal stays read-only. A short file-signature
        cache keeps the five-second sidebar refresh cheap even with many projects.
        """

        database = workspace / ".coding-agent" / "state.db"
        if not database.is_file():
            return []
        wal = database.with_name(database.name + "-wal")
        try:
            db_stat = database.stat()
            wal_stat = wal.stat() if wal.is_file() else None
            signature = (
                int(db_stat.st_mtime_ns), int(db_stat.st_size),
                int(wal_stat.st_mtime_ns) if wal_stat else 0,
                int(wal_stat.st_size) if wal_stat else 0,
            )
        except OSError:
            return []
        key = os.path.normcase(str(workspace))
        cached = self._project_chat_cache.get(key)
        if cached and cached[0] == signature and time.monotonic() - cached[1] < 10:
            return [dict(item) for item in cached[2]]

        chats: list[dict[str, Any]] = []
        connection: sqlite3.Connection | None = None
        try:
            connection = sqlite3.connect(
                f"{database.resolve().as_uri()}?mode=ro",
                uri=True,
                timeout=0.25,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only=ON")
            rows = connection.execute(
                "SELECT session.id,session.state_json,session.run_state,session.updated_at,"
                "(SELECT goal.objective FROM goals AS goal WHERE goal.session_id=session.id "
                " ORDER BY goal.updated_at DESC,goal.id DESC LIMIT 1) AS goal_objective,"
                "(SELECT goal.status FROM goals AS goal WHERE goal.session_id=session.id "
                " ORDER BY goal.updated_at DESC,goal.id DESC LIMIT 1) AS goal_status,"
                "(SELECT goal.updated_at FROM goals AS goal WHERE goal.session_id=session.id "
                " ORDER BY goal.updated_at DESC,goal.id DESC LIMIT 1) AS goal_updated_at "
                "FROM workflow_sessions AS session "
                "ORDER BY COALESCE(goal_updated_at,session.updated_at) DESC,session.id LIMIT 40"
            ).fetchall()
            for row in rows:
                try:
                    state_value = json.loads(str(row["state_json"] or "{}"))
                except (TypeError, ValueError, json.JSONDecodeError):
                    state_value = {}
                state = state_value if isinstance(state_value, Mapping) else {}
                title = self._chat_title(state, row["goal_objective"])
                if not title:
                    continue
                chats.append({
                    "id": str(row["id"]),
                    "title": title,
                    "status": str(row["goal_status"] or row["run_state"] or "idle"),
                    "active": False,
                    "updated_at": str(row["goal_updated_at"] or row["updated_at"] or ""),
                })
                if len(chats) >= 20:
                    break
        except (OSError, ValueError, sqlite3.Error):
            chats = []
        finally:
            if connection is not None:
                connection.close()
        frozen = tuple(dict(item) for item in chats)
        self._project_chat_cache[key] = (signature, time.monotonic(), frozen)
        return [dict(item) for item in frozen]

    def inspector_snapshot(self, section: str | None = None) -> dict[str, Any]:
        """Project the durable environment details for the right Inspector."""

        settings = self.project_settings_snapshot()
        runtime_snapshot = self.runtime.workflow_runtime_snapshot()
        goal = self._workspace_goal()
        execution: dict[str, Any] = {
            "nodes": [],
            "tree": [],
            "agents": [],
            "result": {"artifacts": [], "changed_files": []},
        }
        try:
            execution = self.execution_snapshot()
        except NotFoundError:
            pass
        changes: list[dict[str, Any]] = []
        for path in execution.get("result", {}).get("changed_files", []) or []:
            changes.append({"path": str(path), "status": "modified"})
        try:
            review = self.review_snapshot()
            for file in review.get("files") or []:
                row = {"path": str(file.get("path") or ""), **dict(file)}
                if not any(item.get("path") == row.get("path") for item in changes):
                    changes.append(row)
        except Exception:
            pass
        artifacts = []
        try:
            artifacts = [
                {
                    "id": str(item.get("id") or ""),
                    "name": str(item.get("suggested_name") or item.get("kind") or "artifact"),
                    "kind": str(item.get("kind") or "artifact"),
                    "size": int(item.get("byte_size") or 0),
                }
                for item in self.store.list_chat_artifacts(self.session_id)
            ]
        except Exception:
            artifacts = []
        runtime = runtime_snapshot.to_dict()
        environment = {
            "workspace": str(self.runtime.workspace),
            "name": self.runtime.workspace.name,
            "session_id": self.session_id,
            "platform": __import__("platform").system(),
            "read_only": False,
        }
        model = {
            **dict(settings.get("model") or {}),
            "capability_band": runtime.get("capability_band"),
            "attempt_id": runtime.get("attempt_id"),
            "attempt_state": runtime.get("attempt_state"),
            "local_adaptation_policy": dict(runtime.get("local_adaptation_policy") or {}),
        }
        protection = dict(settings.get("protection") or {})
        inspector = {
            "session_id": self.session_id,
            "content_revision": int(runtime_snapshot.content_revision or 0),
            "activity_sequence": int(runtime_snapshot.activity_sequence or 0),
            "selected_section": str(section or "environment"),
            "environment": environment,
            "model": model,
            "git": protection,
            "access": {
                "level": settings.get("access_level", "normal"),
                "safe_checkpoint": bool(settings.get("safe_checkpoint")),
            },
            "changes": changes,
            "processes": [
                {
                    "id": str(agent.get("id") or ""),
                    "name": str(agent.get("name") or agent.get("role") or "agent"),
                    "status": str(agent.get("status") or "unknown"),
                    "task": str(agent.get("task") or ""),
                    "elapsed_seconds": int(agent.get("elapsed_seconds") or 0),
                }
                for agent in execution.get("agents", []) or []
            ]
            + ([
                {
                    "id": "runtime",
                    "name": "GA3BAD runtime",
                    "status": str(runtime.get("phase") or "ready"),
                    "task": str(runtime.get("active_operation") or ""),
                    "elapsed_seconds": 0,
                }
            ] if runtime.get("active_operation") else []),
            "agents": list(execution.get("agents") or []),
            "tree": list(execution.get("tree") or []),
            "sources": {
                "artifacts": artifacts,
                "timeline_entries": len(self.store.list_timeline_entries(self.session_id, limit=500)),
                "goal_id": goal.id if goal is not None else None,
            },
            "project_settings": settings,
        }
        if section and section in inspector:
            return {
                "session_id": self.session_id,
                "content_revision": inspector["content_revision"],
                "activity_sequence": inspector["activity_sequence"],
                "selected_section": section,
                "section": inspector[section],
            }
        return inspector

    def plan_revisions_snapshot(self, goal_id: str | None = None) -> dict[str, Any]:
        goal = self._goal() if goal_id is None else self._session_goal(goal_id)
        current = self.store.get_latest_plan(goal.id)
        return {
            "goal_id": goal.id,
            "current_revision": current.revision if current else None,
            "revisions": [
                {
                    "revision": item.revision,
                    "status": item.status.value,
                    "summary": item.summary,
                    "fingerprint": item.fingerprint,
                    "execution_strategy": item.execution_strategy,
                    "task_count": len(item.tasks),
                    "created_at": item.created_at.isoformat(),
                    "updated_at": item.updated_at.isoformat(),
                    "accepted_by": item.accepted_by,
                    "accepted_at": item.accepted_at.isoformat() if item.accepted_at else None,
                    "parent_revision": item.revision - 1 if item.revision > 1 else None,
                }
                for item in self.store.list_plan_revisions(goal.id)
            ],
        }

    def execution_snapshot(self) -> dict[str, Any]:
        snapshot = self.agents_snapshot()
        nodes = list(snapshot.get("nodes") or [])
        node_map = {str(item["id"]): {**item, "children": []} for item in nodes}
        roots: list[dict[str, Any]] = []
        for item in node_map.values():
            parent = str(item.get("parent_id") or "")
            if parent and parent in node_map:
                node_map[parent]["children"].append(item)
            else:
                roots.append(item)
        snapshot["tree"] = roots
        snapshot["read_only"] = True
        return snapshot

    def model_catalog_snapshot(self) -> dict[str, Any]:
        """Return a secret-free, on-demand model picker snapshot.

        Discovery stays outside the frequently-polled workspace payload so an
        offline local provider can never make the main control surface slow.
        Runtime replacement still enforces the authoritative safe-checkpoint
        and equal-or-stronger capability rules.
        """

        catalog = ModelCatalog(timeout=1.5)
        models = list(catalog.discover())
        current_id = (
            self.runtime.model_descriptor.id
            if getattr(self.runtime, "model_descriptor", None) is not None
            else ""
        )
        if not current_id:
            current_id = f"{self.runtime.provider_name}:{self.runtime.model_name}"
        model_rows = [
            {
                **item.to_dict(),
                "display_name": item.display_name,
                "selected": item.id == current_id,
            }
            for item in models
        ]
        if not any(str(item.get("id") or "") == current_id for item in model_rows):
            model_rows.append({
                "id": current_id,
                "provider": self.runtime.provider_name,
                "model": self.runtime.model_name,
                "execution_class": self.runtime.execution_class,
                "host": None,
                "capabilities": ["tools"],
                "label": None,
                "source": "current_runtime",
                "metadata": {},
                "display_name": f"{self.runtime.model_name} ({self.runtime.provider_name})",
                "selected": True,
            })
        goal = self._workspace_goal()
        safe_checkpoint = not bool(
            goal is not None
            and goal.status in {
                GoalStatus.RUNNING,
                GoalStatus.VERIFYING,
                GoalStatus.REVIEWING,
                GoalStatus.RECOVERING,
            }
        )
        ultra_session = getattr(self.runtime, "ultra_session", None)
        if (
            safe_checkpoint
            and ultra_session is not None
            and bool(getattr(ultra_session, "running", False))
            and not bool(getattr(ultra_session, "safe_for_reconfiguration", False))
        ):
            safe_checkpoint = False
        return {
            "current_id": current_id,
            "safe_checkpoint": safe_checkpoint,
            "models": model_rows,
            "diagnostics": [
                {"source": item.source, "message": item.message}
                for item in catalog.diagnostics
            ],
        }

    def project_settings_snapshot(self) -> dict[str, Any]:
        """Expose the durable project profile used when reopening a workspace."""

        state = dict(self.runtime.session_snapshot())
        descriptor = self.runtime.model_descriptor
        model = (
            descriptor.to_dict()
            if descriptor is not None
            else {
                "provider": self.runtime.provider_name,
                "model": self.runtime.model_name,
                "execution_class": self.runtime.execution_class,
            }
        )
        manager = GitProtectionManager(self.runtime.workspace)
        config = manager.load_config()
        try:
            status = manager.inspect()
        except (OSError, RuntimeError, VersionControlError) as exc:
            # Git/GitHub diagnostics are informative, not a reason to make the
            # settings surface disappear.  The persisted provider remains the
            # source of truth until the user explicitly reconfigures it.
            status = None
        goal = self.runtime.active_goal()
        mode_lock = self.runtime.workflow_mode_lock()
        safe_checkpoint = not bool(
            goal is not None
            and goal.status in {
                GoalStatus.RUNNING,
                GoalStatus.VERIFYING,
                GoalStatus.REVIEWING,
                GoalStatus.RECOVERING,
            }
        )
        ultra_session = getattr(self.runtime, "ultra_session", None)
        if (
            safe_checkpoint
            and ultra_session is not None
            and bool(getattr(ultra_session, "running", False))
            and not bool(getattr(ultra_session, "safe_for_reconfiguration", False))
        ):
            safe_checkpoint = False
        return {
            "safe_checkpoint": safe_checkpoint,
            "mode_reconfigurable": not mode_lock.locked,
            "mode_lock_reason": mode_lock.reason if mode_lock.locked else "",
            "mode": "ultra-plan" if self.runtime.interaction_mode.value == "plan" else "execution",
            "model": model,
            "access_level": self.runtime.access_level,
            "concurrency": int(state.get("concurrency") or self.runtime._workflow_concurrency_limit()),
            "protection": {
                "configured_provider": str(config.provider or "snapshot"),
                "tier": status.tier if status is not None else str(config.provider or "snapshot"),
                "github_connected": bool(status.github_connected) if status is not None else config.provider == "github",
                "dedicated_repository": bool(status.dedicated_repository) if status is not None else False,
                "git_available": bool(status.git_available) if status is not None else False,
                "branch": status.branch if status is not None else "",
                "dirty": bool(status.dirty) if status is not None else False,
                "commit_count": int(status.commit_count) if status is not None else 0,
                "gh_available": bool(status.gh_available) if status is not None else False,
                "gh_authenticated": bool(status.gh_authenticated) if status is not None else False,
                "detail": status.detail if status is not None else "Protection diagnostics are temporarily unavailable.",
            },
            "reopen_behavior": "These settings are reused when this project opens again. Change them here at a safe checkpoint.",
        }

    def apply_workspace_action(self, request: WorkspaceActionRequest) -> dict[str, Any]:
        """Route every browser action through one idempotent controller."""
        action = request.action
        goal = self._workspace_goal()
        before = self.store.latest_event_sequence()
        duplicate = False
        if goal is not None and request.action_fingerprint:
            pending = dict(goal.metadata.get("pending_tool_approval") or {})
            requested_sequence = (
                int(pending.get("requested_sequence") or 0)
                if action in {"allow_tool", "allow_tool_session", "deny_tool"}
                else 0
            )
            for event in self.store.list_recent_events(goal.id, limit=200):
                if (
                    str(event.payload.get("action_fingerprint") or "") == request.action_fingerprint
                    and event.event_type in {"workspace.action.accepted", "approval.received"}
                    and (not requested_sequence or int(event.sequence or 0) >= requested_sequence)
                ):
                    duplicate = True
                    break
        if duplicate:
            duplicate_message = (
                "Approval already applied. Workspace state has been refreshed."
                if action in {"allow_tool", "allow_tool_session", "deny_tool"}
                else "This action was already accepted; returning the original receipt."
            )
            return WorkspaceActionReceipt(
                accepted=True, action=action, source=request.source, duplicate=True,
                next_view=self._requested_view, next_phase=self.runtime.workflow_runtime_snapshot().phase,
                event_sequence=before, message=duplicate_message,
            ).model_dump()
        if request.expected_sequence is not None and request.expected_sequence != self.store.latest_event_sequence():
            raise ValueError("workspace action sequence is stale; refresh the Workspace and retry")
        action_message = "Workspace action accepted."
        if action == "approve_plan":
            revision = int(request.value or request.target_id or 0)
            self.approve_plan(revision)
            action_message = f"Plan r{revision} approved. Work is starting."
        elif action in {"allow_tool", "allow_tool_session", "deny_tool"}:
            decision = (
                "allow_session"
                if action == "allow_tool_session"
                else "allow_once" if action == "allow_tool" else "deny"
            )
            self.resolve_tool_approval(request.action_fingerprint or str(request.target_id or ""), decision)
            if action == "allow_tool_session":
                action_message = "Allowed for this session. Matching actions will continue without asking again."
        elif action == "retry":
            resume = getattr(self.runtime, "resume", None)
            if not callable(resume):
                raise ValueError("saved workflow cannot be retried")
            resume()
        elif action == "replan":
            if goal is None:
                raise ValueError("there is no active workflow to replan")
            guidance = [
                item.summary
                for item in self.store.list_evidence(goal.id, kind="guidance")
                if str(item.summary or "").strip()
            ]
            feedback = str(request.value or "").strip()
            if not feedback and guidance:
                feedback = "User guidance history (oldest to newest):\n- " + "\n- ".join(
                    guidance[-8:]
                )
            if not feedback:
                feedback = "Revise the master plan from the saved failure evidence."
            # This action is exposed only after the user has saved explicit
            # guidance at a blocked boundary. Treat those named paths/effects
            # as user-authorized evidence-bound scope repair; the resulting
            # expanded revision still returns to Plan Studio for approval.
            self.runtime.replan_ultra(
                feedback,
                allow_scope_expansion=bool(guidance or request.value),
            )
            action_message = "A revised master plan is being prepared from the saved guidance."
        elif action == "resume":
            self.runtime.resume()
        elif action == "pause":
            runtime_snapshot = self.runtime.workflow_runtime_snapshot()
            control = self._runtime_control_snapshot(goal, runtime_snapshot)
            if not control["can_pause"]:
                if control["state"] == "waiting_for_command":
                    raise ValueError(
                        "The current command must finish before work can be paused safely."
                    )
                if control["state"] == "pause_pending":
                    action_message = "Pause is already queued for the next saved checkpoint."
                else:
                    raise ValueError("The workflow is not at a pausable execution state.")
            else:
                self.runtime.request_pause("paused from Workspace")
                action_message = (
                    "Pause requested. Work will stop at the next saved checkpoint."
                )
        elif action == "stop":
            self.runtime.stop_now()
        elif action == "switch_model":
            descriptor_id = str(request.value or request.target_id or "").strip()
            if not descriptor_id:
                raise ValueError("Choose a model before switching.")
            catalog = ModelCatalog(timeout=1.5)
            descriptor = catalog.by_id(descriptor_id)
            if descriptor is None:
                raise ValueError("That model is no longer available. Refresh the model list.")
            provider = descriptor.create_provider()
            setattr(provider, "reasoning_effort", self.runtime.reasoning_effort)
            pending_raw = self.store.get_workflow_session(self.session_id).get(
                "state", {}
            ).get("pending_semantic_turn")
            pending_semantic_wait = bool(
                goal is None
                and isinstance(pending_raw, Mapping)
                and str(pending_raw.get("status") or "").casefold()
                == "awaiting_provider"
            )
            resume_after_switch = pending_semantic_wait or bool(
                goal is not None
                and goal.status in {GoalStatus.RECOVERING, GoalStatus.BLOCKED}
                and str(goal.metadata.get("waiting_on") or "").casefold()
                in {"recovery", "provider", "model"}
                and (
                    goal.status is GoalStatus.BLOCKED
                    or not bool(goal.metadata.get("auto_retryable"))
                )
            )
            self.runtime.replace_provider(provider, descriptor)
            if resume_after_switch:
                self.runtime.resume()
            action_message = (
                f"Model changed to {descriptor.provider}/{descriptor.model}."
                + (
                    " Workflow resumed from the saved stage."
                    if resume_after_switch
                    else ""
                )
            )
        elif action == "reconfigure_protection":
            provider_name = str(request.value or request.target_id or "").strip().casefold()
            if provider_name not in {"github", "local_git", "snapshot"}:
                raise ValueError("Choose GitHub protection, local Git, or snapshot-only recovery.")
            active = self.runtime.active_goal()
            if active is not None and active.status in {
                GoalStatus.RUNNING,
                GoalStatus.VERIFYING,
                GoalStatus.REVIEWING,
                GoalStatus.RECOVERING,
            }:
                raise ValueError("Project protection can change only at a safe checkpoint.")
            manager = GitProtectionManager(self.runtime.workspace)
            try:
                if provider_name == "github":
                    status = manager.connect_github_private()
                elif provider_name == "local_git":
                    status = manager.ensure_local_history()
                    manager.configure(auto_checkpoint=True, auto_push=False, provider="local_git")
                    status = manager.inspect()
                else:
                    status = manager.use_snapshot_only()
            except VersionControlError as exc:
                raise ValueError(str(exc)) from exc
            self.store.append_event(
                "project.settings.changed",
                goal_id=active.id if active is not None else None,
                entity_type="project_settings",
                entity_id="protection",
                payload={"provider": provider_name, "tier": status.tier, "source": request.source},
            )
            action_message = {
                "github": "Project protection now uses GitHub with local checkpoints.",
                "local_git": "Project protection now uses local Git checkpoints without pushing to GitHub.",
                "snapshot": "Project protection now uses current-run snapshots only.",
            }[provider_name]
        elif action == "reconfigure_mode":
            mode = str(request.value or request.target_id or "").strip().casefold()
            mode = {
                "execution": "normal", "working": "normal", "goal": "normal",
                "ultra-plan": "plan", "ultra_plan": "plan",
            }.get(mode, mode)
            if mode not in {"normal", "plan"}:
                raise ValueError("Workflow defaults must be Execution or Ultra Plan.")
            try:
                actual = self.runtime.transition_mode(mode)
            except RuntimeError as exc:
                raise ValueError(str(exc)) from exc
            action_message = f"Project workflow default set to {'Ultra Plan' if actual == 'plan' else 'Execution'}."
        elif action == "reconfigure_access":
            requested = AccessLevel.parse(
                str(request.value or request.target_id or "").strip().casefold()
            )
            active = self.runtime.active_goal()
            if active is not None and active.status in {
                GoalStatus.RUNNING,
                GoalStatus.VERIFYING,
                GoalStatus.REVIEWING,
                GoalStatus.RECOVERING,
            }:
                raise ValueError("Access can change only at a safe checkpoint.")
            sandbox = (
                self.runtime.permission_adapter.sandbox
                if self.runtime.permission_adapter is not None
                else DockerSandbox()
            )
            self.runtime.replace_permission_adapter(PermissionAdapter(requested, sandbox))
            if requested is AccessLevel.FULL:
                self.runtime.set_session_tool_permissions(True)
                self.runtime.set_sleep_mode(True, policy="full")
                action_message = "Full access selected for this project session."
            else:
                self.runtime.set_session_tool_permissions(False)
                if self.runtime.sleep_mode_policy() == "full":
                    self.runtime.set_sleep_mode(False)
                action_message = "Normal access selected; risky actions will ask first."
        elif action == "reconfigure_concurrency":
            try:
                requested = int(str(request.value or request.target_id or "").strip())
            except ValueError as exc:
                raise ValueError("Agent capacity must be a whole number from 1 to 8.") from exc
            if requested < 1 or requested > 8:
                raise ValueError("Agent capacity must be a whole number from 1 to 8.")
            active = self.runtime.active_goal()
            if active is not None and active.status in {
                GoalStatus.RUNNING,
                GoalStatus.VERIFYING,
                GoalStatus.REVIEWING,
                GoalStatus.RECOVERING,
            }:
                raise ValueError("Agent capacity can change only at a safe checkpoint.")
            maximum = int(self.runtime.model_capability_envelope().max_concurrency or 1)
            if requested > maximum:
                raise ValueError(f"This model supports at most {maximum} concurrent agent(s).")
            config = self.runtime.config
            if self.runtime.execution_class == "local":
                config = replace(config, ultra_local_concurrency=requested)
            else:
                config = replace(config, ultra_cloud_concurrency=requested)
            self.runtime.replace_config(config)
            action_message = f"Project agent capacity set to {requested}."
        elif action == "continue_local_model":
            original_goal = self.runtime.active_goal()
            session_state = self.store.get_workflow_session(self.session_id).get(
                "state", {}
            )
            pending_raw = session_state.get("pending_semantic_turn")
            pending_semantic = (
                dict(pending_raw)
                if isinstance(pending_raw, Mapping)
                and str(pending_raw.get("status") or "").casefold()
                != "completed"
                else None
            )
            if original_goal is None and pending_semantic is None:
                raise ValueError("There is no active workflow to continue locally.")
            original_status = original_goal.status if original_goal is not None else None
            if original_status is GoalStatus.RUNNING:
                self.runtime.pause("preparing a safe local-model continuation")
            catalog = ModelCatalog(timeout=1.5)
            ranked: list[tuple[tuple[Any, ...], Any, Any]] = []
            for descriptor in catalog.discover():
                if (
                    descriptor.execution_class is not ExecutionClass.LOCAL
                    or not descriptor.supports_tools
                ):
                    continue
                provider = descriptor.create_provider()
                envelope = self.runtime._capability_envelope_for(provider, descriptor)
                score = (
                    envelope.level,
                    int(envelope.context_window_tokens or 0),
                    int(envelope.maximum_output_tokens or 0),
                    int(envelope.structured_output),
                    int(envelope.thinking),
                    float(envelope.parameter_count_billions or 0),
                    descriptor.id,
                )
                ranked.append((score, descriptor, provider))
            if not ranked:
                detail = "; ".join(item.message for item in catalog.diagnostics[:3])
                raise ValueError(
                    "No tool-capable local model is available."
                    + (f" {detail}" if detail else " Start Ollama and install a tool-capable model.")
                )
            _score, descriptor, provider = max(ranked, key=lambda item: item[0])
            setattr(provider, "reasoning_effort", self.runtime.reasoning_effort)
            continuation = self.runtime.continue_with_local_model(provider, descriptor)
            current_goal = self.runtime.active_goal()
            waiting_on = str((current_goal.metadata if current_goal is not None else {}).get("waiting_on") or "")
            provider_recovery = (
                dict(current_goal.metadata.get("provider_recovery") or {})
                if current_goal is not None
                else {}
            )
            provider_boundary = bool(
                current_goal is not None
                and (
                    original_status is GoalStatus.RUNNING
                    or waiting_on in {"provider", "model"}
                    or current_goal.metadata.get("provider_failure")
                    or (
                        original_status is GoalStatus.PAUSED
                        and current_goal.active_plan_revision is None
                        and bool(provider_recovery.get("error"))
                    )
                )
            )
            resumed = False
            if pending_semantic is not None and current_goal is None:
                self.runtime.resume()
                resumed = True
            elif current_goal is not None and current_goal.status is GoalStatus.PAUSED and provider_boundary:
                self.runtime.resume()
                resumed = True
            action_message = (
                f"Continuing with {descriptor.provider}/{descriptor.model}. "
                f"Remaining work uses {continuation['abstraction_level']} packets "
                f"of at most {continuation['max_cohesive_components_per_packet']} cohesive component(s). "
                "The accepted plan, executable evidence, and independent quality gates are unchanged."
                + (" Workflow resumed." if resumed else "")
            )
        elif action == "answer":
            question_id = str(request.target_id or "").strip()
            answer = str(request.value or "").strip()
            if not question_id or not answer:
                raise ValueError("An answer requires the current question id and a non-empty value.")
            question = self._pending_question()
            if question is None or question["id"] != question_id:
                raise ValueError("That question is stale. Refresh the Workspace and answer the current question.")
            if question["source"] == "intake":
                self.runtime.answer_intake_question(question_id, answer)
            elif question["source"] == "ultra":
                self.runtime.answer_ultra_question(question_id, answer)
            else:
                self.runtime.answer_plan_question(question_id, answer)
        else:
            raise ValueError(f"unsupported workspace action: {action}")
        after = self.events.latest_sequence
        if goal is not None:
            self.store.append_event(
                "workspace.action.accepted",
                goal_id=goal.id,
                entity_type="workspace",
                entity_id=request.target_id or action,
                payload={"action": action, "action_fingerprint": request.action_fingerprint, "source": request.source, "actor": "user"},
            )
        return WorkspaceActionReceipt(
            accepted=True, action=action, source=request.source, duplicate=False,
            next_view="execution" if action in {"retry", "resume", "pause", "stop", "continue_local_model"} else self._requested_view,
            next_phase=self.runtime.workflow_runtime_snapshot().phase,
            event_sequence=max(after, self.store.latest_event_sequence()),
            message=action_message if action in {
                "approve_plan", "allow_tool_session", "switch_model", "continue_local_model",
                "reconfigure_protection", "reconfigure_mode", "reconfigure_concurrency",
            } else (
                "Approved by Web · Harness resuming saved action"
                if action in {"allow_tool", "allow_tool_session", "retry", "resume"}
                else action_message
            ),
        ).model_dump()

    @staticmethod
    def _queued_prompt_snapshot(item: Any) -> dict[str, Any]:
        payload = {
            "id": item.id,
            "sequence": item.sequence,
            "text": item.text,
            "mode": item.mode,
            "status": item.status.value,
            "goal_id": item.goal_id,
            "error": item.error,
            "created_at": item.created_at.isoformat(),
            "started_at": item.started_at.isoformat() if item.started_at else None,
        }
        return payload

    def queue_snapshot(self) -> dict[str, Any]:
        items = self.store.list_queued_prompts(
            self.session_id,
            include_terminal=False,
            limit=10,
        )
        return {
            "items": [self._queued_prompt_snapshot(item) for item in items],
            "pending_count": sum(
                item.status is QueuedPromptStatus.PENDING for item in items
            ),
            "capacity": 10,
        }

    def enqueue_queue_prompt(self, text: str, mode: str | None = None) -> dict[str, Any]:
        goal = self._goal()
        if not self._can_manage_queue(goal):
            raise ValueError(
                "Future requests can be added only while a project is active or completed."
            )
        normalized_text = re.sub(r"\s+", " ", str(text or "")).strip().casefold()
        if normalized_text == re.sub(r"\s+", " ", goal.objective).strip().casefold():
            return {
                "queued": False,
                "duplicate": True,
                "duplicate_of": "active_request",
                "item": None,
                "queue": self.queue_snapshot(),
            }
        for existing in self.store.list_queued_prompts(
            self.session_id,
            include_terminal=False,
            limit=10,
        ):
            if normalized_text == re.sub(
                r"\s+", " ", existing.text
            ).strip().casefold():
                return {
                    "queued": False,
                    "duplicate": True,
                    "duplicate_of": "queued_prompt",
                    "item": self._queued_prompt_snapshot(existing),
                    "queue": self.queue_snapshot(),
                }
        session = self.store.get_workflow_session(self.session_id)
        selected_mode = mode or str(session["session_mode"])
        item = self.store.enqueue_prompt(self.session_id, text, selected_mode)
        self.events.publish(
            "prompt.queued",
            "A new request was added to Up next.",
            session_id=self.session_id,
            prompt_id=item.id,
            sequence=item.sequence,
            mode=item.mode,
            source="local_web",
            actor="user",
        )
        return {
            "queued": True,
            "duplicate": False,
            "item": self._queued_prompt_snapshot(item),
            "queue": self.queue_snapshot(),
        }

    def reorder_queue(self, ordered_ids: Iterable[str]) -> dict[str, Any]:
        goal = self._goal()
        if not self._can_manage_queue(goal):
            raise ValueError(
                "Future requests can be reordered only while a project is active or completed."
            )
        items = self.store.reorder_pending_prompts(self.session_id, ordered_ids)
        self.events.publish(
            "prompt.queue_reordered",
            "Waiting requests were reordered.",
            session_id=self.session_id,
            ordered_ids=list(ordered_ids),
            source="local_web",
            actor="user",
        )
        return {
            "reordered": True,
            "queue": {
                "items": [self._queued_prompt_snapshot(item) for item in items],
                "pending_count": sum(
                    item.status is QueuedPromptStatus.PENDING for item in items
                ),
                "capacity": 10,
            },
        }

    def output_snapshot(self) -> dict[str, Any]:
        """Return the latest finished-task handoff for the standalone Output page."""

        session = self.store.get_workflow_session(self.session_id)
        state = dict(session.get("state") or {})
        raw = state.get("latest_output")
        if not isinstance(raw, Mapping):
            return {
                "session_id": self.session_id,
                "status": "empty",
                "title": "No output yet",
                "message": "The latest task has not published a final result.",
                "copy_sections": [],
                "assets": [],
                "created_at": None,
            }
        output = dict(raw)
        stored_status = str(output.get("status") or "ready").casefold()
        # "Latest output" describes that immutable handoff, not the liveness
        # of a later chat turn.  Reusing session.run_state here made a finished
        # artifact flip back to Working or Needs attention during unrelated work.
        display_status = stored_status
        message = str(output.get("message") or "")
        sanitizer = getattr(self.runtime, "_sanitize_completed_action_text", None)
        if display_status == "ready" and callable(sanitizer):
            # Backward compatibility for Output envelopes published before
            # the evidence-complete message synchronizer existed.
            message = str(sanitizer(message))
        assets = []
        for item in output.get("assets") or ():
            if not isinstance(item, Mapping):
                continue
            asset = dict(item)
            asset_id = str(asset.get("id") or "")
            if not asset_id:
                continue
            asset["url"] = (
                f"/api/sessions/{self.session_id}/output/assets/{asset_id}"
            )
            asset["download_url"] = asset["url"] + "?download=1"
            assets.append(asset)
        return {
            "session_id": self.session_id,
            "status": display_status,
            "output_id": str(output.get("output_id") or ""),
            "title": str(output.get("title") or "Task output"),
            "message": message,
            "copy_sections": [
                dict(item)
                for item in output.get("copy_sections") or ()
                if isinstance(item, Mapping)
            ],
            "assets": assets,
            "created_at": output.get("created_at"),
        }

    def output_asset_path(self, asset_id: str) -> Path:
        """Resolve an asset only when the latest Output envelope owns it."""

        wanted = str(asset_id or "").strip()
        snapshot = self.output_snapshot()
        selected = next(
            (
                item
                for item in snapshot.get("assets") or ()
                if str(item.get("id") or "") == wanted
            ),
            None,
        )
        if selected is None:
            raise NotFoundError(f"output asset not found: {wanted}")
        workspace = Path(self.runtime.workspace).resolve(strict=True)
        candidate = (workspace / str(selected.get("path") or "")).resolve(strict=True)
        try:
            candidate.relative_to(workspace)
        except ValueError as exc:
            raise NotFoundError("output asset is outside this project") from exc
        if not candidate.is_file():
            raise NotFoundError("output asset is no longer available")
        return candidate

    def _runtime_control_snapshot(
        self,
        goal: Any,
        runtime_snapshot: Any,
    ) -> dict[str, Any]:
        """Project one truthful pause/resume state for every local UI.

        A model/coordinator pass can be recomputed from its durable input, so it
        is cooperatively pausable.  An in-flight shell or process boundary must
        reach its terminal result first; interrupting it would make the saved
        checkpoint lie about external side effects.
        """

        phase = str(getattr(runtime_snapshot, "phase", "") or "").casefold()
        waiting_on = str(
            getattr(runtime_snapshot, "waiting_on", "") or ""
        ).casefold()
        last_tool = str(
            getattr(runtime_snapshot, "last_tool", "") or ""
        ).casefold()
        running_tools: list[str] = []
        if goal is not None:
            try:
                running_tools = [
                    str(item.get("tool_name") or "").strip().casefold()
                    for item in self.store.list_actions(goal.id, status="running")
                    if str(item.get("tool_name") or "").strip()
                ]
            except Exception:
                running_tools = []

        non_interruptible_tools = {
            "run_command",
            "run_bash",
            "install_dependencies",
            "start_process",
            "stop_process",
        }
        blocking_tool = next(
            (name for name in running_tools if name in non_interruptible_tools),
            "",
        )
        if (
            not blocking_tool
            and last_tool in non_interruptible_tools
            and waiting_on in {"tool", "process"}
        ):
            blocking_tool = last_tool

        pause_pending = bool(
            goal is not None and goal.metadata.get("pause_requested")
        )
        paused = bool(
            goal is not None
            and goal.status is GoalStatus.PAUSED
            and phase == "paused"
        )
        active = bool(
            goal is not None
            and goal.status
            in {
                GoalStatus.DISCOVERING,
                GoalStatus.RUNNING,
                GoalStatus.REVISING,
                GoalStatus.VERIFYING,
                GoalStatus.REVIEWING,
                GoalStatus.RECOVERING,
            }
            and phase
            not in {
                "awaiting_approval",
                "waiting_for_approval",
                "paused",
                "completed",
                "ready",
            }
        )

        if blocking_tool and active:
            state = "waiting_for_command"
        elif pause_pending:
            state = "pause_pending"
        elif paused:
            state = "paused"
        elif active:
            state = "pausable"
        else:
            state = "idle"
        return {
            "state": state,
            "active": active,
            "can_pause": bool(active and not blocking_tool and not pause_pending),
            "can_resume": paused,
            "blocking_operation": blocking_tool,
            "checkpoint": (
                "waiting_for_command"
                if blocking_tool and active
                else "pending"
                if pause_pending
                else "saved"
                if paused
                else "recomputable"
                if active
                else "idle"
            ),
        }

    def workspace_context(self) -> dict[str, Any]:
        goal = self._workspace_goal()
        goal_is_terminal = bool(
            goal is not None
            and goal.status in {GoalStatus.COMPLETED, GoalStatus.CANCELLED}
        )
        session = self.store.get_workflow_session(self.session_id)
        session_state = dict(session.get("state") or {})
        pending_raw = session_state.get("pending_semantic_turn")
        pending_semantic = (
            dict(pending_raw)
            if isinstance(pending_raw, Mapping)
            and str(pending_raw.get("status") or "").casefold() != "completed"
            else None
        )
        pending_objective = str(
            (pending_semantic or {}).get("original_input") or ""
        ).strip()
        pending_provider_boundary = bool(
            pending_semantic
            and str(pending_semantic.get("status") or "").casefold()
            == "awaiting_provider"
        )
        retry_not_before_raw = (pending_semantic or {}).get("retry_not_before")
        try:
            retry_not_before = (
                float(retry_not_before_raw)
                if retry_not_before_raw is not None
                else None
            )
        except (TypeError, ValueError):
            retry_not_before = None
        semantic_auto_recovery = bool(
            pending_provider_boundary
            and (
                (pending_semantic or {}).get("auto_resumable")
                or int((pending_semantic or {}).get("execution_retry_attempts") or 0) > 0
                or int((pending_semantic or {}).get("full_auto_retry_attempts") or 0) > 0
            )
        )
        runtime_snapshot = self.runtime.workflow_runtime_snapshot()
        try:
            runtime_heartbeat_fresh = float(runtime_snapshot.heartbeat_age) <= 60.0
        except (TypeError, ValueError):
            runtime_heartbeat_fresh = False
        ultra_session = getattr(self.runtime, "ultra_session", None)
        in_memory_worker_active = bool(
            (ultra_session is not None and getattr(ultra_session, "running", False))
            or getattr(self.runtime, "_active_provider_abandon", None) is not None
        )
        runtime_recovery_active = bool(
            in_memory_worker_active
            or (
                runtime_heartbeat_fresh
                and (
                    str(runtime_snapshot.liveness or "").casefold()
                    in {"starting", "working", "running", "retrying"}
                    or str(runtime_snapshot.phase or "").casefold()
                    in {"starting", "working", "running", "recovering", "retrying"}
                )
            )
        )
        semantic_retry_scheduled = bool(
            retry_not_before is not None and retry_not_before > time.time()
        )
        # A stale retry counter is historical evidence, not live work. Once a
        # scheduled time has passed and no worker owns the stage, expose the
        # recovery controls instead of displaying an endless "Retrying" state.
        semantic_auto_recovery = bool(
            semantic_auto_recovery
            and (semantic_retry_scheduled or runtime_recovery_active)
        )
        tool_approval: dict[str, Any] | None = None
        if goal is not None and not goal_is_terminal:
            try:
                pending = dict(goal.metadata.get("pending_tool_approval") or {})
                pending_fingerprint = str(pending.get("action_fingerprint") or "")
                pending_decision = str(pending.get("decision") or "").casefold()
                requested_sequence = int(pending.get("requested_sequence") or 0)
                recent = self.store.list_recent_events(goal.id, limit=200)
                accepted_fingerprints = {
                    str(event.payload.get("action_fingerprint") or "")
                    for event in recent
                    if (not requested_sequence or int(event.sequence or 0) >= requested_sequence)
                    and (
                        event.event_type == "approval.received"
                        or (
                            event.event_type == "workspace.action.accepted"
                            and str(event.payload.get("action") or "")
                            in {"allow_tool", "allow_tool_session", "deny_tool"}
                        )
                    )
                }
                accepted_fingerprints.discard("")
                if pending_fingerprint and pending_fingerprint not in accepted_fingerprints and pending_decision not in {
                    "allow", "allow_once", "allow_session", "deny", "reject"
                }:
                    arguments = pending.get("arguments")
                    tool_approval = {
                        "state": "waiting",
                        "tool": str(pending.get("tool") or "action"),
                        "risk": str(pending.get("risk") or "risky"),
                        "action_fingerprint": pending_fingerprint,
                        "arguments": arguments if isinstance(arguments, Mapping) else {},
                        "policy_group": str(pending.get("policy_group") or ""),
                        "policy_reason": str(pending.get("policy_reason") or ""),
                        "policy_scope": str(pending.get("policy_scope") or "project"),
                    }
                elif not pending_fingerprint:
                    # Compatibility for older saved sessions that emitted the
                    # request before durable pending approval metadata existed.
                    resolved_after: set[str] = set()
                    for event in reversed(recent):
                        if event.event_type == "approval.received":
                            fingerprint = str(event.payload.get("action_fingerprint") or "")
                            if fingerprint:
                                resolved_after.add(fingerprint)
                            continue
                        if event.event_type != "approval.requested":
                            continue
                        event_payload = dict(event.payload or {})
                        fingerprint = str(event_payload.get("action_fingerprint") or "")
                        if not fingerprint or fingerprint in resolved_after:
                            continue
                        tool_approval = {
                            "state": "waiting",
                            "tool": str(event_payload.get("tool") or event.entity_id or "action"),
                            "risk": str(event_payload.get("risk") or "risky"),
                            "action_fingerprint": fingerprint,
                            "arguments": {},
                        }
                        break
            except Exception:
                tool_approval = None
        queue = self.queue_snapshot()
        required_view: str | None = None
        checkpoint_id: str | None = None
        review_badge = 0
        plan_badge = 0
        if goal is None and pending_semantic is not None:
            # Semantic intake is already a durable request even before the
            # Goal row exists.  Route the browser to its saved planning
            # surface so a newly opened Web workspace cannot offer a second
            # empty composer for the same request.
            required_view = "plan"
            checkpoint_id = str(pending_semantic.get("turn_id") or "") or None
            plan_badge = 1
        elif goal is not None and not goal_is_terminal:
            run = self.store.get_active_ultra_run(goal.id)
            if run is not None:
                change_sets = self.store.list_change_sets(run.id)
                reviewable = [
                    item
                    for item in change_sets
                    if item.status in REVIEWABLE_CHANGE_SET_STATES
                    and not (
                        item.status is ChangeSetStatus.BLOCKED
                        and bool(item.metadata.get("latest_user_review"))
                    )
                ]
                if reviewable:
                    required_view = "review"
                    checkpoint_id = reviewable[-1].id
                    review_badge = 1
            if (
                required_view is None
                and goal.status is GoalStatus.AWAITING_PLAN_APPROVAL
            ):
                required_view = "plan"
                plan_badge = 1
        # A durable RUNNING goal owns the truth.  A stale plan badge must not
        # make the browser claim that approval is still pending.
        # Pending boundaries are transient control-plane state.  A terminal
        # Goal always wins over stale question, approval, review, and recovery
        # metadata left behind by an interrupted final persistence step.
        pending_question = None if goal_is_terminal else self._pending_question()
        pending_failure_kind = str(
            (pending_semantic or {}).get("failure_kind")
            or runtime_snapshot.failure_kind
            or ""
        ).casefold()
        pending_envelope = (pending_semantic or {}).get("model_capability_envelope")
        pending_is_local = isinstance(pending_envelope, Mapping) and str(
            pending_envelope.get("execution_class") or ""
        ).casefold() == "local"
        goal_recovery_raw = (
            dict(goal.metadata.get("provider_recovery") or {})
            if goal is not None
            and not goal_is_terminal
            and isinstance(goal.metadata.get("provider_recovery"), Mapping)
            and goal.metadata.get("provider_recovery")
            else (
                dict(goal.metadata.get("harness_recovery") or {})
                if goal is not None
                and not goal_is_terminal
                and isinstance(goal.metadata.get("harness_recovery"), Mapping)
                else {}
            )
        )
        goal_retry_not_before_raw = (
            goal.metadata.get("retry_not_before") if goal is not None else None
        )
        try:
            goal_retry_scheduled = bool(
                goal_retry_not_before_raw is not None
                and float(goal_retry_not_before_raw) > time.time()
            )
        except (TypeError, ValueError, OSError):
            goal_retry_scheduled = False
        goal_auto_recovery = bool(
            goal is not None
            and not str(goal.metadata.get("waiting_question") or "").strip()
            and (goal.metadata.get("auto_retryable") or goal_recovery_raw.get("auto_resumable"))
            and (goal_retry_scheduled or runtime_recovery_active)
        )
        if goal_is_terminal:
            completed = goal.status is GoalStatus.COMPLETED
            attention = {
                "state": "complete" if completed else "stopped",
                "eyebrow": "Project complete" if completed else "Workflow stopped",
                "title": (
                    "The workflow has finished"
                    if completed
                    else "The workflow is no longer running"
                ),
                "body": (
                    "The final plan and execution evidence remain available for inspection."
                    if completed
                    else "Saved history and any recorded evidence remain available for inspection."
                ),
                "action": None,
            }
        elif tool_approval is not None:
            attention = {
                "state": "waiting",
                "eyebrow": "Approval required",
                "title": f"Allow {tool_approval['tool'].replace('_', ' ')}?",
                "body": "The harness is waiting before running this computer action. Allow it once, allow matching actions for this session, or deny it.",
                "action": {"label": "Open approval", "view": "agents"},
            }
        elif pending_question is not None:
            attention = {
                "state": "waiting",
                "eyebrow": "Your answer is needed",
                "title": "Answer one planning question",
                "body": pending_question["question"],
                "action": None,
            }
        elif required_view == "review":
            attention = {
                "state": "waiting",
                "eyebrow": "Your decision is needed",
                "title": "Changes need your attention",
                "body": "Resolve every changed file. Approved work continues; requested changes start a fixer.",
                "action": {"label": "Open changes", "view": "review"},
            }
        elif required_view == "plan" and goal is not None:
            attention = {
                "state": "waiting",
                "eyebrow": "Your decision is needed",
                "title": "Plan ready to start",
                "body": "You can edit this revision, save a draft, or approve it once.",
                "action": {"label": "Open plan", "view": "plan"},
            }
        elif pending_semantic is not None:
            if semantic_auto_recovery:
                attention = {
                    "state": "working",
                    "eyebrow": "Recovering",
                    "title": "The saved request will retry automatically",
                    "body": "The exact stage is saved and Execution will retry it after backoff; no prompt or manual retry is needed.",
                    "action": {"label": "Open saved request", "view": "plan"},
                }
            elif pending_provider_boundary:
                if pending_failure_kind == "quota":
                    boundary_eyebrow = "Provider limit reached"
                    boundary_title = "The provider limit is exhausted"
                    boundary_body = (
                        "The exact request is saved. Change the model/provider or retry "
                        "after the limit resets; no workspace changes were made."
                    )
                elif pending_failure_kind == "rate_limit":
                    boundary_eyebrow = "Provider is rate limited"
                    boundary_title = "The provider asked us to wait"
                    boundary_body = (
                        "The exact request is saved and will not be duplicated. Retry "
                        "after the shown backoff or change the model."
                    )
                elif pending_failure_kind == "contract":
                    boundary_eyebrow = "Model response needs repair"
                    boundary_title = "The saved response was not structured correctly"
                    boundary_body = (
                        "The request is saved at the same stage. Retry uses one targeted "
                        "repair and a smaller packet; no incomplete plan is accepted."
                    )
                elif pending_failure_kind == "transport" and pending_is_local:
                    boundary_eyebrow = "Local runner unavailable"
                    boundary_title = "The local model is not reachable"
                    boundary_body = (
                        "The exact request is saved. Start the local runner or change "
                        "model; no workspace changes were made."
                    )
                else:
                    boundary_eyebrow = "Saved provider checkpoint"
                    boundary_title = "The saved request needs recovery"
                    boundary_body = _public_workflow_reason(
                        pending_semantic.get("last_error")
                        or runtime_snapshot.reason,
                        failure_kind=pending_failure_kind,
                        local=pending_is_local,
                    )
                attention = {
                    "state": "blocked",
                    "eyebrow": boundary_eyebrow,
                    "title": boundary_title,
                    "body": boundary_body,
                    "action": {"label": "Open saved request", "view": "plan"},
                }
            else:
                attention = {
                    "state": "working",
                    "eyebrow": "Request already submitted",
                    "title": "The saved request is being prepared",
                    "body": "The exact prompt is durable. Do not submit it again; this view updates when planning advances.",
                    "action": {"label": "Open saved request", "view": "plan"},
                }
        elif goal is None:
            attention = {
                "state": "idle",
                "eyebrow": "Plan your next request",
                "title": "Describe what you want to change",
                "body": "The request will be inspected and planned. Nothing runs until you choose Approve & work.",
                "action": {"label": "Write a plan request", "view": "plan"},
            }
        elif goal_auto_recovery:
            recovery_stage = str(goal_recovery_raw.get("stage") or "saved stage").replace("_", " ")
            recovery_attempt = int(
                goal_recovery_raw.get("attempts")
                or goal_recovery_raw.get("attempt")
                or goal.metadata.get("consecutive_retries")
                or 1
            )
            next_retry = goal_recovery_raw.get("retry_not_before") or goal.metadata.get(
                "retry_not_before"
            )
            try:
                retry_suffix = (
                    f" Next attempt: {datetime.fromtimestamp(float(next_retry), tz=timezone.utc).astimezone().strftime('%H:%M:%S')}."
                    if next_retry
                    else ""
                )
            except (TypeError, ValueError, OSError):
                retry_suffix = " A bounded retry is scheduled."
            attention = {
                "state": "working",
                "eyebrow": "Recovering",
                "title": f"Retrying {recovery_stage}",
                "body": (
                    f"Attempt {recovery_attempt} with {self.runtime.model_name}. "
                    f"{_public_workflow_reason(goal_recovery_raw.get('last_error') or goal_recovery_raw.get('reason') or goal.metadata.get('retry_reason') or '')}"
                    f"{retry_suffix}"
                ).strip(),
                "action": None,
            }
        elif (
            runtime_snapshot.phase
            in {"paused", "waiting_for_approval", "awaiting_approval"}
            or (
                goal.status
                in {GoalStatus.BLOCKED, GoalStatus.PAUSED, GoalStatus.RECOVERING}
                and not runtime_recovery_active
            )
        ):
            blocker = _public_workflow_reason(
                goal.metadata.get("waiting_question")
                or goal.metadata.get("retry_reason")
                or runtime_snapshot.reason
                or "The saved workflow is paused at a safe checkpoint.",
                failure_kind=str(runtime_snapshot.failure_kind or ""),
                local=self.runtime.execution_class == "local",
            )
            attention = {
                "state": "blocked",
                "eyebrow": "Workflow needs attention",
                "title": "The workflow is paused",
                "body": blocker,
                "action": None,
            }
        else:
            attention = {
                "state": "working",
                "eyebrow": "System is working",
                "title": "No action is required from you",
                "body": "You can inspect progress or add a request for after the current work.",
                "action": None,
            }
        required_action: dict[str, Any] | None = None
        action = attention.get("action") if isinstance(attention, Mapping) else None
        if tool_approval is not None:
            required_action = {
                "kind": "allow_tool",
                "label": "Allow once",
                "description": f"Allow {tool_approval['tool'].replace('_', ' ')} to run in the approved workspace.",
                "consequence": "Allow once resumes only this action. Session access covers matching actions until this session ends. Deny leaves the workflow paused.",
                "target_view": "execution",
                "fingerprint": tool_approval.get("action_fingerprint", ""),
                "owner": "user",
            }
        elif pending_question is not None:
            required_action = {
                "kind": "answer",
                "label": "Submit answer",
                "description": pending_question["question"],
                "consequence": "The saved planning stage resumes after this answer is recorded.",
                "target_view": "plan",
                "fingerprint": pending_question["id"],
                "owner": "user",
                "question": pending_question,
            }
        elif required_view == "plan" and goal is not None:
            pending_plan = self.store.get_latest_plan(goal.id) if goal is not None else None
            saved_guidance = bool(self.store.list_evidence(goal.id, kind="guidance"))
            required_action = {
                "kind": "approve_plan",
                "label": "Approve & work",
                "description": "Accept the current plan revision and start the same workflow.",
                "consequence": "The revision becomes read-only and execution begins.",
                "target_view": "plan",
                "fingerprint": str((pending_plan.fingerprint if pending_plan else "") or (goal.metadata if goal else {}).get("plan_fingerprint") or ""),
                "owner": "user",
                "alternatives": (
                    [{"kind": "replan", "label": "Replan with guidance"}]
                    if saved_guidance
                    else []
                ),
            }
        elif attention.get("state") == "blocked":
            pending_refinement = bool(
                goal is not None
                and (
                    any(
                        isinstance(item, Mapping)
                        and str(item.get("status") or "pending").casefold() == "pending"
                        for item in goal.metadata.get("refinement_actions", ())
                    )
                    or bool(self.store.list_evidence(goal.id, kind="guidance"))
                )
            )
            verification_retry_state = dict(
                (goal.metadata if goal is not None else {}).get(
                    "verification_retry_state"
                )
                or {}
            )
            workflow_stage_checkpoint = dict(
                (goal.metadata if goal is not None else {}).get(
                    "workflow_stage_checkpoint"
                )
                or {}
            )
            quality_retry_exhausted = bool(
                goal is not None
                and not goal_auto_recovery
                and str(goal.metadata.get("recovery_kind") or "").casefold()
                == "quality"
                and (
                    str(goal.metadata.get("recovery_strategy") or "").casefold()
                    == "await_cloud_or_harness_state_change"
                    or str(
                        workflow_stage_checkpoint.get("recovery_disposition") or ""
                    ).casefold()
                    == "await_cloud_or_harness_state_change"
                    or bool(goal_recovery_raw.get("cloud_pool_exhausted"))
                )
            )
            retry_exhausted = bool(
                verification_retry_state.get("exhausted")
                or quality_retry_exhausted
            )
            required_action = {
                "kind": "switch_model" if retry_exhausted else "retry",
                "label": (
                    "Change model and continue"
                    if retry_exhausted
                    else "Retry saved stage"
                ),
                "description": str(attention.get("body") or "Retry the saved stage."),
                "consequence": (
                    (
                        "The bounded quality strategies and compatible provider pool are exhausted. Choose a materially different model for one fresh attempt without replaying accepted mutations."
                        if quality_retry_exhausted
                        else "The identical verification result was already reproduced. Choose a materially different model for one fresh bounded attempt."
                    )
                    if retry_exhausted
                    else "The same stage resumes without replaying accepted mutations."
                ),
                "target_view": "execution",
                "fingerprint": "",
                "owner": "user",
                "retry_exhausted": retry_exhausted,
                "retry_attempts": int(
                    verification_retry_state.get("attempts")
                    or (
                        goal.metadata.get("in_scope_quality_revision_attempts")
                        if goal is not None and quality_retry_exhausted
                        else 0
                    )
                    or 0
                ),
                "alternatives": (
                    [
                        {"kind": "inspect", "label": "Inspect details"},
                        {"kind": "stop", "label": "Keep paused"},
                    ]
                    if retry_exhausted
                    else [
                        *(
                            [{"kind": "replan", "label": "Replan with guidance"}]
                            if pending_refinement
                            else []
                        ),
                        {"kind": "switch_model", "label": "Change model"},
                        {"kind": "inspect", "label": "Inspect details"},
                        {"kind": "stop", "label": "Keep paused"},
                    ]
                ),
            }
        local_policy = (
            dict(goal.metadata.get("local_continuation_policy") or {})
            if goal is not None
            else {}
        )
        local_abstraction = dict(local_policy.get("abstraction") or {})
        local_quality_floor = dict(local_policy.get("quality_floor") or {})
        local_continuation = (
            {
                "active": True,
                "model": str(local_policy.get("model") or ""),
                "provider": str(local_policy.get("provider") or ""),
                "abstraction_level": str(local_abstraction.get("level") or "bounded"),
                "remaining_tasks": len(local_policy.get("remaining_task_packets") or ()),
                "quality_gates_unchanged": bool(
                    local_quality_floor.get("completion_gates_unchanged")
                ),
            }
            if local_policy
            else None
        )
        provider_recovery = None if goal_is_terminal else (
            _public_provider_recovery(
                goal_recovery_raw,
                failure_kind=pending_failure_kind or str(runtime_snapshot.failure_kind or ""),
                local=self.runtime.execution_class == "local",
            )
            if goal is not None and goal_recovery_raw
            else (
                _public_provider_recovery({
                    "state": "recovering" if semantic_auto_recovery else "paused",
                    "automatic_fallback": False,
                    "auto_resumable": semantic_auto_recovery,
                    "full_auto_retry_attempts": int(
                        (pending_semantic or {}).get("full_auto_retry_attempts") or 0
                    ),
                    "attempts": int(
                        (pending_semantic or {}).get("execution_retry_attempts")
                        or (pending_semantic or {}).get("full_auto_retry_attempts")
                        or 0
                    ),
                    "stage": str((pending_semantic or {}).get("stage") or "routing"),
                    "model": str((pending_semantic or {}).get("attempt_model") or self.runtime.model_name),
                    "retry_not_before": retry_not_before,
                    "last_error": str((pending_semantic or {}).get("last_error") or ""),
                }, failure_kind=pending_failure_kind or str(runtime_snapshot.failure_kind or ""), local=pending_is_local)
                if pending_provider_boundary
                else None
            )
        )
        if (
            isinstance(provider_recovery, dict)
            and goal is not None
            and not goal_auto_recovery
        ):
            provider_recovery["auto_resumable"] = False
            if str(provider_recovery.get("state") or "").casefold() in {
                "recovering",
                "retrying",
                "waiting",
            }:
                provider_recovery["state"] = "paused"
        with self._lock:
            requested_view = self._requested_view
        latest_plan = self.store.get_latest_plan(goal.id) if goal is not None else None
        runtime_payload = runtime_snapshot.to_dict()
        runtime_payload["execution_class"] = self.runtime.execution_class
        model_use_raw = session_state.get("model_use")
        runtime_payload["model_use"] = (
            dict(model_use_raw) if isinstance(model_use_raw, Mapping) else {}
        )
        raw_runtime_reason = str(runtime_snapshot.reason or "").strip()
        runtime_payload["reason"] = (
            _public_workflow_reason(
                raw_runtime_reason,
                failure_kind=str(runtime_snapshot.failure_kind or pending_failure_kind or ""),
                local=self.runtime.execution_class == "local",
            )
            if raw_runtime_reason
            else ""
        )
        raw_active_operation = str(runtime_snapshot.active_operation or "").strip()
        runtime_payload["active_operation"] = (
            _public_workflow_reason(
                raw_active_operation,
                failure_kind=str(runtime_snapshot.failure_kind or pending_failure_kind or ""),
                local=self.runtime.execution_class == "local",
            )
            if raw_active_operation
            else ""
        )
        runtime_payload["control"] = self._runtime_control_snapshot(
            goal,
            runtime_snapshot,
        )
        current_plan = {
            "revision": latest_plan.revision if latest_plan is not None else None,
            "approved_revision": (
                goal.active_plan_revision if goal is not None else None
            ),
            "status": latest_plan.status.value if latest_plan is not None else "preparing",
            "summary": (
                latest_plan.summary
                if latest_plan is not None
                else pending_objective
                or (goal.objective if goal is not None else "")
            ),
            "tasks": [
                {
                    "id": task.id,
                    "title": task.title,
                    "description": _public_task_description(task.description),
                    "status": task.status.value,
                    "dependencies": list(task.depends_on),
                }
                for task in (latest_plan.tasks if latest_plan is not None else ())
            ],
        }
        # Terminal `/todo`, the compact TUI checklist, and this Web list all
        # consume the same durable projection.  Do not independently infer
        # status from plan tasks here: Ultra work nodes supersede those rows.
        # The plan is the one user approval boundary.  Its rows become an
        # agent-owned execution checklist only after an accepted revision is
        # active; pending plan rows are review content, not user-approved
        # micro-actions.
        todo_items = (
            [dict(item) for item in runtime_snapshot.task_items]
            if goal is not None and goal.active_plan_revision is not None
            else []
        )
        goal_progress = dict(runtime_snapshot.goal_progress or {})
        todo = {
            "items": todo_items,
            "total": len(todo_items),
            "done": int(goal_progress.get("done") or 0),
            "working": int(goal_progress.get("working") or 0),
            "blocked": int(goal_progress.get("blocked") or 0),
            "pending": int(goal_progress.get("pending") or 0),
            "completion_percent": int(goal_progress.get("completion_percent") or 0),
            "verification_percent": int(goal_progress.get("verification_percent") or 0),
            "verified_units": int(goal_progress.get("verified_units") or 0),
            "total_units": int(goal_progress.get("total_units") or 0),
            "evidence": list(goal_progress.get("evidence") or ()),
            "plan_revision": goal_progress.get("plan_revision"),
            "approved_plan_revision": goal_progress.get("approved_plan_revision"),
            "latest_plan_revision": goal_progress.get("latest_plan_revision"),
            "pending_plan_revision": goal_progress.get("pending_plan_revision"),
            "projection_basis": str(goal_progress.get("projection_basis") or ""),
        }
        payload = {
            "session_id": self.session_id,
            "session_short": self.session_id[:8],
            "requested_view": requested_view,
            "required_view": required_view,
            "current_view": required_view or requested_view,
            "checkpoint_id": checkpoint_id,
            "goal": (
                {
                    "id": goal.id,
                    "objective": goal.objective,
                    "status": (
                        "paused"
                        if goal.status is GoalStatus.RUNNING
                        and runtime_snapshot.phase
                        in {"paused", "retrying", "waiting_for_process"}
                        else "waiting"
                        if runtime_snapshot.phase == "waiting_for_approval"
                        else goal.status.value
                    ),
                    "plan_revision": (
                        goal.active_plan_revision
                        or (latest_plan.revision if latest_plan is not None else None)
                    ),
                    "updated_at": goal.updated_at.isoformat(),
                }
                if goal is not None
                else (
                    {
                        "id": str(pending_semantic.get("turn_id") or "pending-semantic"),
                        "objective": pending_objective,
                        "status": "paused" if pending_provider_boundary else "discovering",
                        "plan_revision": None,
                        "provisional": True,
                    }
                    if pending_semantic is not None
                    else None
                )
            ),
            "mode": _public_interaction_mode(self.runtime.interaction_mode.value),
            "runtime": runtime_payload,
            "route": runtime_snapshot.route,
            "execution_strategy": runtime_snapshot.execution_strategy,
            "phase": runtime_snapshot.phase,
            "waiting_on": runtime_snapshot.waiting_on,
            "resume_action": runtime_snapshot.resume_action,
            "tool_approval": tool_approval,
            "attention": attention,
            "navigation": {
                "thread": {"badge": max(plan_badge, review_badge)},
                "plan": {"badge": plan_badge},
                "review": {"badge": review_badge},
                "agents": {"badge": 0},
                "execution": {"badge": 0},
                "history": {"badge": 0},
            },
            "capabilities": {
                "can_manage_queue": (
                    goal is not None
                    and self._can_manage_queue(goal)
                ),
                "can_open_execution": goal is not None or pending_semantic is not None,
                "can_submit_plan_request": goal is None and pending_semantic is None,
            },
            "queue": queue,
            "current_plan": current_plan,
            "todo": todo,
            "updated_at": _iso_now(),
            "control_surface": "web",
            "required_action": required_action,
            "pending_question": pending_question,
            "workflow_identity": {
                "session_revision": runtime_snapshot.session_revision,
                "content_revision": runtime_snapshot.content_revision,
                "attempt_id": runtime_snapshot.attempt_id,
                "attempt_state": runtime_snapshot.attempt_state,
                "attempt_model": runtime_snapshot.attempt_model,
                "retry_at": runtime_snapshot.retry_at,
                "failure_kind": runtime_snapshot.failure_kind,
                "local_adaptation_policy": dict(
                    runtime_snapshot.local_adaptation_policy
                ),
                "goal_id": (
                    goal.id
                    if goal
                    else str(pending_semantic.get("turn_id") or "") or None
                    if pending_semantic
                    else None
                ),
                "plan_revision": (
                    goal.active_plan_revision
                    or (latest_plan.revision if latest_plan is not None else None)
                ) if goal else None,
                "request_fingerprint": str(
                    (goal.metadata if goal else pending_semantic or {}).get(
                        "request_fingerprint"
                    )
                    or ""
                ),
            },
            "history_cursor": int(
                max(
                    int(runtime_snapshot.activity_sequence or 0),
                    0,
                    *(
                        int(event.sequence or 0)
                        for event in (
                            self.store.list_recent_events(goal.id, limit=1)
                            if goal is not None
                            else ()
                        )
                    ),
                )
            ),
            "local_continuation": local_continuation,
            "provider_recovery": provider_recovery,
            "project_sessions": self.sessions_index_snapshot(),
        }
        return WorkspaceContextPayload.model_validate(payload).model_dump()

    def resolve_tool_approval(self, action_fingerprint: str, decision: str) -> dict[str, Any]:
        """Resolve one exact pending tool approval through the owning runtime."""

        fingerprint = str(action_fingerprint or "").strip()
        value = str(decision or "").strip().casefold()
        if value not in {"allow", "approve", "allow_once", "allow_session", "deny", "reject"}:
            raise ValueError("decision must be Allow once, Allow this session, or Deny")
        resolver = getattr(self.runtime, "resolve_tool_approval", None)
        if not fingerprint or not callable(resolver) or not resolver(fingerprint, value):
            raise ValueError(
                "This approval is stale or is not visible in the owning terminal. Refresh and choose the current request."
            )
        allowed = value in {"allow", "approve", "allow_once", "allow_session"}
        resolved_decision = "allow_session" if value == "allow_session" else "allow" if allowed else "deny"
        return {"resolved": True, "decision": resolved_decision}

    def plan_snapshot(self) -> dict[str, Any]:
        goal = self._workspace_goal()
        runtime_snapshot = self.runtime.workflow_runtime_snapshot()
        runtime_payload = runtime_snapshot.to_dict()
        runtime_payload["execution_class"] = self.runtime.execution_class
        raw_runtime_reason = str(runtime_snapshot.reason or "").strip()
        runtime_payload["reason"] = (
            _public_workflow_reason(
                raw_runtime_reason,
                failure_kind=str(runtime_snapshot.failure_kind or ""),
                local=self.runtime.execution_class == "local",
            )
            if raw_runtime_reason
            else ""
        )
        raw_active_operation = str(runtime_snapshot.active_operation or "").strip()
        runtime_payload["active_operation"] = (
            _public_workflow_reason(
                raw_active_operation,
                failure_kind=str(runtime_snapshot.failure_kind or ""),
                local=self.runtime.execution_class == "local",
            )
            if raw_active_operation
            else ""
        )
        workflow_identity = {
            "session_revision": runtime_snapshot.session_revision,
            "content_revision": runtime_snapshot.content_revision,
            "attempt_id": runtime_snapshot.attempt_id,
            "attempt_state": runtime_snapshot.attempt_state,
            "attempt_model": runtime_snapshot.attempt_model,
            "retry_at": runtime_snapshot.retry_at,
            "failure_kind": runtime_snapshot.failure_kind,
            "provider_state": runtime_snapshot.provider_request_state,
            "local_adaptation_policy": dict(runtime_snapshot.local_adaptation_policy),
        }
        session = self.store.get_workflow_session(self.session_id)
        session_state = dict(session.get("state") or {})
        pending_raw = session_state.get("pending_semantic_turn")
        pending_semantic = (
            dict(pending_raw)
            if isinstance(pending_raw, Mapping)
            and str(pending_raw.get("status") or "").casefold() != "completed"
            else None
        )
        if goal is None and pending_semantic is not None:
            provider_boundary = (
                str(pending_semantic.get("status") or "").casefold()
                == "awaiting_provider"
            )
            objective = str(pending_semantic.get("original_input") or "")
            envelope = pending_semantic.get("model_capability_envelope")
            if not isinstance(envelope, Mapping):
                envelope = self.runtime.model_capability_envelope().to_dict()
            return {
                "session_id": self.session_id,
                "session_short": self.session_id[:8],
                "state": "preparing_plan",
                "goal_id": str(
                    pending_semantic.get("turn_id") or "pending-semantic"
                ),
                "objective": objective,
                "current_request": objective,
                "request_fingerprint": str(
                    pending_semantic.get("request_fingerprint") or ""
                ),
                "revision": None,
                "status": "blocked" if provider_boundary else "in_progress",
                "goal_status": "paused" if provider_boundary else "discovering",
                "session_mode": _public_interaction_mode(session["session_mode"]),
                "interaction_mode": _public_interaction_mode(
                    pending_semantic.get("interaction_mode")
                    or self.runtime.interaction_mode.value
                ),
                "summary": (
                    "The saved request needs a targeted retry before a plan can be created."
                    if provider_boundary
                    else "GA3BAD is preparing the first durable plan revision."
                ),
                "tasks": [],
                "global_constraints": [],
                "protected_paths": [],
                "draft": None,
                "capability_envelope": dict(envelope),
                "provider_recovery": _public_provider_recovery(
                    pending_semantic.get("provider_recovery") or {},
                    failure_kind=str(
                        pending_semantic.get("failure_kind")
                        or runtime_snapshot.failure_kind
                        or ""
                    ),
                    local=str(runtime_payload.get("execution_class") or "").casefold() == "local",
                ),
                "task_demand": dict(pending_semantic.get("task_demand") or {}),
                "strategy_decision": dict(
                    pending_semantic.get("strategy_decision") or {}
                ),
                "capabilities": {
                    "can_edit": False,
                    "can_save_draft": False,
                    "can_create_revision": False,
                    "can_approve": False,
                    "can_manage_queue": False,
                    "can_submit_request": False,
                    "can_increase_depth": False,
                },
                "queue": self.queue_snapshot(),
                "updated_at": _iso_now(),
                "connection": "connected",
                "runtime": runtime_payload,
                "workflow_identity": workflow_identity,
                "document": "",
                "team_preview": None,
            }
        if goal is None:
            envelope = self.runtime.model_capability_envelope()
            return {
                "session_id": self.session_id,
                "session_short": self.session_id[:8],
                "state": "new_request",
                "goal_id": None,
                "objective": "",
                "revision": None,
                "status": "draft",
                "goal_status": "idle",
                "session_mode": "ultra-plan",
                "interaction_mode": "ultra-plan",
                "summary": "",
                "tasks": [],
                "global_constraints": [],
                "protected_paths": [],
                "draft": None,
                "capability_envelope": envelope.to_dict(),
                "task_demand": None,
                "strategy_decision": None,
                "capabilities": {
                    "can_edit": False,
                    "can_save_draft": False,
                    "can_create_revision": False,
                    "can_approve": False,
                    "can_manage_queue": False,
                    "can_submit_request": True,
                    "can_increase_depth": False,
                },
                "queue": self.queue_snapshot(),
                "updated_at": _iso_now(),
                "connection": "connected",
                "runtime": runtime_payload,
                "workflow_identity": workflow_identity,
                "document": "",
                "team_preview": None,
            }
        plan = self.store.get_latest_plan(goal.id)
        projected_goal_status = (
            "paused"
            if goal.status is GoalStatus.RUNNING
            and runtime_snapshot.phase
            in {"paused", "retrying", "waiting_for_process"}
            else "waiting"
            if runtime_snapshot.phase == "waiting_for_approval"
            else goal.status.value
        )
        if plan is None:
            session = self.store.get_workflow_session(self.session_id)
            session_mode = str(session["session_mode"])
            goal_blocked = projected_goal_status in {
                "paused",
                "blocked",
                "cancelled",
                "waiting",
            }
            return {
                "session_id": self.session_id,
                "session_short": self.session_id[:8],
                "state": "preparing_plan",
                "goal_id": goal.id,
                "objective": goal.objective,
                "current_request": goal.objective,
                "request_fingerprint": str(goal.metadata.get("request_fingerprint") or ""),
                "revision": None,
                "status": "blocked" if goal_blocked else "in_progress",
                "goal_status": projected_goal_status,
                "session_mode": _public_interaction_mode(session_mode),
                "interaction_mode": _public_interaction_mode(self.runtime.interaction_mode.value),
                "summary": "GA3BAD is preparing the first durable plan revision.",
                "tasks": [],
                "global_constraints": [],
                "protected_paths": [],
                "draft": None,
                "capability_envelope": dict(
                    goal.metadata.get("model_capability_envelope")
                    or self.runtime.model_capability_envelope().to_dict()
                ),
                "provider_recovery": _public_provider_recovery(
                    goal.metadata.get("provider_recovery") or {},
                    failure_kind=str(runtime_snapshot.failure_kind or ""),
                    local=str(runtime_payload.get("execution_class") or "").casefold() == "local",
                ),
                "task_demand": dict(goal.metadata.get("task_demand") or {}),
                "strategy_decision": dict(
                    goal.metadata.get("strategy_decision") or {}
                ),
                "capabilities": {
                    "can_edit": False,
                    "can_save_draft": False,
                    "can_create_revision": False,
                    "can_approve": False,
                    "can_manage_queue": self._can_manage_queue(goal),
                    "can_submit_request": False,
                    "can_increase_depth": False,
                },
                "queue": self.queue_snapshot(),
                "updated_at": _iso_now(),
                "connection": "connected",
                "runtime": runtime_payload,
                "workflow_identity": workflow_identity,
                "document": "",
                "team_preview": None,
            }
        session_mode = str(session["session_mode"])
        strategy = str(
            goal.metadata.get("execution_strategy")
            or dict(goal.metadata.get("execution_policy") or {}).get("strategy")
            or ("recursive" if session_mode == "ultra" else "staged")
        )
        strategy_locked = bool(goal.metadata.get("strategy_locked"))
        semantic_goal = dict(goal.metadata.get("semantic_goal") or {})
        strategy_decision = dict(goal.metadata.get("strategy_decision") or {})
        execution_nodes: list[dict[str, Any]] = []
        run = self.store.get_active_ultra_run(goal.id)
        if run is None and not goal.metadata.get("goal_change_sets"):
            recorded_runs = self.store.list_ultra_runs(goal.id)
            run = recorded_runs[-1] if recorded_runs else None
        if run is not None:
            execution_nodes = [
                {
                    "id": node.id,
                    "title": node.title,
                    "objective": node.objective,
                    "parent_id": node.parent_id,
                    "dependencies": list(node.depends_on),
                    "assigned_role": node.assigned_role,
                    "status": node.status.value,
                }
                for node in self.store.list_work_nodes(run.id)
            ]
        can_edit = (
            goal.status is GoalStatus.AWAITING_PLAN_APPROVAL
            and session_mode in {"plan", "normal"}
            and plan.status is PlanStatus.PENDING_APPROVAL
        )
        draft = dict(self.runtime.session_snapshot().get("web_plan_draft") or {})
        snapshot = {
            "session_id": self.session_id,
            "session_short": self.session_id[:8],
            "goal_id": goal.id,
            "objective": goal.objective,
            "revision": plan.revision,
            "fingerprint": plan.fingerprint,
            "status": plan.status.value,
            "goal_status": projected_goal_status,
            "session_mode": _public_interaction_mode(session_mode),
            "interaction_mode": _public_interaction_mode(self.runtime.interaction_mode.value),
            "execution_strategy": strategy,
            "strategy_locked": strategy_locked,
            "capability_envelope": dict(goal.metadata.get("model_capability_envelope") or {}),
            "provider_recovery": _public_provider_recovery(
                goal.metadata.get("provider_recovery") or {},
                failure_kind=str(runtime_snapshot.failure_kind or ""),
                local=str(runtime_payload.get("execution_class") or "").casefold() == "local",
            ),
            "workflow_identity": workflow_identity,
            "task_demand": dict(goal.metadata.get("task_demand") or {}),
            "strategy_decision": strategy_decision,
            "model_fit": self._model_fit_snapshot(strategy_decision),
            "revisions": [
                {
                    "revision": item.revision,
                    "status": item.status.value,
                    "summary": item.summary,
                    "fingerprint": item.fingerprint,
                    "created_at": item.created_at.isoformat(),
                    "accepted_at": item.accepted_at.isoformat() if item.accepted_at else None,
                }
                for item in self.store.list_plan_revisions(goal.id)
            ],
            "semantic_goal": semantic_goal,
            "execution_nodes": execution_nodes,
            "summary": plan.summary,
            "tasks": [_task_snapshot(task) for task in plan.tasks],
            "global_constraints": list(
                goal.metadata.get("web_plan_constraints", goal.constraints)
            ),
            "protected_paths": list(goal.metadata.get("protected_paths") or ()),
            "draft": draft if draft.get("base_revision") == plan.revision else None,
            "capabilities": {
                "can_edit": can_edit,
                "can_save_draft": can_edit,
                "can_create_revision": can_edit,
                "can_approve": (
                    goal.status is GoalStatus.AWAITING_PLAN_APPROVAL
                    and plan.status is PlanStatus.PENDING_APPROVAL
                ),
                "can_manage_queue": self._can_manage_queue(goal),
                "can_submit_request": False,
                "can_increase_depth": (
                    goal.status is GoalStatus.AWAITING_PLAN_APPROVAL
                    and plan.status is PlanStatus.PENDING_APPROVAL
                    and not strategy_locked
                    and strategy == "staged"
                ),
            },
            "queue": self.queue_snapshot(),
            "updated_at": plan.updated_at.isoformat(),
            "connection": "connected",
            "runtime": runtime_payload,
        }
        snapshot["document"] = self._plan_document(snapshot)
        preview = dict(session_state.get("web_team_preview") or {})
        snapshot["team_preview"] = (
            preview
            if int(preview.get("plan_revision") or 0) == int(plan.revision)
            and str(preview.get("plan_fingerprint") or "") == str(plan.fingerprint)
            else None
        )
        return snapshot

    @staticmethod
    def _plan_document(snapshot: Mapping[str, Any]) -> str:
        """Render every execution contract field in one editable document."""

        blocks = [str(snapshot.get("summary") or snapshot.get("objective") or "").strip()]
        for index, task in enumerate(snapshot.get("tasks") or (), 1):
            if not isinstance(task, Mapping):
                continue
            title = str(task.get("title") or f"Step {index}").strip()
            description = str(task.get("description") or "").strip()
            block = f"{index}. {title}"
            if description:
                block += "\n" + description
            acceptance = [str(item).strip() for item in task.get("acceptance_criteria") or () if str(item).strip()]
            verification = [str(item).strip() for item in task.get("tests") or () if str(item).strip()]
            dependencies = [str(item).strip() for item in task.get("dependencies") or () if str(item).strip()]
            block += "\n\nAcceptance:\n" + "\n".join(
                f"- {item}" for item in (acceptance or [f"{title} satisfies the requested outcome."])
            )
            block += "\n\nVerification:\n" + "\n".join(
                f"- {item}" for item in (verification or [f"Verify {title.casefold()} with authoritative evidence."])
            )
            block += f"\n\nDepends on: {', '.join(dependencies) if dependencies else 'None'}"
            blocks.append(block)
        return "\n\n".join(block for block in blocks if block).strip()

    @staticmethod
    def _parse_plan_document(document: str) -> tuple[str, list[dict[str, Any]]]:
        value = str(document or "").replace("\r\n", "\n").strip()
        matches = list(re.finditer(r"(?m)^\s*\d+\.\s+(.+?)\s*$", value))
        if not matches:
            raise ValueError("Keep at least one numbered plan step, for example: 1. Inspect the workspace")
        summary = value[: matches[0].start()].strip()
        if not summary:
            raise ValueError("Write a short plan summary before the numbered steps.")
        steps: list[dict[str, Any]] = []
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(value)
            title = match.group(1).strip()
            body = value[match.end():end].strip()
            if not title:
                raise ValueError("Every numbered step needs a title.")
            sections = list(re.finditer(
                r"(?mi)^\s*(Acceptance|Verification|Depends on):\s*(.*)$",
                body,
            ))
            description_end = sections[0].start() if sections else len(body)
            description = body[:description_end].strip()
            parsed: dict[str, Any] = {
                "title": title[:180],
                "description": description[:4_000],
                "acceptance_criteria": [],
                "tests": [],
                "dependencies": [],
                "dependencies_specified": False,
            }
            for section_index, section in enumerate(sections):
                section_end = sections[section_index + 1].start() if section_index + 1 < len(sections) else len(body)
                name = section.group(1).casefold()
                inline = section.group(2).strip()
                tail = body[section.end():section_end].strip()
                if name == "depends on":
                    parsed["dependencies_specified"] = True
                    dependency_text = " ".join(part for part in (inline, tail) if part).strip()
                    if dependency_text.casefold() not in {"", "none", "-"}:
                        parsed["dependencies"] = [item.strip() for item in dependency_text.split(",") if item.strip()]
                    continue
                items = []
                if inline:
                    items.append(inline.removeprefix("- ").strip())
                items.extend(
                    line.strip().removeprefix("- ").strip()
                    for line in tail.splitlines()
                    if line.strip()
                )
                parsed["acceptance_criteria" if name == "acceptance" else "tests"] = items
            steps.append(parsed)
        return summary[:20_000], steps

    @staticmethod
    def _team_name(title: str, index: int) -> str:
        words = [word for word in re.split(r"\s+", str(title).strip()) if word]
        while words and words[0].casefold() in {
            "build", "create", "implement", "add", "update", "verify", "test", "design",
        }:
            words.pop(0)
        stem = " ".join(words[:3]).strip(" .:-") or f"Module {index}"
        return stem.title()

    def prepare_team_preview(self, payload: PlanDocumentPayload) -> dict[str, Any]:
        """Create one exact plan revision and bind a first-layer team preview to it."""

        current = self.plan_snapshot()
        if current.get("revision") != payload.base_revision:
            raise StalePlanError(
                f"Plan r{payload.base_revision} is stale. The current plan is Plan r{current.get('revision')}."
            )
        summary, steps = self._parse_plan_document(payload.document)
        existing = list(current.get("tasks") or ())
        task_values: list[dict[str, Any]] = []
        for index, step in enumerate(steps, 1):
            title = str(step.get("title") or "").strip()
            description = str(step.get("description") or "").strip()
            old = dict(existing[index - 1]) if index <= len(existing) else {}
            task_id = str(old.get("id") or f"T{index:03d}")
            acceptance = list(step.get("acceptance_criteria") or old.get("acceptance_criteria") or ())
            tests = list(step.get("tests") or old.get("tests") or ())
            if not acceptance:
                acceptance = [f"{title} is complete and satisfies the approved outcome."]
            if not tests:
                tests = [f"Verify {title.casefold()} with authoritative evidence."]
            task_values.append({
                "id": task_id,
                "title": title,
                "description": description or str(old.get("description") or title),
                "parent_id": old.get("parent_id"),
                "dependencies": list(
                    step.get("dependencies")
                    if step.get("dependencies_specified")
                    else old.get("dependencies") or ()
                ),
                "agent_role": str(old.get("agent_role") or "specialist"),
                "inputs": list(old.get("inputs") or ()),
                "outputs": list(old.get("outputs") or ()),
                "expected_files": list(old.get("expected_files") or ()),
                "acceptance_criteria": acceptance,
                "requirement_refs": list(old.get("requirement_refs") or ()),
                "tests": tests,
                "risk_level": str(old.get("risk_level") or "medium"),
                "required_tools": list(old.get("required_tools") or ()),
                "memory_dependencies": list(old.get("memory_dependencies") or ()),
                "retry_policy": dict(old.get("retry_policy") or {}),
                "approval_gate": bool(old.get("approval_gate", False)),
                "constraints": list(old.get("constraints") or ()),
                "parallel": bool(old.get("parallel", False)),
                "comments": list(old.get("comments") or ()),
            })
        normalized_document = self._plan_document({"summary": summary, "tasks": task_values})
        if normalized_document != self._plan_document(current):
            result = self.save_plan_revision(PlanPayload.model_validate({
                "base_revision": payload.base_revision,
                "summary": summary,
                "tasks": task_values,
                "global_constraints": list(current.get("global_constraints") or ()),
                "protected_paths": list(current.get("protected_paths") or ()),
                "change_note": "Prepared from the Ultra Plan document",
            }))
            current = self.plan_snapshot()
        plan_fingerprint = str(current.get("fingerprint") or "")
        agents = [
            {
                "node_id": str(task.get("id") or f"T{index:03d}"),
                "name": self._team_name(str(task.get("title") or ""), index),
                "role": str(task.get("agent_role") or "specialist"),
                "mission": str(task.get("description") or task.get("title") or ""),
                "depends_on": list(task.get("dependencies") or ()),
            }
            for index, task in enumerate(current.get("tasks") or (), 1)
        ]
        team_fingerprint = hashlib.sha256(
            repr((current.get("revision"), plan_fingerprint, agents)).encode("utf-8")
        ).hexdigest()
        preview = {
            "plan_revision": int(current.get("revision") or 0),
            "plan_fingerprint": plan_fingerprint,
            "team_fingerprint": team_fingerprint,
            "agents": agents,
        }
        session = self.store.get_workflow_session(self.session_id)
        self.store.mutate_workflow_session(
            self.session_id,
            lambda value: {
                "state": {
                    **dict(value.get("state") or {}),
                    "web_team_preview": preview,
                    "web_team_preview_required": True,
                }
            },
            expected_revision=int(session.get("revision") or 0),
        )
        return preview

    @staticmethod
    def _model_fit_snapshot(strategy_decision: Mapping[str, Any]) -> dict[str, Any]:
        """Explain model fit without turning a weaker model into a false blocker.

        Recursive execution is the runtime's explicit compensation mechanism for
        demand above a model's cohesive capability.  The browser should surface
        that trade-off before approval instead of claiming the run is unsafe.
        """

        reasons = [str(item) for item in strategy_decision.get("reasons", ())]
        lowered = " ".join(reasons).casefold()
        compensated = "exceeds" in lowered or "conservative minimal" in lowered
        incomplete = "metadata is incomplete" in lowered
        if compensated:
            status = "compensated"
            summary = (
                "This model can run the plan, but the harness will split the work "
                "into smaller verified units. Expect more hand-offs and a longer run."
            )
        else:
            status = "fit"
            summary = "The selected model fits the recorded task demand."
        return {
            "status": status,
            "summary": summary,
            "metadata_complete": not incomplete,
            "reasons": reasons,
        }

    def submit_plan_request(self, request: str) -> dict[str, Any]:
        with self._lock:
            if self.runtime.active_goal() is not None:
                raise ValueError("Finish or cancel the active workflow before starting another plan.")
            value = str(request)
            # The Build/change composer is already an explicit Goal surface.
            # For real local runners, avoid spending the first call on a
            # second semantic router; ``start_goal`` creates the durable Goal
            # and lets the staged planner perform its own semantic contract.
            # A pending semantic turn still owns the request, and scripted or
            # cloud providers keep the legacy routed path for compatibility.
            session_state = dict(self.runtime.session_snapshot() or {})
            pending = session_state.get("pending_semantic_turn")
            pending_active = isinstance(pending, Mapping) and str(
                pending.get("status") or ""
            ).casefold() != "completed"
            local_provider = str(getattr(self.runtime, "provider_name", "")).casefold() in {
                "ollama",
                "lmstudio",
                "llamacpp",
                "local",
            }
            if (
                str(getattr(self.runtime, "execution_class", "")).casefold() == "local"
                and local_provider
                and not pending_active
            ):
                self.runtime.start_goal(
                    value,
                    planning_only=True,
                    execution_mode="plan",
                    entry_surface="build",
                )
            else:
                self.runtime.transition_mode("plan")
                self.runtime.route_input(value)
            return self.plan_snapshot()

    def increase_execution_depth(self) -> dict[str, Any]:
        with self._lock:
            before = self.plan_snapshot()
            if not bool(before.get("capabilities", {}).get("can_increase_depth")):
                raise ValueError("Strategy depth can increase only on an unapproved staged plan.")
            self.runtime.increase_execution_depth()
            after = self.plan_snapshot()
            return {
                "increased": True,
                "previous_revision": before.get("revision"),
                "revision": after.get("revision"),
                "strategy": after.get("execution_strategy"),
            }

    @staticmethod
    def _task_value(item: Any, index: int) -> dict[str, Any]:
        metadata = {
            "inputs": item.inputs,
            "outputs": item.outputs,
            "expected_files": item.expected_files,
            "required_tools": item.required_tools,
            "memory_dependencies": item.memory_dependencies,
            "retry_policy": item.retry_policy.model_dump(),
            "approval_gate": item.approval_gate,
            "constraints": item.constraints,
            "parallel": item.parallel,
            "comments": item.comments,
            "requirement_refs": item.requirement_refs,
        }
        return {
            "id": item.id.upper(),
            "title": item.title,
            "description": item.description,
            "parent_id": item.parent_id.upper() if item.parent_id else None,
            # A revision describes intended future work. Runtime state belongs
            # to the harness and is never accepted from the browser payload.
            "status": TaskStatus.PENDING.value,
            "depends_on": [dependency.upper() for dependency in item.dependencies],
            "acceptance_criteria": item.acceptance_criteria,
            "verification": item.tests,
            "role": RoleProfile(
                name=item.agent_role,
                mission=f"Own {item.title}",
            ).to_dict(),
            "mode": "parallel" if item.parallel else "auto",
            "risk": item.risk_level,
            "priority": -index,
            "origin": "local-web",
            "metadata": metadata,
        }

    def _validate_and_basis(
        self, payload: PlanPayload, goal: Any, old_plan: Plan
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        values = [self._task_value(item, index) for index, item in enumerate(payload.tasks)]
        preview = tuple(
            self.store.coerce_task(value, goal.id, old_plan.revision + 1, "local-web")
            for value in values
        )
        validate_task_dag(preview)
        semantic_goal = dict(goal.metadata.get("semantic_goal") or {})
        anchors = {
            str(item.get("id") or "").strip().upper()
            for item in semantic_goal.get("requirement_anchors", ())
            if isinstance(item, Mapping) and str(item.get("id") or "").strip()
        }
        if anchors:
            covered = {
                str(ref).strip().upper()
                for task in preview
                for ref in task.metadata.get("requirement_refs", ())
                if str(ref).strip()
            }
            unknown = covered - anchors
            if unknown:
                raise ValueError(
                    "Plan revision references unknown requirement anchors: "
                    + ", ".join(sorted(unknown))
                )
            uncovered = anchors - covered
            if uncovered:
                raise ValueError(
                    "Plan revision would drop user requirement anchors: "
                    + ", ".join(sorted(uncovered))
                )
        ids = {task.id for task in preview}
        applicability: list[dict[str, Any]] = []
        for item in old_plan.applicability_evidence:
            copied = dict(item)
            copied["supports_tasks"] = [
                str(task_id).upper()
                for task_id in copied.get("supports_tasks", ())
                if str(task_id).upper() in ids
            ]
            if copied["supports_tasks"]:
                applicability.append(copied)
        expected: list[dict[str, Any]] = []
        for item in old_plan.expected_changes:
            copied = dict(item)
            copied["supports_tasks"] = [
                str(task_id).upper()
                for task_id in copied.get("supports_tasks", ())
                if str(task_id).upper() in ids
            ]
            if copied["supports_tasks"]:
                expected.append(copied)
        evidence_ids = {
            str(task_id).upper()
            for item in applicability
            for task_id in item.get("supports_tasks", ())
        }
        expected_ids = {
            str(task_id).upper()
            for item in expected
            for task_id in item.get("supports_tasks", ())
        }
        for task in preview:
            if task.id not in evidence_ids:
                applicability.append(
                    {
                        "source": "Plan Studio user revision",
                        "fact": f"{task.title}: {task.description or task.title}",
                        "supports_tasks": [task.id],
                    }
                )
            if task.id not in expected_ids:
                expected_files = list(task.metadata.get("expected_files") or ())
                outputs = list(task.metadata.get("outputs") or ())
                paths = expected_files or outputs or [f"<resolved during {task.id}>"]
                for path in paths:
                    expected.append(
                        {
                            "path": path,
                            "intent": task.description or task.title,
                            "supports_tasks": [task.id],
                        }
                    )
        return values, applicability, expected

    def save_plan_draft(self, payload: PlanPayload) -> dict[str, Any]:
        current = self.plan_snapshot()
        if not bool(current["capabilities"]["can_save_draft"]):
            raise ValueError(
                "The active plan is read-only. Wait for a planning checkpoint before editing it."
            )
        session = self.store.get_workflow_session(self.session_id)
        draft_value = {
            **payload.model_dump(),
            "saved_at": _iso_now(),
            "stale": payload.base_revision != current["revision"],
        }
        self.store.mutate_workflow_session(
            self.session_id,
            lambda current_state: {
                "state": {
                    **dict(current_state.get("state") or {}),
                    "web_plan_draft": draft_value,
                }
            },
            expected_revision=int(session.get("revision") or 0),
        )
        self.store.append_event(
            "plan.draft.saved",
            goal_id=current["goal_id"],
            payload={
                "session_id": self.session_id,
                "base_revision": payload.base_revision,
                "source": "local_web",
            },
        )
        self.events.publish(
            "plan.draft.saved",
            f"Plan r{payload.base_revision} draft saved.",
            session_id=self.session_id,
            plan_revision=payload.base_revision,
            source="local_web",
        )
        return {"saved": True, "base_revision": payload.base_revision}

    def save_plan_revision(self, payload: PlanPayload) -> dict[str, Any]:
        with self._lock:
            goal = self._goal()
            session = self.store.get_workflow_session(self.session_id)
            session_mode = str(session["session_mode"])
            if goal.status is not GoalStatus.AWAITING_PLAN_APPROVAL:
                raise ValueError(
                    "The active plan is read-only while work is running. "
                    "Wait for a planning checkpoint before creating a revision."
                )
            if session_mode not in {"plan", "normal"}:
                raise ValueError(
                    "This recursive plan is governed by its specialist hierarchy. "
                    "Use the guided replan flow to change it before approval."
                )
            old_plan = self.store.get_latest_plan(goal.id)
            if old_plan is None:
                raise NotFoundError("there is no plan to edit")
            if old_plan.revision != payload.base_revision:
                self.events.publish(
                    "plan.revision.conflict",
                    f"Plan r{payload.base_revision} is stale; current revision is r{old_plan.revision}.",
                    session_id=self.session_id,
                    opened_revision=payload.base_revision,
                    current_revision=old_plan.revision,
                    source="local_web",
                )
                raise StalePlanError(
                    f"This page was opened with Plan r{payload.base_revision}. "
                    f"The current plan is Plan r{old_plan.revision}."
                )
            values, applicability, expected = self._validate_and_basis(payload, goal, old_plan)
            old_by_id = {task.id: _task_snapshot(task) for task in old_plan.tasks}
            new_by_id = {item.id.upper(): item.model_dump() for item in payload.tasks}
            added = sorted(set(new_by_id) - set(old_by_id))
            deleted = sorted(set(old_by_id) - set(new_by_id))
            modified = sorted(
                task_id
                for task_id in set(old_by_id) & set(new_by_id)
                if old_by_id[task_id] != new_by_id[task_id]
            )
            original_status = goal.status
            if original_status is not GoalStatus.REVISING:
                self.store.transition_goal(
                    goal.id,
                    GoalStatus.REVISING,
                    reason="Plan Studio revision requested",
                )
            try:
                plan = self.store.create_plan(
                    goal.id,
                    payload.summary,
                    values,
                    applicability_evidence=applicability,
                    execution_strategy=(
                        old_plan.execution_strategy
                        + f"\nPlan Studio revision: {payload.change_note or 'User applied edits.'}"
                    ),
                    expected_changes=expected,
                    proposed_by="local-web",
                    submit=True,
                    expected_parent_revision=payload.base_revision,
                )
                self.store.update_goal_metadata(
                    goal.id,
                    web_plan_constraints=payload.global_constraints,
                    protected_paths=payload.protected_paths,
                    last_web_plan_revision=plan.revision,
                )
                self.store.transition_goal(
                    goal.id,
                    GoalStatus.AWAITING_PLAN_APPROVAL,
                    reason=f"Plan Studio created r{plan.revision}",
                )
            except Exception:
                current = self.store.get_goal(goal.id)
                if current.status is GoalStatus.REVISING and original_status is not GoalStatus.REVISING:
                    self.store.transition_goal(
                        goal.id,
                        original_status,
                        reason="Plan Studio revision rolled back before creation",
                    )
                raise
            session = self.store.get_workflow_session(self.session_id)
            change_summary = {
                "parent_revision": payload.base_revision,
                "revision": plan.revision,
                "timestamp": _iso_now(),
                "session_id": self.session_id,
                "tasks_added": added,
                "tasks_deleted": deleted,
                "tasks_modified": modified,
            }
            self.store.mutate_workflow_session(
                self.session_id,
                lambda current_state: {
                    "state": {
                        **{
                            key: value
                            for key, value in dict(current_state.get("state") or {}).items()
                            if key not in {
                                "web_plan_draft", "web_team_preview", "web_team_preview_required"
                            }
                        },
                        "web_plan_change_summary": change_summary,
                    },
                    "goal_id": current_state.get("goal_id") or goal.id,
                },
                expected_revision=int(session.get("revision") or 0),
            )
            message = (
                f"Plan revision created: r{payload.base_revision} -> r{plan.revision}; "
                f"{len(modified)} modified; {len(added)} added."
            )
            self.store.append_event(
                "plan.revision.created",
                goal_id=goal.id,
                entity_type="plan",
                entity_id=plan.id,
                payload={
                    "session_id": self.session_id,
                    "parent_revision": payload.base_revision,
                    "revision": plan.revision,
                    "tasks_added": added,
                    "tasks_deleted": deleted,
                    "tasks_modified": modified,
                    "source": "local_web",
                    "actor": "user",
                },
            )
            self.events.publish(
                "plan.revision.created",
                message,
                session_id=self.session_id,
                previous_revision=payload.base_revision,
                plan_revision=plan.revision,
                tasks_added=len(added),
                tasks_deleted=len(deleted),
                tasks_modified=len(modified),
                source="local_web",
                actor="user",
            )
            return {
                "saved": True,
                "approved": False,
                "previous_revision": payload.base_revision,
                "revision": plan.revision,
                "summary": {
                    "tasks_added": len(added),
                    "tasks_deleted": len(deleted),
                    "tasks_modified": len(modified),
                },
            }

    def apply_plan(self, payload: PlanPayload) -> dict[str, Any]:
        """Compatibility alias that creates an unapproved revision."""

        return self.save_plan_revision(payload)

    def approve_plan(
        self,
        revision: int,
        *,
        plan_fingerprint: str = "",
        team_fingerprint: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            goal = self._goal()
            plan = self.store.get_latest_plan(goal.id)
            if plan is None:
                raise NotFoundError("there is no plan to approve")
            if plan.revision != revision:
                raise StalePlanError(
                    f"Plan r{revision} is stale. The current plan is Plan r{plan.revision}."
                )
            if goal.status is not GoalStatus.AWAITING_PLAN_APPROVAL:
                raise ValueError("This plan is not waiting for approval.")
            if plan.status is not PlanStatus.PENDING_APPROVAL:
                raise ValueError(f"Plan r{revision} is already {plan.status.value}.")
            session = self.store.get_workflow_session(self.session_id)
            state = dict(session.get("state") or {})
            if bool(state.get("web_team_preview_required")):
                preview = dict(state.get("web_team_preview") or {})
                if not preview:
                    raise ValueError("Prepare the first-layer agents before starting work.")
                if (
                    int(preview.get("plan_revision") or 0) != revision
                    or str(preview.get("plan_fingerprint") or "") != plan.fingerprint
                    or str(plan_fingerprint or "") != plan.fingerprint
                    or str(team_fingerprint or "") != str(preview.get("team_fingerprint") or "")
                ):
                    raise StalePlanError(
                        "The plan or first-layer team changed. Prepare agents again before starting."
                    )
            approved = self.runtime.approve_plan(
                revision,
                approved_by="user@local-web",
            )
            self.store.append_event(
                "plan.approved.local_web",
                goal_id=goal.id,
                entity_type="plan",
                entity_id=approved.id,
                payload={
                    "session_id": self.session_id,
                    "revision": approved.revision,
                    "source": "local_web",
                    "actor": "user",
                },
            )
            execution_requested = False
            if self._on_execution_requested is not None:
                execution_requested = bool(self._on_execution_requested())
            self.events.publish(
                "plan.approved.local_web",
                "Approval accepted in Plan Studio; execution is starting.",
                goal_id=goal.id,
                session_id=self.session_id,
                revision=approved.revision,
                execution_requested=execution_requested,
                source="local_web",
            )
            latest_session = self.store.get_workflow_session(self.session_id)
            self.store.mutate_workflow_session(
                self.session_id,
                lambda current_state: {
                    "state": {
                        key: value
                        for key, value in dict(current_state.get("state") or {}).items()
                        if key not in {"web_team_preview", "web_team_preview_required"}
                    }
                },
                expected_revision=int(latest_session.get("revision") or 0),
            )
            return {
                "approved": True,
                "revision": approved.revision,
                "goal_status": self.store.get_goal(goal.id).status.value,
                "execution_requested": execution_requested,
            }

    def discard_plan_draft(self) -> dict[str, Any]:
        session = self.store.get_workflow_session(self.session_id)
        discarded = bool((session.get("state") or {}).get("web_plan_draft"))
        self.store.mutate_workflow_session(
            self.session_id,
            lambda current_state: {
                "state": {
                    key: value
                    for key, value in dict(current_state.get("state") or {}).items()
                    if key != "web_plan_draft"
                }
            },
            expected_revision=int(session.get("revision") or 0),
        )
        return {"discarded": discarded}

    def _active_change_set(self, checkpoint_id: str | None = None) -> tuple[Any, Any]:
        goal = self._goal()
        run = self.store.get_active_ultra_run(goal.id)
        if run is None:
            raise NotFoundError("this session has no active change checkpoint")
        items = self.store.list_change_sets(run.id)
        if checkpoint_id:
            checkpoint = next((item for item in items if item.id == checkpoint_id), None)
        else:
            checkpoint = items[-1] if items else None
        if checkpoint is None:
            raise NotFoundError("change checkpoint not found")
        return run, checkpoint

    def review_snapshot(self, checkpoint_id: str | None = None) -> dict[str, Any]:
        run, checkpoint = self._active_change_set(checkpoint_id)
        files = _diff_files(checkpoint.diff, checkpoint.changed_files)
        reasons = dict(checkpoint.metadata.get("file_reasons") or {})
        task_map = dict(checkpoint.metadata.get("file_tasks") or {})
        test_results = checkpoint.metadata.get("test_results") or checkpoint.review_status
        evidence = [
            {
                "id": evidence.id,
                "summary": evidence.summary,
                "kind": evidence.kind,
                "verified": evidence.verified,
            }
            for evidence in self.store.list_evidence(run.goal_id)
            if evidence.id in set(checkpoint.verification_evidence_ids)
        ]
        for item in files:
            item["patch_available"] = bool(item.get("diff") or item.get("hunks"))
            item["reason"] = reasons.get(item["path"], checkpoint.metadata.get("reason", "The artifact changed during this task; inspect the recorded evidence below."))
            item["patch_message"] = "" if item["patch_available"] else "No recorded patch is available yet. Artifact/evidence inspection is required."
            item["task"] = task_map.get(item["path"], checkpoint.parent_id)
            item["agent"] = checkpoint.responsible_agent_id
            item["tests"] = test_results
            item["evidence"] = evidence
        review_history = list(checkpoint.metadata.get("user_reviews") or ())
        return {
            "session_id": self.session_id,
            "session_short": self.session_id[:8],
            "checkpoint_id": checkpoint.id,
            "checkpoint_status": checkpoint.status.value,
            "plan_revision": run.plan_revision,
            "snapshot_created_at": checkpoint.created_at.isoformat(),
            "files": files,
            "review_history": review_history,
            "immutable": True,
            "connection": "connected",
        }

    @staticmethod
    def _diff_counts(files: Iterable[Mapping[str, Any]]) -> dict[str, int]:
        rows = list(files)
        return {
            "file_count": len(rows),
            "additions": sum(int(item.get("additions") or 0) for item in rows),
            "deletions": sum(int(item.get("deletions") or 0) for item in rows),
        }

    def _workflow_change_sets(self) -> tuple[Any | None, tuple[Any, ...]]:
        """Return every recorded change set for the latest goal in this session."""

        goal = self.runtime.active_goal() or self.store.get_latest_goal(self.session_id)
        if goal is None:
            return None, ()
        changes: list[Any] = []
        for run in self.store.list_ultra_runs(goal.id):
            changes.extend(self.store.list_change_sets(run.id))
        changes.sort(key=lambda item: (item.created_at, item.id), reverse=True)
        return goal, tuple(changes)

    def _working_diff_detail(self) -> dict[str, Any]:
        try:
            raw_diff = self.runtime.version_control.diff(None, limit=500_000)
            error = ""
        except (OSError, RuntimeError, VersionControlError) as exc:
            raw_diff = ""
            error = str(exc)
        files = _diff_files(raw_diff, ())
        for item in files:
            item["patch_available"] = bool(item.get("diff") or item.get("hunks"))
        counts = self._diff_counts(files)
        return {
            "id": "working",
            "label": "Current workspace",
            "kind": "working",
            "status": "live" if files else "clean",
            "agent": "workspace",
            "task": "Uncheckpointed project changes",
            "created_at": _iso_now(),
            "updated_at": _iso_now(),
            "changed_files": [item["path"] for item in files],
            "files": files,
            "diff": raw_diff if files else "",
            "diff_hash": hashlib.sha256(raw_diff.encode("utf-8")).hexdigest() if files else "",
            "has_diff": bool(files),
            "error": error,
            **counts,
        }

    def _recorded_diff_detail(self, checkpoint: Any) -> dict[str, Any]:
        files = _diff_files(checkpoint.diff, checkpoint.changed_files)
        reasons = dict(checkpoint.metadata.get("file_reasons") or {})
        tasks = dict(checkpoint.metadata.get("file_tasks") or {})
        for item in files:
            item["patch_available"] = bool(item.get("diff") or item.get("hunks"))
            item["agent"] = checkpoint.responsible_agent_id
            item["task"] = tasks.get(item["path"], checkpoint.parent_id)
            item["reason"] = reasons.get(
                item["path"],
                checkpoint.metadata.get("reason", "Changed during this workflow step."),
            )
        counts = self._diff_counts(files)
        return {
            "id": checkpoint.id,
            "label": f"Recorded change · {checkpoint.id[-8:]}",
            "kind": "change_set",
            "status": checkpoint.status.value,
            "agent": checkpoint.responsible_agent_id,
            "task": checkpoint.parent_id,
            "created_at": checkpoint.created_at.isoformat(),
            "updated_at": checkpoint.updated_at.isoformat(),
            "changed_files": list(checkpoint.changed_files),
            "files": files,
            "diff": checkpoint.diff,
            "diff_hash": hashlib.sha256(checkpoint.diff.encode("utf-8")).hexdigest() if checkpoint.diff else "",
            "has_diff": any(bool(item.get("patch_available")) for item in files),
            "verification_evidence_ids": list(checkpoint.verification_evidence_ids),
            "review_status": dict(checkpoint.review_status),
            "integration_status": checkpoint.integration_status,
            **counts,
        }

    def diff_workflow_snapshot(self) -> dict[str, Any]:
        """Small read-only index for the standalone live workflow diff page."""

        goal, changes = self._workflow_change_sets()
        working = self._working_diff_detail()
        recorded = [self._recorded_diff_detail(item) for item in changes]
        entries = ([working] if working["has_diff"] else []) + recorded
        selected = entries[0] if entries else None
        terminal = bool(
            goal is not None
            and goal.status in {GoalStatus.COMPLETED, GoalStatus.CANCELLED, GoalStatus.BLOCKED}
        )
        return {
            "session_id": self.session_id,
            "workspace": str(self.runtime.workspace),
            "goal_id": getattr(goal, "id", None),
            "goal_status": getattr(getattr(goal, "status", None), "value", "idle"),
            "state": "FROZEN" if terminal else ("LIVE" if goal is not None else "IDLE"),
            "updated_at": _iso_now(),
            "has_diff": bool(entries),
            "selected_id": selected["id"] if selected else None,
            "selected": selected,
            "changes": [
                {
                    key: value
                    for key, value in item.items()
                    if key not in {"files", "diff"}
                }
                for item in entries
            ],
            "message": (
                "No diff yet. Changes will appear here live as soon as the workflow writes a file."
                if not entries
                else ""
            ),
            "working_error": working.get("error") or "",
        }

    def diff_workflow_detail(self, change_id: str) -> dict[str, Any]:
        """Return one current or historical diff without mutating workflow state."""

        selected = str(change_id or "").strip()
        if selected == "working":
            detail = self._working_diff_detail()
            if not detail["has_diff"]:
                raise NotFoundError("the working tree does not have a diff yet")
            return detail
        _goal, changes = self._workflow_change_sets()
        checkpoint = next((item for item in changes if item.id == selected), None)
        if checkpoint is None:
            raise NotFoundError("workflow diff was not found in this session")
        return self._recorded_diff_detail(checkpoint)

    def submit_review(self, payload: ReviewSubmissionPayload) -> dict[str, Any]:
        with self._lock:
            run, checkpoint = self._active_change_set(payload.checkpoint_id)
            if checkpoint.status not in REVIEWABLE_CHANGE_SET_STATES:
                raise ValueError(f"checkpoint {checkpoint.id} is closed for review")
            files = _diff_files(checkpoint.diff, checkpoint.changed_files)
            file_paths = {item["path"] for item in files}
            hunks_by_file = {
                item["path"]: {hunk["id"] for hunk in item["hunks"]}
                for item in files
            }
            hunk_ids = set().union(*hunks_by_file.values()) if hunks_by_file else set()
            seen_targets: set[tuple[str, str, str | None]] = set()
            file_decisions: set[str] = set()
            hunk_decisions: dict[str, set[str]] = {
                path: set() for path in file_paths
            }
            for decision in payload.decisions:
                if decision.file_path not in file_paths:
                    raise ValueError(f"decision references a file outside the checkpoint: {decision.file_path}")
                target = (
                    decision.target_type,
                    decision.file_path,
                    decision.hunk_id,
                )
                if target in seen_targets:
                    raise ValueError("the same review target was submitted more than once")
                seen_targets.add(target)
                if decision.target_type == "file":
                    if decision.hunk_id is not None:
                        raise ValueError("file decisions cannot include a hunk id")
                    file_decisions.add(decision.file_path)
                else:
                    if decision.hunk_id not in hunks_by_file[decision.file_path]:
                        raise ValueError(
                            f"decision references an invalid hunk for "
                            f"{decision.file_path}: {decision.hunk_id}"
                        )
                    hunk_decisions[decision.file_path].add(str(decision.hunk_id))
                if decision.decision in {"rejected", "changes_requested"} and not decision.reason:
                    raise ValueError("rejections and change requests require a reason")
            mixed = sorted(
                path
                for path in file_paths
                if path in file_decisions and hunk_decisions[path]
            )
            if mixed:
                raise ValueError(
                    "choose either a file decision or hunk decisions, not both: "
                    + ", ".join(mixed)
                )
            unresolved = sorted(
                path
                for path in file_paths
                if path not in file_decisions
                and (
                    not hunks_by_file[path]
                    or hunk_decisions[path] != hunks_by_file[path]
                )
            )
            if unresolved:
                raise ValueError(
                    "every changed file must be resolved before submit: "
                    + ", ".join(unresolved)
                )
            for comment in payload.comments:
                if comment.file_path not in file_paths:
                    raise ValueError(f"comment references a file outside the checkpoint: {comment.file_path}")
                if comment.hunk_id and comment.hunk_id not in hunk_ids:
                    raise ValueError(f"comment references an invalid hunk: {comment.hunk_id}")
            per_file: dict[str, set[str]] = {path: set() for path in file_paths}
            for decision in payload.decisions:
                per_file[decision.file_path].add(decision.decision)
            counts = {
                "approved": sum(1 for states in per_file.values() if states and states == {"accepted"}),
                "changes_requested": sum(
                    1 for states in per_file.values()
                    if "changes_requested" in states or "rejected" in states
                ),
                "partially_accepted": sum(
                    1 for states in per_file.values()
                    if "accepted" in states and len(states) > 1
                ),
                "comments": len(payload.comments),
            }
            needs_fixer = counts["changes_requested"] > 0
            review = {
                "revision": len(checkpoint.metadata.get("user_reviews") or ()) + 1,
                "submitted_at": _iso_now(),
                "actor": "user",
                "source": "local_web",
                "plan_revision": run.plan_revision,
                "decisions": [item.model_dump() for item in payload.decisions],
                "comments": [item.model_dump() for item in payload.comments],
                "summary": payload.summary,
                "counts": counts,
            }
            metadata = dict(checkpoint.metadata)
            metadata["user_reviews"] = [*list(metadata.get("user_reviews") or ()), review]
            metadata["latest_user_review"] = review
            updated = replace(
                checkpoint,
                status=ChangeSetStatus.BLOCKED if needs_fixer else ChangeSetStatus.APPROVED,
                review_status={
                    **dict(checkpoint.review_status),
                    "user": "changes_requested" if needs_fixer else "passed",
                },
                metadata=metadata,
                updated_at=datetime.now(timezone.utc),
            )
            self.store.save_change_set(updated)
            fixer_node = None
            if needs_fixer:
                try:
                    node = self.store.get_work_node(checkpoint.parent_id)
                    feedback_lines = [
                        "User review feedback. Preserve accepted files and hunks unless a "
                        "requested fix makes a change unavoidable; explain any such change."
                    ]
                    feedback_lines.extend(
                        (
                            f"- {item.decision}: {item.file_path}"
                            f"{' ' + item.hunk_id if item.hunk_id else ''}"
                            f"{' — ' + item.reason if item.reason else ''}"
                        )
                        for item in payload.decisions
                    )
                    feedback_lines.extend(
                        (
                            f"- comment: {item.file_path}"
                            f"{':' + str(item.line) if item.line else ''} — {item.body}"
                        )
                        for item in payload.comments
                    )
                    fixer_node = self.store.transition_work_node(
                        node.id,
                        WorkNodeStatus.FIXING,
                        checkpoint="\n".join(feedback_lines)[:4000],
                        increment_attempt=True,
                    )
                except NotFoundError:
                    fixer_node = None
            event_kind = "review.changes_requested" if needs_fixer else "checkpoint.approved"
            self.store.append_event(
                "review.submitted",
                goal_id=run.goal_id,
                entity_type="change_set",
                entity_id=checkpoint.id,
                payload={
                    "session_id": self.session_id,
                    "checkpoint_id": checkpoint.id,
                    "plan_revision": run.plan_revision,
                    "counts": counts,
                    "fixer_node_id": getattr(fixer_node, "id", None),
                    "source": "local_web",
                    "actor": "user",
                },
            )
            self.events.publish(
                event_kind,
                (
                    f"Changes submitted · {counts['approved']} files approved · "
                    f"{counts['changes_requested']} require changes"
                    + (" · Fixer started." if needs_fixer else ".")
                ),
                session_id=self.session_id,
                checkpoint_id=checkpoint.id,
                plan_revision=run.plan_revision,
                counts=counts,
                fixer_node_id=getattr(fixer_node, "id", None),
                source="local_web",
                actor="user",
            )
            return {
                "submitted": True,
                "checkpoint_id": checkpoint.id,
                "counts": counts,
                "fixer_started": bool(fixer_node),
                "fixer_node_id": getattr(fixer_node, "id", None),
            }

    def agents_snapshot(self) -> dict[str, Any]:
        goal = self._workspace_goal()
        if goal is None:
            return {
                "session_id": self.session_id,
                "session_short": self.session_id[:8],
                "plan_revision": None,
                "core": None,
                "nodes": [],
                "agents": [],
                "result": {
                    "status": "empty",
                    "summary": "",
                    "artifacts": [],
                    "changed_files": [],
                },
                "updated_at": _iso_now(),
                "connection": "connected",
            }
        runtime_snapshot = self.runtime.workflow_runtime_snapshot()
        normal_plan = self.store.get_latest_plan(goal.id)
        normal_tasks = {
            item.id: item for item in (() if normal_plan is None else normal_plan.tasks)
        }
        normal_agent_rows: list[dict[str, Any]] = []
        normal_role_counts: dict[str, int] = {}
        for delegation in self.store.list_delegations(goal.id):
            role_label = " ".join(
                str(delegation.role.name or "worker").replace("_", " ").split()
            ).title()
            role_key = role_label.casefold()
            normal_role_counts[role_key] = normal_role_counts.get(role_key, 0) + 1
            ordinal = normal_role_counts[role_key]
            task = normal_tasks.get(delegation.task_id)
            raw_problem = delegation.status in {
                DelegationStatus.FAILED,
                DelegationStatus.UNCERTAIN,
            }
            attention_required = bool(
                raw_problem
                and goal.status in {GoalStatus.PAUSED, GoalStatus.BLOCKED}
            )
            normal_agent_rows.append(
                {
                    "id": delegation.id,
                    "short_id": delegation.id[-6:],
                    "ordinal": ordinal,
                    "display_name": f"{role_label} #{ordinal}",
                    "name": delegation.role.name,
                    "role": delegation.role.name,
                    "status": delegation.status.value,
                    "raw_status": delegation.status.value,
                    "task_id": delegation.task_id,
                    "task": task.title if task is not None else delegation.brief,
                    "goal": delegation.brief,
                    "provider": self.runtime.provider_name,
                    "model": self.runtime.model_name,
                    "attempt": delegation.attempt,
                    "progress": None,
                    "phase": "delegation",
                    "last_action": (
                        str(delegation.result_summary or "").strip()
                        or str(delegation.error or "").strip()
                        or (
                            "Working on the announced assignment"
                            if delegation.status is DelegationStatus.IN_PROGRESS
                            else "Waiting for its dependency or execution slot"
                            if delegation.status is DelegationStatus.PENDING
                            else "Assignment checkpointed"
                        )
                    )[:500],
                    "current_file": "",
                    "files_inspected": [],
                    "files_modifying": [],
                    "start_time": delegation.created_at.isoformat(),
                    "updated_at": delegation.updated_at.isoformat(),
                    "finished_at": (
                        delegation.updated_at.isoformat()
                        if delegation.status
                        in {
                            DelegationStatus.COMPLETED,
                            DelegationStatus.FAILED,
                            DelegationStatus.CANCELLED,
                        }
                        else None
                    ),
                    "elapsed_seconds": max(
                        0,
                        int(
                            (
                                delegation.updated_at - delegation.created_at
                            ).total_seconds()
                        ),
                    ),
                    "retries": max(0, delegation.attempt - 1),
                    "parent_agent": delegation.parent_id,
                    "parent_node": None,
                    "child_agents": 0,
                    "blocked": attention_required,
                    "attention_required": attention_required,
                    "recovered": False,
                    "retrying": False,
                    "superseded": False,
                    "resolution_state": (
                        "needs_attention"
                        if attention_required
                        else "active"
                        if delegation.status
                        in {DelegationStatus.PENDING, DelegationStatus.IN_PROGRESS}
                        else "complete"
                    ),
                    "problem": (
                        {
                            "kind": "worker_failure",
                            "summary": str(delegation.error or "Worker stopped")[:500],
                        }
                        if raw_problem
                        else None
                    ),
                    "action_options": (
                        ["advanced_tracing"] if raw_problem else []
                    ),
                    "blockers": (
                        [str(delegation.error or "Worker needs attention")[:500]]
                        if attention_required
                        else []
                    ),
                    "latest_output": {
                        "summary": str(delegation.result_summary or ""),
                    },
                    "decisions": [],
                    "logs": [],
                    "memory": [],
                    "tools": list(delegation.role.tool_policy.get("allowed_tools", ())),
                    "plan_revision": delegation.plan_revision,
                    "source": "normal_delegation",
                }
            )
        projected_status = goal.status.value
        # A tool approval is a durable user boundary even while the worker's
        # goal remains RUNNING in order to keep the blocked call resumable.
        # The Web execution view must not expose that implementation detail as
        # active work: its badge and summary are projections of the same
        # runtime snapshot used by the workspace header.
        if runtime_snapshot.phase == "waiting_for_approval":
            projected_status = "waiting"
        elif runtime_snapshot.phase in {
            "paused",
            "retrying",
            "waiting_for_process",
        } and projected_status == GoalStatus.RUNNING.value:
            projected_status = "paused"
        run = self.store.get_active_ultra_run(goal.id)
        if run is None and not goal.metadata.get("goal_change_sets"):
            recorded_runs = self.store.list_ultra_runs(goal.id)
            run = recorded_runs[-1] if recorded_runs else None
        if run is None:
            # Staged/normal runs intentionally do not create an UltraRun.  The
            # result surface still needs to expose the durable files and
            # evidence produced by the coordinator; otherwise a successfully
            # completed Web workflow misleadingly renders an empty result.
            changed_files: list[str] = []
            for change_set in goal.metadata.get("goal_change_sets", ()):
                if not isinstance(change_set, Mapping):
                    continue
                for path in change_set.get("changed_files", ()) or ():
                    value = str(path or "").strip()
                    if value and value not in changed_files:
                        changed_files.append(value)
            evidence_by_path: dict[str, Any] = {}
            for evidence in self.store.list_evidence(goal.id):
                data = dict(evidence.data or {})
                path = str(data.get("path") or "").strip()
                if not path:
                    continue
                previous = evidence_by_path.get(path)
                if previous is None or (bool(evidence.verified) and not bool(previous.verified)):
                    evidence_by_path[path] = evidence
                if path not in changed_files:
                    changed_files.append(path)
            artifact_rows = []
            for path, evidence in evidence_by_path.items():
                data = dict(evidence.data or {})
                artifact_rows.append(
                    {
                        "id": evidence.id,
                        "kind": "file",
                        "path": path,
                        "content_hash": str(data.get("file_hash") or ""),
                        "preview_url": "",
                        "verified": bool(evidence.verified),
                        "created_at": evidence.created_at.isoformat(),
                    }
                )
            staged_summary = str(
                goal.metadata.get("completion_summary")
                or goal.metadata.get("outcome_summary")
                or goal.metadata.get("result_summary")
                or (
                    "The workflow completed with recorded evidence."
                    if goal.status is GoalStatus.COMPLETED
                    else "Outputs appear here as the workflow records them."
                )
            )
            return {
                "session_id": self.session_id,
                "session_short": self.session_id[:8],
                "plan_revision": goal.active_plan_revision,
                "core": {"id": "core", "name": "GA3BAD Core", "status": projected_status},
                "nodes": [],
                "agents": normal_agent_rows,
                "result": {
                    "status": goal.status.value,
                    "summary": staged_summary,
                    "artifacts": artifact_rows,
                    "changed_files": changed_files,
                },
                "updated_at": _iso_now(),
                "connection": "connected",
            }
        nodes = self.store.list_work_nodes(run.id)
        node_by_id = {node.id: node for node in nodes}
        agents = self.store.list_agent_runs(run.id)
        role_counts: dict[str, int] = {}
        agent_identity: dict[str, tuple[str, int]] = {}
        for candidate in agents:
            role_label = " ".join(str(candidate.role or "agent").replace("_", " ").split()).title()
            role_key = role_label.casefold()
            role_counts[role_key] = role_counts.get(role_key, 0) + 1
            agent_identity[candidate.id] = (role_label, role_counts[role_key])
        brain = self.store.list_brain_entries(run.id, limit=500)
        recent = self.store.list_recent_events(goal.id, limit=200)
        artifact_rows = []
        for artifact in self.store.list_artifacts(run.id, limit=200):
            uri = str(artifact.uri or "").strip()
            preview_url = ""
            if uri:
                parsed = urlsplit(uri)
                if (
                    parsed.scheme in {"http", "https"}
                    and (parsed.hostname or "").casefold() in {"127.0.0.1", "localhost", "::1"}
                    and parsed.username is None
                    and parsed.password is None
                ):
                    preview_url = parsed._replace(query="", fragment="").geturl()
            evidence = dict(artifact.evidence or {})
            artifact_rows.append({
                "id": artifact.id,
                "kind": str(artifact.kind),
                "path": str(artifact.path or ""),
                "content_hash": artifact.content_hash,
                "preview_url": preview_url,
                "verified": bool(
                    evidence.get("verified")
                    or evidence.get("passed")
                    or evidence.get("success")
                ),
                "created_at": artifact.created_at.isoformat(),
            })
        change_sets = self.store.list_change_sets(run.id)
        changed_files = list(dict.fromkeys(
            path
            for change_set in change_sets
            for path in change_set.changed_files
        ))
        agent_rows = []
        for position, agent in enumerate(agents):
            node = node_by_id.get(agent.work_node_id or "")
            role_label, ordinal = agent_identity[agent.id]
            logical_key = (
                str(agent.work_node_id or f"foundation:{agent.phase}"),
                role_label.casefold(),
                str(agent.phase or "").casefold(),
            )
            later_attempts = [
                other
                for other in agents[position + 1:]
                if (
                    str(other.work_node_id or f"foundation:{other.phase}"),
                    " ".join(str(other.role or "agent").replace("_", " ").split()).title().casefold(),
                    str(other.phase or "").casefold(),
                ) == logical_key
            ]
            raw_problem = bool(agent.error) or agent.status in {
                AgentRunStatus.FAILED,
                AgentRunStatus.UNCERTAIN,
            }
            node_completed = bool(node and node.status is WorkNodeStatus.COMPLETED)
            recovered = raw_problem and (
                node_completed
                or any(other.status is AgentRunStatus.COMPLETED for other in later_attempts)
            )
            retrying = raw_problem and not recovered and any(
                other.status in {AgentRunStatus.QUEUED, AgentRunStatus.RUNNING, AgentRunStatus.RATE_LIMITED}
                for other in later_attempts
            )
            superseded = raw_problem and not recovered and not retrying and bool(later_attempts)
            operator_boundary = goal.status in {GoalStatus.BLOCKED, GoalStatus.PAUSED}
            attention_required = bool(
                raw_problem
                and not (recovered or retrying or superseded)
                and operator_boundary
            )
            displayed_status = (
                "recovered"
                if recovered
                else "retrying"
                if retrying
                else "superseded"
                if superseded
                else agent.status.value
            )
            problem = _public_agent_problem(agent.error) if raw_problem else None
            memory = [
                {"id": item.id, "title": item.title, "section": item.section.value}
                for item in brain
                if item.agent_run_id == agent.id
                or (node is not None and item.work_node_id == node.id)
            ][:20]
            logs = [
                {
                    "type": item.event_type,
                    "timestamp": item.created_at.isoformat(),
                    "summary": str(item.payload.get("summary") or item.payload.get("reason") or item.event_type),
                }
                for item in recent
                if str(item.payload.get("actor") or "") == agent.id
                or item.entity_id in {agent.id, agent.work_node_id}
            ][-20:]
            elapsed = max(
                0,
                int(
                    (
                        (agent.finished_at or datetime.now(timezone.utc))
                        - agent.started_at
                    ).total_seconds()
                ),
            )
            result = agent.result.to_dict() if agent.result else {}
            last_action = str(agent.phase or "").replace("_", " ") or "Waiting"
            for log in reversed(logs):
                summary = str(log.get("summary") or "").strip()
                if summary and summary != str(log.get("type") or "").strip():
                    last_action = summary
                    break
            if agent.status is AgentRunStatus.QUEUED:
                last_action = "Waiting for a dependency or execution slot"
            elif (
                agent.status is AgentRunStatus.COMPLETED
                and str(result.get("summary") or "").strip()
            ):
                last_action = str(result["summary"]).strip()[:500]
            progress_value = agent.usage.get("progress")
            progress = (
                int(progress_value)
                if bool(agent.usage.get("progress_authoritative"))
                and isinstance(progress_value, (int, float))
                else None
            )
            agent_rows.append(
                {
                    "id": agent.id,
                    "short_id": agent.id[-6:],
                    "ordinal": ordinal,
                    "display_name": f"{role_label} #{ordinal}",
                    "name": agent.role,
                    "role": agent.role,
                    "status": displayed_status,
                    "raw_status": agent.status.value,
                    "task_id": agent.work_node_id,
                    "task": node.title if node else agent.phase,
                    "goal": node.objective if node else goal.objective,
                    "provider": agent.provider,
                    "model": agent.model,
                    "attempt": agent.attempt,
                    "progress": progress,
                    "phase": agent.phase,
                    "last_action": last_action,
                    "current_file": (
                        node.contract.write_paths[0]
                        if node and node.contract.write_paths
                        else ""
                    ),
                    "files_inspected": list(node.contract.read_paths) if node else [],
                    "files_modifying": list(node.contract.write_paths) if node else [],
                    "start_time": agent.started_at.isoformat(),
                    "updated_at": agent.updated_at.isoformat(),
                    "finished_at": (
                        agent.finished_at.isoformat()
                        if agent.finished_at is not None
                        else None
                    ),
                    "elapsed_seconds": elapsed,
                    "retries": max(0, agent.attempt - 1),
                    "parent_agent": None,
                    "parent_node": node.parent_id if node else None,
                    "child_agents": sum(
                        1
                        for other in agents
                        if node
                        and other.work_node_id
                        and node_by_id.get(other.work_node_id)
                        and node_by_id[other.work_node_id].parent_id == node.id
                    ),
                    "blocked": attention_required,
                    "attention_required": attention_required,
                    "recovered": recovered,
                    "retrying": retrying,
                    "superseded": superseded,
                    "resolution_state": (
                        "needs_attention"
                        if attention_required
                        else "recovered"
                        if recovered
                        else "retrying"
                        if retrying
                        else "superseded"
                        if superseded
                        else "active"
                        if agent.status in {AgentRunStatus.QUEUED, AgentRunStatus.RUNNING, AgentRunStatus.RATE_LIMITED}
                        else "complete"
                    ),
                    "problem": problem,
                    "action_options": (
                        ["retry", "switch_model", "stop", "advanced_tracing"]
                        if attention_required
                        else ["advanced_tracing"] if raw_problem else []
                    ),
                    "blockers": [problem["summary"]] if problem and attention_required else [],
                    "latest_output": result,
                    "decisions": result.get("decisions", []) if isinstance(result, Mapping) else [],
                    "logs": logs,
                    "memory": memory,
                    "tools": list(agent.usage.get("tools") or ()),
                    "plan_revision": run.plan_revision,
                }
            )
        progress_by_id = {
            str(item.get("id") or ""): dict(item)
            for item in runtime_snapshot.task_items
            if str(item.get("id") or "")
        }
        node_rows = []
        for node in nodes:
            row = {
                "id": node.id,
                "title": node.title,
                "status": node.status.value,
                "parent_id": node.parent_id,
                "dependencies": list(node.depends_on),
                "assigned_role": node.assigned_role,
                "objective": node.objective,
                "read_paths": list(node.contract.read_paths),
                "write_paths": list(node.contract.write_paths),
                "success_criteria": list(node.contract.success_criteria),
                "attempts": node.attempts,
                "blocked": node.status in {
                    WorkNodeStatus.BLOCKED,
                    WorkNodeStatus.FAILED,
                    WorkNodeStatus.CONFLICT,
                    WorkNodeStatus.UNCERTAIN,
                },
            }
            detail = progress_by_id.get(node.id)
            if detail:
                row.update({
                    "state": detail.get("state", row["status"]),
                    "checklist": list(detail.get("checklist") or ()),
                    "evidence": list(detail.get("evidence") or ()),
                    "verified_evidence": list(detail.get("verified_evidence") or ()),
                    "verification_percent": int(detail.get("verification_percent") or 0),
                    "result_summary": str(detail.get("result_summary") or ""),
                    "issues": list(detail.get("issues") or ()),
                    "changed_files": list(detail.get("changed_files") or ()),
                })
            node_rows.append(row)
        return {
            "session_id": self.session_id,
            "session_short": self.session_id[:8],
            "plan_revision": run.plan_revision,
            "core": {"id": "core", "name": "GA3BAD Core", "status": projected_status},
            "nodes": node_rows,
            "agents": [*normal_agent_rows, *agent_rows],
            "result": {
                "status": goal.status.value,
                "summary": str(
                    goal.metadata.get("completion_summary")
                    or goal.metadata.get("outcome_summary")
                    or goal.metadata.get("result_summary")
                    or (
                        "The workflow completed with recorded evidence."
                        if goal.status is GoalStatus.COMPLETED
                        else "Outputs appear here as the workflow records them."
                    )
                ),
                "artifacts": artifact_rows,
                "changed_files": changed_files,
            },
            "goal_progress": dict(runtime_snapshot.goal_progress or {}),
            "updated_at": _iso_now(),
            "connection": "connected",
        }

    def request_agent_explanation(self, agent_id: str, question: str) -> dict[str, Any]:
        snapshot = self.agents_snapshot()
        selected = next(
            (agent for agent in snapshot["agents"] if agent["id"] == agent_id),
            None,
        )
        if selected is None:
            raise NotFoundError(f"agent is outside this session: {agent_id}")
        goal = self._goal()
        ultra_run = self.store.get_active_ultra_run(goal.id)
        ultra_agent_ids = {
            item.id
            for item in self.store.list_agent_runs(ultra_run.id)
        } if ultra_run is not None else set()
        if ultra_run is None or agent_id not in ultra_agent_ids:
            evidence = self.runtime.add_guidance(
                f"Guidance for worker {selected.get('display_name') or agent_id}: {question}"
            )
            payload = {
                "session_id": self.session_id,
                "agent_id": agent_id,
                "question": question,
                "evidence_id": getattr(evidence, "id", ""),
                "source": "local_web",
                "actor": "user",
            }
            self.store.append_event(
                "agent.explanation_requested",
                goal_id=goal.id,
                entity_type="delegation",
                entity_id=agent_id,
                payload=payload,
            )
            self.events.publish(
                "agent.explanation_requested",
                f"Guidance recorded for {selected.get('display_name') or agent_id}.",
                **payload,
            )
            return {
                "requested": True,
                "agent_id": agent_id,
                "message_id": getattr(evidence, "id", ""),
            }
        message = self.store.post_swarm_message(
            ultra_run_id=ultra_run.id,
            sender_agent_id="user@local-web",
            recipient_agent_id=agent_id,
            message_type="request",
            topic="explain.current_work",
            payload={
                "question": question,
                "plan_revision": selected["plan_revision"],
                "requested_at": _iso_now(),
            },
            correlation_id=f"web-explain:{agent_id}:{int(datetime.now(timezone.utc).timestamp())}",
        )
        payload = {
            "session_id": self.session_id,
            "agent_id": agent_id,
            "question": question,
            "message_id": message["id"],
            "source": "local_web",
            "actor": "user",
        }
        self.store.append_event(
            "agent.explanation_requested",
            goal_id=goal.id,
            entity_type="agent_run",
            entity_id=agent_id,
            payload=payload,
        )
        self.events.publish(
            "agent.explanation_requested",
            f"Explanation requested from {agent_id}.",
            **payload,
        )
        return {"requested": True, "agent_id": agent_id, "message_id": message["id"]}

    # Advanced Tracing is a separate, strictly read-only projection.  It does
    # not change ``_requested_view`` and therefore cannot take control away
    # from the deliberately simple Plan/Live workspace.
    def advanced_trace_overview(
        self,
        *,
        goal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        projection = self._advanced_trace(goal_id=goal_id, run_id=run_id)
        frozen = projection.ensure_frozen_snapshot()
        value = projection.overview()
        if frozen is not None:
            value["frozen_snapshot"] = {
                key: frozen[key]
                for key in (
                    "id", "revision", "terminal_status", "cutoff_sequence",
                    "payload_hash", "created_at",
                )
            }
        return value

    def advanced_trace_timeline(
        self,
        *,
        goal_id: str | None = None,
        run_id: str | None = None,
        after: int = 0,
        limit: int = 250,
        category: str = "",
        query: str = "",
    ) -> dict[str, Any]:
        return self._advanced_trace(goal_id=goal_id, run_id=run_id).timeline(
            after=after,
            limit=limit,
            category=category,
            query=query,
        )

    def advanced_trace_section(
        self,
        section: str,
        *,
        goal_id: str | None = None,
        run_id: str | None = None,
        include_stored_text: bool = False,
    ) -> dict[str, Any]:
        projection = self._advanced_trace(goal_id=goal_id, run_id=run_id)
        readers = {
            "files": projection.files,
            "problems": projection.problems,
            "agents": projection.agents,
            "context": projection.context,
            "changes": projection.changes,
        }
        if section == "prompts":
            return projection.prompts(include_stored_text=include_stored_text)
        reader = readers.get(str(section))
        if reader is None:
            raise NotFoundError(f"unknown advanced trace section: {section}")
        return reader()

    def advanced_trace_reveal_prompt(
        self,
        trace_id: str,
        *,
        goal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        return self._advanced_trace(goal_id=goal_id, run_id=run_id).reveal_prompt(trace_id)

    def advanced_trace_inspector(
        self,
        entity_type: str,
        entity_id: str,
        *,
        goal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        projection = self._advanced_trace(goal_id=goal_id, run_id=run_id)
        sources = {
            "file": projection.files().get("items", ()),
            "problem": projection.problems().get("items", ()),
            "agent": projection.agents().get("agents", ()),
            "node": projection.agents().get("nodes", ()),
            "change": projection.changes().get("items", ()),
            "prompt": projection.prompts().get("traces", ()),
        }
        rows = sources.get(str(entity_type))
        if rows is None:
            raise NotFoundError("unknown advanced trace entity type")
        candidate_keys = ("id", "path")
        selected = next(
            (
                item for item in rows
                if any(str(item.get(key) or "") == str(entity_id) for key in candidate_keys)
            ),
            None,
        )
        if selected is None:
            raise NotFoundError("advanced trace entity was not found")
        return {"entity_type": entity_type, "entity": selected}

    def advanced_trace_export(
        self,
        *,
        goal_id: str | None = None,
        run_id: str | None = None,
        include_stored_text: bool = False,
    ) -> dict[str, Any]:
        projection = self._advanced_trace(goal_id=goal_id, run_id=run_id)
        if not include_stored_text:
            frozen = projection.ensure_frozen_snapshot()
            if frozen is not None:
                return dict(frozen["payload"])
        return projection.export_payload(include_stored_text=include_stored_text)
