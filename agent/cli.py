"""Import-safe CLI and interactive ASCII interface for the persistent runtime."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
import traceback
import unicodedata
import uuid
from collections import Counter
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from typing import Any, Callable, Iterable, Mapping, TextIO
from urllib.parse import quote, urlsplit

from colorama import just_fix_windows_console

from . import tools
from dotenv import load_dotenv

from . import __version__
from .commands import (
    CommandKind,
    CommandParseError,
    InternalActionKind,
    UnknownCommandParseError,
    UserCommand,
    internal_action,
    parse_command,
)
from .capability import InteractionModeV2
from .config import (
    InteractionMode,
    RuntimeConfig,
    SessionPreferences,
    normalize_runtime_setting_name,
    runtime_config_values,
    runtime_setting_names,
    update_runtime_config,
)
from .diagnostics import (
    audit_agent_readiness,
    benchmark_agent_readiness,
    probe_ollama_orchestration_delta_live,
    record_agent_readiness_report,
)
from .evaluation import learn_from_benchmark_trend, record_benchmark_trend
from .events import EventBus
from .model_catalog import ExecutionClass, ModelCatalog, ModelDescriptor
from .local_provider import ProviderRequestError
from .models import DomainError, GoalStatus
from .providers import get_provider
from .runtime import AgentRuntime, ProviderUnavailableError, RuntimeErrorBase, SliceResult
from .safety import redact_data, redact_text
from .ultra import AgentProtocolError
from .session_owner import SessionOwnerLease
from .rock_coding_agent_intro import play_intro
from .sandbox import AccessLevel, DockerSandbox, PermissionAdapter, SandboxError
from .store import StateCorruptionError, StateStore, StateStoreError
from .workspace_registry import list_recent_workspaces, record_workspace
from .tui import (
    ChoiceItem,
    PersistentWorkspaceApp,
    UserExitRequested,
    WorkspaceInput,
    prompt_text,
    rich_terminal_available,
    run_loading_task,
    run_swarm_inspector,
    select_choice,
    select_horizontal_action,
)
from .concurrency import ConcurrencyCapacity, probe_concurrency
from .credentials import (
    api_key_status,
    normalize_api_key_provider,
    save_provider_api_key,
)
from .tui_telemetry import TelemetrySampler
from .ui_state import (
    ActivityStage,
    AttentionKind,
    AttentionOption,
    AttentionRequest,
    ExperienceMode,
    WorkspaceUIStore,
    answer_question,
    answer_recommended_remaining,
    is_recommended_defaults_utterance,
    question_session,
)
from .action_policy import plan_review_reasons
from .ui import (
    ApprovalPromptRequested,
    COMMAND_GROUPS,
    SLASH_COMMANDS,
    ConsoleUI,
    DashboardView,
    HELP_TEXT,
    WorkspaceRefreshRequested,
    render_agent_detail,
    render_agents,
    render_memory,
    render_plan,
    render_slash_menu,
    render_trace,
    render_tree,
    contextual_commands,
)
from .ultra_models import AgentRunStatus, BrainSection
from .version_control import GitProtectionManager, GitProtectionStatus, VersionControlError


APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROJECTS_ROOT = APP_ROOT / "projects"


class PickerBack(Exception):
    """Internal navigation signal used by the staged interactive setup."""


def _provider_request_failure(error: BaseException) -> ProviderRequestError | None:
    """Find a typed provider failure through wrapper exceptions."""

    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ProviderRequestError):
            return current
        cause = getattr(current, "__cause__", None)
        current = cause if isinstance(cause, BaseException) else getattr(
            current, "__context__", None
        )
    return None


def _semantic_recovery_failure_kinds(
    pending_semantic: Mapping[str, Any] | None,
) -> tuple[bool, bool]:
    """Return ``(contract_failure, provider_failure)`` for a saved turn.

    A pending semantic checkpoint only proves that a turn is unfinished. It
    does not prove that the provider failed: the model may have returned a
    response that the schema or semantic validator rejected. Validation
    category is authoritative when present; the coarser failure kind supports
    legacy checkpoints.
    """

    if not isinstance(pending_semantic, Mapping):
        return False, False
    validation_raw = pending_semantic.get("last_validation_error")
    validation = dict(validation_raw) if isinstance(validation_raw, Mapping) else {}
    category = str(validation.get("category") or "").strip().casefold()
    failure_kind = str(pending_semantic.get("failure_kind") or "").strip().casefold()
    contract_failure = category in {"schema", "semantic", "contract"} or (
        not category and failure_kind in {"schema", "semantic", "contract"}
    )
    provider_failure = not contract_failure and (
        category
        in {
            "provider",
            "transport",
            "network",
            "quota",
            "rate_limit",
            "timeout",
        }
        or failure_kind
        in {
            "provider",
            "transport",
            "network",
            "quota",
            "rate_limit",
            "timeout",
        }
    )
    return contract_failure, provider_failure


def _full_auto_retry_delay(attempt: int) -> float:
    """Persistent provider retry backoff for unattended local execution."""

    normalized = max(1, int(attempt))
    return float(min(300, 5 * (2 ** min(6, normalized - 1))))


def _model_size_billions(value: object) -> float:
    """Parse common Ollama parameter-size labels without trusting free text."""

    text = str(value or "").strip().upper().replace(",", "")
    match = re.search(r"(\d+(?:\.\d+)?)\s*([TGMK]?B)?", text)
    if match is None:
        return 0.0
    try:
        amount = float(match.group(1))
    except (TypeError, ValueError):
        return 0.0
    multiplier = {
        "TB": 1_000.0,
        "GB": 1.0,
        "MB": 0.001,
        "KB": 0.000001,
        # Ollama's parameter labels use ``B`` for billions (for example
        # ``70B``), not bytes.
        "B": 1.0,
        None: 1.0,
    }.get(match.group(2), 1.0)
    return amount * multiplier


def _local_model_strength(descriptor: ModelDescriptor) -> tuple[object, ...]:
    """Rank local fallbacks by advertised capability, not catalog name order."""

    metadata = getattr(descriptor, "metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {}
    band = str(metadata.get("capability_band") or "").casefold()
    band_score = {
        "frontier": 4.0,
        "high": 3.0,
        "medium": 2.0,
        "low": 1.0,
    }.get(band, 0.0)

    def numeric(*keys: str) -> float:
        for key in keys:
            raw = metadata.get(key)
            if raw is None:
                continue
            try:
                return float(raw)
            except (TypeError, ValueError):
                parsed = _model_size_billions(raw)
                if parsed:
                    return parsed
        return 0.0

    # The final model name makes ties stable across providers/platforms.
    return (
        numeric("parameter_count_billions", "parameter_size", "parameters"),
        numeric("active_parameter_size", "active_parameters"),
        band_score,
        numeric("context_window_tokens", "context_length", "num_ctx"),
        numeric("maximum_output_tokens", "max_output_tokens", "num_predict"),
        str(getattr(descriptor, "model", "")).casefold(),
    )


def _local_model_identity_keys(descriptor: object) -> frozenset[str]:
    """Return stable aliases used to avoid retrying a failed local model."""

    provider = str(getattr(descriptor, "provider", "") or "").strip().casefold()
    model = str(getattr(descriptor, "model", "") or "").strip().casefold()
    descriptor_id = str(getattr(descriptor, "id", "") or "").strip().casefold()
    keys = {item for item in (model, descriptor_id) if item}
    if provider and model:
        keys.update({f"{provider}/{model}", f"{provider}:{model}"})
    return frozenset(keys)


def _runtime_model_identity_keys(runtime: object) -> frozenset[str]:
    """Normalize the active runtime model into the same aliases as a catalog entry."""

    raw_model = str(getattr(runtime, "model_name", "") or "").strip().casefold()
    provider = str(getattr(runtime, "provider_name", "") or "").strip().casefold()
    keys = {item for item in (raw_model,) if item}
    model = raw_model
    if "/" in model:
        maybe_provider, model = model.split("/", 1)
        keys.add(model)
        if maybe_provider and model:
            keys.update({f"{maybe_provider}/{model}", f"{maybe_provider}:{model}"})
    if provider and model:
        keys.update({f"{provider}/{model}", f"{provider}:{model}"})
    return frozenset(keys)


def _strongest_local_model(
    models: Iterable[ModelDescriptor],
    *,
    excluded: Iterable[str] = (),
) -> ModelDescriptor | None:
    """Choose the strongest tool-capable local model not in the failover set."""

    excluded_keys = {
        str(item).strip().casefold()
        for item in excluded
        if str(item).strip()
    }
    candidates = tuple(
        descriptor
        for descriptor in models
        if descriptor.execution_class is ExecutionClass.LOCAL
        and descriptor.supports_tools
        and not (_local_model_identity_keys(descriptor) & excluded_keys)
    )
    return max(candidates, key=_local_model_strength, default=None)


def _strongest_cloud_model(
    models: Iterable[ModelDescriptor],
    *,
    excluded: Iterable[str] = (),
) -> ModelDescriptor | None:
    """Choose the strongest compatible cloud model without crossing to local."""

    excluded_keys = {
        str(item).strip().casefold()
        for item in excluded
        if str(item).strip()
    }
    candidates = tuple(
        descriptor
        for descriptor in models
        if descriptor.execution_class is ExecutionClass.CLOUD
        and descriptor.supports_tools
        and not (_local_model_identity_keys(descriptor) & excluded_keys)
    )
    return max(candidates, key=_local_model_strength, default=None)


# A transient local load/GPU timeout should get one retry before Full Auto
# changes models.  The bounded threshold avoids silently switching on a single
# hiccup while preventing an unattended run from retrying one broken runner
# forever when another compatible local model is available.
_FULL_AUTO_LOCAL_FAILOVER_AFTER = 2
_AUTOMATIC_SEMANTIC_REPAIR_CYCLES = 2


def _next_project_name(root: Path) -> str:
    index = 1
    while (root / f"project-{index:03d}").exists():
        index += 1
    return f"project-{index:03d}"


def _resolve_workspace(path: str | os.PathLike[str], *, create: bool = False) -> Path:
    candidate = Path(path).expanduser()
    try:
        if create:
            # ``--create-workspace`` is an ensure operation: shell commands
            # should remain repeatable after the first invocation creates the
            # directory or after a later setup step leaves durable metadata in
            # it. An existing non-directory is still rejected below.
            candidate.mkdir(parents=True, exist_ok=True)
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"workspace does not exist or is invalid: {candidate}") from exc
    if not resolved.is_dir():
        raise ValueError(f"workspace is not a directory: {resolved}")
    return resolved


def _choose_existing_folder(initial: Path) -> Path | None:
    """Open the platform folder picker, returning ``None`` when cancelled."""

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
        # Headless/SSH sessions and minimal Python builds may not provide a
        # usable GUI. The caller keeps the keyboard menu open or offers the
        # plain path fallback instead of crashing setup.
        return None
    finally:
        if dialog_root is not None:
            try:
                dialog_root.destroy()
            except Exception:
                pass


def choose_workspace(
    projects_root: str | os.PathLike[str] = DEFAULT_PROJECTS_ROOT,
    *,
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    rich: bool | None = None,
    initial: str | os.PathLike[str] | None = None,
    step_label: str = "Setup 1 of 5",
    no_color: bool = False,
    reduced_motion: bool = False,
) -> Path:
    """Choose any existing directory, or create a contained numbered workspace."""
    root = Path(projects_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve(strict=True)

    def selected_workspace(value: Path) -> Path:
        """Persist selection before model/provider setup can block or fail."""

        try:
            record_workspace(value)
        except (OSError, RuntimeError, ValueError):
            pass
        return value

    contained: list[Path] = []
    for candidate in root.iterdir():
        if not candidate.is_dir():
            continue
        try:
            resolved = candidate.resolve(strict=True)
            if resolved.parent == root:
                contained.append(resolved)
        except (OSError, RuntimeError):
            continue
    contained.sort(key=lambda item: item.name.casefold())
    recent_entries = list_recent_workspaces(limit=50)
    recent_activity: dict[str, tuple[float, Path, str]] = {}
    for item in recent_entries:
        if not item.get("available"):
            continue
        workspace = Path(str(item["path"]))
        key = os.path.normcase(str(workspace))
        recent_activity[key] = (
            float(item.get("last_opened") or 0),
            workspace,
            str(item.get("name") or workspace.name),
        )
    # Backfill projects opened before the global registry existed. A state DB
    # is durable evidence that the workspace was used by this application.
    for workspace in contained:
        state_db = workspace / ".coding-agent" / "state.db"
        try:
            activity = state_db.stat().st_mtime
        except OSError:
            continue
        key = os.path.normcase(str(workspace))
        registered = recent_activity.get(key)
        if registered is None or activity > registered[0]:
            recent_activity[key] = (activity, workspace, workspace.name)
    recent_values = sorted(
        recent_activity.values(), key=lambda value: value[0], reverse=True
    )[:5]
    use_rich = (
        rich_terminal_available(input_func=input_func, output=output)
        if rich is None
        else bool(rich)
    )
    if use_rich:
        next_name = _next_project_name(root)
        last_workspace: Path | None = None
        if initial is not None:
            try:
                candidate = Path(initial).expanduser().resolve(strict=True)
                if candidate.is_dir():
                    last_workspace = candidate
            except (OSError, RuntimeError):
                pass
        if last_workspace is None and recent_values:
            last_workspace = recent_values[0][1]
        picker_start = last_workspace or root

        while True:
            recent_count = len(recent_values)
            latest_copy = (
                f"Last opened: {last_workspace.name}\n{last_workspace}"
                if last_workspace is not None
                else "No recent project has been recorded yet."
            )
            selected = select_choice(
                (
                    ChoiceItem(
                        key="__create__",
                        label=f"1. Create {next_name}",
                        description=(
                            f"Create {root / next_name}\nA clean new folder inside this workspace."
                        ),
                        meta="New folder",
                        value="__create__",
                    ),
                    ChoiceItem(
                        key="__picker__",
                        label="2. Open an existing folder",
                        description=(
                            f"Open the system folder picker.\nIt starts from {picker_start}."
                        ),
                        meta="Folder picker",
                        value="__picker__",
                    ),
                    ChoiceItem(
                        key="__recent__",
                        label="3. Recent projects",
                        description=latest_copy,
                        meta=f"{recent_count} saved" if recent_count else "None yet",
                        value="__recent__",
                        disabled=not bool(recent_values),
                        disabled_reason="Open or create a project first; it will appear here next time.",
                    ),
                ),
                title="How do you want to open a workspace?",
                subtitle="Press 1, 2, or 3; you can also use the arrow keys and Enter.",
                initial_key="__recent__" if recent_values else "__create__",
                filterable=False,
                step_label=step_label,
                action_label="Continue",
                shortcuts={"1": "__create__", "2": "__picker__", "3": "__recent__"},
                no_color=no_color,
                reduced_motion=reduced_motion,
                input_func=input_func,
                output=output,
            )
            if selected is None:
                raise PickerBack()
            if selected.value == "__create__":
                return selected_workspace(_resolve_workspace(root / next_name, create=True))
            if selected.value == "__picker__":
                chosen = _choose_existing_folder(picker_start)
                if chosen is None:
                    continue
                return selected_workspace(_resolve_workspace(chosen))

            recent_choice = select_choice(
                tuple(
                    ChoiceItem(
                        key=str(workspace),
                        label=name,
                        description=(
                            f"{workspace}\nRecent project. Enter opens it without changing files."
                        ),
                        meta="Last opened" if index == 0 else "Recent",
                        value=workspace,
                    )
                    for index, (_timestamp, workspace, name) in enumerate(recent_values)
                ),
                title="Recent projects",
                subtitle="Choose a saved project, or press Esc to return to the three options.",
                initial_key=str(last_workspace) if last_workspace is not None else None,
                filterable=True,
                step_label=step_label,
                action_label="Open",
                no_color=no_color,
                reduced_motion=reduced_motion,
                input_func=input_func,
                output=output,
            )
            if recent_choice is None:
                continue
            return selected_workspace(Path(recent_choice.value))

    recent_workspaces = [value[1] for value in recent_values]
    while True:
        next_name = _next_project_name(root)
        print("How do you want to open a workspace?", file=output)
        print(f"  1. Create {next_name}", file=output)
        print("  2. Open an existing folder", file=output)
        print(f"  3. Recent projects ({len(recent_workspaces)})", file=output)
        choice = input_func("choice [1]> ").strip()
        if not choice or choice == "1":
            created = root / _next_project_name(root)
            return selected_workspace(_resolve_workspace(created, create=True))
        if choice == "2":
            initial_folder = recent_workspaces[0] if recent_workspaces else root
            chosen = _choose_existing_folder(initial_folder)
            if chosen is not None:
                return selected_workspace(_resolve_workspace(chosen))
            try:
                raw_path = input_func("folder path (blank returns)> ").strip()
            except (EOFError, KeyboardInterrupt):
                continue
            if raw_path:
                try:
                    return selected_workspace(_resolve_workspace(raw_path))
                except ValueError as exc:
                    print(str(exc), file=output)
            continue
        if choice == "3":
            if not recent_workspaces:
                print("No recent projects yet.", file=output)
                continue
            print("Recent projects", file=output)
            for index, workspace in enumerate(recent_workspaces, start=1):
                print(f"  {index}. {workspace.name}  {workspace}", file=output)
            recent_choice = input_func("recent number (blank returns)> ").strip()
            if recent_choice.isdigit() and 1 <= int(recent_choice) <= len(recent_workspaces):
                return selected_workspace(recent_workspaces[int(recent_choice) - 1])
            continue
        print("Choose 1, 2, or 3.", file=output)


def _session_public_title(session: Mapping[str, Any]) -> str:
    state = dict(session.get("state") or {})
    title = " ".join(str(state.get("session_title") or "").split())
    if title:
        return title
    objective = " ".join(str(session.get("goal_objective") or "").split())
    if objective:
        return textwrap.shorten(objective, width=64, placeholder="…")
    return "Previous project session"


def choose_workspace_session(
    workspace: Path,
    *,
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    rich: bool = True,
    no_color: bool = False,
    reduced_motion: bool = False,
) -> str:
    """Choose a fresh session or a named prior session for one project."""

    state_db = workspace / ".coding-agent" / "state.db"
    new_id = f"workspace-{uuid.uuid4().hex[:12]}"
    if not state_db.is_file():
        return new_id
    session_store: StateStore | None = None
    try:
        session_store = StateStore(workspace)
        sessions = list(session_store.list_workflow_sessions(limit=50))
    except (OSError, StateStoreError, ValueError, RuntimeError):
        return new_id
    finally:
        if session_store is not None:
            session_store.close()
    if not sessions:
        return new_id

    if rich:
        choices = [
            ChoiceItem(
                key="__new_session__",
                label="Start a new session",
                description=(
                    "Keep the same project files and settings, but start with a clean "
                    "conversation and workflow history."
                ),
                meta="New",
                value=new_id,
            )
        ]
        for index, session in enumerate(sessions):
            status = str(
                session.get("goal_status")
                or session.get("run_state")
                or "idle"
            )
            updated = str(session.get("updated_at") or "")
            choices.append(
                ChoiceItem(
                    key=str(session["id"]),
                    label=_session_public_title(session),
                    description=(
                        "Continue this project's saved conversation and workflow.\n"
                        f"Updated {updated} · status {status}"
                    ),
                    meta="Recent" if index == 0 else "Saved",
                    value=str(session["id"]),
                )
            )
        selected = select_choice(
            choices,
            title="Choose a session",
            subtitle=(
                f"{workspace.name} has saved sessions. Start clean or continue one by name."
            ),
            initial_key="__new_session__",
            filterable=True,
            step_label="2. Choose a session",
            action_label="Continue",
            no_color=no_color,
            reduced_motion=reduced_motion,
            input_func=input_func,
            output=output,
        )
        if selected is None:
            raise PickerBack()
        return str(selected.value)

    print(f"Sessions for {workspace.name}", file=output)
    print("  0. Start a new session", file=output)
    for index, session in enumerate(sessions, start=1):
        print(f"  {index}. {_session_public_title(session)}", file=output)
    while True:
        raw = input_func("session [0]> ").strip()
        if not raw or raw == "0":
            return new_id
        if raw.isdigit() and 1 <= int(raw) <= len(sessions):
            return str(sessions[int(raw) - 1]["id"])
        print("Choose a listed session number.", file=output)


def choose_model(
    catalog: ModelCatalog,
    *,
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    rich: bool | None = None,
    initial: str | None = None,
    step_label: str = "Setup 3 of 5",
    no_color: bool = False,
    reduced_motion: bool = False,
) -> ModelDescriptor:
    """Require one explicit tool-capable model selection, Ollama first."""

    use_rich = (
        rich_terminal_available(input_func=input_func, output=output)
        if rich is None
        else bool(rich)
    )
    discovered = (
        run_loading_task(
            catalog.discover,
            title="Finding available models",
            detail="Checking Ollama and configured cloud providers",
            state="search",
            input_func=input_func,
            output=output,
            no_color=no_color,
            reduced_motion=reduced_motion,
        )
        if use_rich
        else catalog.discover()
    )
    if discovered is None:
        raise PickerBack()
    models = tuple(discovered)
    if not models:
        for diagnostic in catalog.diagnostics:
            print(f"  {diagnostic.source}: {diagnostic.message}", file=output)
        raise ValueError(
            "no tool-capable model is available; start Ollama or configure OpenAI/Gemini"
        )
    if use_rich:
        recommended = next(
            (item for item in models if item.execution_class is ExecutionClass.CLOUD),
            models[0],
        )
        initial_key = next(
            (
                item.id
                for item in models
                if initial in {item.id, item.model, item.display_name}
            ),
            recommended.id,
        )
        choices = []
        for descriptor in models:
            speed = (
                "PARALLEL"
                if descriptor.execution_class is ExecutionClass.CLOUD
                else "SEQUENTIAL"
            )
            location = descriptor.execution_class.value.upper()
            provider_note = (
                (
                    "Credentials configured; connectivity and model access are verified on first use."
                    if descriptor.source == "environment"
                    else "Network inference; independent agents can run in parallel."
                )
                if descriptor.execution_class is ExecutionClass.CLOUD
                else "Runs locally; one agent works at a time."
            )
            choices.append(
                ChoiceItem(
                    key=descriptor.id,
                    label=descriptor.display_name,
                    description=(
                        f"{provider_note}\nProvider: {descriptor.provider} · Tool calling available."
                    ),
                    meta=(
                        f"{location} · {speed} · Recommended"
                        if descriptor.id == recommended.id
                        else f"{location} · {speed}"
                    ),
                    value=descriptor,
                )
            )
        selected = select_choice(
            choices,
            title="Choose a model",
            subtitle="Ollama models are probed now; configured cloud models are verified on first use.",
            initial_key=initial_key,
            filterable=True,
            step_label=step_label,
            action_label="Use model",
            no_color=no_color,
            reduced_motion=reduced_motion,
            input_func=input_func,
            output=output,
        )
        if selected is None:
            raise PickerBack()
        return selected.value
    print("Models", file=output)
    for index, descriptor in enumerate(models, start=1):
        speed = "parallel" if descriptor.execution_class is ExecutionClass.CLOUD else "sequential"
        print(
            f"  {index:>2}. {descriptor.display_name}  "
            f"[{descriptor.execution_class.value} · {speed}]",
            file=output,
        )
    while True:
        choice = input_func("model> ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(models):
            return models[int(choice) - 1]
        if choice:
            exact = [
                item
                for item in models
                if choice in {item.id, item.model, item.display_name}
            ]
            if len(exact) == 1:
                return exact[0]
        print("Choose one listed model by number or exact name.", file=output)


def choose_access_level(
    *,
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    sandbox: DockerSandbox | None = None,
    rich: bool | None = None,
    initial: str | AccessLevel = AccessLevel.NORMAL,
    step_label: str = "Setup 4 of 5",
    no_color: bool = False,
    reduced_motion: bool = False,
) -> AccessLevel:
    use_rich = (
        rich_terminal_available(input_func=input_func, output=output)
        if rich is None
        else bool(rich)
    )
    if use_rich:
        choices = (
            ChoiceItem(
                key=AccessLevel.NORMAL.value,
                label="Normal",
                description=(
                    "Ask before dependency, process, browser-control, and other risky actions."
                ),
                meta="Recommended",
                value=AccessLevel.NORMAL,
            ),
            ChoiceItem(
                key=AccessLevel.FULL.value,
                label="Full access",
                description=(
                    "Run the accepted task unattended in this workspace; auto-resolve approvals and bounded retries."
                ),
                meta="No more questions",
                value=AccessLevel.FULL,
            ),
        )
        initial_level = AccessLevel.parse(initial)
        selected = select_choice(
            choices,
            title="Choose access",
            subtitle="You can change this later with F4 or in Settings.",
            initial_key=(
                initial_level.value
            ),
            filterable=False,
            step_label=step_label,
            action_label="Use access",
            no_color=no_color,
            reduced_motion=reduced_motion,
            input_func=input_func,
            output=output,
        )
        if selected is None:
            raise PickerBack()
        return selected.value
    print("Access", file=output)
    print("  1. normal  approvals stay enabled", file=output)
    print("  2. full    unattended execution for the accepted task in this workspace", file=output)
    while True:
        choice = input_func("permissions [normal]> ").strip().lower()
        if choice in {"2", "full"}:
            return AccessLevel.FULL
        if choice in {"", "1", "normal"}:
            return AccessLevel.NORMAL
        print("Choose normal or full.", file=output)


def choose_project_protection(
    workspace: str | os.PathLike[str],
    *,
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    rich: bool | None = None,
    step_label: str = "Setup 2 of 5",
    no_color: bool = False,
    reduced_motion: bool = False,
) -> GitProtectionStatus:
    """Choose an honest recovery tier before model execution can modify files."""

    manager = GitProtectionManager(workspace)
    use_rich = (
        rich_terminal_available(input_func=input_func, output=output)
        if rich is None
        else bool(rich)
    )
    while True:
        status = (
            run_loading_task(
                manager.inspect,
                title="Checking project protection",
                detail="Inspecting local Git history and GitHub backup",
                state="sync",
                input_func=input_func,
                output=output,
                no_color=no_color,
                reduced_motion=reduced_motion,
            )
            if use_rich
            else manager.inspect()
        )
        if status is None:
            raise PickerBack()

        github_unavailable_reason = ""
        if not status.gh_available:
            github_unavailable_reason = (
                "GitHub CLI is not installed. Install `gh`, run `gh auth login`, then reopen project protection."
            )
        elif not status.gh_authenticated:
            github_unavailable_reason = (
                "GitHub CLI is not signed in. Run `gh auth login`, then reopen project protection."
            )

        if status.github_connected:
            # The inspection result is authoritative. A connected project does
            # not need another protection decision every time it is opened.
            manager.configure(auto_checkpoint=True, auto_push=True, provider="github")
            return manager.inspect()

        connect_description = (
            "Create a private repository in your signed-in GitHub account, connect origin, and push the protected baseline."
            if not github_unavailable_reason
            else f"Unavailable: {github_unavailable_reason}"
        )
        can_connect = not bool(github_unavailable_reason)
        choices = (
            ChoiceItem(
                key="github",
                label="Connect this project to GitHub",
                description=connect_description,
                meta="Recommended" if can_connect else "Unavailable",
                value="github",
                disabled=not can_connect,
                disabled_reason=github_unavailable_reason,
            ),
            ChoiceItem(
                key="local",
                label="Continue without GitHub",
                description=(
                    "Keep or create local Git checkpoints for undo; nothing is published or pushed."
                    if status.git_available
                    else "Continue with current-run recovery only because Git is not installed."
                ),
                meta="Local only" if status.git_available else "Limited undo",
                value="local" if status.git_available else "snapshot",
            ),
        )
        initial_key = "github" if can_connect else "local"

        if use_rich:
            selected = select_choice(
                choices,
                title="Protect this project before starting",
                subtitle=(
                    "This project is not connected to GitHub. Connect it automatically, or continue locally without publishing anything."
                ),
                initial_key=initial_key,
                filterable=False,
                step_label=step_label,
                action_label="Continue",
                no_color=no_color,
                reduced_motion=reduced_motion,
                input_func=input_func,
                output=output,
            )
            if selected is None:
                raise PickerBack()
            action = str(selected.value)
        else:
            print("Project protection", file=output)
            print(f"  {status.detail}", file=output)
            available = [item for item in choices if not item.disabled]
            for index, item in enumerate(available, start=1):
                recommended = " [Recommended]" if item.key == initial_key else ""
                print(f"  {index}. {item.label}{recommended}", file=output)
                print(f"     {item.description}", file=output)
            while True:
                raw = input_func("protection [1]> ").strip()
                if not raw:
                    action = initial_key
                    break
                if raw.isdigit() and 1 <= int(raw) <= len(available):
                    action = str(available[int(raw) - 1].value)
                    break
                print("Choose one available protection option.", file=output)

        if action == "github":
            try:
                return manager.connect_github_private()
            except VersionControlError as exc:
                print(f"GitHub connection could not be completed: {exc}", file=output)
                continue
        if action == "local":
            protected = manager.ensure_local_history()
            # An already-connected repository can intentionally disable auto-push.
            if status.github_connected:
                manager.configure(auto_checkpoint=True, auto_push=False, provider="local_git")
                return manager.inspect()
            return protected
        if action == "snapshot":
            return manager.use_snapshot_only()


def choose_interaction_mode(
    *,
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    rich: bool | None = None,
    initial: str | InteractionMode = InteractionMode.NORMAL,
    step_label: str = "Setup 5 of 5",
    no_color: bool = False,
    reduced_motion: bool = False,
    ultra_disabled_reason: str = "",
) -> InteractionMode:
    use_rich = (
        rich_terminal_available(input_func=input_func, output=output)
        if rich is None
        else bool(rich)
    )
    if use_rich:
        selected_mode = InteractionMode.parse(initial)
        selected = select_choice(
            (
                ChoiceItem(
                    key=InteractionMode.NORMAL.value,
                    label="Execution",
                    description=(
                        "Run the recursive agent workflow from the terminal. The harness "
                        "chooses specialist count from the approved task demand."
                    ),
                    meta="Current" if selected_mode is InteractionMode.NORMAL else "Recommended",
                    value=InteractionMode.NORMAL,
                ),
                ChoiceItem(
                    key=InteractionMode.PLAN.value,
                    label="Ultra Plan",
                    description=(
                        "Open the calm planning workspace, refine the plan and first-layer "
                        "agents, then hand the approved Goal back to the terminal."
                    ),
                    meta="Current" if selected_mode is InteractionMode.PLAN else "Plan first",
                    value=InteractionMode.PLAN,
                ),
            ),
            title="Choose the next workflow",
            subtitle="Execution routes each message automatically; Ultra Plan adds an explicit planning boundary.",
            initial_key=(
                InteractionMode.PLAN.value
                if selected_mode is InteractionMode.PLAN
                else InteractionMode.NORMAL.value
            ),
            filterable=False,
            step_label=step_label,
            action_label="Use mode",
            no_color=no_color,
            reduced_motion=reduced_motion,
            input_func=input_func,
            output=output,
        )
        if selected is None:
            raise PickerBack()
        return selected.value
    print("Mode", file=output)
    print("  1. execution    automatic Chat or recursive execution for each message", file=output)
    print("  2. ultra-plan   explicit terminal plan review, then Execution", file=output)
    while True:
        choice = input_func("mode> ").strip().lower()
        aliases = {"1": "normal", "2": "plan", "execution": "normal", "ultra-plan": "plan", "ultraplan": "plan"}
        choice = aliases.get(choice, choice)
        choice = {
            "working": "normal", "work": "normal", "goal": "normal",
            "ultra": "normal", "deep": "normal", "max": "normal",
        }.get(choice, choice)
        if choice in {"normal", "chat", "plan"}:
            return InteractionMode.parse(choice)
        print("Choose execution or ultra-plan.", file=output)


def choose_concurrency(
    capacity: ConcurrencyCapacity,
    *,
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    rich: bool = False,
    no_color: bool = False,
    reduced_motion: bool = False,
    step_label: str = "Choose agent count",
    initial: int | None = None,
) -> int:
    """Ask only when the selected model can safely run multiple workers."""

    if capacity.safe_max <= 1:
        return 1
    initial_value = (
        int(initial)
        if initial is not None and 1 <= int(initial) <= capacity.safe_max
        else capacity.recommended
    )
    choices = tuple(
        ChoiceItem(
            key=str(value),
            label=f"{value} agent{'s' if value != 1 else ''}",
            description=(
                "Conservative recommended balance with context headroom."
                if value == capacity.recommended
                else "Parallel work still uses disjoint write scopes and file leases."
            ),
            meta="Recommended" if value == capacity.recommended else "",
            value=value,
        )
        for value in range(1, capacity.safe_max + 1)
    )
    if rich:
        selected = select_choice(
            choices,
            title="Choose active agent capacity",
            subtitle=capacity.reason,
            initial_key=str(initial_value),
            filterable=False,
            step_label=step_label,
            action_label="Use capacity",
            no_color=no_color,
            reduced_motion=reduced_motion,
            input_func=input_func,
            output=output,
        )
        if selected is None:
            raise PickerBack()
        return int(selected.value)
    print(f"Agent capacity · {capacity.reason}", file=output)
    for value in range(1, capacity.safe_max + 1):
        marker = " [Recommended]" if value == capacity.recommended else ""
        print(f"  {value}. {value} agent{'s' if value != 1 else ''}{marker}", file=output)
    while True:
        raw = input_func(f"agents [{initial_value}]> ").strip()
        if not raw:
            return initial_value
        if raw.isdigit() and 1 <= int(raw) <= capacity.safe_max:
            return int(raw)
        print(f"Choose a value from 1 to {capacity.safe_max}.", file=output)


def _descriptor_for_explicit_model(
    provider: str,
    model: str,
    *,
    catalog: ModelCatalog | None = None,
) -> ModelDescriptor:
    model = _validated_model_name(model)
    if catalog is not None and provider == "ollama":
        for item in catalog.discover():
            if item.provider == provider and item.model == model:
                return item
        omitted = [
            item.message
            for item in catalog.diagnostics
            if item.source == f"ollama:{model}" and "omit" in item.message.casefold()
        ]
        if omitted:
            raise ValueError(
                f"Ollama model {model!r} is not selectable because it does not advertise tool calling"
            )
    cloud = provider in {"openai", "gemini"} or model.casefold().endswith(
        (":cloud", "-cloud")
    )
    host = (catalog.ollama_host if catalog is not None else os.getenv("OLLAMA_HOST")) if provider == "ollama" else None
    if provider == "ollama" and host:
        lowered = host.casefold()
        if not any(marker in lowered for marker in ("localhost", "127.0.0.1", "[::1]")):
            cloud = True
    return ModelDescriptor(
        provider=provider,
        model=model,
        host=host,
        execution_class=ExecutionClass.CLOUD if cloud else ExecutionClass.LOCAL,
        capabilities=("tools",),
        source="explicit",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coding-agent",
        description="Persistent plan-first coding agent with adaptive workers and an ASCII control surface.",
    )
    parser.add_argument("--workspace", help="Existing project directory. Interactive selection is used when omitted.")
    parser.add_argument(
        "--session",
        help="Resume an existing session ID from --workspace without repeating model or concurrency setup.",
    )
    parser.add_argument(
        "--new-session",
        action="store_true",
        help=(
            "Start a fresh empty workflow thread in the selected workspace. "
            "Project protection and files are reused, but no previous prompt, goal, or chat is loaded."
        ),
    )
    parser.add_argument(
        "--create-workspace",
        action="store_true",
        help="Create the path passed to --workspace when it does not already exist.",
    )
    parser.add_argument("--projects-root", default=os.getenv("AGENT_PROJECTS_DIR", str(DEFAULT_PROJECTS_ROOT)))
    parser.add_argument("--provider", choices=("openai", "gemini", "ollama"), help="Override LLM_PROVIDER.")
    parser.add_argument("--model", help="Override the selected provider's model for this run.")
    parser.add_argument(
        "--mode",
        type=lambda value: InteractionMode.parse(value).value,
        metavar="{execution,ultra-plan}",
        help=(
            "Choose Execution or Ultra Plan, which keeps an explicit terminal review before "
            "the same recursive execution engine. Legacy saved mode spellings remain accepted."
        ),
    )
    parser.add_argument(
        "--permissions",
        choices=(AccessLevel.NORMAL.value, AccessLevel.FULL.value),
        help="Workspace permission profile. Full continues the accepted task without further questions.",
    )
    parser.add_argument(
        "--setup-sandbox",
        action="store_true",
        help="Build/validate the one-time versioned Docker sandbox, then continue.",
    )
    parser.add_argument(
        "--command",
        action="append",
        default=[],
        metavar="TEXT",
        help="Run a public UI command (repeatable), for example --command '/help'.",
    )
    parser.add_argument(
        "--web-only",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Persist through no-progress attempts; pause on repeated provider failures or real user input.",
    )
    parser.add_argument("--interactive", action="store_true", help="Enter the REPL after --command actions.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Use the line-oriented UI instead of full-screen pickers and motion.",
    )
    parser.add_argument(
        "--reduced-motion",
        action="store_true",
        help="Use slower, simpler terminal animation without shimmer.",
    )
    parser.add_argument("--debug", action="store_true", help="Show tracebacks for harness errors.")
    parser.add_argument("--version", action="version", version=f"coding-agent {__version__}")
    return parser


def _validated_model_name(value: str) -> str:
    model = str(value).strip()
    if (
        not model
        or len(model) > 200
        or any(unicodedata.category(character).startswith("C") for character in model)
    ):
        raise ValueError(
            "model must be a non-empty name without control characters (maximum 200 characters)"
        )
    return model


def _configure_provider_environment(provider: str | None, model: str | None) -> str:
    if provider:
        os.environ["LLM_PROVIDER"] = provider
    selected = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if selected not in {"openai", "gemini", "ollama"}:
        raise ValueError(
            f"Unknown LLM_PROVIDER {selected!r}; choose openai, gemini, or ollama"
        )
    if model is not None:
        model = _validated_model_name(model)
        variable = {"openai": "OPENAI_MODEL", "gemini": "GEMINI_MODEL", "ollama": "OLLAMA_MODEL"}[selected]
        os.environ[variable] = model
    return selected


def _show_history(runtime: AgentRuntime, console: ConsoleUI) -> None:
    goal = runtime.active_goal() or runtime.store.get_latest_goal(runtime.session_id)
    if goal is None:
        console.write("No goal history yet.")
        return
    events = runtime.store.list_recent_events(goal.id, limit=50)
    console.write(f"History for {goal.id} ({goal.status.value})")
    for event in events[-30:]:
        detail = event.payload.get("reason") or event.payload.get("summary") or event.payload.get("to") or event.entity_id or ""
        console.write(f"  {event.sequence:>4}  {event.event_type:<28} {str(detail)[:120]}")
    delegations = runtime.store.list_delegations(goal.id)
    if delegations:
        console.write("Adaptive workers")
        for worker in delegations[-20:]:
            console.write(
                f"  {worker.id[-10:]:<10} {worker.status.value:<12} {worker.task_id:<8} "
                f"{worker.role.name}: {(worker.result_summary or worker.brief)[:100]}"
            )
    uncertain = runtime.store.list_actions(goal.id, status="uncertain")
    if uncertain:
        console.write("Uncertain actions (inspect and resolve from the recovery card)")
        for action in uncertain:
            console.write(
                f"  {action['id']}  {action['tool_name']} task={action['task_id'] or '-'} risk={action['risk']}"
            )
    uncertain_workers = [
        worker for worker in delegations if worker.status.value == "uncertain"
    ]
    if uncertain_workers:
        console.write("Uncertain workers (inspect and resolve from the recovery card)")
        for worker in uncertain_workers:
            console.write(
                f"  {worker.id}  task={worker.task_id} role={worker.role.name}"
            )


def _show_versions(runtime: AgentRuntime, console: ConsoleUI) -> None:
    status = runtime.version_control.inspect()
    checkpoints = runtime.version_history(30)
    console.write(f"Project protection: {status.detail}")
    if status.remote_url:
        console.write(f"GitHub: {status.remote_url}")
    if not checkpoints:
        console.write("No protected checkpoints yet.")
        return
    console.write("Protected checkpoints (newest first)")
    for index, item in enumerate(checkpoints, start=1):
        summary = runtime.version_control.change_summary(item.commit)
        console.write(
            f"  {index:>2}. {item.commit[:8]}  {item.kind:<9}  "
            f"{item.created_at[:19]}  {item.subject}\n      {summary}"
        )


def _show_runtime_state(
    runtime: AgentRuntime,
    console: ConsoleUI,
    *,
    force: bool = False,
) -> None:
    view = runtime.dashboard()
    active_agents = 0
    try:
        ultra_run = runtime.active_ultra_run()
        if ultra_run is not None and isinstance(getattr(ultra_run, "id", None), str):
            active_agents = len(
                runtime.store.list_agent_runs(
                    ultra_run.id,
                    status=AgentRunStatus.RUNNING,
                )
            )
    except (AttributeError, StateStoreError, TypeError):
        active_agents = 0
    access = getattr(runtime, "access_level", "normal")
    execution = getattr(runtime, "execution_class", "local")
    console.set_context_window(getattr(runtime.provider, "context_size", None))
    console.set_runtime_identity(
        access_level=access if isinstance(access, str) else "normal",
        execution_class=execution if isinstance(execution, str) else "local",
        active_agents=active_agents,
        model=runtime.model_name,
        reasoning_effort=runtime.reasoning_effort,
        workspace=str(runtime.workspace),
    )
    try:
        console.set_runtime_snapshot(runtime.workflow_runtime_snapshot())
    except Exception:
        pass
    console.show_status(view, force=force)
    try:
        console.set_runtime_snapshot(runtime.workflow_runtime_snapshot())
    except Exception:
        pass
    # The durable plan event and review attention own plan readiness. A status
    # refresh must not create another transcript receipt.


def _set_interaction_mode(
    runtime: AgentRuntime,
    console: ConsoleUI,
    preferences: SessionPreferences,
    mode: str | InteractionMode,
    *,
    detailed: bool = True,
) -> bool:
    previous = preferences.mode
    selected = InteractionMode.parse(mode)
    if selected == InteractionMode.ULTRA:
        runtime.increase_execution_depth()
        goal = runtime.active_goal()
        if goal is None:
            preferences.mode = InteractionMode.ULTRA
            console.set_mode(InteractionMode.ULTRA)
        else:
            console.set_workflow_phase(runtime.interaction_mode.value)
        if detailed:
            console.write(
                "Execution selected for the next Goal; recursive execution is now the minimum."
            )
        return False
    runtime.transition_mode(selected.value)
    preferences.mode = selected
    console.set_mode(selected)
    goal = runtime.active_goal()
    needs_ultra_foundation = False
    changed = selected is not previous
    if not detailed:
        if changed:
            console.write(
                "Input set to ULTRA PLAN." if selected is InteractionMode.PLAN else "Input set to EXECUTION."
            )
        return needs_ultra_foundation
    if selected == InteractionMode.PLAN:
        console.write(
            "ULTRA PLAN active: the next request stops at an explicit plan review. "
            "The complete plan and approval actions stay available in this terminal; "
            "use /chat only when you want the Web workspace."
        )
        return needs_ultra_foundation
    suffix = (
        " The current goal is already approved; use /auto to continue it now."
        if goal is not None and goal.status == GoalStatus.RUNNING
        else ""
    )
    console.write(
        "EXECUTION active: Chat versus execution, routing, and depth are selected per message "
        f"for the configured model.{suffix}"
    )
    return needs_ultra_foundation


def _show_settings(
    runtime: AgentRuntime,
    console: ConsoleUI,
    preferences: SessionPreferences,
    key: str | None = None,
) -> None:
    runtime_values = runtime_config_values(runtime.config)
    pending = runtime.session_snapshot().get("pending_semantic_turn")
    in_workflow = runtime.active_goal() is not None or (
        isinstance(pending, Mapping) and str(pending.get("status")) != "completed"
    )
    public_mode = (
        "ultra-plan"
        if (runtime.interaction_mode is InteractionModeV2.PLAN if in_workflow else preferences.mode is InteractionMode.PLAN)
        else "execution"
    )
    safe_values: dict[str, object] = {
        "mode": public_mode,
        "color": console.color_mode,
        "provider": runtime.provider_name,
        "model": runtime.model_name,
        "reasoning_effort": runtime.reasoning_effort,
        "permissions": runtime.access_level,
        "execution_class": runtime.execution_class,
        "workspace": str(runtime.workspace),
        "api_key": "configured/missing (values are never shown)",
        **runtime_values,
    }
    if key:
        normalized = normalize_runtime_setting_name(key)
        if normalized not in safe_values:
            available = ", ".join(
                ("mode", "color", "provider", "model", "workspace", "api_key", *runtime_setting_names())
            )
            raise ValueError(f"unknown setting {key!r}; available settings: {available}")
        console.write(f"{normalized} = {safe_values[normalized]}")
        return

    console.write("Session settings (API keys and secrets are never shown)")
    console.write(f"  mode       = {public_mode}")
    console.write(f"  color      = {console.color_mode}")
    console.write(f"  provider   = {runtime.provider_name}")
    console.write(f"  model      = {runtime.model_name}")
    console.write(f"  reasoning  = {runtime.reasoning_effort}")
    console.write(f"  access     = {runtime.access_level}")
    console.write(f"  execution  = {runtime.execution_class}")
    console.write(f"  workspace  = {runtime.workspace}")
    statuses = api_key_status()
    console.write(
        "  API keys   = "
        + ", ".join(
            f"{provider} {'configured' if configured else 'missing'}"
            for provider, configured in statuses.items()
        )
    )
    console.write("Runtime limits (session only)")
    for name, value in runtime_values.items():
        console.write(f"  {name:<27} = {value}")
    console.write(
        "Use the interactive Settings hub to change limits or enter masked credentials."
    )


def _execute_settings(
    runtime: AgentRuntime,
    console: ConsoleUI,
    preferences: SessionPreferences,
    command: UserCommand,
) -> None:
    key = command.args.get("key")
    value = command.args.get("value")
    if key is None:
        _open_settings_hub(runtime, console, preferences)
        return
    if key == "mode":
        if value is None:
            _show_settings(runtime, console, preferences, "mode")
        else:
            console.write(
                "Execution is automatic and model-aware. Use /ultra-plan when you explicitly want "
                "planning before workspace changes."
            )
        return
    if key == "api_key":
        if value is None:
            console.write(
                "API key values are never shown. Choose Providers in Settings to enter one."
            )
            return
        provider = normalize_api_key_provider(value)
        secret = getpass.getpass(
            f"{provider} API key (hidden; Ctrl+C cancels): ",
            stream=console.stream,
        )
        variable = save_provider_api_key(APP_ROOT / ".env", provider, secret)
        console.write(
            f"{provider} credential saved as {variable}. "
            "Choose Runtime / Model in Settings to reconnect; the key is never added to chat history."
        )
        return
    if key == "color":
        if value is None:
            _show_settings(runtime, console, preferences, "color")
        else:
            console.set_color(value)
            console.write(f"color = {console.color_mode}")
        return
    if key == "reset":
        if value is not None:
            raise ValueError("Usage: /settings reset")
        runtime.replace_config(RuntimeConfig.from_env())
        console.write("Runtime limits reset from environment/defaults; mode and color were kept.")
        return
    if key in {"provider", "workspace", "model"}:
        if value is not None:
            hint = "Choose Runtime / Model in Settings." if key == "model" else "Restart with the matching CLI option."
            raise ValueError(f"{key} is read-only here. {hint}")
        _show_settings(runtime, console, preferences, key)
        return
    if value is None:
        _show_settings(runtime, console, preferences, key)
        return
    updated = update_runtime_config(runtime.config, key, value)
    runtime.replace_config(updated)
    canonical = normalize_runtime_setting_name(key)
    console.write(f"{canonical} = {getattr(updated, canonical)} (session only)")


def _manage_processes_settings(runtime: AgentRuntime, console: ConsoleUI) -> None:
    with tools.workspace_context(runtime.workspace):
        processes = tools.process_manager.list_processes()
        previews = tools.web_preview.list_previews()
    resources = [
        ChoiceItem(
            key=str(item["process_id"]),
            label=str(item["process_id"]),
            description=str(item.get("command") or "managed process"),
            meta=str(item.get("status") or "process"),
        )
        for item in processes
    ]
    resources.extend(
        ChoiceItem(
            key=str(item["preview_id"]),
            label=str(item["preview_id"]),
            description=str(item.get("url") or "managed preview"),
            meta="preview",
        )
        for item in previews
    )
    if not resources:
        console.write("No managed processes or previews are active.")
        return
    selected = select_choice(
        resources,
        title="Managed processes",
        subtitle="Select one resource to stop it; Esc leaves everything running.",
        filterable=True,
        step_label="Settings · Diagnostics",
        action_label="Stop",
        input_func=console.input_func,
        output=console.stream,
        no_color=not console.color,
        reduced_motion=console.reduced_motion,
    )
    if selected is None:
        return
    execute_command(
        runtime,
        console,
        internal_action(
            InternalActionKind.STOP_PROCESS,
            resource_id=str(selected.resolved_value),
        ),
        SessionPreferences(),
    )


def _change_runtime_limit_settings(runtime: AgentRuntime, console: ConsoleUI) -> None:
    names = tuple(runtime_setting_names())
    selected = select_choice(
        tuple(
            ChoiceItem(
                key=name,
                label=name.replace("_", " ").title(),
                description=f"Current: {getattr(runtime.config, name)}",
                meta="Runtime",
            )
            for name in names
        ),
        title="Runtime limits",
        subtitle="Choose one bounded session value. Esc keeps the current configuration.",
        filterable=True,
        step_label="Settings · Runtime",
        action_label="Edit",
        input_func=console.input_func,
        output=console.stream,
        no_color=not console.color,
        reduced_motion=console.reduced_motion,
    )
    if selected is None:
        return
    name = str(selected.resolved_value)
    value = prompt_text(
        title=name.replace("_", " ").title(),
        subtitle=f"Current value: {getattr(runtime.config, name)}",
        step_label="Settings · Runtime",
        input_func=console.input_func,
        output=console.stream,
        no_color=not console.color,
    )
    if not value:
        return
    updated = update_runtime_config(runtime.config, name, value)
    runtime.replace_config(updated)
    console.write(f"{name} = {getattr(updated, name)} (session only)")


def _open_settings_hub(
    runtime: AgentRuntime,
    console: ConsoleUI,
    preferences: SessionPreferences,
) -> None:
    """One progressive-disclosure surface for every non-workflow setting."""

    rich = rich_terminal_available(
        input_func=console.input_func,
        output=console.stream,
    ) and not bool(getattr(console, "plain", False))
    if not rich:
        _show_settings(runtime, console, preferences)
        console.write(
            "Open /settings in an interactive terminal to change Runtime, Providers, "
            "Project, Terminal, or Diagnostics values."
        )
        return

    actions = (
        ChoiceItem("model", "Model & reasoning", "Choose a capable model and effort.", "Runtime"),
        ChoiceItem("limits", "Runtime limits", "Edit concurrency and bounded engine limits.", "Runtime"),
        ChoiceItem("api", "Provider credentials", "Add or replace a masked API key.", "Providers"),
        ChoiceItem("provider_health", "Provider readiness", "Run local and provider readiness checks.", "Providers"),
        ChoiceItem("project", "Project profile", "Reconfigure model, protection, and workflow.", "Project"),
        ChoiceItem("sandbox", "Full-access sandbox", "Build or validate the isolated sandbox.", "Project"),
        ChoiceItem("color", "Terminal color", "Choose auto, on, or off.", "Terminal"),
        ChoiceItem("keymap", "Keyboard reference", "Show the current TUI key map.", "Terminal"),
        ChoiceItem("tools", "Tools & approval policy", "Inspect available local capabilities.", "Diagnostics"),
        ChoiceItem("processes", "Managed processes", "Inspect and stop processes or previews.", "Diagnostics"),
        ChoiceItem("doctor", "Architecture doctor", "Run the bounded readiness audit.", "Diagnostics"),
    )
    with console.full_screen_modal():
        selected = select_choice(
            actions,
            title="Settings",
            subtitle="Runtime · Providers · Project · Terminal · Diagnostics",
            filterable=True,
            step_label="Settings",
            action_label="Open",
            input_func=console.input_func,
            output=console.stream,
            no_color=not console.color,
            reduced_motion=console.reduced_motion,
        )
        if selected is None:
            return
        action = str(selected.resolved_value)
        if action == "model":
            _execute_model(runtime, console, None, None)
        elif action == "limits":
            _change_runtime_limit_settings(runtime, console)
        elif action == "api":
            provider = select_choice(
                tuple(ChoiceItem(name, name.title(), "Masked local credential") for name in ("openai", "gemini", "ollama")),
                title="Provider credentials",
                subtitle="Values are hidden and never enter chat history.",
                step_label="Settings · Providers",
                action_label="Continue",
                input_func=console.input_func,
                output=console.stream,
                no_color=not console.color,
                reduced_motion=console.reduced_motion,
            )
            if provider is not None:
                _execute_settings(
                    runtime,
                    console,
                    preferences,
                    UserCommand(
                        CommandKind.SETTINGS,
                        {"key": "api_key", "value": str(provider.resolved_value)},
                    ),
                )
        elif action in {"provider_health", "doctor"}:
            _show_doctor(runtime, console, live=False, record=False)
        elif action == "project":
            _reconfigure_project_setup(runtime, console, preferences)
        elif action == "sandbox":
            _setup_sandbox(runtime, console)
        elif action == "color":
            color = select_choice(
                tuple(ChoiceItem(value, value.title()) for value in ("auto", "on", "off")),
                title="Terminal color",
                initial_key=console.color_mode,
                step_label="Settings · Terminal",
                action_label="Apply",
                input_func=console.input_func,
                output=console.stream,
                no_color=not console.color,
                reduced_motion=console.reduced_motion,
            )
            if color is not None:
                console.set_color(str(color.resolved_value))
        elif action == "keymap":
            execute_command(runtime, console, internal_action(InternalActionKind.KEYMAP), preferences)
        elif action == "tools":
            execute_command(runtime, console, internal_action(InternalActionKind.SKILLS), preferences)
        elif action == "processes":
            _manage_processes_settings(runtime, console)


def _choose_reasoning_effort(console: ConsoleUI, initial: str = "medium") -> str:
    options = (
        ("low", "Fast", "Quick edits and straightforward questions"),
        ("medium", "Balanced", "Default balance of speed and reasoning"),
        ("high", "Deep", "Complex implementation and debugging"),
        ("xhigh", "Maximum", "Long-horizon, difficult agentic work"),
    )
    rich = not console.plain and rich_terminal_available(console.input_func, console.stream)
    if rich:
        selected = select_choice(
            [ChoiceItem(key, label, description, meta="Current" if key == initial else "") for key, label, description in options],
            title="Choose reasoning effort",
            subtitle="More reasoning can improve difficult work but may take longer.",
            initial_key=initial,
            input_func=console.input_func,
            output=console.stream,
            no_color=not console.color,
            reduced_motion=console.reduced_motion,
        )
        if selected is None:
            raise PickerBack()
        return str(selected.resolved_value)
    answer = console.input_func(f"reasoning [low|medium|high|xhigh] [{initial}]> ").strip().lower()
    return answer or initial


def _execute_model(runtime: AgentRuntime, console: ConsoleUI, value: str | None, effort: str | None = None) -> None:
    catalog = ModelCatalog()
    descriptor = None
    if value is None:
        if effort is not None:
            selected = runtime.set_reasoning_effort(effort)
            console.write(f"reasoning effort = {selected} (session only)")
            return
        try:
            with console.full_screen_modal():
                descriptor = choose_model(
                    catalog,
                    input_func=console.input_func,
                    output=console.stream,
                    rich=(
                        not bool(getattr(console, "plain", False))
                        and rich_terminal_available(
                            input_func=console.input_func,
                            output=console.stream,
                        )
                    ),
                    initial=runtime.model_name,
                    step_label="Session · Model",
                    no_color=not console.color,
                    reduced_motion=console.reduced_motion,
                )
                effort = _choose_reasoning_effort(console, runtime.reasoning_effort)
        except PickerBack:
            return
    else:
        model = _validated_model_name(value)
        discovered = catalog.discover()
        matches = [
            item
            for item in discovered
            if model in {item.id, item.model, item.display_name}
        ]
        if len(matches) == 1:
            descriptor = matches[0]
        else:
            if runtime.provider_name not in {"openai", "gemini", "ollama"}:
                raise ValueError("the active provider does not support session model switching")
            descriptor = _descriptor_for_explicit_model(
                runtime.provider_name,
                model,
                catalog=catalog,
            )
    provider = descriptor.create_provider()
    setattr(provider, "reasoning_effort", effort or runtime.reasoning_effort)
    runtime.replace_provider(provider, descriptor)
    variable = {
        "openai": "OPENAI_MODEL",
        "gemini": "GEMINI_MODEL",
        "ollama": "OLLAMA_MODEL",
    }.get(descriptor.provider)
    if variable:
        os.environ[variable] = descriptor.model
    os.environ["LLM_PROVIDER"] = descriptor.provider
    console.set_runtime_identity(
        access_level=runtime.access_level,
        execution_class=runtime.execution_class,
        model=runtime.model_name,
        reasoning_effort=runtime.reasoning_effort,
        workspace=str(runtime.workspace),
    )
    console.write(
        f"model = {descriptor.provider}/{descriptor.model} · "
        f"{descriptor.execution_class.value} · reasoning {runtime.reasoning_effort} (session only)"
    )


def _run_auto(runtime: AgentRuntime, console: ConsoleUI) -> SliceResult:
    console.write(
        "Durable goal mode is active. No-progress attempts self-reprompt until completion or real user input; "
        "the durable retry policy keeps transient provider failures at a saved recovering checkpoint; "
        "press Ctrl-C to checkpoint."
    )
    def checkpoint(_result: SliceResult) -> None:
        _show_runtime_state(runtime, console)

    planning_result: Any = None
    while True:
        planning_goal = runtime.active_goal()
        if (
            planning_goal is None
            or planning_goal.status not in {
                GoalStatus.DISCOVERING,
                GoalStatus.REVISING,
                GoalStatus.RECOVERING,
            }
            or not bool(planning_goal.metadata.get("auto_retryable"))
        ):
            break
        runtime.wait_for_scheduled_retry()
        console.write(
            "Planning recovery is resuming the saved stage; accepted work will not be replayed."
        )
        planning_result = runtime.resume()
    result = (
        runtime.continue_until_boundary(on_checkpoint=checkpoint)
        if runtime.active_goal() is not None
        else planning_result
    )
    while True:
        recovery_goal = runtime.active_goal()
        if (
            recovery_goal is None
            or recovery_goal.status not in {
                GoalStatus.BLOCKED,
                GoalStatus.PAUSED,
                GoalStatus.RECOVERING,
            }
            or not bool(recovery_goal.metadata.get("auto_retryable"))
            or str(recovery_goal.metadata.get("waiting_question") or "").strip()
        ):
            break
        runtime.wait_for_scheduled_retry()
        console.write(
            "Recovery is resuming the same saved execution checkpoint; completed mutations will not be replayed."
        )
        resumed = runtime.resume()
        result = (
            runtime.continue_until_boundary(on_checkpoint=checkpoint)
            if runtime.active_goal() is not None
            else resumed
        )
    # Recursive convergence returns its engine result object. Convert that
    # internal value into the same terminal boundary contract used by Normal
    # execution so an exhausted saved recovery never looks like a silent hang.
    boundary_goal = runtime.active_goal()
    if not isinstance(result, SliceResult) and boundary_goal is not None:
        boundary_needs_user = boundary_goal.status in {
            GoalStatus.AWAITING_PLAN_APPROVAL,
            GoalStatus.PAUSED,
            GoalStatus.BLOCKED,
        } or (
            boundary_goal.status is GoalStatus.RECOVERING
            and not bool(boundary_goal.metadata.get("auto_retryable"))
        )
        boundary_reason = str(
            boundary_goal.metadata.get("waiting_question")
            or boundary_goal.metadata.get("retry_reason")
            or ""
        )
        result = SliceResult(
            boundary_goal.status.value,
            f"Workflow checkpointed at {boundary_goal.status.value}.",
            completed=boundary_goal.status is GoalStatus.COMPLETED,
            needs_user=boundary_needs_user,
            phase="paused" if boundary_needs_user else boundary_goal.status.value,
            reason=boundary_reason,
            waiting_on=str(boundary_goal.metadata.get("waiting_on") or ""),
            resume_action="Retry" if boundary_needs_user else "",
        )
    # Bounded Action requests do not create a Goal row.  Full access still
    # owns their unattended continuation contract, so consume the same
    # durable missing-evidence retry claims used by the interactive worker.
    # The runtime caps these claims with no_action_limit; this loop therefore
    # cannot become an unbounded retry spinner.
    while (
        str(getattr(runtime, "access_level", "normal")).casefold() == "full"
        and runtime.prepare_automatic_semantic_retry()
    ):
        console.write(
            "Full access is continuing the saved Action for its remaining evidence; "
            "completed tools will not be replayed."
        )
        result = runtime.resume()
        if not isinstance(result, SliceResult) or result.status != "action_incomplete":
            break
    # Keep the terminal truthful at every boundary.  The old controller only
    # rendered intermediate callbacks and silently discarded this final value,
    # which made a paused process look idle or still awaiting approval.
    if isinstance(result, SliceResult):
        phase = result.phase or result.status
        if result.completed:
            console.write(f"Completed — {result.message}")
        elif result.needs_user:
            console.write(
                f"Paused — {result.reason or result.message}"
                + (f" Waiting on {result.waiting_on}." if result.waiting_on else "")
            )
        elif result.status == "running":
            console.write(f"Execution — {result.message}")
        else:
            console.write(f"Boundary — {phase}: {result.message}")
    return result


def _current_ultra_run(runtime: AgentRuntime) -> object | None:
    try:
        return runtime.active_ultra_run()
    except (AttributeError, StateStoreError):
        return None


def _empty_swarm_snapshot() -> dict[str, Any]:
    """Return session-local empty agent state for a run-free workflow."""

    return {
        "run_id": "",
        "status": "idle",
        "nodes": (),
        "agents": (),
        "profiles": {},
        "traces": {},
    }


def _show_questions(runtime: AgentRuntime, console: ConsoleUI) -> None:
    session = question_session(runtime)
    if session is None or session.current is None:
        console.write("Decisions\n\nNo decisions are waiting for you.")
        return
    item = session.current
    question_id = str(item.get("id", "?"))
    position = session.completed + 1
    lines = [
        f"Decision {position}/{session.total}  {item.get('header', '')}",
        "",
        str(item.get("question", "")),
        "",
    ]
    for index, option in enumerate(item.get("options", ()), 1):
        if not isinstance(option, Mapping):
            continue
        recommended = "  Recommended" if option.get("recommended") or index == 1 else ""
        lines.append(f"  {index}  {option.get('label', '')}{recommended}")
        description = str(option.get("description", "")).strip()
        if description:
            lines.append(f"     {description}")
        lines.append("")
    lines.extend(
        (
            "  4  Write your own answer",
            "",
            "Reply normally, press D in the decision screen to use defaults,",
            f"or use /answer {question_id} 1.",
        )
    )
    console.write("\n".join(lines))


def _answer_pending_question_with_picker(
    runtime: AgentRuntime,
    console: ConsoleUI,
) -> bool:
    """Answer one normalized question with arrows/Enter."""

    session = question_session(runtime)
    if session is None or session.current is None:
        return False
    question = session.current
    options = [
        ChoiceItem(
            key=str(index),
            label=str(option.get("label") or f"Option {index}"),
            description=str(option.get("description") or ""),
            meta="Recommended" if option.get("recommended") or index == 1 else "",
            value=str(option.get("label") or ""),
        )
        for index, option in enumerate(question.get("options", ()), 1)
        if isinstance(option, Mapping)
    ]
    custom_key = str(len(options) + 1)
    options.append(
        ChoiceItem(
            key=custom_key,
            label="Write your answer",
            description="Enter a custom decision in your own words.",
            value=None,
        )
    )
    options.append(
        ChoiceItem(
            key="__defaults__",
            label="Use recommended defaults",
            description=(
                "Accept the recommended option for this decision and every "
                "remaining decision in this interview."
            ),
            meta=f"All {len(session.pending)} remaining",
            value="__defaults__",
        )
    )
    selected = select_choice(
        options,
        title=str(question.get("question") or "Choose an answer"),
        subtitle=str(question.get("reason") or ""),
        step_label=(
            f"Decision {session.completed + 1}/{session.total}  "
            f"{question.get('header', 'Planning')}"
        ),
        action_label="Answer",
        initial_key="1",
        filterable=False,
        page_size=5,
        input_func=console.input_func,
        output=console.stream,
        no_color=not console.color,
        shortcuts={"d": "__defaults__"},
    )
    if selected is None:
        return False
    if selected.key == "__defaults__":
        answer_recommended_remaining(runtime)
        console.write("Recommended answers saved.")
        return True
    if selected.value is None:
        answer = prompt_text(
            title="Write your answer",
            subtitle=str(question.get("question") or ""),
            step_label=f"Decision {session.completed + 1}/{session.total}",
            input_func=console.input_func,
            output=console.stream,
            no_color=not console.color,
        )
        if not answer:
            return False
    else:
        answer = str(selected.resolved_value)
    result = answer_question(runtime, session, str(question.get("id")), answer)
    if isinstance(result, SliceResult):
        console.write(result.message)
    return True


def _review_pending_plan_with_picker(
    runtime: AgentRuntime,
    console: ConsoleUI,
) -> UserCommand | None:
    """Show the plan and its fixed approval actions on one focused screen."""

    goal = runtime.active_goal()
    if goal is None or goal.status != GoalStatus.AWAITING_PLAN_APPROVAL:
        return None
    view = runtime.dashboard()
    width = max(44, min(104, shutil.get_terminal_size((112, 30)).columns - 4))

    def wrapped(value: Any, *, lines: int) -> list[str]:
        normalized = " ".join(str(value or "").split())
        values = textwrap.wrap(normalized, width=width) or ["-"]
        if len(values) > lines:
            values = values[:lines]
            values[-1] = textwrap.shorten(values[-1], width=max(8, width - 3), placeholder="...")
        return values

    body_lines = ["GOAL", *wrapped(view.objective, lines=2), "", "PLAN SUMMARY"]
    body_lines.extend(wrapped(view.plan_summary or view.objective, lines=3))
    body_lines.extend(("", f"TASKS  {len(view.tasks)}"))
    for task in view.tasks[:6]:
        title = textwrap.shorten(
            " ".join(str(task.title).split()),
            width=max(24, width - len(str(task.id)) - 7),
            placeholder="...",
        )
        body_lines.append(f"  {task.id}  {title}")
    if len(view.tasks) > 6:
        body_lines.append(f"  + {len(view.tasks) - 6} more task(s) in Full plan")
    body_lines.extend(("", "EXPECTED CHANGES"))
    if view.expected_changes:
        for item in view.expected_changes[:4]:
            path = str(item.get("path") or "Resolved during execution")
            body_lines.append(f"  {path}")
        if len(view.expected_changes) > 4:
            body_lines.append(f"  + {len(view.expected_changes) - 4} more change(s) in Full plan")
    else:
        body_lines.append("  No file list supplied")

    options = (
        ChoiceItem(
            key="approve",
            label="Approve",
            description="Approve this exact revision and start work.",
            meta="Recommended",
            value="approve",
        ),
        ChoiceItem(
            key="revise",
            label="Request changes",
            description="Describe what the plan got wrong and rebuild this approval-bound revision.",
            value="revise",
        ),
        ChoiceItem(
            key="view",
            label="Full plan",
            description="Print every acceptance criterion, verification step, and file change.",
            value="view",
        ),
        ChoiceItem(
            key="back",
            label="Back",
            description="Keep the plan pending and return to the composer.",
            value="back",
        ),
    )
    selected = select_horizontal_action(
        options,
        title=f"Plan r{view.plan_revision} is ready",
        body="\n".join(body_lines),
        subtitle="The plan stays visible; switch actions with Left/Right and press Enter.",
        step_label="Plan review",
        initial_key="approve",
        input_func=console.input_func,
        output=console.stream,
        no_color=not console.color,
        shortcuts={"a": "approve", "r": "revise", "v": "view", "b": "back"},
    )
    if selected is None or selected.key == "back":
        return None
    if selected.key == "approve":
        return internal_action(
            InternalActionKind.APPROVE,
            revision=view.plan_revision,
        )
    if selected.key == "view":
        console.write(render_plan(view))
        return None
    feedback = prompt_text(
        title="What should change?",
        subtitle="Be specific about scope, files, behavior, or verification.",
        step_label=f"Revise plan r{view.plan_revision}",
        input_func=console.input_func,
        output=console.stream,
        no_color=not console.color,
    )
    return (
        internal_action(InternalActionKind.REPLAN, feedback=feedback)
        if feedback
        else None
    )


def _swarm_inspector_snapshot(runtime: AgentRuntime, run: Any) -> Mapping[str, Any]:
    """Read one consistent-enough observer frame from durable ULTRA state."""

    nodes = list(runtime.store.list_work_nodes(run.id))
    agents = list(runtime.store.list_agent_runs(run.id))
    profiles = {
        str(item.get("work_node_id")): item
        for item in runtime.store.list_specialist_profiles(run.id)
    }
    traces: dict[str, Any] = {}
    for trace in runtime.store.list_prompt_traces(run.id, limit=1_000):
        node_id = str(getattr(trace, "work_node_id", "") or "")
        if node_id and node_id not in traces:
            traces[node_id] = trace
    return {
        "run_id": run.id,
        "status": getattr(getattr(run, "status", ""), "value", getattr(run, "status", "")),
        "nodes": nodes,
        "agents": agents,
        "profiles": profiles,
        "traces": traces,
    }


def _open_swarm_inspector(
    runtime: AgentRuntime,
    console: ConsoleUI,
    run: Any,
    *,
    initial_tab: str,
) -> bool:
    if not (
        not console.workspace_active
        and rich_terminal_available(input_func=console.input_func, output=console.stream)
        and not console.plain
        and console.stream is sys.stdout
    ):
        return False
    with console.full_screen_modal(coalesce_events=True):
        run_swarm_inspector(
            lambda: _swarm_inspector_snapshot(runtime, run),
            initial_tab=initial_tab,
            input_func=console.input_func,
            output=console.stream,
            no_color=not console.color,
            reduced_motion=console.reduced_motion,
        )
    return True


def _show_tree(runtime: AgentRuntime, console: ConsoleUI, target: str | None) -> None:
    run = _current_ultra_run(runtime)
    if run is None:
        console.write("Project tree\n  (no Execution run yet)")
        return
    if target is None and _open_swarm_inspector(
        runtime, console, run, initial_tab="tree"
    ):
        return
    nodes = runtime.store.list_work_nodes(run.id, parent_id=target, recursive=True)
    if target:
        try:
            root = runtime.store.get_work_node(target)
        except StateStoreError:
            console.write(f"Project tree\n  (node {target!r} was not found)")
            return
        values: list[object] = [
            {
                "id": root.id,
                "parent_id": None,
                "title": root.title,
                "status": root.status.value,
                "kind": root.kind.value,
                "position": root.position,
            }
        ]
        values.extend(
            {
                "id": item.id,
                "parent_id": item.parent_id,
                "title": item.title,
                "status": item.status.value,
                "kind": item.kind.value,
                "position": item.position,
            }
            for item in nodes
            if item.id != root.id
        )
        console.write(render_tree(values))
        return
    console.write(render_tree(nodes))


def _show_agents(
    runtime: AgentRuntime,
    console: ConsoleUI,
    *,
    include_finished: bool,
) -> None:
    run = _current_ultra_run(runtime)
    if run is None:
        console.write("Agents\n  (no Execution run yet)")
        return
    if not include_finished and _open_swarm_inspector(
        runtime, console, run, initial_tab="agents"
    ):
        return
    nodes = runtime.store.list_work_nodes(run.id)
    node_titles = {node.id: node.title for node in nodes}
    console.write(
        render_agents(
            runtime.store.list_agent_runs(run.id),
            include_finished=include_finished,
            node_titles=node_titles,
            nodes=nodes,
            run_id=run.id,
        )
    )


def _show_agent(runtime: AgentRuntime, console: ConsoleUI, target: str | None) -> None:
    run = _current_ultra_run(runtime)
    if run is None:
        console.write("Specialist view | READ ONLY\n  (no Execution run yet)")
        return
    nodes = list(runtime.store.list_work_nodes(run.id))
    agents = list(runtime.store.list_agent_runs(run.id))
    if not target:
        _show_agents(runtime, console, include_finished=False)
        return

    normalized = target.strip().casefold()
    selected_node = None
    selected_agent = None
    display_index = None
    if normalized.isdigit():
        index = int(normalized)
        if 1 <= index <= len(nodes):
            display_index = index
            selected_node = nodes[index - 1]
    if selected_node is None:
        selected_agent = next(
            (
                item
                for item in reversed(agents)
                if item.id.casefold() == normalized
                or item.id.casefold().startswith(normalized)
            ),
            None,
        )
        node_target = selected_agent.work_node_id if selected_agent is not None else normalized
        matches = [
            (index, item)
            for index, item in enumerate(nodes, 1)
            if item.id.casefold() == str(node_target).casefold()
            or item.id.casefold().startswith(str(node_target).casefold())
            or item.title.casefold() == normalized
        ]
        if len(matches) == 1:
            display_index, selected_node = matches[0]
    if selected_node is None and selected_agent is None:
        console.write(
            f"Specialist view | READ ONLY\n  No unique agent or specialist matches {target!r}.\n"
            "  Open Live for the concise team view or Advanced Tracing for every agent id."
        )
        return
    if selected_node is not None and selected_agent is None:
        selected_agent = next(
            (
                item
                for item in reversed(agents)
                if item.work_node_id == selected_node.id
            ),
            None,
        )

    node_id = selected_node.id if selected_node is not None else selected_agent.work_node_id
    profiles = {
        str(item.get("work_node_id")): item
        for item in runtime.store.list_specialist_profiles(run.id)
    }
    trace = None
    if selected_agent is not None:
        traces = runtime.store.list_prompt_traces(
            run.id,
            agent_run_id=selected_agent.id,
            limit=1,
        )
        trace = traces[0] if traces else None
    if trace is None and node_id:
        traces = runtime.store.list_prompt_traces(
            run.id,
            work_node_id=node_id,
            limit=1,
        )
        trace = traces[0] if traces else None
    ancestry = (
        runtime.store.work_node_ancestors(selected_node.id)
        if selected_node is not None
        else ()
    )
    console.write(
        render_agent_detail(
            node=selected_node,
            agent_run=selected_agent,
            profile=profiles.get(str(node_id)),
            trace=trace,
            ancestry=ancestry,
            display_index=display_index,
        )
    )


def _show_memory(runtime: AgentRuntime, console: ConsoleUI, target: str | None) -> None:
    run = _current_ultra_run(runtime)
    if run is None:
        console.write("Project Brain\n  (no Execution run yet)")
        return
    section = None
    query = ""
    if target:
        normalized = target.strip().lower()
        if normalized in {"artifact", "artifacts", "artifact_index"}:
            entries = [
                {
                    "section": "artifact_index",
                    "title": item.path or item.uri,
                    "content": (
                        f"{item.kind} · sha256 {item.content_hash or 'not recorded'}"
                    ),
                }
                for item in runtime.store.list_artifacts(run.id)
            ]
            console.write(render_memory(entries, title="Project Brain · Artifact Index"))
            return
        try:
            section = BrainSection(normalized)
        except ValueError:
            query = target
    entries = (
        runtime.store.search_brain(run.id, query, section=section)
        if query
        else runtime.store.list_brain_entries(run.id, section=section)
    )
    console.write(render_memory(entries))


def _queue_text(runtime: AgentRuntime) -> str:
    items = runtime.store.list_queued_prompts(
        runtime.session_id,
        include_terminal=False,
    )
    if not items:
        return "Prompt Queue\n\nNo prompts are waiting."
    lines = [
        f"Prompt Queue · {len(items)}/10",
        "",
        "ID         MODE    STATUS     PROMPT",
    ]
    for item in items:
        marker = {
            "pending": "○",
            "running": "●",
            "blocked": "!",
        }.get(item.status.value, "·")
        prompt = textwrap.shorten(" ".join(item.text.split()), width=72, placeholder="…")
        lines.append(
            f"{marker} {item.id[-8:]:<8}  {item.mode.upper():<6}  "
            f"{item.status.value:<10} {prompt}"
        )
    return "\n".join(lines)


def _sessions_text(runtime: AgentRuntime) -> str:
    sessions = runtime.store.list_workflow_sessions(limit=100)
    lines = [f"Sessions · {runtime.workspace.name}", ""]
    for session in sessions:
        current = "*" if str(session["id"]) == runtime.session_id else " "
        public_title = _session_public_title(session)
        objective = textwrap.shorten(
            " ".join(str(session.get("goal_objective") or "No goal yet").split()),
            width=66,
            placeholder="…",
        )
        state = dict(session.get("state", {}))
        model = dict(state.get("model_snapshot") or {}).get("model") or "unrecorded"
        lines.extend(
            (
                f"{current} {public_title} · "
                f"{str(session.get('session_mode') or 'normal').upper()} · "
                f"{str(session.get('goal_status') or session.get('run_state') or 'idle')} · "
                f"queued {session.get('queued_count', 0)}",
                f"    {objective}",
                f"    model {model} · updated {session.get('updated_at', '')}"
                f" · internal {str(session['id'])[-8:]}",
            )
        )
    lines.extend(("", "* current session · session switching requires a safe checkpoint"))
    return "\n".join(lines)


def _effective_plan_text(runtime: AgentRuntime) -> str:
    goal = runtime.active_goal() or runtime.store.get_latest_goal(runtime.session_id)
    if goal is None:
        return "Effective Plan\n\nNo goal exists in this session."
    plan = runtime.store.get_accepted_plan(goal.id)
    if plan is None:
        latest = runtime.store.get_latest_plan(goal.id)
        suffix = (
            f" Draft revision r{latest.revision} exists but is not approved."
            if latest is not None
            else ""
        )
        return "Effective Plan\n\nNo approved plan is in force." + suffix
    tasks = runtime.store.list_tasks(goal.id, plan.revision)
    lines = [
        f"Effective Plan · r{plan.revision} · {plan.fingerprint[:12]}",
        f"Goal: {goal.objective}",
        "",
        plan.summary,
        "",
        "Tasks",
    ]
    for task in tasks:
        marker = {
            "completed": "✓",
            "blocked": "!",
            "failed": "×",
            "in_progress": "●",
            "verifying": "●",
        }.get(task.status.value, "○")
        lines.append(f"  {marker} {task.id} · {task.status.value:<11} · {task.title}")
    lines.extend(("", "READ ONLY · edit /ultra-plan only at an approval-safe checkpoint"))
    return "\n".join(lines)


def _todo_text(runtime: AgentRuntime) -> str:
    """Render the shared evidence-backed task projection for terminal users."""

    snapshot = runtime.workflow_runtime_snapshot()
    progress = dict(snapshot.goal_progress or {})
    items = tuple(snapshot.task_items or ())
    if not snapshot.objective and not items:
        return "Goal & To-do\n\nNo goal exists in this session yet."

    completion = int(progress.get("completion_percent") or 0)
    verification = int(progress.get("verification_percent") or 0)
    lines = [
        "Goal & To-do / read only",
        "",
        f"GOAL  {snapshot.objective or progress.get('objective') or 'Not recorded'}",
        (
            f"PROGRESS  {completion}% complete / {verification}% evidence-verified / "
            f"{int(progress.get('done') or 0)} done / {int(progress.get('working') or 0)} working / "
            f"{int(progress.get('pending') or 0)} waiting / {int(progress.get('blocked') or 0)} blocked"
        ),
    ]
    pending_revision = progress.get("pending_plan_revision")
    projected_revision = progress.get("plan_revision")
    if pending_revision is not None and projected_revision is not None:
        lines.append(
            f"PLAN CONTINUITY  accepted r{projected_revision} progress is shown; "
            f"repair r{pending_revision} awaits approval and is not counted yet"
        )
    goal_evidence = tuple(progress.get("evidence") or ())
    if goal_evidence:
        lines.append("EVIDENCE")
        lines.extend(f"  + {receipt}" for receipt in goal_evidence)
    lines.extend(("", f"TASKS / {len(items)}", ""))
    marks = {
        "done": "[x]",
        "verified": "[x]",
        "working": "[>]",
        "blocked": "[!]",
        "pending": "[ ]",
    }
    for item in items:
        state = str(item.get("state") or item.get("status") or "pending").casefold()
        indent = "  " * max(0, int(item.get("depth") or 0))
        task_id = str(item.get("id") or "task")
        title = str(item.get("title") or task_id)
        task_verification = int(item.get("verification_percent") or 0)
        lines.append(
            f"{indent}{marks.get(state, '[ ]')} {task_id} / {title} / "
            f"{state.replace('_', ' ')} / evidence {task_verification}%"
        )
        description = " ".join(
            str(item.get("description") or item.get("objective") or "").split()
        )
        if description and description.casefold() != title.casefold():
            lines.extend(
                f"{indent}    {line}"
                for line in textwrap.wrap(description, width=100)
            )
        checklist = tuple(item.get("checklist") or ())
        if checklist:
            lines.append(f"{indent}    CHECKLIST")
        for check in checklist:
            check_state = str(check.get("state") or check.get("status") or state).casefold()
            check_title = " ".join(str(check.get("title") or "Check").split())
            lines.append(
                f"{indent}      {marks.get(check_state, '[ ]')} {check_title}"
            )
            for receipt in tuple(check.get("evidence") or ())[:3]:
                lines.append(f"{indent}          proof: {receipt}")
        files = tuple(item.get("changed_files") or ())
        if files:
            lines.append(f"{indent}    CHANGED  {', '.join(str(path) for path in files)}")
        issues = tuple(item.get("issues") or ())
        for issue in issues[:5]:
            lines.append(f"{indent}    ISSUE  {' '.join(str(issue).split())}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _project_brain_text(runtime: AgentRuntime, target: str | None = None) -> str:
    goal = runtime.active_goal() or runtime.store.get_latest_goal(runtime.session_id)
    lines = ["Project Brain · project-scoped durable context", ""]
    if goal is not None:
        lines.extend(
            (
                f"North Star · {goal.objective}",
                f"State · {goal.status.value} · goal {goal.id[-12:]}",
                "",
            )
        )
    query = str(target or "").strip()
    run = _current_ultra_run(runtime)
    if run is not None:
        entries = (
            runtime.store.search_brain(run.id, query, limit=40)
            if query
            else runtime.store.list_brain_entries(run.id, limit=40)
        )
        for entry in entries:
            lines.append(
                f"[{entry.section.value}] {entry.title}\n"
                f"  {textwrap.shorten(' '.join(entry.content.split()), width=110, placeholder='…')}"
            )
    memories = runtime.store.search_project_memory(
        query,
        min_confidence=0.0,
        limit=30,
    )
    if memories:
        lines.extend(("", "Project knowledge"))
        for item in memories:
            lines.append(
                f"[{item['section']}] {item['title']} · confidence {float(item['confidence']):.2f}\n"
                f"  {textwrap.shorten(' '.join(str(item['content']).split()), width=110, placeholder='…')}"
            )
    if len(lines) <= 3:
        lines.append("No durable project memory has been recorded yet.")
    lines.extend(("", "Hidden chain-of-thought is never stored or displayed."))
    return "\n".join(lines)


def _ultra_details_text(runtime: AgentRuntime, console: ConsoleUI) -> str:
    run = _current_ultra_run(runtime)
    if run is None:
        return "Execution details\n\nNo recursive specialist run exists in this session."
    snapshot = _swarm_inspector_snapshot(runtime, run)
    nodes = tuple(snapshot.get("nodes") or ())
    agents = tuple(snapshot.get("agents") or ())
    active_agents = [
        item for item in agents
        if str(getattr(getattr(item, "status", ""), "value", getattr(item, "status", "")))
        == "running"
    ]
    goal = runtime.active_goal()
    lines = [
        f"Recursive execution details · run {run.id[-12:]}",
        f"Phase · {getattr(getattr(run, 'phase', ''), 'value', getattr(run, 'phase', ''))}",
        f"Agents · {len(active_agents)} active / {len(agents)} materialized",
        "",
        "ACTIVE AGENTS",
    ]
    for agent in active_agents[:8]:
        lines.append(
            f"  ● {getattr(agent, 'role', 'agent')} · "
            f"{getattr(agent, 'state', getattr(agent, 'status', 'running'))} · "
            f"node {str(getattr(agent, 'work_node_id', '') or '-')[-10:]}"
        )
    lines.extend(("", "PLAN"))
    for node in nodes[:20]:
        status = str(getattr(getattr(node, "status", ""), "value", getattr(node, "status", "")))
        marker = "✓" if status == "completed" else "●" if status == "running" else "!" if status in {"blocked", "failed"} else "○"
        lines.append(f"  {marker} {str(getattr(node, 'title', 'step'))[:80]} · {status}")
    thoughts = console.thought_blocks()
    lines.extend(("", "REDACTED REASONING SUMMARIES"))
    if thoughts:
        for block in thoughts[-4:]:
            lines.append(
                f"  [{block.get('actor', 'agent')}] "
                f"{textwrap.shorten(' '.join(str(block.get('text') or '').split()), width=104, placeholder='…')}"
            )
    else:
        lines.append("  (none captured in this process)")
    lines.extend(("", "LATEST TOOL"))
    actions = runtime.store.list_actions(goal.id) if goal is not None else ()
    if actions:
        action = actions[-1]
        lines.append(
            f"  {action.get('tool_name', 'tool')} · {action.get('status', 'unknown')} · "
            f"{textwrap.shorten(str(action.get('result_summary') or ''), width=96, placeholder='…')}"
        )
    else:
        lines.append("  (no tool action recorded)")
    try:
        raw_diff = runtime.version_control.diff(None)
        paths = tuple(dict.fromkeys(
            line.split(" b/", 1)[1]
            for line in raw_diff.splitlines()
            if line.startswith("diff --git ") and " b/" in line
        ))
        additions = sum(
            line.startswith("+") and not line.startswith("+++")
            for line in raw_diff.splitlines()
        )
        deletions = sum(
            line.startswith("-") and not line.startswith("---")
            for line in raw_diff.splitlines()
        )
        diff = (
            f"{len(paths)} file(s) · +{additions} / -{deletions}. "
            "Open the focused review action for the immutable checkpoint."
        )
    except Exception as exc:
        diff = f"(diff unavailable: {redact_text(exc, 300)})"
    lines.extend(("", "LATEST CHANGE SUMMARY", diff or "(no workspace changes)"))
    return "\n".join(lines)


def _show_trace(runtime: AgentRuntime, console: ConsoleUI, target: str | None) -> None:
    run = _current_ultra_run(runtime)
    trace = None
    if target and target.lower() not in {"latest"}:
        try:
            trace = runtime.store.get_prompt_trace(target)
        except StateStoreError:
            traces = runtime.store.list_prompt_traces(target, limit=1)
            trace = traces[0] if traces else None
    elif run is not None:
        trace = runtime.store.latest_prompt_trace(run.id)
    console.write(render_trace(trace))


def _show_thinking(console: ConsoleUI) -> None:
    blocks = console.thought_blocks()
    if not blocks:
        console.write("Thinking\n  (no model thoughts captured in this session)")
        return
    if (
        not console.workspace_active
        and rich_terminal_available(input_func=console.input_func, output=console.stream)
        and not console.plain
        and console.stream is sys.stdout
    ):
        items = tuple(
            ChoiceItem(
                key=str(block["id"]),
                label=f"Thought {block['id']}",
                description=str(block.get("text") or "(empty)"),
                meta=(
                    f"{str(block.get('actor', 'agent')).replace('_', ' ')} · "
                    f"step {block.get('step', '?')} · {block.get('duration_seconds', 0)}s"
                ),
                value=block["id"],
            )
            for block in blocks
        )
        with console.full_screen_modal():
            select_choice(
                items,
                title="Thinking history",
                subtitle="Raw provider thoughts are redacted, session-only, and collapsed by default.",
                initial_key=items[-1].key,
                filterable=True,
                step_label="Inspect · Thinking",
                action_label="Close",
                no_color=not console.color,
                reduced_motion=console.reduced_motion,
                input_func=console.input_func,
                output=console.stream,
            )
        return
    lines = ["Thinking · session only"]
    for block in blocks:
        lines.extend(
            (
                f"  Thought {block['id']} · {block.get('actor', 'agent')} · "
                f"step {block.get('step', '?')} · {block.get('duration_seconds', 0)}s",
                textwrap.indent(str(block.get("text") or "(empty)"), "    "),
            )
        )
    console.write("\n".join(lines))


def _show_insights(runtime: AgentRuntime, console: ConsoleUI, target: str | None) -> None:
    run = _current_ultra_run(runtime)
    if run is None:
        console.write("Insights\n  (no Execution run yet)")
        return
    entries = []
    for section in (BrainSection.DECISION, BrainSection.LESSON, BrainSection.KNOWLEDGE):
        entries.extend(
            runtime.store.list_brain_entries(
                run.id,
                section=section,
                work_node_id=target,
                limit=100,
            )
        )
    console.write(render_memory(entries, title="Insights"))


def _show_metrics(runtime: AgentRuntime, console: ConsoleUI) -> None:
    run = _current_ultra_run(runtime)
    if run is None:
        console.write(
            f"Metrics\n  provider {runtime.provider_name}/{runtime.model_name}\n"
            "  (no Execution run yet)"
        )
        return
    nodes = runtime.store.list_work_nodes(run.id)
    agents = runtime.store.list_agent_runs(run.id)
    node_counts = Counter(item.status.value for item in nodes)
    agent_counts = Counter(item.status.value for item in agents)
    input_tokens = sum(int(item.usage.get("input_tokens", 0) or 0) for item in agents)
    output_tokens = sum(int(item.usage.get("output_tokens", 0) or 0) for item in agents)
    fixes = sum(item.attempts for item in nodes)
    lines = [
        f"Metrics · run {run.id}",
        f"  execution   {run.execution_class.value} · configured concurrency {run.concurrency}",
        f"  nodes       {len(nodes)} · " + ", ".join(f"{key}={value}" for key, value in sorted(node_counts.items())),
        f"  agents      {len(agents)} · " + ", ".join(f"{key}={value}" for key, value in sorted(agent_counts.items())),
        f"  fix attempts {fixes}",
        f"  tokens      in={input_tokens} out={output_tokens}",
        f"  traces      {len(runtime.store.list_prompt_traces(run.id, limit=10_000))}",
        f"  artifacts   {len(runtime.store.list_artifacts(run.id, limit=10_000))}",
    ]
    console.write("\n".join(lines))


def _show_doctor(
    runtime: AgentRuntime,
    console: ConsoleUI,
    *,
    live: bool = False,
    record: bool = False,
) -> None:
    require_gpu = bool(getattr(getattr(runtime, "config", None), "require_local_gpu", False))
    report = audit_agent_readiness(require_gpu=require_gpu)
    behavioral = benchmark_agent_readiness(require_gpu=require_gpu)
    recorded: list[dict[str, Any]] = []
    trends: list[dict[str, Any]] = []
    learned: list[Mapping[str, Any]] = []
    provider_label = str(getattr(runtime, "provider_name", "") or "provider")
    model_label = str(getattr(runtime, "model_name", "") or "agent")
    lines = [
        f"Agent readiness · {'PASS' if report.passed else 'FAIL'}",
        f"  required local GPU: {'yes' if report.require_gpu else 'no'}",
        f"  GPU probe: {'available' if report.gpu.gpu_available else 'unavailable'} via {report.gpu.source}",
    ]
    if record:
        recorded.append(
            record_agent_readiness_report(
                runtime.store,
                report,
                scenario_name="structural",
                provider=provider_label,
                model=model_label,
            )
        )
        trends.append(
            record_benchmark_trend(
                runtime.store,
                suite_name="agent-readiness",
                scenario_name="structural",
                provider=provider_label,
                model=model_label,
            )
        )
        learned.append(learn_from_benchmark_trend(runtime.store, trends[-1]))
        recorded.append(
            record_agent_readiness_report(
                runtime.store,
                behavioral,
                scenario_name="behavioral",
                provider=provider_label,
                model=model_label,
            )
        )
        trends.append(
            record_benchmark_trend(
                runtime.store,
                suite_name="agent-readiness",
                scenario_name="behavioral",
                provider=provider_label,
                model=model_label,
            )
        )
        learned.append(learn_from_benchmark_trend(runtime.store, trends[-1]))
    if report.gpu.devices:
        for device in report.gpu.devices:
            name = str(device.get("name") or "GPU")
            driver = str(device.get("driver") or "").strip()
            memory = str(device.get("memory") or "").strip()
            detail = " · ".join(item for item in (driver, memory) if item)
            lines.append(f"    - {name}{(' · ' + detail) if detail else ''}")
    elif report.gpu.message:
        lines.append(f"    {report.gpu.message}")
    for check in report.checks:
        mark = "OK" if check.passed else "FAIL"
        detail = ", ".join(check.evidence if check.passed else check.missing)
        lines.append(f"  [{mark}] {check.name}{(' · ' + detail) if detail else ''}")
        if not check.passed and check.message:
            lines.append(f"       {check.message}")
    lines.append(f"Behavioral probes · {'PASS' if behavioral.passed else 'FAIL'}")
    for check in behavioral.checks:
        mark = "OK" if check.passed else "FAIL"
        detail = ", ".join(check.evidence if check.passed else check.missing)
        lines.append(f"  [{mark}] {check.name}{(' · ' + detail) if detail else ''}")
        if not check.passed and check.message:
            lines.append(f"       {check.message}")
    if live:
        provider_name = str(getattr(runtime, "provider_name", "") or "").casefold()
        model_name = str(getattr(runtime, "model_name", "") or "").strip()
        if provider_name != "ollama":
            lines.append("Live model probe · SKIPPED · current provider is not Ollama")
        else:
            host = None
            descriptor = getattr(runtime, "model_descriptor", None)
            if descriptor is not None:
                host = getattr(descriptor, "host", None)
            live_report = probe_ollama_orchestration_delta_live(
                model_name,
                host=host,
                require_gpu=require_gpu,
            )
            if record:
                recorded.append(
                    record_agent_readiness_report(
                        runtime.store,
                        live_report,
                        scenario_name="live-orchestration-delta",
                        provider=provider_name or "ollama",
                        model=model_name or "ollama",
                    )
                )
                trends.append(
                    record_benchmark_trend(
                        runtime.store,
                        suite_name="agent-readiness",
                        scenario_name="live-orchestration-delta",
                        provider=provider_name or "ollama",
                        model=model_name or "ollama",
                    )
                )
                learned.append(learn_from_benchmark_trend(runtime.store, trends[-1]))
            lines.append(f"Live orchestration delta · {'PASS' if live_report.passed else 'FAIL'}")
            for check in live_report.checks:
                mark = "OK" if check.passed else "FAIL"
                detail = ", ".join(check.evidence if check.passed else check.missing)
                lines.append(f"  [{mark}] {check.name}{(' · ' + detail) if detail else ''}")
                if not check.passed and check.message:
                    lines.append(f"       {check.message}")
    if recorded:
        details = ", ".join(f"{item['scenario_name']}={item['id']}" for item in recorded)
        lines.append(f"Recorded benchmark runs · {details}")
    if trends:
        trend_details = []
        for item in trends:
            inputs = item.get("inputs") if isinstance(item.get("inputs"), dict) else {}
            trend = inputs.get("trend") if isinstance(inputs.get("trend"), dict) else {}
            source = str(inputs.get("source_scenario_name") or item.get("scenario_name") or "scenario")
            verdict = str(trend.get("verdict") or ("regressed" if item.get("result") == "failed" else "stable"))
            trend_details.append(f"{source}={verdict}:{item['id']}")
        lines.append("Benchmark trends · " + ", ".join(trend_details))
    learned_items = [item for item in learned if item.get("recorded")]
    if learned_items:
        details = ", ".join(f"{item['verdict']}={item['brain_entry_id']}" for item in learned_items)
        lines.append("Benchmark learning · " + details)
    console.write("\n".join(lines))


def _execute_permissions(
    runtime: AgentRuntime,
    console: ConsoleUI,
    level: str | None,
) -> None:
    if level is None:
        if rich_terminal_available(
            input_func=console.input_func,
            output=console.stream,
        ) and not bool(getattr(console, "plain", False)):
            sandbox = (
                runtime.permission_adapter.sandbox
                if runtime.permission_adapter is not None
                else DockerSandbox()
            )
            try:
                with console.full_screen_modal():
                    level = choose_access_level(
                        input_func=console.input_func,
                        output=console.stream,
                        sandbox=sandbox,
                        rich=True,
                        initial=runtime.access_level,
                        step_label="Session · Access",
                        no_color=not console.color,
                        reduced_motion=console.reduced_motion,
                    ).value
            except PickerBack:
                return
        else:
            console.write(f"permissions = {runtime.access_level}")
            return
    sandbox = (
        runtime.permission_adapter.sandbox
        if runtime.permission_adapter is not None
        else DockerSandbox()
    )
    adapter = PermissionAdapter(level, sandbox)
    runtime.replace_permission_adapter(adapter)
    console.set_runtime_identity(
        access_level=runtime.access_level,
        execution_class=runtime.execution_class,
    )
    if adapter.selection.reason:
        console.write(adapter.selection.reason)
    console.write(f"permissions = {adapter.access_level.value} (this session)")


def _execute_access(
    runtime: AgentRuntime,
    console: ConsoleUI,
    level: str | None,
) -> None:
    """Apply the public access profile as one coherent runtime contract.

    Normal keeps the ordinary approval/question boundaries. Full is an
    explicit unattended opt-in for the selected workspace and accepted task.
    It keeps browser, process, and file tools in the same host environment and
    immediately re-evaluates a durable boundary so a paused run can continue.
    """

    if level is None:
        sandbox = (
            runtime.permission_adapter.sandbox
            if runtime.permission_adapter is not None
            else DockerSandbox()
        )
        try:
            level = choose_access_level(
                input_func=console.input_func,
                output=console.stream,
                sandbox=sandbox,
                rich=(
                    rich_terminal_available(
                        input_func=console.input_func,
                        output=console.stream,
                    )
                    and not bool(getattr(console, "plain", False))
                ),
                initial=runtime.access_level,
                step_label="Session · Access",
                no_color=not console.color,
                reduced_motion=console.reduced_motion,
            ).value
        except PickerBack:
            return

    requested = AccessLevel.parse(level)
    sandbox = (
        runtime.permission_adapter.sandbox
        if runtime.permission_adapter is not None
        else DockerSandbox()
    )
    adapter = PermissionAdapter(requested, sandbox)
    runtime.replace_permission_adapter(adapter)
    console.set_runtime_identity(
        access_level=runtime.access_level,
        execution_class=runtime.execution_class,
    )

    if requested is AccessLevel.FULL:
        runtime.set_session_tool_permissions(True)
        runtime.set_sleep_mode(True, policy="full")
        # Update the live owner as well as the durable runtime.  This resolves
        # an approval card that is already on screen and wakes its waiting
        # worker; persisting alone would only affect the next checkpoint.
        console.set_sleep_mode(True, policy="full")
        resolved = runtime.auto_resolve_full_auto_boundary()
        suffix = f" Resolved: {', '.join(resolved)}." if resolved else ""
        console.write(
            "access = full · unattended continuation is on; tool approvals and "
            f"bounded workflow questions are handled and audited automatically.{suffix}"
        )
    else:
        runtime.set_session_tool_permissions(False)
        if runtime.sleep_mode_policy() == "full":
            runtime.set_sleep_mode(False)
        console.set_sleep_mode(False)
        console.write(
            "access = normal · ordinary approval and question boundaries are active."
        )


def _setup_sandbox(runtime: AgentRuntime, console: ConsoleUI) -> None:
    sandbox = (
        runtime.permission_adapter.sandbox
        if runtime.permission_adapter is not None
        else DockerSandbox()
    )
    config = sandbox.setup()
    console.write(f"Full sandbox ready · {config.image} · user {config.container_user}")


def _reconfigure_project_setup(
    runtime: AgentRuntime,
    console: ConsoleUI,
    preferences: SessionPreferences,
) -> None:
    """Reopen the project profile at a safe checkpoint instead of restarting setup."""

    goal = runtime.active_goal()
    if goal is not None and goal.status in {
        GoalStatus.RUNNING,
        GoalStatus.VERIFYING,
        GoalStatus.REVIEWING,
        GoalStatus.RECOVERING,
    }:
        raise RuntimeStateError(
            "Project settings can change only after the current work reaches a safe checkpoint."
        )

    current_descriptor = runtime.model_descriptor
    selected_descriptor = current_descriptor
    if current_descriptor is not None and current_descriptor.provider in {"ollama", "openai", "gemini"}:
        selected_descriptor = choose_model(
            ModelCatalog(),
            input_func=console.input_func,
            output=console.stream,
            rich=not console.plain,
            initial=current_descriptor.id,
            step_label="Project settings · Model",
            no_color=not console.color,
            reduced_motion=console.reduced_motion,
        )

    choose_project_protection(
        runtime.workspace,
        input_func=console.input_func,
        output=console.stream,
        rich=not console.plain,
        step_label="Project settings · Protection",
        no_color=not console.color,
        reduced_motion=console.reduced_motion,
    )

    assert selected_descriptor is not None
    capacity = probe_concurrency(selected_descriptor)
    # Capacity is a safety ceiling, not a user-selected agent count. The
    # semantic task-demand decision chooses the actual concurrency per Goal.
    selected_concurrency = capacity.safe_max
    # Access is deliberately not part of project setup. Every launch starts in
    # Normal unless the user explicitly opts into `/access full` for the live
    # session.
    selected_access = AccessLevel.parse(runtime.access_level)
    selected_mode = choose_interaction_mode(
        input_func=console.input_func,
        output=console.stream,
        rich=not console.plain,
        initial=("plan" if runtime.interaction_mode is InteractionModeV2.PLAN else "normal"),
        step_label="Project settings · Workflow",
        no_color=not console.color,
        reduced_motion=console.reduced_motion,
        ultra_disabled_reason=str(runtime.ultra_readiness_issue() or ""),
    )

    if (
        selected_descriptor is not None
        and current_descriptor is not None
        and selected_descriptor.id != current_descriptor.id
    ):
        provider = selected_descriptor.create_provider()
        setattr(provider, "reasoning_effort", runtime.reasoning_effort)
        runtime.replace_provider(provider, selected_descriptor)
    sandbox = (
        runtime.permission_adapter.sandbox
        if runtime.permission_adapter is not None
        else DockerSandbox()
    )
    runtime.replace_permission_adapter(PermissionAdapter(selected_access, sandbox))
    config = runtime.config
    if runtime.execution_class == "local":
        config = replace(config, ultra_local_concurrency=selected_concurrency)
    else:
        config = replace(config, ultra_cloud_concurrency=selected_concurrency)
    runtime.replace_config(config)
    try:
        runtime.transition_mode(selected_mode.value)
    except RuntimeErrorBase as exc:
        console.write(f"Workflow mode kept at the active checkpoint ({exc}).")
    preferences.mode = selected_mode
    preferences.concurrency = selected_concurrency
    console.set_mode(selected_mode)
    console.set_runtime_identity(
        access_level=runtime.access_level,
        execution_class=runtime.execution_class,
        model=runtime.model_name,
    )
    console.write(
        "Project settings saved · future launches will reuse this model, protection, "
        f"automatic capacity (up to {selected_concurrency}), and workflow default."
    )


def _open_command_palette_inner(console: ConsoleUI, status: str) -> str | None:
    """Open a small contextual root, then one command group at a time."""

    if not rich_terminal_available(
        input_func=console.input_func,
        output=console.stream,
    ) or bool(getattr(console, "plain", False)) or console.stream is not sys.stdout:
        return None

    descriptions = dict(SLASH_COMMANDS)
    group_map = {label: (description, commands) for label, description, commands in COMMAND_GROUPS}
    roots = [
        ChoiceItem(
            key="__suggested__",
            label="Suggested now",
            description="Actions that match the current goal checkpoint.",
            meta=str(status).replace("_", " ").title(),
            value="__suggested__",
        )
    ]
    roots.extend(
        ChoiceItem(
            key=label,
            label=label,
            description=description,
            meta=f"{len(commands)} commands",
            value=label,
        )
        for label, description, commands in COMMAND_GROUPS
    )

    while True:
        selected_group = select_choice(
            roots,
            title="Commands",
            subtitle="Choose a category. Type part of a command at the prompt for direct search.",
            initial_key="__suggested__",
            filterable=False,
            step_label="Command palette",
            action_label="Open",
            no_color=not console.color,
            reduced_motion=console.reduced_motion,
            input_func=console.input_func,
            output=console.stream,
        )
        if selected_group is None:
            return None
        if selected_group.value == "__suggested__":
            command_pairs = contextual_commands(status)
            group_title = "Suggested now"
        else:
            group_title = str(selected_group.value)
            command_pairs = tuple(
                (command, descriptions[command])
                for command in group_map[group_title][1]
            )
        selected_command = select_choice(
            tuple(
                ChoiceItem(
                    key=command,
                    label=command,
                    description=description,
                    meta="Enter to open",
                    value=command,
                )
                for command, description in command_pairs
            ),
            title=group_title,
            subtitle="Esc returns to command categories.",
            filterable=True,
            step_label="Command palette",
            action_label="Choose",
            no_color=not console.color,
            reduced_motion=console.reduced_motion,
            input_func=console.input_func,
            output=console.stream,
        )
        if selected_command is not None:
            return str(selected_command.value)


def _open_command_palette(console: ConsoleUI, status: str) -> str | None:
    with console.full_screen_modal():
        return _open_command_palette_inner(console, status)


def _open_local_web_view(
    runtime: AgentRuntime,
    console: ConsoleUI,
    view_name: str,
) -> None:
    if view_name == "output":
        view_name = "chat"
    server = getattr(runtime, "local_web_server", None)
    running = getattr(server, "running", False) if server is not None else False
    if not isinstance(running, bool) or not running:
        console.write("The local web workspace is not running.")
        return
    public_view = (
        view_name
        if view_name in {"chat", "plan", "live", "output", "show-diff", "advanced-tracing"}
        else "live"
    )
    result = server.open_view(public_view)
    label = {
        "chat": "Chat",
        "plan": "Ultra Plan",
        "live": "Execution Live",
        "output": "Output",
        "show-diff": "Workflow Diff",
        "review": "Change Review",
        "agents": "Agent Tree",
        "execution": "Execution",
        "history": "Workflow History",
        "tree": "Execution Tree",
        "diff": "Change Diff",
        "advanced-tracing": "Advanced Tracing",
    }.get(view_name, "Execution Live")
    if not isinstance(result, Mapping):
        return
    if result["browser_opened"]:
        console.write(f"{label} opened in your browser. You can continue chatting.")
    else:
        console.write(f"Open {label}:\n{result['manual_url']}")


def _uses_plan_web_workspace(runtime: AgentRuntime) -> bool:
    """Return the durable user-selected Web planning mode.

    Internal planning is part of every Working goal and must never be treated
    as permission to open a browser. Only the persisted public interaction
    mode owns automatic Plan workspace presentation.
    """

    try:
        return str(runtime.interaction_mode.value).casefold() == "plan"
    except (StateStoreError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _auto_open_browser_enabled() -> bool:
    """Keep terminal launches terminal-first unless explicitly opted in."""

    return str(os.getenv("GA3BAD_AUTO_OPEN_BROWSER") or "").strip().casefold() in {
        "1", "true", "yes", "on",
    }


def execute_command(
    runtime: AgentRuntime,
    console: ConsoleUI,
    command: UserCommand,
    preferences: SessionPreferences,
) -> bool:
    """Execute one parsed command. Return False when the session should exit."""
    if command.kind == CommandKind.QUIT:
        return False
    if command.kind is InternalActionKind.CANCEL and not str(command.args.get("confirmation") or "").strip():
        goal = runtime.active_goal()
        if goal is None and not runtime.session_snapshot().get("pending_semantic_turn"):
            console.write("There is no active workflow to cancel.")
            return True
        decision = runtime.store.request_attention(
            AttentionRequest(
                id=f"cancel:{time.monotonic_ns()}",
                kind=AttentionKind.QUESTION,
                title="Cancel workflow?",
                message="The saved request and any unfinished work will stop at the next safe checkpoint.",
                options=(
                    AttentionOption("cancel", "Cancel workflow", "cancel", shortcut="c", primary=True, recommended=True),
                    AttentionOption("keep", "Keep working", "keep", shortcut="k"),
                ),
                default_key="keep",
                cancel_key="keep",
            )
        )
        if decision.value == "cancel":
            runtime.cancel("CANCEL")
            console.write("Workflow cancelled at a safe checkpoint.")
        return True
    if command.kind == CommandKind.MENU:
        selected_command = _open_command_palette(
            console,
            getattr(runtime.dashboard(), "status", "idle"),
        )
        if selected_command is None:
            if not rich_terminal_available(
                input_func=console.input_func,
                output=console.stream,
            ) or bool(getattr(console, "plain", False)):
                console.write(render_slash_menu())
            return True
        return execute_command(
            runtime,
            console,
            parse_command(selected_command),
            preferences,
        )
    if command.kind == CommandKind.HELP:
        console.write(HELP_TEXT.rstrip())
        return True
    if command.kind == InternalActionKind.MODE:
        selected = command.args.get("mode")
        if selected is None:
            console.write(
                "Workflow type and execution depth are selected automatically after your prompt. "
                "Use /ultra-plan only when you explicitly want planning before workspace changes."
            )
        else:
            needs_ultra_foundation = _set_interaction_mode(
                runtime, console, preferences, selected
            )
            if needs_ultra_foundation:
                console.write(
                    "Applying recursive Execution depth to the saved unified goal."
                )
                runtime.prepare_ultra_from_existing_goal()
        return True
    if command.kind in {CommandKind.SETTINGS, InternalActionKind.SETTINGS_UPDATE}:
        _execute_settings(runtime, console, preferences, command)
        return True
    if command.kind == InternalActionKind.MODEL:
        _execute_model(runtime, console, command.args.get("model"), command.args.get("effort"))
        return True
    if command.kind == InternalActionKind.PERMISSIONS:
        _execute_permissions(runtime, console, command.args.get("level"))
        return True
    if command.kind == InternalActionKind.KEYMAP:
        console.write(
            "Keymap: F2 Simple/Advanced display, F3 model, F5 activity, "
            "F7 diff, F8 project folder, Ctrl+K actions, Ctrl+C "
            "cooperative pause, Ctrl+Q checkpoint-safe exit."
        )
        return True
    if command.kind == CommandKind.ACCESS:
        _execute_access(runtime, console, command.args.get("level"))
        return True
    if command.kind == InternalActionKind.SKILLS:
        rows = tools.capability_report()
        lines = ["Available local agent capabilities"]
        for item in rows:
            status = "ready" if item["available"] else "unavailable"
            detail = f" · {item['detail']}" if item.get("detail") else ""
            lines.append(
                f"  {item['name']:<24} {item['category']:<9} {status:<11} "
                f"risk={item['risk']} approval={item['approval']}{detail}"
            )
        console.write("\n".join(lines))
        return True
    if command.kind == InternalActionKind.DOCTOR:
        _show_doctor(
            runtime,
            console,
            live=bool(command.args.get("live")),
            record=bool(command.args.get("record")),
        )
        return True
    if command.kind == InternalActionKind.PROCESSES:
        with tools.workspace_context(runtime.workspace):
            processes = tools.process_manager.list_processes()
            previews = tools.web_preview.list_previews()
        if not processes and not previews:
            console.write("No managed processes or previews are active.")
        else:
            lines = ["Managed resources"]
            lines.extend(f"  {item['process_id']} · {item['status']} · {item['command']}" for item in processes)
            lines.extend(f"  {item['preview_id']} · preview · {item['url']}" for item in previews)
            console.write("\n".join(lines))
        return True
    if command.kind == InternalActionKind.STOP_PROCESS:
        resource_id = str(command.args["resource_id"])
        with tools.workspace_context(runtime.workspace):
            result = (
                tools.run_tool("stop_preview", {"preview_id": resource_id})
                if resource_id.startswith("preview-")
                else tools.run_tool("stop_process", {"process_id": resource_id})
            )
        console.write(result)
        return True
    if command.kind == CommandKind.STOP:
        result = runtime.stop_now(
            shutdown_ollama=bool(command.args.get("shutdown_ollama"))
        )
        console.write(
            "Stopped now. The saved stage is resumable."
            + (" Ollama shutdown was requested." if command.args.get("shutdown_ollama") else "")
        )
        return True
    if command.kind == InternalActionKind.SETUP:
        if command.args.get("project"):
            _reconfigure_project_setup(runtime, console, preferences)
        else:
            _setup_sandbox(runtime, console)
        return True
    if command.kind == InternalActionKind.SLEEP:
        action = str(command.args["action"]).strip().lower()
        if action == "status":
            enabled = bool(runtime.sleep_mode_enabled())
            policy_getter = getattr(runtime, "sleep_mode_policy", None)
            policy = str(policy_getter() if callable(policy_getter) else ("safe" if enabled else "off"))
            console.set_sleep_mode(enabled, policy=policy if enabled else "safe")
            console.write(
                f"Access automation {policy if enabled else 'off'} · "
                + (
                    "critic-reviewed plans, deterministic questions, and every tool approval are accepted and audited"
                    if policy == "full"
                    else "safe recommended choices only; unsafe decisions stay manual"
                )
            )
            if preferences.mode is InteractionMode.ULTRA:
                status = runtime.sleep_profile("status", preferences.mode)
                console.write(
                    f"Recursive access profile {status['profile']} · state {status['state']}"
                )
            return True

        enabled = action != "off"
        policy = "full" if action == "full" else "safe"
        runtime.set_sleep_mode(enabled, policy=policy)
        console.set_sleep_mode(enabled, policy=policy)
        if enabled:
            # Re-evaluate only the exact durable fingerprint. Safe mode keeps
            # policy gates; explicit Full Auto accepts the pending boundary.
            try:
                auto_resolve_boundary = getattr(runtime, "auto_resolve_full_auto_boundary", None)
                auto_resolve_tool = getattr(runtime, "auto_resolve_pending_sleep_approval", None)
                if callable(auto_resolve_boundary) and policy == "full":
                    candidate = auto_resolve_boundary()
                    resolved = (
                        tuple(str(item) for item in candidate)
                        if isinstance(candidate, (tuple, list, set))
                        else ()
                    )
                elif callable(auto_resolve_tool) and auto_resolve_tool():
                    resolved = ("tool",)
                else:
                    resolved = ()
                if resolved:
                    console.write(
                        f"Access automation {policy} resumed the pending "
                        + ("plan and action." if "plan" in resolved else "action.")
                    )
            except Exception as exc:
                console.write(f"Access automation {policy} is on; pending approval remains visible ({exc}).")
        if action == "off":
            runtime.sleep_profile("off", preferences.mode)
        elif preferences.mode is InteractionMode.ULTRA:
            try:
                status = runtime.sleep_profile("on", preferences.mode)
                console.write(
                    f"Recursive access profile {status['profile']} · state {status['state']}"
                )
            except RuntimeError as exc:
                console.write(
                    "Full access automation remains on, but deeper recursive automation was not armed: "
                    f"{exc}"
                )
        return True
    if command.kind in {InternalActionKind.TREE, InternalActionKind.AGENTS, InternalActionKind.AGENT}:
        _open_local_web_view(runtime, console, "agents")
        return True
    if command.kind is InternalActionKind.OPEN_WEB:
        _open_local_web_view(runtime, console, "execution")
        console.write("Workspace opened. Web is the primary control surface; terminal remains a mirror.")
        return True
    if command.kind == InternalActionKind.MEMORY:
        _show_memory(runtime, console, command.args.get("target"))
        return True
    if command.kind == InternalActionKind.PROJECT_BRAIN:
        console.write(_project_brain_text(runtime, command.args.get("target")))
        return True
    if command.kind == InternalActionKind.QUEUE:
        console.write(_queue_text(runtime))
        return True
    if command.kind == InternalActionKind.ENQUEUE:
        item = runtime.store.enqueue_prompt(
            runtime.session_id,
            str(command.args["text"]),
            str(command.args["mode"]),
        )
        console.write(
            f"Queued {item.id[-8:]} · {item.mode.upper()} · position {item.sequence}"
        )
        return True
    if command.kind == InternalActionKind.GUIDE:
        runtime.add_guidance(str(command.args["text"]))
        console.write("Guidance saved for the current goal.")
        return True
    if command.kind == InternalActionKind.EFFECTIVE_PLAN:
        console.write(_effective_plan_text(runtime))
        return True
    if command.kind == InternalActionKind.ULTRA_DETAILS:
        console.write(_ultra_details_text(runtime, console))
        return True
    if command.kind == InternalActionKind.SESSIONS:
        console.write(_sessions_text(runtime))
        return True
    if command.kind == InternalActionKind.TRACE:
        _show_trace(runtime, console, command.args.get("target"))
        return True
    if command.kind == InternalActionKind.THINKING:
        _show_thinking(console)
        return True
    if command.kind == InternalActionKind.DETAILS:
        console.write(
            "Details\n  The persistent workspace opens collapsed messages and diagnostics here. "
            "In plain mode use /live for progress or /advanced-tracing for the complete trace."
        )
        return True
    if command.kind == InternalActionKind.ACTIVITY:
        snapshot = runtime.workflow_runtime_snapshot()
        lines = [
            f"Live workflow activity · {snapshot.phase} · {snapshot.liveness}",
            f"Now: {snapshot.active_operation or snapshot.current_task or snapshot.reason or 'Ready'}",
            (
                f"Provider: {snapshot.provider}/{snapshot.model} · "
                f"{snapshot.received_bytes} bytes · {snapshot.received_chunks} chunks · "
                f"{snapshot.received_tokens} tokens"
            ),
            "",
        ]
        for item in snapshot.timeline_preview:
            lines.append(
                f"{item.get('timestamp', '')} · {item.get('source', 'HARNESS')} · "
                f"{item.get('message') or item.get('operation') or 'Activity'}"
            )
        console.write("\n".join(lines))
        return True
    if command.kind == InternalActionKind.INSIGHTS:
        _show_insights(runtime, console, command.args.get("target"))
        return True
    if command.kind == InternalActionKind.QUESTIONS:
        _show_questions(runtime, console)
        return True
    if command.kind == InternalActionKind.METRICS:
        _show_metrics(runtime, console)
        return True
    if command.kind == CommandKind.PLAN:
        if runtime.active_goal() is None:
            _set_interaction_mode(
                runtime, console, preferences, InteractionMode.PLAN, detailed=False
            )
            console.write(
                "Ultra Plan is ready in this terminal. Send a request; the complete "
                "plan will appear here before any workspace change."
            )
        else:
            console.write(render_plan(runtime.dashboard()))
        return True
    if command.kind == CommandKind.LIVE:
        _open_local_web_view(runtime, console, "live")
        return True
    if command.kind == CommandKind.OUTPUT:
        _open_local_web_view(runtime, console, "output")
        return True
    if command.kind == CommandKind.TODO:
        console.write(_todo_text(runtime))
        return True
    if command.kind == CommandKind.SHOW_DIFF:
        _open_local_web_view(runtime, console, "show-diff")
        return True
    if command.kind == CommandKind.ADVANCED_TRACING:
        _open_local_web_view(runtime, console, "advanced-tracing")
        return True
    if command.kind == InternalActionKind.REVIEW:
        _open_local_web_view(runtime, console, "review")
        return True
    if command.kind == InternalActionKind.CHAT:
        _open_local_web_view(runtime, console, "chat")
        return True
    if command.kind == InternalActionKind.EXPLORER:
        path = str(Path(runtime.workspace).resolve(strict=True))
        if os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
        console.write(f"Opened project folder: {path}")
        return True
    if command.kind == InternalActionKind.STATUS:
        _show_runtime_state(runtime, console, force=True)
        return True
    if command.kind == InternalActionKind.HISTORY:
        _open_local_web_view(runtime, console, "history")
        console.write("History opened in the Workspace. Use the terminal view only as a fallback mirror.")
        return True
    if command.kind == InternalActionKind.DIFF:
        _open_local_web_view(runtime, console, "show-diff")
        return True
    if command.kind == InternalActionKind.VERSIONS:
        _show_versions(runtime, console)
        return True
    if command.kind == CommandKind.UNDO:
        reverted = runtime.undo_versions(int(command.args.get("steps") or 1))
        console.write(
            f"Undo complete: reverted {len(reverted)} accepted checkpoint(s). "
            "The undo itself is preserved in Git history."
        )
        return True
    if command.kind == InternalActionKind.AUTO:
        if preferences.mode == InteractionMode.ULTRA:
            console.write("Execution already runs in the background after master approval.")
            _show_runtime_state(runtime, console)
            return True
        _run_auto(runtime, console)
        return True

    if command.kind in {
        InternalActionKind.GOAL,
        CommandKind.TEXT,
    }:
        text = command.args.get("objective", command.args.get("text", "")).strip()
        if not text:
            return True
        active = runtime.active_goal()
        active_metadata = getattr(active, "metadata", {}) if active is not None else {}
        session = question_session(runtime) if command.kind == CommandKind.TEXT else None
        if session is not None and session.current is not None:
            if is_recommended_defaults_utterance(text):
                answers = answer_recommended_remaining(runtime)
                result = answers[-1] if answers else None
                console.write("Recommended answers saved.")
            else:
                result = answer_question(
                    runtime,
                    session,
                    str(session.current.get("id", "")),
                    text,
                )
        elif active is not None and active_metadata.get("ultra_run_id"):
            pending = [
                item
                for item in runtime.ultra_questions()
                if not active_metadata.get("plan_answers", {}).get(
                    str(item.get("id"))
                )
            ]
            result = (
                runtime.answer_ultra_question(str(pending[0].get("id")), text)
                if len(pending) == 1
                else runtime.add_ultra_guidance(text)
            )
        else:
            result = runtime.apply_command(command)
    elif preferences.mode == InteractionMode.ULTRA and command.kind == InternalActionKind.RUN:
        console.write("Execution waves run in the background; use /live, /advanced-tracing, or /pause.")
        result = None
    else:
        result = runtime.apply_command(command)
    if isinstance(result, SliceResult):
        console.write(result.message)
        if result.completed:
            if result.status != "action_completed":
                publisher = getattr(runtime, "publish_result_output", None)
                if callable(publisher):
                    publisher(result.message, title="Task output")
    if (
        result is not None
        and runtime.sleep_mode_policy() == "full"
        and runtime.active_goal() is not None
        and runtime.active_goal().status
        in {GoalStatus.AWAITING_PLAN_APPROVAL, GoalStatus.PAUSED}
    ):
        resolved = runtime.auto_resolve_full_auto_boundary()
        if resolved:
            console.write(
                "Full Auto resolved the saved " + ", ".join(resolved) + " boundary."
            )
    if (
        result is not None
        and runtime.active_goal() is not None
        and runtime.active_goal().status == GoalStatus.AWAITING_PLAN_APPROVAL
        and _uses_plan_web_workspace(runtime)
    ):
        view = runtime.dashboard()
        console.write(render_plan(view))
        console.write(
            f"Plan r{view.plan_revision} is ready in the terminal. "
            "Approve, request changes, or choose Open in website from the review card."
        )
    try:
        actual_mode = (
            InteractionMode.PLAN
            if runtime.interaction_mode.value == "plan"
            else InteractionMode.ULTRA
            if preferences.mode is InteractionMode.ULTRA
            else InteractionMode.NORMAL
        )
        if actual_mode is not preferences.mode:
            preferences.mode = actual_mode
            console.set_mode(actual_mode)
    except (StateStoreError, ValueError, TypeError, KeyError, AttributeError):
        pass
    pending_intake = runtime.intake_questions()
    if isinstance(pending_intake, (tuple, list)) and pending_intake:
        _show_questions(runtime, console)
    _show_runtime_state(runtime, console)
    if command.kind is CommandKind.RESUME:
        goal = runtime.active_goal()
        if (
            goal is not None
            and goal.metadata.get("ultra_run_id")
            and goal.status not in {GoalStatus.COMPLETED, GoalStatus.CANCELLED}
        ):
            console.write(
                "Execution: resumed the saved recursive checkpoint; continuing to completion "
                "or a real boundary."
            )
            _run_auto(runtime, console)
    goal_mode_triggers = {
        InternalActionKind.GOAL,
        InternalActionKind.APPROVE,
        CommandKind.RESUME,
        CommandKind.TEXT,
    }
    nonempty_guidance = command.kind != CommandKind.TEXT or bool(command.args.get("text", "").strip())
    if (
        command.kind in goal_mode_triggers
        and nonempty_guidance
        and preferences.mode == InteractionMode.NORMAL
    ):
        goal = runtime.active_goal()
        if goal is not None and goal.status == GoalStatus.RUNNING:
            reason = {
                InternalActionKind.APPROVE: "plan approved",
                CommandKind.RESUME: "goal resumed",
                CommandKind.TEXT: "guidance received",
                InternalActionKind.GOAL: "goal submitted",
            }[command.kind]
            console.write(f"Execution: {reason}; continuing automatically.")
            _run_auto(runtime, console)
    return True


def _question_attention(question: Mapping[str, Any], *, source: str) -> AttentionRequest:
    question_id = str(question.get("id") or "question")
    raw_options = question.get("options") or ()
    raw_sequence = tuple(raw_options[:3]) if isinstance(raw_options, (list, tuple)) else ()
    recommended_index = next(
        (
            index
            for index, raw in enumerate(raw_sequence, 1)
            if isinstance(raw, Mapping) and bool(raw.get("recommended"))
        ),
        None,
    )
    options: list[AttentionOption] = []
    for index, raw in enumerate(raw_sequence, 1):
        if not isinstance(raw, Mapping):
            continue
        label = str(raw.get("label") or f"Option {index}")
        recommended = recommended_index is not None and index == recommended_index
        options.append(
            AttentionOption(
                key=f"option-{index}",
                label=label,
                value=str(index),
                description=str(raw.get("description") or ""),
                shortcut=str(index),
                primary=recommended,
                recommended=recommended,
                auto_safe=recommended and question_id != "execution_mode",
            )
        )
    if not options:
        raise ValueError("a model-authored question must contain at least one valid option")
    default_key = (
        "option-2"
        if question_id == "execution_mode" and len(options) >= 2
        else next((option.key for option in options if option.recommended), "")
    )
    return AttentionRequest(
        id=f"question:{source}:{question_id}:{time.monotonic_ns()}",
        kind=AttentionKind.QUESTION,
        title=str(question.get("header") or "One choice needed"),
        message=str(question.get("question") or "Choose how you want this to work."),
        options=tuple(options),
        allow_custom=True,
        source=source,
        default_key=default_key,
        auto_resolve_safe=(
            question_id != "execution_mode" and any(option.recommended for option in options)
        ),
    )


def _plan_attention(
    view: Any,
    reasons: tuple[str, ...],
    *,
    plan_only: bool = False,
    ultra_available: bool = True,
    normal_available: bool = True,
) -> AttentionRequest:
    task_lines = [
        f"{index}. {str(getattr(task, 'title', '') or 'Project step')}"
        for index, task in enumerate(tuple(getattr(view, "tasks", ()) or ())[:4], 1)
    ]
    summary = str(getattr(view, "plan_summary", "") or "I prepared a focused plan.")
    message = "\n".join([summary, *task_lines][:6])
    if plan_only:
        options = [
            AttentionOption(
                "open", "Open and review", "open",
                description="Open the complete editable plan before work begins.",
                shortcut="o", recommended=True,
            ),
            AttentionOption(
                "approve", "Approve & work", "approve",
                description="Approve this revision and continue the same Goal in Execution.",
                shortcut="a",
            ),
        ]
        options.extend(
            (
                AttentionOption(
                    "change", "Ask model to revise", "change",
                    description="Revise the latest saved plan without executing it.",
                    shortcut="r",
                ),
                AttentionOption(
                    "cancel", "Keep planning", "cancel",
                    description="Keep this revision unapproved and remain in Plan.",
                    shortcut="k",
                ),
            )
        )
        return AttentionRequest(
            id=f"plan:{getattr(view, 'goal_id', 'goal')}:r{getattr(view, 'plan_revision', 0)}:{time.monotonic_ns()}",
            kind=AttentionKind.PLAN_REVIEW,
            title="Plan is ready for review",
            message=message,
            options=tuple(options),
            details="\n".join(reasons) or "Work begins only after explicit approval.",
            default_key="cancel",
            cancel_key="cancel",
            auto_resolve_safe=False,
        )
    return AttentionRequest(
        id=f"plan:{getattr(view, 'goal_id', 'goal')}:r{getattr(view, 'plan_revision', 0)}:{time.monotonic_ns()}",
        kind=AttentionKind.PLAN_REVIEW,
        title="Review this plan",
        message=message,
        options=(
            AttentionOption(
                "start", "Approve and start", "start",
                description="Approve exactly this revision and begin execution.",
                shortcut="a", recommended=True,
            ),
            AttentionOption(
                "open", "Review or edit", "open",
                description="Open the complete plan here; Ctrl+E edits it before approval.",
                shortcut="r",
            ),
            AttentionOption(
                "web", "Open in website", "web",
                description="Review the same saved revision and approve it in Plan Studio.",
                shortcut="w",
            ),
            AttentionOption(
                "cancel", "Keep paused", "cancel",
                description="Leave this revision unapproved.", shortcut="n",
            ),
        ),
        details="\n".join(reasons) or "Every implementation plan requires explicit approval.",
        default_key="cancel",
        cancel_key="cancel",
        auto_resolve_safe=False,
    )


def _recovery_boundary_inspection(
    goal: Any,
    reason: str,
) -> tuple[str, str]:
    """Explain one saved recovery boundary without pretending work is active."""

    metadata = dict(getattr(goal, "metadata", {}) or {})
    blocker = dict(metadata.get("verification_blocker") or {})
    retry_state = dict(metadata.get("verification_retry_state") or {})
    retry_exhausted = bool(retry_state.get("exhausted"))
    owner = str(blocker.get("blocker_owner") or "").strip().casefold()
    owner_copy = {
        "test_harness": (
            "The verification harness rejected its own result contract. This is a "
            "verification-system failure, not evidence that the candidate code is wrong."
        ),
        "tooling": (
            "A verification tool failed before it could judge the candidate code."
        ),
        "environment": (
            "The verification environment failed before it could judge the candidate code."
        ),
    }.get(
        owner,
        "The saved verification boundary needs a fresh bounded attempt before work can continue.",
    )
    mutation_copy = (
        "The accepted files were preserved and no product mutation is allowed from this diagnosis."
        if bool(blocker.get("mutation_prohibited"))
        else "Completed files and evidence remain preserved at the checkpoint."
    )
    public = " ".join(
        (
            owner_copy,
            mutation_copy,
            (
                "No agent is working while this checkpoint is paused. The identical retry "
                "was already reproduced, so change the model or inspect the evidence before continuing."
                if retry_exhausted
                else "No agent is working while this checkpoint is paused. Choose Retry "
                "to rerun only unfinished verification work."
            ),
        )
    )
    fingerprint = str(blocker.get("failure_fingerprint") or "").strip()
    technical = json.dumps(
        redact_data(
            {
                "reason": reason,
                "waiting_on": metadata.get("waiting_on"),
                "resume_action": metadata.get("resume_action"),
                "blocker_owner": blocker.get("blocker_owner"),
                "failure_kind": blocker.get("failure_kind"),
                "failure_fingerprint": fingerprint,
                "occurrences": blocker.get("occurrences"),
                "verification_repair_attempts": blocker.get(
                    "verification_repair_attempts"
                ),
                "infrastructure_retries": blocker.get("infrastructure_retries"),
                "mutation_prohibited": blocker.get("mutation_prohibited"),
                "verification_retry_state": retry_state,
            }
        ),
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    return public, technical


def _completion_attention(
    view: DashboardView,
    *,
    preview_available: bool = False,
) -> AttentionRequest:
    """Offer a small, safe handoff after verified work completes."""

    tasks = tuple(getattr(view, "tasks", ()) or ())
    completed = sum(
        str(getattr(task, "status", "")).casefold() in {"done", "completed", "skipped"}
        for task in tasks
    )
    options = [
        AttentionOption(
            "explorer",
            "Open project folder",
            "explorer",
            description="Open the finished workspace in the system file explorer.",
            shortcut="o",
            recommended=True,
        )
    ]
    if preview_available:
        options.append(
            AttentionOption(
                "preview",
                "Open running preview",
                "preview",
                description="Open the managed local preview recorded by this run.",
                shortcut="p",
            )
        )
    options.extend(
        (
            AttentionOption(
                "changes",
                "Review changes",
                "changes",
                description="Inspect the final project diff without changing it.",
                shortcut="r",
            ),
            AttentionOption(
                "dismiss",
                "Done",
                "dismiss",
                description="Close this handoff and return to the composer.",
                shortcut="d",
            ),
        )
    )
    count = f"{completed}/{len(tasks)} planned steps complete" if tasks else "Verified work complete"
    return AttentionRequest(
        id=f"complete:{getattr(view, 'goal_id', 'goal')}:{time.monotonic_ns()}",
        kind=AttentionKind.QUESTION,
        title="Work complete",
        message=f"{count}. Choose what you want to inspect next.",
        options=tuple(options),
        details="The result is saved. These actions only open local read-only views or the recorded preview.",
        default_key="dismiss",
        cancel_key="dismiss",
        auto_resolve_safe=False,
    )


def _action_attention(store: WorkspaceUIStore) -> AttentionRequest:
    snapshot = store.snapshot()
    running = snapshot.running
    ar = snapshot.locale == "ar"
    def copy(en: str, arabic: str) -> str:
        return arabic if ar else en
    values = [
        AttentionOption("new", copy("New task", "مهمة جديدة"), "new", description=copy("Start a separate goal.", "ابدأ هدفًا منفصلًا."), shortcut="n", primary=not running),
        AttentionOption("stop", copy("Stop safely", "إيقاف آمن"), "stop", description=copy("Save a checkpoint after the current action.", "احفظ نقطة استعادة بعد الإجراء الحالي."), shortcut="s"),
        AttentionOption("status", copy("Task status", "حالة المهمة"), "status", description=copy("Show the durable goal and plan state.", "اعرض حالة الهدف والخطة المحفوظة."), shortcut="t"),
        AttentionOption("changes", copy("Review changes", "مراجعة التغييرات"), "changes", description=copy("Show the current Git diff.", "اعرض تغييرات Git الحالية."), shortcut="r"),
        AttentionOption("result", copy("Managed previews", "المعاينات المُدارة"), "result", description=copy("List running previews and processes.", "اعرض المعاينات والعمليات الجارية."), shortcut="o"),
        AttentionOption("advanced", copy("Advanced details", "تفاصيل متقدمة"), "advanced", description=copy("Show technical activity in the workspace.", "اعرض النشاط التقني في مساحة العمل."), shortcut="a"),
    ]
    values.append(
        AttentionOption(
            "cancel",
            copy("Back", "رجوع"),
            "cancel",
            description=copy(
                "Close this menu without changing anything.",
                "أغلق هذه القائمة بدون تغيير.",
            ),
            shortcut="esc",
        )
    )
    return AttentionRequest(
        id=f"actions:{time.monotonic_ns()}",
        kind=AttentionKind.QUESTION,
        title=copy("What would you like to do?", "ماذا تريد أن تفعل؟"),
        options=tuple(values),
        default_key="cancel",
        cancel_key="cancel",
    )


def _tool_approval_attention(pending: Mapping[str, Any]) -> AttentionRequest:
    """Rehydrate a durable tool approval after a terminal restart."""

    tool = str(pending.get("tool") or "action").replace("_", " ")
    arguments = pending.get("arguments")
    target = json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)
    fingerprint = str(pending.get("action_fingerprint") or "")
    return AttentionRequest(
        id=f"tool-approval:{fingerprint}:{time.monotonic_ns()}",
        kind=AttentionKind.APPROVAL,
        title=f"Allow {tool}?",
        message=(
            f"The saved workflow is waiting before this computer action runs. "
            f"Risk: {pending.get('risk') or 'risky'}. Target: {target[:600]}"
        ),
        options=(
            AttentionOption(
                "allow_once", "Allow once", "allow_once", shortcut="y",
                description="Authorize this exact saved action and resume it.",
            ),
            AttentionOption(
                "deny", "Deny", "deny", shortcut="n", primary=True,
                description="Keep the action stopped at the saved checkpoint.",
            ),
        ),
        details=target,
        default_key="deny",
        cancel_key="deny",
        action_fingerprint=fingerprint,
    )


def _persistent_interactive_loop(
    runtime: AgentRuntime,
    console: ConsoleUI,
    preferences: SessionPreferences,
) -> None:
    """Own keyboard and rendering in one prompt_toolkit application for the session."""

    store = WorkspaceUIStore()
    # The browser is the primary decision surface while the local web server
    # is alive; terminal controls remain available as an emergency fallback.
    runtime.web_control_state_sink = lambda connected: store.set_control_surface(
        "web" if connected else "terminal_fallback"
    )
    store.set_control_surface(
        "web" if bool(getattr(runtime, "web_control_connected", False)) else "terminal_fallback"
    )
    store.update_identity(
        workspace=str(runtime.workspace),
        model=str(runtime.model_name),
        status=str(runtime.dashboard().status),
        workflow_mode=preferences.mode.value,
    )
    # Hydrate the presentation store from the durable session before either
    # surface starts rendering. Access automation can change while the
    # terminal process is reconnecting; without this initial projection the
    # terminal footer would incorrectly start at Normal until the next
    # event arrived.
    try:
        raw_sleep_enabled = runtime.sleep_mode_enabled()
        raw_sleep_policy = runtime.sleep_mode_policy()
        # Test doubles and legacy runtime adapters may expose these methods
        # without returning the durable scalar.  Treat those as unavailable
        # rather than accidentally enabling unattended work from truthy
        # objects such as ``Mock``.
        durable_sleep_enabled = raw_sleep_enabled if isinstance(raw_sleep_enabled, bool) else False
        durable_sleep_policy = raw_sleep_policy.casefold() if isinstance(raw_sleep_policy, str) else "off"
    except (AttributeError, RuntimeError, ValueError):
        durable_sleep_enabled = False
        durable_sleep_policy = "off"
    store.set_sleep_mode(
        durable_sleep_enabled,
        policy=durable_sleep_policy if durable_sleep_enabled else "safe",
    )
    last_loaded: tuple[str, str] | None = None
    try:
        timeline_entries = runtime.store.list_timeline_entries(runtime.session_id, limit=500)
        if not isinstance(timeline_entries, (tuple, list)):
            timeline_entries = ()
    except (AttributeError, StateStoreError, TypeError):
        timeline_entries = ()
    for timeline_item in timeline_entries:
        if str(timeline_item.get("visibility")) != "transcript":
            continue
        message = timeline_item.get("message") or {}
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "assistant")
        content = str(message.get("content") or "").strip()
        if not content or last_loaded == (role, content):
            continue
        store.append_transcript(
            role,
            content,
            event_key=f"timeline:{timeline_item.get('sequence')}",
        )
        last_loaded = (role, content)
    work_running = Event()
    if isinstance(getattr(runtime, "session_id", None), str):
        def persist_presented_timeline(role: str, content: str, key: str) -> None:
            # A new semantic turn persists its exact user input itself with a
            # stable turn key before the provider call. Persisting the same
            # composer echo here creates the duplicate rows visible in
            # Workspace Chat. Guidance entered while a worker is already live
            # is presentation-owned and still needs this sink.
            if str(role) == "user" and not work_running.is_set():
                return
            runtime.store.append_chat_message(
                runtime.session_id,
                {"role": role, "content": content},
                event_key=key,
                visibility="transcript",
            )

        store.bind_timeline_sink(
            persist_presented_timeline
        )
    console.bind_workspace_store(store)
    # Web approvals must resolve the same in-memory AttentionRequest that is
    # blocking the worker.  They never bypass the terminal's fingerprint or
    # permission policy.
    set_approval_resolver = getattr(runtime, "set_external_tool_approval_resolver", None)
    if callable(set_approval_resolver):
        set_approval_resolver(console.resolve_external_approval)
    inbox: Queue[WorkspaceInput] = Queue()
    stop = Event()

    def submit(item: WorkspaceInput) -> None:
        inbox.put(item)

    def interrupt() -> None:
        try:
            runtime.request_pause()
            store.set_activity(
                ActivityStage.CHECKING,
                "Pause requested · waiting for the current operation to reach a saved checkpoint",
                running=True,
            )
        except Exception as exc:
            store.append_log(f"interrupt: {exc}")

    def exit_session() -> bool:
        if work_running.is_set():
            interrupt()
            store.append_transcript(
                "assistant",
                "Exit will be available after the current action reaches its saved checkpoint.",
            )
            return False
        stop.set()
        store.mark_exit()
        return True

    app = PersistentWorkspaceApp(
        store,
        on_input=submit,
        on_interrupt=interrupt,
        on_exit=exit_session,
        output=console.stream,
        no_color=not console.color,
        reduced_motion=console.reduced_motion,
    )
    try:
        durable_queue_count = runtime.store.count_queued_prompts(runtime.session_id)
        store.set_queued_count(
            durable_queue_count if isinstance(durable_queue_count, int) else 0
        )
    except (AttributeError, StateStoreError, TypeError, ValueError):
        store.set_queued_count(0)
    # Restored transcript rows are already visible in the main workspace.
    # Do not force-open the Chat overlay on startup; an old overlay looked
    # like the current workflow even when it belonged to a previous project.
    telemetry = TelemetrySampler(
        lambda sample: store.update_resources(**sample.as_update())
    )
    telemetry.start()

    def controller() -> None:
        active_work: Thread | None = None
        work_done = Event()
        work_errors: list[BaseException] = []
        work_results: list[Any] = []
        work_boundaries: list[SliceResult] = []
        last_command: UserCommand | None = None
        last_action: UserCommand | Callable[[], None] | None = None
        shown_questions: set[str] = set()
        reviewed_plans: set[str] = set()
        completed_goals: set[str] = set()
        shown_boundaries: set[str] = set()
        continued_running_goals: set[str] = set()
        queued: list[str] = []
        deferred_observers: list[UserCommand] = []
        pending_controls: list[UserCommand] = []
        pending_session_switch: list[str] = []
        pending_new_task: list[str] = []
        slow_request_id: str | None = None
        next_slow_notice = 60.0
        work_transcript_count = 0
        last_swarm_refresh = 0.0
        cached_swarm_snapshot: Mapping[str, Any] = {}
        workspace_auto_opened = False
        last_preview_probe = 0.0
        pending_plan_attention_id = ""
        pending_plan_key = ""
        pending_completion_attention_id = ""
        pending_completion_goal_id = ""
        parked_recovery_goal_id = ""

        def automatic_recovery_allowed() -> bool:
            """Return whether the saved checkpoint may resume without input."""

            goal = runtime.active_goal()
            if goal is None:
                return True
            metadata = goal.metadata
            if bool(metadata.get("hard_stop")):
                return False
            if metadata.get("auto_retryable") is False:
                return False
            provider_recovery = (
                dict(metadata.get("provider_recovery") or {})
                if isinstance(metadata.get("provider_recovery"), Mapping)
                else {}
            )
            provider_capacity_wait = bool(
                provider_recovery.get("auto_resumable")
                and str(metadata.get("waiting_on") or "").casefold() == "provider"
                and str(provider_recovery.get("state") or "").casefold()
                in {"recovering", "retrying", "waiting", "cloud_failover"}
            )
            if bool(metadata.get("recovery_duplicate_suppressed")) and not provider_capacity_wait:
                return False
            return provider_capacity_wait or str(metadata.get("recovery_strategy") or "") != (
                "await_cloud_or_harness_state_change"
            )

        def park_exhausted_recovery() -> None:
            """Turn exhausted automatic recovery into one actionable checkpoint."""

            nonlocal parked_recovery_goal_id
            goal = runtime.active_goal()
            if goal is None or (
                parked_recovery_goal_id == goal.id
                and goal.status is GoalStatus.PAUSED
            ):
                return
            parked_recovery_goal_id = goal.id
            try:
                if goal.status is not GoalStatus.PAUSED:
                    runtime.pause("automatic recovery exhausted; waiting for /resume")
            except Exception as exc:
                store.append_log(f"recovery pause: {redact_text(str(exc), 500)}")
            store.update_identity(
                workspace=str(runtime.workspace),
                model=str(runtime.model_name),
                status="paused",
                workflow_mode=preferences.mode.value,
            )
            store.set_activity(
                ActivityStage.PAUSED,
                "Saved checkpoint is paused · use /resume after fixing the provider or harness",
                running=False,
            )
            store.append_transcript(
                "assistant",
                "Automatic recovery stopped at the saved checkpoint. Use /resume when the provider or harness is ready.",
            )

        def clear_pending_plan_attention(*, origin: str = "controller") -> None:
            """Retire a stale plan card after approval, editing, or cancellation."""

            nonlocal pending_plan_attention_id, pending_plan_key
            request_id = pending_plan_attention_id
            if not request_id:
                return
            active = store.active_attention()
            if active is not None and active.id == request_id:
                store.resolve_attention("cancel", origin=origin)
            store.take_attention_result(request_id)
            pending_plan_attention_id = ""
            pending_plan_key = ""

        def clear_pending_completion_attention(*, origin: str = "controller") -> None:
            """Retire the completion handoff when a new goal or state takes over."""

            nonlocal pending_completion_attention_id, pending_completion_goal_id
            request_id = pending_completion_attention_id
            if not request_id:
                return
            active = store.active_attention()
            if active is not None and active.id == request_id:
                store.resolve_attention("dismiss", origin=origin)
            store.take_attention_result(request_id)
            pending_completion_attention_id = ""
            pending_completion_goal_id = ""

        def managed_preview_url() -> str:
            """Return one recorded loopback preview without trusting arbitrary URLs."""

            try:
                with tools.workspace_context(runtime.workspace):
                    previews = tools.web_preview.list_previews()
            except Exception:
                return ""
            for preview in tuple(previews or ()):
                if not isinstance(preview, Mapping):
                    continue
                value = str(preview.get("url") or "").strip()
                parsed = urlsplit(value)
                if (
                    parsed.scheme in {"http", "https"}
                    and (parsed.hostname or "").casefold()
                    in {"127.0.0.1", "localhost", "::1"}
                    and parsed.username is None
                    and parsed.password is None
                ):
                    return parsed._replace(fragment="").geturl()
            return ""

        def open_managed_preview(url: str) -> None:
            """Open one trusted managed preview in the user's browser."""

            if not url:
                store.append_transcript(
                    "assistant",
                    "No managed preview is running. The project folder and final diff are still available.",
                )
                return
            try:
                import webbrowser

                opened = bool(webbrowser.open(url, new=2))
            except Exception as exc:
                store.append_transcript(
                    "assistant",
                    f"Could not open the managed preview: {redact_text(exc, 500)}",
                )
                return
            store.append_transcript(
                "assistant",
                "Opened the managed preview in your browser."
                if opened
                else f"Open the managed preview manually: {url}",
                event_key=f"completion-preview:{time.monotonic_ns()}",
            )

        def switch_session(target_session_id: str) -> None:
            """Rebuild the runtime from one secret-free saved checkpoint."""

            nonlocal runtime
            target = str(target_session_id).strip()
            saved = runtime.store.get_workflow_session(target)
            state = dict(saved.get("state", {}))
            snapshot = state.get("model_snapshot")
            if not isinstance(snapshot, Mapping):
                raise RuntimeError(
                    "The selected session has no saved model snapshot; it remains unchanged."
                )
            descriptor = ModelDescriptor(
                provider=str(snapshot.get("provider", "")),
                model=str(snapshot.get("model", "")),
                execution_class=str(snapshot.get("execution_class", "local")),
                host=snapshot.get("host"),
                capabilities=tuple(snapshot.get("capabilities", ("tools",))),
                label=snapshot.get("label"),
                source=str(snapshot.get("source", "session-recovery")),
                metadata=dict(snapshot.get("metadata", {})),
            )
            sandbox = DockerSandbox()
            requested = AccessLevel.parse(
                str(state.get("access_level", AccessLevel.NORMAL.value))
            )
            concurrency = max(1, min(8, int(state.get("concurrency", 1))))
            next_config = replace(
                RuntimeConfig.from_env(),
                **(
                    {"ultra_local_concurrency": concurrency}
                    if descriptor.execution_class is ExecutionClass.LOCAL
                    else {"ultra_cloud_concurrency": concurrency}
                ),
            )
            provider = descriptor.create_provider()
            effort = str(state.get("reasoning_effort") or "").strip()
            if effort:
                setattr(provider, "reasoning_effort", effort)
            adapter = PermissionAdapter(requested, sandbox)
            previous = runtime
            previous.close()
            runtime = AgentRuntime(
                provider,
                previous.store,
                previous.workspace,
                events=previous.events,
                approval=console.confirm_action_decision,
                config=next_config,
                model_descriptor=descriptor,
                permission_adapter=adapter,
                session_id=target,
            )
            runtime.terminal_only = bool(getattr(previous, "terminal_only", False))
            runtime.web_control_state_sink = lambda connected: store.set_control_surface(
                "web" if connected else "terminal_fallback"
            )
            # Keep browser approvals attached to the newly restored runtime;
            # otherwise a session switch would leave the terminal showing the
            # request while the web button could no longer wake its worker.
            set_approval_resolver = getattr(runtime, "set_external_tool_approval_resolver", None)
            if callable(set_approval_resolver):
                set_approval_resolver(console.resolve_external_approval)
            preferences.mode = (
                InteractionMode.PLAN
                if str(state.get("interaction_mode") or saved["session_mode"]) == "plan"
                else InteractionMode.NORMAL
            )
            preferences.concurrency = concurrency
            console.set_mode(preferences.mode)
            console.set_runtime_identity(
                access_level=adapter.access_level.value,
                execution_class=descriptor.execution_class.value,
                model=descriptor.model,
                workspace=str(runtime.workspace),
            )
            store.set_queued_count(runtime.store.count_queued_prompts(target))
            store.append_transcript(
                "assistant",
                f"Switched to session {target[-12:]} at its saved checkpoint · "
                f"{descriptor.model} · "
                f"{'ultra-plan' if preferences.mode is InteractionMode.PLAN else 'execution'} · "
                f"{concurrency} agent(s).",
            )

        def sync_workflow_mode() -> None:
            try:
                interaction = runtime.interaction_mode.value
                actual = InteractionMode.PLAN if interaction == "plan" else InteractionMode.NORMAL
            except (StateStoreError, ValueError, TypeError, KeyError, AttributeError):
                return
            if actual is not preferences.mode:
                preferences.mode = actual
                console.set_mode(actual)
            goal = runtime.active_goal()
            pending = runtime.session_snapshot().get("pending_semantic_turn")
            if goal is not None or (
                isinstance(pending, Mapping) and str(pending.get("status")) != "completed"
            ):
                console.set_workflow_phase(interaction)

        def work(action: UserCommand | Callable[[], None]) -> None:
            try:
                if isinstance(action, UserCommand):
                    work_results.append(execute_command(runtime, console, action, preferences))
                else:
                    result = action()
                    if isinstance(result, SliceResult):
                        work_boundaries.append(result)
            except BaseException as exc:
                work_errors.append(exc)
            finally:
                work_running.clear()
                work_done.set()

        def start(
            action: UserCommand | Callable[[], None],
            *,
            summary: str = "Understanding your request",
        ) -> None:
            nonlocal active_work, last_command, last_action, next_slow_notice, work_transcript_count, workspace_auto_opened
            last_action = action
            open_workspace_after_intake = False
            if isinstance(action, UserCommand):
                last_command = action
                if action.kind in {CommandKind.TEXT, InternalActionKind.GOAL}:
                    console.set_workflow_phase(
                        "plan" if preferences.mode is InteractionMode.PLAN else "working"
                    )
                    if (
                        _auto_open_browser_enabled()
                        and
                        _uses_plan_web_workspace(runtime)
                        and not workspace_auto_opened
                    ):
                        workspace_auto_opened = True
                        open_workspace_after_intake = True
            next_slow_notice = 60.0
            work_transcript_count = len(store.snapshot().transcript)
            store.reset_request_context()
            work_done.clear()
            active_work = Thread(
                target=work,
                args=(action,),
                name="ga3bad-persistent-work",
                daemon=False,
            )
            console.set_background_working(True)
            work_running.set()
            store.set_activity(ActivityStage.UNDERSTANDING, summary, running=True)
            active_work.start()
            if open_workspace_after_intake:
                # Do not expose an empty new-request composer while the exact
                # terminal prompt is already being accepted. Wait briefly for
                # either the durable semantic turn or its goal to exist, then
                # open the shared workspace. This preserves one request truth
                # and prevents an accidental duplicate-submission race.
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    session_state = runtime.session_snapshot()
                    if (
                        runtime.active_goal() is not None
                        or isinstance(session_state.get("pending_semantic_turn"), Mapping)
                        or work_done.wait(0.02)
                    ):
                        break
                _open_local_web_view(runtime, console, "execution")

        def sync_durable_queue() -> bool:
            """Reconcile the running item and start one ready FIFO prompt."""

            items = runtime.store.list_queued_prompts(
                runtime.session_id,
                include_terminal=False,
            )
            running_item = next(
                (item for item in items if item.status.value == "running"),
                None,
            )
            if running_item is not None:
                goal = None
                if running_item.goal_id:
                    try:
                        goal = runtime.store.get_goal(running_item.goal_id)
                    except StateStoreError:
                        goal = None
                elif active_work is None:
                    candidate = (
                        runtime.active_goal()
                        or runtime.store.get_latest_goal(runtime.session_id)
                    )
                    if (
                        candidate is not None
                        and (
                            running_item.started_at is None
                            or candidate.created_at >= running_item.started_at
                        )
                    ):
                        running_item = runtime.store.bind_prompt_goal(
                            running_item.id,
                            candidate.id,
                        )
                        goal = candidate
                if goal is not None and goal.status in {
                    GoalStatus.COMPLETED,
                    GoalStatus.CANCELLED,
                }:
                    runtime.store.finish_queued_prompt(
                        running_item.id,
                        status=(
                            "completed"
                            if goal.status is GoalStatus.COMPLETED
                            else "cancelled"
                        ),
                        error=(
                            ""
                            if goal.status is GoalStatus.COMPLETED
                            else "goal was cancelled"
                        ),
                    )
                    store.append_transcript(
                        "assistant",
                        f"Queued prompt {running_item.id[-8:]} finished; checking the next item.",
                    )
                    items = runtime.store.list_queued_prompts(
                        runtime.session_id,
                        include_terminal=False,
                    )
                    running_item = None
                else:
                    store.set_queued_count(
                        runtime.store.count_queued_prompts(runtime.session_id)
                    )
                    return False

            if (
                active_work is not None
                or store.active_attention() is not None
                or running_item is not None
            ):
                return False
            active_goal = runtime.active_goal()
            if active_goal is not None:
                return False
            session_state = runtime.store.get_workflow_session(
                runtime.session_id
            ).get("state", {})
            if isinstance(session_state.get("pending_semantic_turn"), Mapping):
                return False
            item = runtime.store.claim_next_prompt(runtime.session_id)
            store.set_queued_count(
                runtime.store.count_queued_prompts(runtime.session_id)
            )
            if item is None:
                return False
            try:
                issue = runtime.mode_transition_issue(item.mode)
                if issue:
                    raise RuntimeError(issue)
                needs_ultra = _set_interaction_mode(
                    runtime,
                    console,
                    preferences,
                    item.mode,
                    detailed=False,
                )
                if needs_ultra:
                    # A queued item has no active goal yet; unified intake will
                    # apply the selected execution-depth policy.
                    pass
            except Exception as exc:
                runtime.store.finish_queued_prompt(
                    item.id,
                    status="blocked",
                    error=redact_text(exc, 800),
                )
                store.set_queued_count(
                    runtime.store.count_queued_prompts(runtime.session_id)
                )
                store.set_activity(
                    ActivityStage.PROBLEM,
                    "A queued prompt is blocked by its saved mode",
                    running=False,
                )
                store.append_transcript(
                    "assistant",
                    f"Queued prompt {item.id[-8:]} is blocked: {redact_text(exc, 800)}",
                )
                return False
            store.append_transcript(
                "assistant",
                f"Starting queued prompt {item.id[-8:]} in {item.mode.upper()} mode.",
            )
            start(
                parse_command(item.text),
                summary=f"Queued {item.mode.upper()} task · {item.id[-8:]}",
            )
            return True

        def ask_custom(title: str, message: str) -> str:
            resolution = store.request_attention(
                AttentionRequest(
                    id=f"custom:{time.monotonic_ns()}",
                    kind=AttentionKind.QUESTION,
                    title=title,
                    message=message,
                    options=(AttentionOption("cancel", "Cancel", "", shortcut="c"),),
                    allow_custom=True,
                    default_key="cancel",
                    cancel_key="cancel",
                )
            )
            return resolution.text.strip() if resolution.key == "custom" else ""

        def handle_permissions() -> None:
            options = [
                AttentionOption(
                    "normal", "Normal", "normal",
                    description="Ask before risky actions on this computer.",
                    shortcut="n", primary=runtime.access_level == "normal",
                )
            ]
            options.append(
                AttentionOption(
                    "full", "Full access", "full",
                    description=(
                        "Continue the accepted task in this workspace without more "
                        "tool questions; bounded retries and recovery are automatic."
                    ),
                    shortcut="f", primary=runtime.access_level == "full",
                )
            )
            options.append(AttentionOption("cancel", "Cancel", "", shortcut="c"))
            choice = store.request_attention(
                AttentionRequest(
                    id=f"permissions:{time.monotonic_ns()}",
                    kind=AttentionKind.APPROVAL,
                    title="Choose permissions",
                    message="Choose the approval policy for this session.",
                    options=tuple(options),
                    default_key="cancel",
                    cancel_key="cancel",
                    auto_resolve_safe=False,
                )
            )
            if choice.value:
                start(
                    internal_action(
                        InternalActionKind.PERMISSIONS,
                        level=choice.value,
                    )
                )

        def handle_model(
            *,
            local_only: bool = False,
            cloud_only: bool = False,
            automatic: bool = False,
            exclude_model_ids: Iterable[str] = (),
        ) -> bool:
            if local_only and cloud_only:
                raise ValueError("model selection cannot be both local-only and cloud-only")
            excluded_model_ids = tuple(
                str(item).strip()
                for item in exclude_model_ids
                if str(item).strip()
            )
            goal = runtime.active_goal()
            if goal is not None and goal.status in {
                GoalStatus.RUNNING, GoalStatus.VERIFYING, GoalStatus.REVIEWING, GoalStatus.RECOVERING,
            } and not automatic:
                store.append_transcript(
                    "assistant",
                    "Pause at a safe checkpoint before changing models.",
                )
                return False
            store.set_activity(ActivityStage.UNDERSTANDING, "Checking available models", running=True)
            catalog = ModelCatalog()
            models = catalog.discover()
            if local_only:
                models = tuple(
                    descriptor
                    for descriptor in models
                    if descriptor.execution_class is ExecutionClass.LOCAL
                    and descriptor.supports_tools
                )
            elif cloud_only:
                models = tuple(
                    descriptor
                    for descriptor in models
                    if descriptor.execution_class is ExecutionClass.CLOUD
                    and descriptor.supports_tools
                )
            if not models:
                if automatic and cloud_only:
                    current_goal = runtime.active_goal()
                    if current_goal is not None:
                        recovery = dict(
                            current_goal.metadata.get("provider_recovery") or {}
                        )
                        runtime.store.update_goal_metadata(
                            current_goal.id,
                            provider_recovery={
                                **recovery,
                                "state": "waiting",
                                "automatic_fallback": False,
                                "cloud_pool_exhausted": True,
                                "cloud_pool_checked_at": time.time(),
                                "failed_models": sorted(
                                    set(recovery.get("failed_models") or ())
                                    | set(excluded_model_ids)
                                ),
                            },
                        )
                detail = "; ".join(f"{item.source}: {item.message}" for item in catalog.diagnostics)
                store.set_activity(ActivityStage.PROBLEM, "No model is currently available", running=False)
                store.append_transcript(
                    "assistant",
                    (
                        (
                            "No alternate compatible tool-capable local model is available."
                            if excluded_model_ids
                            else "No compatible tool-capable local model is available."
                        )
                        if local_only
                        else "No alternate compatible tool-capable cloud model is available."
                        if cloud_only and excluded_model_ids
                        else "No compatible tool-capable cloud model is available."
                        if cloud_only
                        else "No tool-capable model is available."
                    )
                    + (f" {detail}" if detail else ""),
                )
                return False
            if automatic:
                # Discovery is deterministic and Ollama-first. Rank the
                # advertised local envelopes so a fallback does not silently
                # choose a smaller model merely because its name sorts first.
                descriptor = (
                    _strongest_local_model(models, excluded=excluded_model_ids)
                    if local_only
                    else _strongest_cloud_model(models, excluded=excluded_model_ids)
                    if cloud_only
                    else max(models, key=_local_model_strength, default=None)
                )
                if descriptor is None:
                    if cloud_only:
                        current_goal = runtime.active_goal()
                        if current_goal is not None:
                            recovery = dict(
                                current_goal.metadata.get("provider_recovery") or {}
                            )
                            runtime.store.update_goal_metadata(
                                current_goal.id,
                                provider_recovery={
                                    **recovery,
                                    "state": "waiting",
                                    "automatic_fallback": False,
                                    "cloud_pool_exhausted": True,
                                    "cloud_pool_checked_at": time.time(),
                                    "failed_models": sorted(
                                        set(recovery.get("failed_models") or ())
                                        | set(excluded_model_ids)
                                    ),
                                },
                            )
                    store.set_activity(
                        ActivityStage.PROBLEM,
                        (
                            "No alternate compatible local model is available"
                            if excluded_model_ids
                            else "No compatible local model is available"
                        )
                        if local_only
                        else (
                            "No alternate compatible cloud model is available"
                            if excluded_model_ids
                            else "No compatible cloud model is available"
                        )
                        if cloud_only
                        else "No alternate compatible model is available",
                        running=False,
                    )
                    return False
            else:
                descriptor = None
                by_key = {f"model-{index}": descriptor for index, descriptor in enumerate(models, 1)}
                options = tuple(
                    AttentionOption(
                        key,
                        descriptor.display_name,
                        key,
                        description=(
                            f"{descriptor.provider} · {descriptor.execution_class.value} · "
                            + ("configured; connection is verified on first use" if descriptor.source == "environment" else "tool calling verified")
                        ),
                        shortcut=str(index) if index < 10 else "",
                        primary=descriptor.model == runtime.model_name,
                    )
                    for index, (key, descriptor) in enumerate(by_key.items(), 1)
                )
                resolution = store.request_attention(
                    AttentionRequest(
                        id=f"model:{time.monotonic_ns()}",
                        kind=AttentionKind.QUESTION,
                        title="Choose a model",
                        message="Cloud credentials are configuration evidence; connectivity is checked on first use.",
                        options=options + (AttentionOption("cancel", "Cancel", "", shortcut="c"),),
                        default_key="cancel",
                        cancel_key="cancel",
                    )
                )
                descriptor = by_key.get(resolution.value)
                if descriptor is None:
                    store.set_activity(ActivityStage.PAUSED, "Model selection cancelled", running=False)
                    return False
            provider = descriptor.create_provider()
            setattr(provider, "reasoning_effort", runtime.reasoning_effort)
            current_goal = runtime.active_goal()
            accepted_scope = False
            if current_goal is not None:
                accepted_scope = bool(getattr(current_goal, "active_plan_revision", None))
                if not accepted_scope:
                    try:
                        accepted_scope = runtime.store.get_accepted_plan(current_goal.id) is not None
                    except (AttributeError, StateStoreError):
                        accepted_scope = False
            if automatic and local_only and accepted_scope:
                runtime.continue_with_local_model(provider, descriptor)
            else:
                runtime.replace_provider(provider, descriptor)
            if automatic and local_only:
                # A provider-specific planning backoff belongs to the failed
                # cloud endpoint.  Switching providers is an explicit recovery
                # boundary, so the new local attempt must not inherit that
                # stale delay.
                current_goal = runtime.active_goal()
                if current_goal is not None:
                    runtime.store.update_goal_metadata(
                        current_goal.id,
                        retry_after_ms=0,
                        retry_not_before=None,
                        auto_retryable=False,
                    )
            console.set_context_window(getattr(provider, "context_size", None))
            console.set_runtime_identity(
                access_level=runtime.access_level,
                execution_class=runtime.execution_class,
                model=runtime.model_name,
                reasoning_effort=runtime.reasoning_effort,
                workspace=str(runtime.workspace),
            )
            store.set_activity(ActivityStage.IDLE, "Ready", running=False)
            if automatic and local_only:
                current_goal = runtime.active_goal()
                if current_goal is not None:
                    runtime.store.update_goal_metadata(
                        current_goal.id,
                        provider_recovery={
                            "state": "switched_to_local",
                            "automatic_fallback": True,
                            "provider": descriptor.provider,
                            "model": descriptor.model,
                            "execution_class": descriptor.execution_class.value,
                        },
                    )
                    runtime.store.append_event(
                        "provider.local_fallback",
                        goal_id=current_goal.id,
                        entity_type="model",
                        entity_id=descriptor.id,
                        payload={
                            "provider": descriptor.provider,
                            "model": descriptor.model,
                            "automatic": True,
                            "quality_gates_unchanged": bool(accepted_scope),
                        },
                    )
                store.append_transcript(
                    "assistant",
                    (
                        "Full Auto switched to the next compatible local model "
                        if excluded_model_ids
                        else "Full Auto switched to local "
                    )
                    + f"{descriptor.provider}/{descriptor.model} and will resume the saved stage."
                    + (" Accepted quality gates remain unchanged." if accepted_scope else ""),
                )
            elif automatic and cloud_only:
                current_goal = runtime.active_goal()
                if current_goal is not None:
                    recovery = dict(current_goal.metadata.get("provider_recovery") or {})
                    tried = list(
                        dict.fromkeys(
                            (
                                *(
                                    str(item)
                                    for item in recovery.get("failed_models", ())
                                    if str(item)
                                ),
                                descriptor.id,
                            )
                        )
                    )
                    runtime.store.update_goal_metadata(
                        current_goal.id,
                        retry_after_ms=0,
                        retry_not_before=None,
                        auto_retryable=True,
                        provider_recovery={
                            **recovery,
                            "state": "cloud_failover",
                            "automatic_fallback": False,
                            "provider": descriptor.provider,
                            "model": descriptor.model,
                            "execution_class": descriptor.execution_class.value,
                            "failed_models": tried,
                            "cloud_pool_exhausted": False,
                        },
                    )
                    runtime.store.append_event(
                        "provider.cloud_failover",
                        goal_id=current_goal.id,
                        entity_type="model",
                        entity_id=descriptor.id,
                        payload={
                            "provider": descriptor.provider,
                            "model": descriptor.model,
                            "automatic": True,
                            "local_fallback": False,
                        },
                    )
                store.append_transcript(
                    "assistant",
                    f"Recovery switched to cloud {descriptor.provider}/{descriptor.model} and will resume the saved stage.",
                )
            else:
                store.append_transcript(
                    "assistant",
                    f"Model changed to {descriptor.provider}/{descriptor.model} ({descriptor.execution_class.value}).",
                )
            return True

        def handle_workflow_mode(*, apply: bool = True) -> str | None:
            options = [
                AttentionOption(
                    "normal", "Execution", "normal",
                    description=(
                        "Send normally. Route and model-aware execution depth are selected after the request."
                    ),
                    shortcut="w", primary=preferences.mode is not InteractionMode.PLAN,
                ),
                AttentionOption(
                    "plan", "Ultra Plan", "plan",
                    description=(
                        "Open a plan before mutation, then Approve & work continues the same Goal."
                    ),
                    shortcut="p", primary=preferences.mode is InteractionMode.PLAN,
                ),
            ]
            options.append(AttentionOption("cancel", "Cancel", "", shortcut="c"))
            resolution = store.request_attention(
                AttentionRequest(
                    id=f"mode:{time.monotonic_ns()}",
                    kind=AttentionKind.QUESTION,
                    title="Choose how to send the next request",
                    message=(
                        "Execution chooses Chat, Action, or Goal per message and selects the required "
                        "depth. Ultra Plan prepares the same Goal before any mutation."
                    ),
                    options=tuple(options),
                    default_key=(
                        "plan"
                        if preferences.mode is InteractionMode.PLAN
                        else "normal"
                    ),
                    cancel_key="cancel",
                )
            )
            if resolution.value:
                if apply:
                    needs_ultra_foundation = _set_interaction_mode(
                        runtime, console, preferences, resolution.value, detailed=False
                    )
                    if needs_ultra_foundation:
                        start(
                            runtime.prepare_ultra_from_existing_goal,
                            summary="Applying recursive Execution depth",
                        )
                return str(resolution.value)
            return None

        def handle_api_key_settings(provider: str | None) -> None:
            selected = str(provider or "").strip().casefold()
            if not selected:
                resolution = store.request_attention(
                    AttentionRequest(
                        id=f"api-key-provider:{time.monotonic_ns()}",
                        kind=AttentionKind.QUESTION,
                        title="Add a provider API key",
                        message=(
                            "The key is entered in a masked field and saved only in the "
                            "application .env, which is excluded from Git."
                        ),
                        options=(
                            AttentionOption(
                                "openai",
                                "OpenAI",
                                "openai",
                                shortcut="o",
                                description="Configure OPENAI_API_KEY.",
                            ),
                            AttentionOption(
                                "gemini",
                                "Gemini",
                                "gemini",
                                shortcut="g",
                                description="Configure GEMINI_API_KEY.",
                            ),
                            AttentionOption(
                                "ollama",
                                "Ollama cloud",
                                "ollama",
                                shortcut="l",
                                description="Configure optional OLLAMA_API_KEY.",
                            ),
                            AttentionOption("cancel", "Cancel", "", shortcut="c"),
                        ),
                        default_key="cancel",
                        cancel_key="cancel",
                        auto_resolve_safe=False,
                    )
                )
                selected = str(resolution.value or "")
            if not selected:
                return
            try:
                normalized = normalize_api_key_provider(selected)
            except ValueError as exc:
                store.append_transcript("assistant", str(exc))
                return
            app.open_secret_input(normalized)

        def handle_actions() -> None:
            resolution = store.request_attention(_action_attention(store))
            action = resolution.value
            if action == "advanced":
                store.set_mode(ExperienceMode.ADVANCED)
            elif action == "stop":
                interrupt()
            elif action == "changes":
                start(internal_action(InternalActionKind.DIFF, target=None))
            elif action == "result":
                start(internal_action(InternalActionKind.PROCESSES))
            elif action == "status":
                start(internal_action(InternalActionKind.STATUS))
            elif action == "permissions":
                handle_permissions()
            elif action == "new":
                objective = ask_custom("Start a new task", "Describe what you want to build or change.")
                if objective:
                    current_goal = runtime.active_goal()
                    if current_goal is not None and current_goal.status not in {
                        GoalStatus.COMPLETED, GoalStatus.CANCELLED,
                    }:
                        runtime.cancel("CANCEL")
                    store.observe_user_text(objective)
                    store.append_transcript("user", objective)
                    start(parse_command(objective))

        def publish_change_summary(value: str) -> None:
            files = {
                line.split(" b/", 1)[1]
                for line in value.splitlines()
                if line.startswith("diff --git ") and " b/" in line
            }
            additions = sum(
                1 for line in value.splitlines()
                if line.startswith("+") and not line.startswith("+++")
            )
            deletions = sum(
                1 for line in value.splitlines()
                if line.startswith("-") and not line.startswith("---")
            )
            try:
                undo_available = (
                    runtime.active_goal() is None
                    and bool(runtime.version_control.undo_candidates(1))
                )
            except Exception:
                undo_available = False
            store.update_changes(
                files=len(files),
                additions=additions,
                deletions=deletions,
                undo_available=undo_available,
            )

        def refresh_change_summary() -> None:
            try:
                publish_change_summary(runtime.version_control.diff(None))
            except Exception as exc:
                store.append_log(f"change summary: {exc}")

        def open_live_observer(command: UserCommand) -> bool:
            """Open read-only workspace overlays without touching live engine objects."""

            nonlocal cached_swarm_snapshot, last_swarm_refresh
            if command.kind is InternalActionKind.ACTIVITY:
                app.open_details(
                    "Live workflow activity",
                    app._activity_timeline_text(),
                    kind="activity",
                )
                return True
            if command.kind in {InternalActionKind.AGENTS, InternalActionKind.AGENT, InternalActionKind.TREE}:
                run = _current_ultra_run(runtime)
                if run is None:
                    cached_swarm_snapshot = _empty_swarm_snapshot()
                else:
                    cached_swarm_snapshot = _swarm_inspector_snapshot(runtime, run)
                # Always replace the dashboard projection.  This matters when
                # switching from a historical run to a fresh session in the
                # same TUI process: absence of a run is authoritative empty
                # state, not permission to retain the previous panel.
                store.update_swarm_summary(cached_swarm_snapshot)
                last_swarm_refresh = time.monotonic()
                app.open_swarm(
                    cached_swarm_snapshot,
                    tab="tree" if command.kind is InternalActionKind.TREE else "agents",
                    target=str(command.args.get("target") or "") or None,
                )
                return True
            if command.kind is InternalActionKind.OPEN_WEB:
                _open_local_web_view(runtime, console, "execution")
                return True
            if command.kind is CommandKind.PLAN:
                if runtime.active_goal() is None:
                    _set_interaction_mode(
                        runtime,
                        console,
                        preferences,
                        InteractionMode.PLAN,
                        detailed=False,
                    )
                    store.update_workflow_mode("plan")
                    app.open_details(
                        "Ultra Plan",
                        "Ultra Plan is selected. Send a request and its complete plan "
                        "will open here for review before workspace changes begin.",
                        kind="plan",
                    )
                else:
                    app.open_details(
                        f"Plan r{runtime.dashboard().plan_revision}",
                        render_plan(runtime.dashboard()),
                        kind="plan",
                    )
                return True
            if command.kind is CommandKind.LIVE:
                _open_local_web_view(runtime, console, "live")
                return True
            if command.kind is CommandKind.OUTPUT:
                _open_local_web_view(runtime, console, "output")
                return True
            if command.kind is CommandKind.TODO:
                app.open_details(
                    "Goal, tasks, and evidence",
                    _todo_text(runtime),
                    kind="todo",
                )
                return True
            if command.kind is CommandKind.SHOW_DIFF:
                _open_local_web_view(runtime, console, "show-diff")
                return True
            if command.kind is CommandKind.ADVANCED_TRACING:
                _open_local_web_view(runtime, console, "advanced-tracing")
                return True
            if command.kind is CommandKind.SETTINGS:
                _execute_settings(runtime, console, preferences, command)
                return True
            if command.kind is InternalActionKind.REVIEW:
                _open_local_web_view(runtime, console, "review")
                return True
            if command.kind is InternalActionKind.DIFF:
                _open_local_web_view(runtime, console, "show-diff")
                return True
            if command.kind is InternalActionKind.HISTORY:
                _open_local_web_view(runtime, console, "history")
                return True
            if command.kind is InternalActionKind.CHAT:
                _open_local_web_view(runtime, console, "chat")
                return True
            if command.kind is InternalActionKind.EXPLORER:
                try:
                    path = str(Path(runtime.workspace).resolve(strict=True))
                    if os.name == "nt":
                        os.startfile(path)  # type: ignore[attr-defined]
                    elif sys.platform == "darwin":
                        subprocess.Popen(["open", path])
                    else:
                        subprocess.Popen(["xdg-open", path])
                    store.append_transcript(
                        "assistant", f"Opened project folder: {path}", event_key=f"explorer:{time.monotonic_ns()}"
                    )
                except Exception as exc:
                    store.append_transcript("assistant", f"Could not open the project folder: {exc}")
                return True
            if command.kind is InternalActionKind.THINKING:
                action = str(command.args.get("action") or "show")
                if action == "hide":
                    if app.overlay_kind == "thinking":
                        app.close_overlay()
                    store.append_transcript("assistant", "Reasoning summaries are hidden.")
                    return True
                blocks = console.thought_blocks()
                if action == "status":
                    store.append_transcript(
                        "assistant",
                        f"Reasoning summaries are collapsed by default · {len(blocks)} captured.",
                    )
                    return True
                lines = [
                    "Redacted model summaries · session only · raw chain-of-thought is never shown",
                    "",
                ]
                for block in blocks:
                    lines.extend(
                        (
                            f"Thought {block.get('id', '?')} · {block.get('actor', 'agent')} "
                            f"· step {block.get('step', '?')} · {block.get('duration_seconds', 0)}s",
                            textwrap.indent(str(block.get("text") or "(empty)"), "  "),
                            "",
                        )
                    )
                app.open_details(
                    "Thinking summaries",
                    "\n".join(lines) if blocks else "No model summaries have been captured yet.",
                    kind="thinking",
                )
                return True
            if command.kind is InternalActionKind.QUEUE:
                app.open_details("Prompt Queue", _queue_text(runtime), kind="queue")
                return True
            if command.kind in {InternalActionKind.MEMORY, InternalActionKind.PROJECT_BRAIN}:
                app.open_details(
                    "Project Brain",
                    _project_brain_text(runtime, command.args.get("target")),
                    kind="project_brain",
                )
                return True
            if command.kind is InternalActionKind.EFFECTIVE_PLAN:
                app.open_details(
                    "Effective Plan",
                    _effective_plan_text(runtime),
                    kind="effective_plan",
                )
                return True
            if command.kind is InternalActionKind.SESSIONS:
                if command.args.get("target"):
                    return False
                app.open_details(
                    "Sessions",
                    _sessions_text(runtime),
                    kind="sessions",
                )
                return True
            if command.kind is InternalActionKind.ULTRA_DETAILS:
                app.open_details(
                    "Execution details",
                    _ultra_details_text(runtime, console),
                    kind="ultra_details",
                )
                return True
            if command.kind is InternalActionKind.DETAILS:
                snapshot = store.snapshot()
                target = str(command.args.get("target") or "").strip()
                entry = None
                if target.isdigit():
                    entry = next(
                        (item for item in snapshot.transcript if item.id == int(target)),
                        None,
                    )
                if entry is None:
                    entry = next(
                        (
                            item
                            for item in reversed(snapshot.transcript)
                            if len(item.text) > 2_000 or item.text.count("\n") >= 12
                        ),
                        None,
                    )
                if entry is not None:
                    app.open_details(
                        f"Message {entry.id} · {entry.role}",
                        store.transcript_details(entry.id) or entry.text,
                    )
                elif snapshot.advanced_log:
                    app.open_details("Latest diagnostic", snapshot.advanced_log[-1])
                else:
                    app.open_details("Details", "No collapsed message or diagnostic is available.")
                return True
            return False

        try:
            Thread(
                target=refresh_change_summary,
                name="ga3bad-initial-change-summary",
                daemon=True,
            ).start()
            _show_runtime_state(runtime, console, force=True)
            while not stop.is_set():
                now = time.monotonic()
                if now - last_swarm_refresh >= 1.0:
                    run = _current_ultra_run(runtime)
                    if run is not None:
                        try:
                            cached_swarm_snapshot = _swarm_inspector_snapshot(runtime, run)
                            store.update_swarm_summary(cached_swarm_snapshot)
                            if app.overlay_kind == "swarm":
                                app.update_swarm(cached_swarm_snapshot)
                            elif app.overlay_kind == "ultra_details":
                                app.open_details(
                                    "Execution details",
                                    _ultra_details_text(runtime, console),
                                    kind="ultra_details",
                                )
                        except Exception as exc:
                            store.append_log(f"swarm snapshot: {exc}")
                    elif cached_swarm_snapshot:
                        cached_swarm_snapshot = _empty_swarm_snapshot()
                        store.update_swarm_summary(cached_swarm_snapshot)
                        if app.overlay_kind == "swarm":
                            app.update_swarm(cached_swarm_snapshot)
                    last_swarm_refresh = now
                if active_work is not None and work_done.is_set():
                    active_work.join()
                    active_work = None
                    console.set_background_working(False)
                    work_done.clear()
                    try:
                        runtime.complete_requested_pause()
                    except Exception as exc:
                        store.append_log(f"pause finalizer: {exc}")
                    store.finalize_stream(commit=not work_errors)
                    sync_workflow_mode()
                    try:
                        _show_runtime_state(runtime, console, force=True)
                    except Exception as exc:
                        store.append_log(f"finalizer dashboard refresh: {exc}")
                    if work_boundaries:
                        boundary = work_boundaries.pop(0)
                        # A boundary is durable state, not an exception.  Keep
                        # it visible and present one actionable attention item
                        # instead of falling through to the generic recovery
                        # copy.
                        if boundary.needs_user:
                            store.set_activity(
                                ActivityStage.PAUSED,
                                f"Paused — {boundary.reason or boundary.message}",
                                running=False,
                            )
                            store.append_transcript(
                                "assistant",
                                (
                                    f"Paused — {boundary.reason or boundary.message}"
                                    + (f" Waiting on {boundary.waiting_on}." if boundary.waiting_on else "")
                                    + (f" Use /{str(boundary.resume_action).casefold()} when ready." if boundary.resume_action else "")
                                ),
                            )
                        elif boundary.completed:
                            store.set_activity(ActivityStage.DONE, "Completed", running=False)
                        else:
                            store.append_transcript("assistant", boundary.message)
                    if slow_request_id is not None:
                        active_attention = store.active_attention()
                        if active_attention is not None and active_attention.id == slow_request_id:
                            store.resolve_attention("keep")
                        store.take_attention_result(slow_request_id)
                        slow_request_id = None
                    store.append_log("work.finalized: stream flushed; dashboard refreshed")
                    Thread(
                        target=refresh_change_summary,
                        name="ga3bad-change-summary",
                        daemon=True,
                    ).start()
                    if pending_new_task:
                        objective = pending_new_task.pop(0)
                        pending_new_task.clear()
                        queued.clear()
                        deferred_observers.clear()
                        store.set_queued_count(0)
                        current_goal = runtime.active_goal()
                        if current_goal is not None and current_goal.status not in {
                            GoalStatus.COMPLETED, GoalStatus.CANCELLED,
                        }:
                            runtime.cancel("CANCEL")
                        work_errors.clear()
                        work_results.clear()
                        work_boundaries.clear()
                        store.append_transcript(
                            "assistant",
                            "The previous task reached a checkpoint. Starting your new task now.",
                        )
                        start(parse_command(objective))
                        continue
                    for guidance in tuple(queued):
                        try:
                            runtime.add_guidance(guidance)
                        except Exception as exc:
                            store.append_log(f"queued guidance: {exc}")
                    queued.clear()
                    store.set_queued_count(0)
                    if work_errors:
                        exc = work_errors.pop(0)
                        diagnostic = redact_text(
                            "".join(traceback.format_exception(exc)),
                            6_000,
                        )
                        store.append_log(f"error: {diagnostic}")
                        try:
                            pending_semantic = runtime.store.get_workflow_session(
                                runtime.session_id
                            ).get("state", {}).get("pending_semantic_turn")
                        except (StateStoreError, KeyError, TypeError, AttributeError):
                            pending_semantic = None
                        semantic_recovery = isinstance(pending_semantic, Mapping)
                        typed_provider_failure = _provider_request_failure(exc)
                        (
                            semantic_contract_failure,
                            semantic_provider_failure,
                        ) = _semantic_recovery_failure_kinds(
                            pending_semantic if semantic_recovery else None
                        )
                        recoverable_harness_failure = False
                        stable_harness_defect_boundary = False
                        failed_checkpoint: dict[str, Any] = {}
                        if isinstance(exc, AgentProtocolError):
                            try:
                                failed_ultra_run = runtime.active_ultra_run()
                                failed_engine_metadata = dict(
                                    failed_ultra_run.config.get("engine_metadata") or {}
                                )
                                failed_checkpoint = dict(
                                    failed_engine_metadata.get("foundation_checkpoint")
                                    or {}
                                )
                                recoverable_harness_failure = bool(
                                    failed_checkpoint.get("auto_resumable")
                                    or failed_checkpoint.get("resumable")
                                )
                            except Exception:
                                recoverable_harness_failure = False
                        if recoverable_harness_failure:
                            try:
                                _defect_goal, stable_harness_defect_boundary = (
                                    runtime.record_harness_defect_candidate(
                                        str(exc),
                                        failed_checkpoint,
                                    )
                                )
                            except Exception as defect_audit_error:
                                store.append_log(
                                    "harness defect audit failed: "
                                    f"{redact_text(str(defect_audit_error), 800)}"
                                )
                                stable_harness_defect_boundary = False
                            if stable_harness_defect_boundary:
                                recoverable_harness_failure = False
                        provider_status = (
                            typed_provider_failure.diagnostic.status_code
                            if typed_provider_failure is not None
                            else None
                        )
                        credential_boundary = provider_status in {401, 403} or any(
                            marker in str(exc).casefold()
                            for marker in (
                                "missing api key",
                                "api key is required",
                                "invalid api key",
                                "authentication required",
                                "invalid credential",
                            )
                        )
                        # Providers normally expose a typed diagnostic, but
                        # the runtime deliberately wraps legacy/raw provider
                        # exceptions (including plain ``429 quota`` or DNS
                        # messages) in ProviderUnavailableError.  Treat that
                        # wrapper as a provider boundary too; otherwise Full
                        # Auto would surface a manual retry instead of moving
                        # to the local fallback it was explicitly asked to use.
                        provider_failure = (
                            typed_provider_failure is not None
                            or (
                                not semantic_contract_failure
                                and (
                                    isinstance(exc, ProviderUnavailableError)
                                    or semantic_provider_failure
                                )
                            )
                        )
                        recoverable_failure = (
                            provider_failure
                            or semantic_contract_failure
                            or recoverable_harness_failure
                        )
                        local_provider = (
                            str(getattr(runtime, "execution_class", "local")).casefold()
                            != "cloud"
                        )
                        validation_error = (
                            dict(pending_semantic.get("last_validation_error") or {})
                            if semantic_recovery
                            else {}
                        )
                        provider_message = (
                            str(validation_error.get("message") or pending_semantic.get("last_error") or exc)
                            if semantic_recovery
                            else
                            (
                                "The local model runner could not complete its structured response."
                                if local_provider
                                else "The cloud provider could not complete this request."
                            )
                            if provider_failure
                            else redact_text(str(exc), 800)
                        )
                        semantic_stage = (
                            str(pending_semantic.get("stage") or "route").replace("_", " ")
                            if semantic_recovery
                            else ""
                        )
                        title = (
                            f"{semantic_stage.title()} needs attention"
                            if semantic_recovery
                            else
                            (
                                "Local model stopped unexpectedly"
                                if local_provider
                                else "Cloud model request failed"
                            )
                            if provider_failure
                            else "That step did not finish"
                        )
                        action_records = (
                            tuple(pending_semantic.get("action_records") or ())
                            if semantic_recovery
                            else ()
                        )
                        effect_receipt = (
                            "No workspace changes or commands were run."
                            if semantic_recovery and not action_records
                            else "Any completed workspace actions are recorded and will not be replayed."
                            if semantic_recovery
                            else ""
                        )
                        message = (
                            (
                                f"The exact request is saved at the {semantic_stage} stage. "
                                f"{effect_receipt} Retry continues the same turn."
                            )
                            if semantic_recovery
                            else
                            (
                                "Ollama stopped while preparing the current step. "
                                "Saved intake and project state are still intact."
                                if local_provider
                                else "The provider request ended before this step completed. "
                                "Saved project state is still intact."
                            )
                            if provider_failure
                            else "The project state is saved. You can inspect the error or retry safely."
                        )
                        retry_action: UserCommand | Callable[[], None] | None = (
                            parse_command("/resume") if semantic_recovery else last_action
                        )
                        goal = runtime.active_goal()
                        if stable_harness_defect_boundary:
                            title = "Harness defect needs attention"
                            message = str(
                                (goal.metadata if goal is not None else {}).get(
                                    "waiting_question"
                                )
                                or "The same harness failure survived checkpoint restore and compatible-model failover."
                            )
                        if (
                            recoverable_failure
                            and goal is not None
                            and goal.active_plan_revision is None
                        ):
                            try:
                                schedule_recovery = getattr(
                                    runtime, "_schedule_goal_retry", None
                                )
                                if callable(schedule_recovery):
                                    schedule_recovery(
                                        goal,
                                        provider_message,
                                        recovery_kind="provider_or_contract",
                                    )
                            except Exception as recovery_error:
                                store.append_log(
                                    "provider recovery scheduling failed: "
                                    f"{redact_text(str(recovery_error), 800)}"
                                )
                            retry_action = None
                        # Schema/semantic contract failures are internal weak-
                        # model recovery work, not user decisions. Give them a
                        # fresh bounded routing cycle in every access mode before
                        # presenting any recovery surface. Provider/network
                        # failures and authority questions still retain their
                        # explicit boundaries.
                        validation_category = str(
                            validation_error.get("category") or ""
                        ).casefold()
                        automatic_contract_cycle = int(
                            pending_semantic.get("automatic_contract_repair_cycles") or 0
                        ) if semantic_recovery else 0
                        if (
                            semantic_recovery
                            and validation_category in {"schema", "semantic"}
                            and automatic_contract_cycle < _AUTOMATIC_SEMANTIC_REPAIR_CYCLES
                        ):
                            automatic_contract_cycle += 1
                            pending_retry = dict(pending_semantic)
                            pending_retry.update({
                                "status": "awaiting_provider",
                                "schema_attempts": 0,
                                "semantic_attempts": 0,
                                "route_schema_attempts": 0,
                                "route_semantic_attempts": 0,
                                "automatic_contract_repair_cycles": automatic_contract_cycle,
                            })
                            runtime._save_pending_semantic_turn(pending_retry)
                            repair_message = (
                                "Weak-model route contract was incomplete · "
                                f"automatic fresh recovery {automatic_contract_cycle}/"
                                f"{_AUTOMATIC_SEMANTIC_REPAIR_CYCLES}"
                            )
                            store.handle_event(
                                "activity.step",
                                repair_message,
                                {
                                    "source": "HARNESS",
                                    "actor": "semantic-router",
                                    "phase": "routing",
                                    "state": "active",
                                    "operation": "Reopening the saved request with a clean structured context",
                                    "detail": provider_message,
                                    "waiting_on": "model",
                                },
                            )
                            store.append_log(
                                "semantic.auto_contract_repair: "
                                f"cycle={automatic_contract_cycle} category={validation_category}"
                            )
                            start(
                                parse_command("/resume"),
                                summary=repair_message,
                            )
                            continue
                        store.set_activity(ActivityStage.PROBLEM, title, running=False)
                        store.append_transcript(
                            "assistant",
                            f"{title}. {message} Cause: {provider_message}",
                        )
                        # Provider recovery is an Execution guarantee, not a
                        # Full Auto-only feature. Preserve the exact durable
                        # stage and fail over only within the compatible cloud
                        # pool. Local continuation is an explicit Advanced
                        # recovery override and is never selected here.
                        if recoverable_failure and not local_provider and not credential_boundary:
                            fallback_goal = runtime.active_goal()
                            try:
                                failed_cloud_models = _runtime_model_identity_keys(runtime)
                                if fallback_goal is not None:
                                    recovery = dict(
                                        fallback_goal.metadata.get("provider_recovery") or {}
                                    )
                                    failed_cloud_models = frozenset(
                                        {
                                            *failed_cloud_models,
                                            *(
                                                str(item).strip().casefold()
                                                for item in recovery.get("failed_models", ())
                                                if str(item).strip()
                                            ),
                                        }
                                    )
                                if handle_model(
                                    cloud_only=True,
                                    automatic=True,
                                    exclude_model_ids=failed_cloud_models,
                                ):
                                    start(
                                        runtime.resume,
                                        summary="Resuming from the saved checkpoint with a compatible cloud model",
                                    )
                                    continue
                            except Exception as fallback_error:
                                store.append_log(
                                    f"automatic cloud failover failed: {redact_text(str(fallback_error), 800)}"
                                )
                        if recoverable_failure and local_provider and not credential_boundary:
                            # A local provider can disappear transiently while
                            # Ollama reloads a model or the GPU recovers. Full
                            # Auto must not turn that into a hidden modal. Save
                            # an exponential retry checkpoint and let the idle
                            # controller resume the exact semantic/goal stage.
                            if semantic_recovery:
                                pending_retry = dict(pending_semantic)
                                retry_attempt = int(
                                    pending_retry.get("full_auto_retry_attempts") or 0
                                ) + 1
                                failed_local_models = {
                                    str(item).strip().casefold()
                                    for item in (
                                        pending_retry.get("full_auto_failed_local_models") or ()
                                    )
                                    if str(item).strip()
                                }
                                failed_local_models.update(
                                    _runtime_model_identity_keys(runtime)
                                )
                                # After two failures, move to the next
                                # strongest compatible local model once. The
                                # durable continuation policy keeps the same
                                # quality floor while narrowing only the
                                # remaining packets for the new envelope.
                                if retry_attempt == _FULL_AUTO_LOCAL_FAILOVER_AFTER:
                                    try:
                                        if handle_model(
                                            local_only=True,
                                            automatic=True,
                                            exclude_model_ids=failed_local_models,
                                        ):
                                            latest_pending = pending_retry
                                            try:
                                                latest_state = runtime.store.get_workflow_session(
                                                    runtime.session_id
                                                ).get("state", {})
                                                latest_raw = latest_state.get(
                                                    "pending_semantic_turn"
                                                )
                                                if isinstance(latest_raw, Mapping):
                                                    latest_pending = dict(latest_raw)
                                            except Exception:
                                                pass
                                            try:
                                                current_envelope = runtime.model_capability_envelope()
                                                latest_pending.update(
                                                    {
                                                        "model_capability_envelope": current_envelope.to_dict(),
                                                        "capability_fingerprint": current_envelope.fingerprint,
                                                        "attempt_model": runtime.model_name,
                                                    }
                                                )
                                            except Exception:
                                                pass
                                            latest_pending.update(
                                                {
                                                    "status": "awaiting_provider",
                                                        "full_auto_retry_attempts": 0,
                                                        "full_auto_failed_local_models": sorted(
                                                            failed_local_models
                                                        ),
                                                        "full_auto_model_failover": True,
                                                        "retry_not_before": None,
                                                        "last_error": "",
                                                        "failure_kind": "",
                                                        "attempt_state": "running",
                                                    }
                                            )
                                            runtime._save_pending_semantic_turn(
                                                latest_pending
                                            )
                                            store.set_activity(
                                                ActivityStage.CHECKING,
                                                "Recovery switched to the next compatible local model",
                                                running=True,
                                            )
                                            store.append_log(
                                                "sleep.full_auto_local_failover: "
                                                f"semantic stage={semantic_stage or 'route'} "
                                                f"failed={sorted(failed_local_models)}"
                                            )
                                            start(
                                                parse_command("/resume"),
                                                summary="Recovery · resuming with the next local model",
                                            )
                                            continue
                                    except Exception as failover_error:
                                        store.append_log(
                                            "automatic local model failover failed: "
                                            f"{redact_text(str(failover_error), 800)}"
                                        )
                                retry_at = time.time() + _full_auto_retry_delay(
                                    retry_attempt
                                )
                                pending_retry.update(
                                    {
                                        "status": "awaiting_provider",
                                        "full_auto_retry_attempts": retry_attempt,
                                        "full_auto_failed_local_models": sorted(
                                            failed_local_models
                                        ),
                                        "retry_not_before": retry_at,
                                        "last_error": provider_message,
                                    }
                                )
                                runtime._save_pending_semantic_turn(pending_retry)
                                store.set_activity(
                                    ActivityStage.CHECKING,
                                    f"Local provider unavailable · recovery retry {retry_attempt} is scheduled",
                                    running=True,
                                )
                                store.append_log(
                                    f"sleep.full_auto_local_retry: semantic stage={semantic_stage or 'route'} "
                                    f"attempt={retry_attempt} retry_at={retry_at:.3f}"
                                )
                                continue
                            if goal is not None:
                                recovery_metadata = dict(
                                    goal.metadata.get("provider_recovery") or {}
                                )
                                retry_attempt = int(
                                    recovery_metadata.get("full_auto_retry_attempts")
                                    or 0
                                ) + 1
                                failed_local_models = {
                                    str(item).strip().casefold()
                                    for item in (
                                        recovery_metadata.get(
                                            "full_auto_failed_local_models"
                                        )
                                        or ()
                                    )
                                    if str(item).strip()
                                }
                                failed_local_models.update(
                                    _runtime_model_identity_keys(runtime)
                                )
                                if retry_attempt == _FULL_AUTO_LOCAL_FAILOVER_AFTER:
                                    try:
                                        if handle_model(
                                            local_only=True,
                                            automatic=True,
                                            exclude_model_ids=failed_local_models,
                                        ):
                                            recovery_metadata.update(
                                                {
                                                    "state": "switched_to_local",
                                                    "error": "",
                                                    "automatic_fallback": True,
                                                    "full_auto_retry": False,
                                                    "full_auto_retry_attempts": 0,
                                                    "full_auto_failed_local_models": sorted(
                                                        failed_local_models
                                                    ),
                                                    "full_auto_model_failover": True,
                                                }
                                            )
                                            runtime.store.update_goal_metadata(
                                                goal.id,
                                                retry_not_before=None,
                                                auto_retryable=False,
                                                provider_recovery=recovery_metadata,
                                            )
                                            store.set_activity(
                                                ActivityStage.CHECKING,
                                                "Recovery switched to the next compatible local model",
                                                running=True,
                                            )
                                            store.append_log(
                                                "sleep.full_auto_local_failover: "
                                                f"goal={goal.id} failed={sorted(failed_local_models)}"
                                            )
                                            start(
                                                runtime.resume,
                                                summary="Recovery · resuming with the next local model",
                                            )
                                            continue
                                    except Exception as failover_error:
                                        store.append_log(
                                            "automatic local model failover failed: "
                                            f"{redact_text(str(failover_error), 800)}"
                                        )
                                retry_at = time.time() + _full_auto_retry_delay(
                                    retry_attempt
                                )
                                recovery_metadata.update(
                                    {
                                        "state": "waiting",
                                        "error": provider_message,
                                        "automatic_fallback": False,
                                        "full_auto_retry": True,
                                        "full_auto_retry_attempts": retry_attempt,
                                        "full_auto_failed_local_models": sorted(
                                            failed_local_models
                                        ),
                                    }
                                )
                                runtime.store.update_goal_metadata(
                                    goal.id,
                                    retry_not_before=retry_at,
                                    provider_recovery=recovery_metadata,
                                )
                                store.set_activity(
                                    ActivityStage.CHECKING,
                                    f"Local provider unavailable · recovery retry {retry_attempt} is scheduled",
                                    running=True,
                                )
                                continue
                        if recoverable_failure and not credential_boundary:
                            if semantic_recovery:
                                pending_retry = dict(pending_semantic)
                                retry_attempt = int(
                                    pending_retry.get("execution_retry_attempts")
                                    or pending_retry.get("full_auto_retry_attempts")
                                    or 0
                                ) + 1
                                retry_at = time.time() + _full_auto_retry_delay(
                                    retry_attempt
                                )
                                pending_retry.update(
                                    {
                                        "status": "awaiting_provider",
                                        "execution_retry_attempts": retry_attempt,
                                        "retry_not_before": retry_at,
                                        "last_error": provider_message,
                                        "recovery_disposition": "retry_same_stage",
                                        "auto_resumable": True,
                                    }
                                )
                                runtime._save_pending_semantic_turn(pending_retry)
                                store.set_activity(
                                    ActivityStage.CHECKING,
                                    f"Provider unavailable · recovery retry {retry_attempt} is scheduled",
                                    running=True,
                                )
                                store.append_log(
                                    "execution.provider_retry: "
                                    f"semantic stage={semantic_stage or 'route'} "
                                    f"attempt={retry_attempt} retry_at={retry_at:.3f}"
                                )
                                continue
                            if goal is not None:
                                runtime._schedule_provider_retry(
                                    runtime.store.get_goal(goal.id),
                                    provider_message,
                                )
                                store.set_activity(
                                    ActivityStage.CHECKING,
                                    "Provider unavailable · recovery is scheduled",
                                    running=True,
                                )
                                continue
                        recovery_options = [
                            AttentionOption(
                                "retry", "Retry now", "retry", shortcut="r",
                                recommended=True, primary=True,
                                description="Continue the same saved stage without replaying accepted work.",
                            ),
                            AttentionOption(
                                "wait", "Keep saved and return later", "wait", shortcut="w",
                                description="Leave the request saved. Nothing retries automatically.",
                            ),
                        ]
                        if not local_provider:
                            recovery_options.append(
                                AttentionOption(
                                    "local",
                                    "Switch to compatible local",
                                    "local",
                                    shortcut="l",
                                )
                            )
                        recovery_options.extend(
                            (
                                AttentionOption("model", "Change model", "model", shortcut="m"),
                                AttentionOption("stop", "Stop safely", "stop", shortcut="s"),
                                AttentionOption("details", "Details", "details", shortcut="d"),
                            )
                        )
                        resolution = store.request_attention(
                            AttentionRequest(
                                id=f"recovery:{time.monotonic_ns()}",
                                kind=AttentionKind.RECOVERY,
                                title=title,
                                message=message,
                                details=(
                                    diagnostic
                                    + (
                                        "\nStructured validation: "
                                        + json.dumps(validation_error, ensure_ascii=False)
                                        if validation_error
                                        else ""
                                    )
                                ),
                                options=tuple(recovery_options),
                                default_key="retry",
                                cancel_key="wait",
                                auto_resolve_safe=False,
                            )
                        )
                        if resolution.value == "retry" and retry_action is not None:
                            start(retry_action, summary="Retrying the saved step")
                        elif resolution.value in {"model", "local"}:
                            local_only = resolution.value == "local"
                            if resolution.value == "local":
                                store.append_transcript(
                                    "assistant",
                                    "Choose a compatible local model. The saved cloud model remains in session recovery history.",
                                )
                            if semantic_recovery:
                                def change_model_and_resume(
                                    only_local: bool = local_only,
                                ) -> None:
                                    if handle_model(local_only=only_local):
                                        runtime.resume()

                                start(
                                    change_model_and_resume,
                                    summary="Changing model and resuming the saved stage",
                                )
                            else:
                                start(
                                    lambda only_local=local_only: handle_model(
                                        local_only=only_local
                                    ),
                                    summary="Checking available models",
                                )
                        elif resolution.value == "wait":
                            goal = runtime.active_goal()
                            if goal is not None and not semantic_recovery:
                                stored_retry = goal.metadata.get("retry_not_before")
                                try:
                                    retry_not_before = max(
                                        time.time() + 300,
                                        float(stored_retry),
                                    )
                                except (TypeError, ValueError):
                                    retry_not_before = time.time() + 300
                                runtime.store.update_goal_metadata(
                                    goal.id,
                                    retry_not_before=retry_not_before,
                                    provider_recovery={
                                        "state": "waiting",
                                        "automatic_fallback": False,
                                    },
                                )
                            store.set_activity(
                                ActivityStage.PAUSED,
                                "Saved · use /resume when you want to retry",
                                running=False,
                            )
                        elif resolution.value == "stop":
                            try:
                                if semantic_recovery:
                                    runtime.cancel("CANCEL")
                                else:
                                    runtime.checkpoint_interrupt()
                            except Exception as stop_error:
                                store.append_log(f"safe stop: {stop_error}")
                        elif resolution.value == "details":
                            store.set_mode(ExperienceMode.ADVANCED)
                        continue
                    if work_results and work_results.pop(0) is False:
                        stop.set()
                        store.mark_exit()
                        break
                    if pending_controls:
                        control = pending_controls.pop(0)
                        if control.kind is InternalActionKind.MODEL and not control.args.get("model") and not control.args.get("effort"):
                            start(handle_model, summary="Checking available models")
                        elif control.kind is InternalActionKind.PERMISSIONS and not control.args.get("level"):
                            handle_permissions()
                        else:
                            start(control, summary="Applying the queued session change")
                        continue
                    if pending_session_switch:
                        target_session = pending_session_switch.pop(0)
                        try:
                            switch_session(target_session)
                        except Exception as exc:
                            store.append_transcript(
                                "assistant",
                                f"Session recovery could not continue: {redact_text(exc, 800)}",
                            )
                        continue
                    if deferred_observers:
                        observer = deferred_observers.pop(0)
                        store.append_transcript(
                            "assistant",
                            "The worker reached a checkpoint; opening the requested details now.",
                        )
                        start(observer, summary="Loading requested details")
                        continue

                if active_work is not None:
                    snapshot = store.snapshot()
                    last_signal = snapshot.activity.last_signal_at
                    quiet = (
                        0.0
                        if last_signal is None
                        else time.monotonic() - last_signal
                    )
                    if quiet >= next_slow_notice and snapshot.attention is None:
                        next_slow_notice = max(next_slow_notice * 2.0, quiet + 60.0)
                        model_activity = snapshot.resources.model_activity
                        waiting_on = (
                            "A model call is still open."
                            if model_activity in {"calling model", "thinking", "streaming"}
                            else f"The worker is still active ({model_activity})."
                        )
                        store.set_activity(
                            ActivityStage.CHECKING,
                            f"{waiting_on} Work is still active; Ctrl+C or /pause requests a safe checkpoint.",
                            running=True,
                        )
                        store.append_log(
                            f"watchdog: {quiet:.0f}s without a runtime event; worker remains active"
                        )

                if active_work is None:
                    # A worker can be restored after a process restart while
                    # its in-memory approval request is gone. Rehydrate the
                    # exact saved action instead of showing a generic Working
                    # screen with no way to continue.
                    try:
                        restored_goal = runtime.active_goal()
                        restored_pending = (
                            dict(restored_goal.metadata.get("pending_tool_approval") or {})
                            if restored_goal is not None
                            else {}
                        )
                    except Exception:
                        restored_goal, restored_pending = None, {}
                    if (
                        restored_pending.get("action_fingerprint")
                        and not restored_pending.get("decision")
                        and store.active_attention() is None
                    ):
                        store.set_activity(
                            ActivityStage.PAUSED,
                            f"Approval required · {str(restored_pending.get('tool') or 'action').replace('_', ' ')}",
                            running=False,
                        )
                        resolution = store.request_attention(
                            _tool_approval_attention(restored_pending)
                        )
                        if runtime.resolve_tool_approval(
                            str(restored_pending.get("action_fingerprint")),
                            resolution.value,
                        ):
                            start(
                                parse_command("/resume"),
                                summary=(
                                    "Approved · resuming the saved action"
                                    if resolution.value in {"allow_once", "allow_session"}
                                    else "Denied · recording the saved boundary"
                                ),
                            )
                        continue
                    local_web = getattr(runtime, "local_web_server", None)
                    take_execution_request = getattr(
                        local_web,
                        "take_execution_request",
                        None,
                    )
                    web_execution_requested = bool(
                        callable(take_execution_request) and take_execution_request()
                    )
                    approved_goal = runtime.active_goal()
                    automatic_ultra_replan = bool(
                        approved_goal is not None
                        and approved_goal.status is GoalStatus.PAUSED
                        and bool(approved_goal.metadata.get("auto_retryable"))
                        and str(approved_goal.metadata.get("resume_action") or "")
                        == "ultra_replan"
                    )
                    if automatic_ultra_replan:
                        repair_fingerprint = str(
                            approved_goal.metadata.get("automatic_replan_fingerprint")
                            or approved_goal.id
                        )
                        runtime.store.update_goal_metadata(
                            approved_goal.id,
                            auto_retryable=False,
                            automatic_replan_started_for=repair_fingerprint,
                        )
                        store.append_transcript(
                            "assistant",
                            "Candidate-code evidence was found. Rebuilding the failed branch automatically from the saved checkpoint.",
                        )
                        start(
                            parse_command("/resume"),
                            summary="Repairing the failed candidate branch",
                        )
                        continue
                    if approved_goal is not None and approved_goal.status is not GoalStatus.RUNNING:
                        # A goal that reached a durable user boundary may be
                        # resumed later by Full Auto.  It must be eligible for
                        # the next recovery pass; keeping the one-shot guard
                        # forever would strand a successfully approved retry.
                        continued_running_goals.discard(approved_goal.id)
                    recover_running_goal = bool(
                        approved_goal is not None
                        and approved_goal.status is GoalStatus.RUNNING
                        and approved_goal.active_plan_revision is not None
                        and approved_goal.id not in continued_running_goals
                    )
                    if web_execution_requested or recover_running_goal:
                        if approved_goal is not None and approved_goal.status is GoalStatus.RUNNING:
                            clear_pending_plan_attention(origin="web")
                            continued_running_goals.add(approved_goal.id)
                            console.set_workflow_phase(runtime.interaction_mode.value)
                            console.set_runtime_snapshot(
                                runtime.workflow_runtime_snapshot()
                            )
                            store.append_transcript(
                                "assistant",
                                (
                                    "Plan approval received from Plan Studio. Starting the first ready task now."
                                    if web_execution_requested
                                    else "Recovered approved work. Continuing the first ready task automatically."
                                ),
                            )
                            start(
                                lambda: _run_auto(runtime, console),
                                summary="Approval received · starting work",
                            )
                            store.set_activity(
                                ActivityStage.BUILDING,
                                "Starting the first ready task",
                                running=True,
                            )
                            continue
                    if str(getattr(runtime, "sleep_mode_policy", lambda: "off")()).casefold() == "full":
                        try:
                            auto_resolve_boundary = getattr(
                                runtime, "auto_resolve_full_auto_boundary", None
                            )
                            candidate = (
                                auto_resolve_boundary()
                                if callable(auto_resolve_boundary)
                                else ()
                            )
                            resolved_boundaries = (
                                tuple(str(item) for item in candidate)
                                if isinstance(candidate, (tuple, list, set))
                                else ()
                            )
                        except Exception as exc:
                            store.append_log(
                                f"Full Auto boundary check: {redact_text(str(exc), 600)}"
                            )
                            resolved_boundaries = ()
                        if resolved_boundaries:
                            # Re-enter the loop so the normal approved-goal
                            # recovery path starts the first ready task once,
                            # including a tool approval restored after restart.
                            continue
                        try:
                            pending_retry_state = runtime.store.get_workflow_session(
                                runtime.session_id
                            ).get("state", {})
                            pending_retry_raw = pending_retry_state.get(
                                "pending_semantic_turn"
                            )
                            pending_retry = (
                                dict(pending_retry_raw)
                                if isinstance(pending_retry_raw, Mapping)
                                else {}
                            )
                        except Exception:
                            pending_retry = {}
                        if (
                            str(pending_retry.get("status") or "").casefold()
                            == "awaiting_provider"
                            and automatic_recovery_allowed()
                        ):
                            retry_raw = pending_retry.get("retry_not_before")
                            try:
                                retry_ready = (
                                    retry_raw is None
                                    or float(retry_raw) <= time.time()
                                )
                            except (TypeError, ValueError):
                                retry_ready = True
                            if retry_ready:
                                start(
                                    parse_command("/resume"),
                                    summary="Full Auto · retrying the saved provider checkpoint",
                                )
                                continue
                        if (
                            str(pending_retry.get("status") or "").casefold()
                            == "needs_evidence"
                            and runtime.prepare_automatic_semantic_retry()
                        ):
                            store.append_transcript(
                                "assistant",
                                "Full access is retrying the saved Action with its missing-evidence receipt; completed tool evidence will not be replayed.",
                            )
                            start(
                                parse_command("/resume"),
                                summary="Full access · retrying missing deliverables",
                            )
                            continue
                    # Provider recovery belongs to Execution itself. Full Auto
                    # may resolve ordinary approval boundaries, but a saved
                    # provider/contract checkpoint resumes after backoff in
                    # every Execution mode.
                    try:
                        execution_retry_state = runtime.store.get_workflow_session(
                            runtime.session_id
                        ).get("state", {})
                        execution_retry_raw = execution_retry_state.get(
                            "pending_semantic_turn"
                        )
                        execution_retry = (
                            dict(execution_retry_raw)
                            if isinstance(execution_retry_raw, Mapping)
                            else {}
                        )
                    except Exception:
                        execution_retry = {}
                    if (
                        str(execution_retry.get("status") or "").casefold()
                        == "awaiting_provider"
                        and not automatic_recovery_allowed()
                    ):
                        park_exhausted_recovery()
                    semantic_auto_recovery = bool(
                        str(execution_retry.get("status") or "").casefold()
                        == "awaiting_provider"
                        and automatic_recovery_allowed()
                        and (
                            execution_retry.get("auto_resumable")
                            or int(execution_retry.get("execution_retry_attempts") or 0) > 0
                            or int(execution_retry.get("full_auto_retry_attempts") or 0) > 0
                        )
                    )
                    if semantic_auto_recovery:
                        retry_raw = execution_retry.get("retry_not_before")
                        try:
                            semantic_retry_ready = (
                                retry_raw is None or float(retry_raw) <= time.time()
                            )
                        except (TypeError, ValueError):
                            semantic_retry_ready = True
                        if semantic_retry_ready:
                            start(
                                parse_command("/resume"),
                                summary="Recovery · resuming the saved provider checkpoint",
                            )
                            continue
                    waiting_goal = runtime.active_goal()
                    waiting_until = (
                        waiting_goal.metadata.get("retry_not_before")
                        if waiting_goal is not None
                        else None
                    )
                    recovery_state = (
                        dict(waiting_goal.metadata.get("provider_recovery", {})).get("state")
                        if waiting_goal is not None
                        and isinstance(waiting_goal.metadata.get("provider_recovery"), Mapping)
                        else ""
                    )
                    recovery_metadata = (
                        dict(waiting_goal.metadata.get("provider_recovery") or {})
                        if waiting_goal is not None
                        and isinstance(waiting_goal.metadata.get("provider_recovery"), Mapping)
                        else {}
                    )
                    harness_recovery_metadata = (
                        dict(waiting_goal.metadata.get("harness_recovery") or {})
                        if waiting_goal is not None
                        and isinstance(waiting_goal.metadata.get("harness_recovery"), Mapping)
                        else {}
                    )
                    automatic_goal_recovery = bool(
                        waiting_goal is not None
                        and waiting_goal.status in {
                            GoalStatus.BLOCKED,
                            GoalStatus.DISCOVERING,
                            GoalStatus.REVISING,
                            GoalStatus.RUNNING,
                            GoalStatus.RECOVERING,
                            GoalStatus.PAUSED,
                        }
                        and waiting_goal.metadata.get("auto_retryable")
                        and automatic_recovery_allowed()
                        and not str(
                            waiting_goal.metadata.get("waiting_question") or ""
                        ).strip()
                    )
                    try:
                        automatic_retry_ready = bool(
                            automatic_goal_recovery
                            and (
                                waiting_until is None
                                or float(waiting_until) <= time.time()
                            )
                        )
                    except (TypeError, ValueError):
                        automatic_retry_ready = automatic_goal_recovery
                    if automatic_retry_ready and waiting_goal is not None:
                        disposition = str(
                            recovery_metadata.get("recovery_disposition")
                            or harness_recovery_metadata.get("recovery_disposition")
                            or "retry_same_stage"
                        ).casefold()
                        recovery_attempt = int(
                            recovery_metadata.get("attempts")
                            or harness_recovery_metadata.get("attempt")
                            or waiting_goal.metadata.get("consecutive_retries")
                            or 0
                        )
                        failover_marker = int(
                            recovery_metadata.get("model_failover_attempted_at")
                            or harness_recovery_metadata.get(
                                "model_failover_attempted_at"
                            )
                            or 0
                        )
                        if (
                            disposition == "model_failover"
                            and failover_marker < recovery_attempt
                        ):
                            failed_models = {
                                str(item).strip().casefold()
                                for item in (
                                    recovery_metadata.get("failed_models", ())
                                    or harness_recovery_metadata.get("failed_models", ())
                                )
                                if str(item).strip()
                            }
                            failed_models.update(_runtime_model_identity_keys(runtime))
                            if recovery_metadata:
                                recovery_metadata["model_failover_attempted_at"] = recovery_attempt
                                runtime.store.update_goal_metadata(
                                    waiting_goal.id,
                                    provider_recovery=recovery_metadata,
                                )
                            else:
                                harness_recovery_metadata[
                                    "model_failover_attempted_at"
                                ] = recovery_attempt
                                runtime.store.update_goal_metadata(
                                    waiting_goal.id,
                                    harness_recovery=harness_recovery_metadata,
                                )
                            try:
                                recovering_in_cloud = (
                                    str(
                                        getattr(runtime, "execution_class", "local")
                                    ).casefold()
                                    == "cloud"
                                )
                                if handle_model(
                                    local_only=not recovering_in_cloud,
                                    cloud_only=recovering_in_cloud,
                                    automatic=True,
                                    exclude_model_ids=failed_models,
                                ):
                                    store.set_activity(
                                        ActivityStage.CHECKING,
                                        "Recovery switched to the next compatible model",
                                        running=True,
                                    )
                            except Exception as failover_error:
                                store.append_log(
                                    "automatic Execution model failover failed: "
                                    f"{redact_text(str(failover_error), 800)}"
                                )
                        if waiting_goal.status is GoalStatus.RUNNING:
                            continued_running_goals.discard(waiting_goal.id)
                            start(
                                lambda: _run_auto(runtime, console),
                                summary="Recovery · continuing the saved execution checkpoint",
                            )
                        else:
                            start(
                                runtime.resume,
                                summary="Recovery · continuing the saved workflow stage",
                            )
                        continue
                    # ``start_goal`` catches planning ProviderUnavailableError
                    # internally and leaves a paused goal instead of raising to
                    # the worker.  Without this branch Full Auto only handled
                    # failures that escaped through ``work_errors`` (semantic
                    # intake/execution), so a cloud limit during initial
                    # planning stranded the unattended run at a retry card.
                    planning_cloud_failure = (
                        waiting_goal is not None
                        and waiting_goal.status
                        in {GoalStatus.PAUSED, GoalStatus.RECOVERING}
                        and waiting_goal.active_plan_revision is None
                        and str(getattr(runtime, "execution_class", "local")).casefold() == "cloud"
                        and recovery_state in {"paused", "recovering", "waiting"}
                        and bool(recovery_metadata.get("error"))
                        and not bool(recovery_metadata.get("automatic_fallback_attempted"))
                    )
                    if (
                        planning_cloud_failure
                        and automatic_recovery_allowed()
                        and str(getattr(runtime, "sleep_mode_policy", lambda: "off")()).casefold() == "full"
                    ):
                        recovery_metadata["automatic_fallback_attempted"] = True
                        try:
                            runtime.store.update_goal_metadata(
                                waiting_goal.id,
                                provider_recovery=recovery_metadata,
                            )
                            failed_cloud_models = {
                                *(
                                    str(item).strip().casefold()
                                    for item in recovery_metadata.get("failed_models", ())
                                    if str(item).strip()
                                ),
                                *_runtime_model_identity_keys(runtime),
                            }
                            if handle_model(
                                cloud_only=True,
                                automatic=True,
                                exclude_model_ids=failed_cloud_models,
                            ):
                                start(
                                    runtime.resume,
                                    summary="Cloud planning recovery · continuing with a compatible cloud model",
                                )
                                continue
                        except Exception as fallback_error:
                            store.append_log(
                                f"automatic planning cloud failover failed: {redact_text(str(fallback_error), 800)}"
                            )
                    planning_local_failure = (
                        waiting_goal is not None
                        and waiting_goal.status is GoalStatus.PAUSED
                        and waiting_goal.active_plan_revision is None
                        and str(getattr(runtime, "execution_class", "local")).casefold()
                        != "cloud"
                        and recovery_state == "paused"
                        and bool(recovery_metadata.get("error"))
                    )
                    if (
                        planning_local_failure
                        and automatic_recovery_allowed()
                        and str(
                            getattr(runtime, "sleep_mode_policy", lambda: "off")()
                        ).casefold()
                        == "full"
                    ):
                        retry_attempt = int(
                            recovery_metadata.get("full_auto_retry_attempts") or 0
                        ) + 1
                        failed_local_models = {
                            str(item).strip().casefold()
                            for item in (
                                recovery_metadata.get(
                                    "full_auto_failed_local_models"
                                )
                                or ()
                            )
                            if str(item).strip()
                        }
                        failed_local_models.update(_runtime_model_identity_keys(runtime))
                        if retry_attempt == _FULL_AUTO_LOCAL_FAILOVER_AFTER:
                            try:
                                if handle_model(
                                    local_only=True,
                                    automatic=True,
                                    exclude_model_ids=failed_local_models,
                                ):
                                    recovery_metadata.update(
                                        {
                                            "state": "switched_to_local",
                                            "error": "",
                                            "automatic_fallback": True,
                                            "full_auto_retry": False,
                                            "full_auto_retry_attempts": 0,
                                            "full_auto_failed_local_models": sorted(
                                                failed_local_models
                                            ),
                                            "full_auto_model_failover": True,
                                        }
                                    )
                                    runtime.store.update_goal_metadata(
                                        waiting_goal.id,
                                        retry_not_before=None,
                                        auto_retryable=False,
                                        provider_recovery=recovery_metadata,
                                    )
                                    store.set_activity(
                                        ActivityStage.PAUSED,
                                        "Full Auto switched to the next compatible local model",
                                        running=False,
                                    )
                                    store.append_log(
                                        "sleep.full_auto_local_failover: "
                                        f"planning goal={waiting_goal.id} "
                                        f"failed={sorted(failed_local_models)}"
                                    )
                                    start(
                                        runtime.resume,
                                        summary="Full Auto · resuming with the next local model",
                                    )
                                    continue
                            except Exception as failover_error:
                                store.append_log(
                                    "automatic planning local model failover failed: "
                                    f"{redact_text(str(failover_error), 800)}"
                                )
                        retry_at = time.time() + _full_auto_retry_delay(retry_attempt)
                        recovery_metadata.update(
                            {
                                "state": "waiting",
                                "automatic_fallback": False,
                                "full_auto_retry": True,
                                "full_auto_retry_attempts": retry_attempt,
                                "full_auto_failed_local_models": sorted(
                                    failed_local_models
                                ),
                            }
                        )
                        runtime.store.update_goal_metadata(
                            waiting_goal.id,
                            retry_not_before=retry_at,
                            provider_recovery=recovery_metadata,
                        )
                        store.set_activity(
                            ActivityStage.PAUSED,
                            f"Local provider unavailable · Full Auto retry {retry_attempt} is scheduled",
                            running=False,
                        )
                        continue
                    if (
                        waiting_goal is not None
                        and waiting_goal.status is GoalStatus.PAUSED
                        and recovery_state == "waiting"
                        and waiting_until is not None
                        and float(waiting_until) <= time.time()
                    ):
                        start(
                            parse_command("/resume"),
                            summary="Retry window reached · resuming saved checkpoint",
                        )
                        continue

                    # Durable pauses can be restored after a process restart
                    # without a worker result in memory.  Surface the saved
                    # question/reason once and make the recovery action
                    # explicit; never render this as Idle.
                    if (
                        waiting_goal is not None
                        and waiting_goal.status is GoalStatus.PAUSED
                        and str(waiting_goal.metadata.get("waiting_question") or "").strip()
                    ):
                        boundary_key = f"{waiting_goal.id}:{waiting_goal.updated_at.isoformat()}"
                        if boundary_key not in shown_boundaries:
                            shown_boundaries.add(boundary_key)
                            reason = str(waiting_goal.metadata.get("waiting_question") or waiting_goal.metadata.get("retry_reason") or "The saved workflow is paused.")
                            provider_recovery = dict(
                                waiting_goal.metadata.get("provider_recovery") or {}
                            )
                            cloud_provider_boundary = bool(
                                str(getattr(runtime, "execution_class", "local")).casefold()
                                == "cloud"
                                and provider_recovery.get("error")
                            )
                            local_continuation_ready = False
                            if cloud_provider_boundary:
                                try:
                                    eligibility = runtime.local_continuation_eligibility()
                                    local_continuation_ready = bool(
                                        isinstance(eligibility, Mapping)
                                        and eligibility.get("eligible")
                                    )
                                except Exception:
                                    local_continuation_ready = False
                            verification_retry_state = dict(
                                waiting_goal.metadata.get("verification_retry_state")
                                or {}
                            )
                            verification_retry_exhausted = bool(
                                verification_retry_state.get("exhausted")
                            )
                            inspection_summary, inspection_details = (
                                _recovery_boundary_inspection(waiting_goal, reason)
                            )
                            recovery_options = []
                            if not verification_retry_exhausted:
                                recovery_options.append(
                                    AttentionOption(
                                        "retry",
                                        "Retry saved checkpoint",
                                        "retry",
                                        shortcut="r",
                                        recommended=not cloud_provider_boundary,
                                        primary=not cloud_provider_boundary,
                                        description=(
                                            "Rerun unfinished verification only; accepted work is preserved."
                                        ),
                                    )
                                )
                            else:
                                recovery_options.append(
                                    AttentionOption(
                                        "model",
                                        "Change model and continue",
                                        "model",
                                        shortcut="m",
                                        recommended=True,
                                        primary=True,
                                        description=(
                                            "Use a materially different model before one fresh bounded attempt."
                                        ),
                                    )
                                )
                            if local_continuation_ready:
                                recovery_options.append(
                                    AttentionOption(
                                        "local",
                                        "Continue with strongest local model",
                                        "local",
                                        shortcut="l",
                                        recommended=True,
                                        primary=True,
                                    )
                                )
                            recovery_options.extend(
                                (
                                    AttentionOption(
                                        "inspect",
                                        "Inspect why it stopped",
                                        "inspect",
                                        shortcut="i",
                                        description=(
                                            "Read the saved evidence only; this keeps the workflow paused."
                                        ),
                                    ),
                                    AttentionOption(
                                        "live",
                                        "Open Live website",
                                        "live",
                                        shortcut="w",
                                    ),
                                    AttentionOption(
                                        "stop",
                                        "Keep paused",
                                        "stop",
                                        shortcut="s",
                                        description=(
                                            "Leave the checkpoint saved without cancelling the goal."
                                        ),
                                    ),
                                )
                            )
                            store.set_activity(ActivityStage.PAUSED, f"Paused — {reason}", running=False)
                            resolution = store.request_attention(
                                AttentionRequest(
                                    id=f"boundary:{time.monotonic_ns()}",
                                    kind=AttentionKind.RECOVERY,
                                    title="Workflow paused",
                                    message=reason,
                                    details=inspection_details,
                                    options=tuple(recovery_options),
                                    default_key=(
                                        "model"
                                        if verification_retry_exhausted
                                        else "retry"
                                    ),
                                    cancel_key="stop",
                                )
                            )
                            if resolution.value == "retry":
                                start(runtime.resume, summary="Resuming saved checkpoint")
                            elif resolution.value == "model":
                                if handle_model():
                                    runtime.store.update_goal_metadata(
                                        waiting_goal.id,
                                        verification_retry_state={
                                            **verification_retry_state,
                                            "attempts": 0,
                                            "exhausted": False,
                                            "last_outcome": "model_changed",
                                            "model": runtime.model_name,
                                        },
                                        resume_action="retry_verification",
                                    )
                                    start(
                                        runtime.resume,
                                        summary="Model changed آ· resuming saved verification",
                                    )
                            elif resolution.value == "local":
                                if handle_model(local_only=True, automatic=True):
                                    start(
                                        runtime.resume,
                                        summary="Cloud checkpoint saved · continuing with the strongest local model",
                                    )
                            elif resolution.value == "inspect":
                                store.append_transcript(
                                    "assistant",
                                    f"Checkpoint inspection: {inspection_summary}",
                                )
                                store.set_mode(ExperienceMode.ADVANCED)
                                store.set_activity(
                                    ActivityStage.PAUSED,
                                    "Paused · checkpoint inspected · no worker is running",
                                    running=False,
                                )
                                # Inspect is observational. Keep the durable
                                # boundary actionable instead of consuming its
                                # one-shot presentation key and stranding the
                                # user at an empty paused screen.
                                shown_boundaries.discard(boundary_key)
                            elif resolution.value == "live":
                                _open_local_web_view(runtime, console, "live")
                                shown_boundaries.discard(boundary_key)
                            elif resolution.value == "stop":
                                store.set_activity(
                                    ActivityStage.PAUSED,
                                    "Paused at the saved checkpoint · use /resume when ready",
                                    running=False,
                                )
                                store.append_transcript(
                                    "assistant",
                                    "The checkpoint remains paused. The goal was not cancelled and no work is running.",
                                )
                            continue
                    session = question_session(runtime)
                    if session is not None and session.current is not None:
                        question = session.current
                        key = f"{session.source}:{question.get('id')}"
                        if key not in shown_questions:
                            shown_questions.add(key)
                            store.set_activity(ActivityStage.PAUSED, "One choice is needed", running=False)
                            resolution = store.request_attention(
                                _question_attention(question, source=session.source)
                            )
                            answer = resolution.text if resolution.key == "custom" else resolution.value
                            question_id = str(question.get("id", ""))

                            def apply_answer(
                                session_view: Any = session,
                                selected_question_id: str = question_id,
                                selected_answer: str = answer or "1",
                                presentation_key: str = key,
                            ) -> None:
                                try:
                                    answer_question(
                                        runtime,
                                        session_view,
                                        selected_question_id,
                                        selected_answer,
                                    )
                                    _show_runtime_state(runtime, console, force=True)
                                except BaseException:
                                    # If persistence failed before routing, the
                                    # durable question remains pending and must
                                    # be allowed to render again. If routing
                                    # succeeded, question_session() is empty and
                                    # recovery resumes the saved goal instead.
                                    shown_questions.discard(presentation_key)
                                    raise

                            start(apply_answer, summary="Applying your choice")
                            continue
                        continue

                    goal = runtime.active_goal()
                    goal_id = str(getattr(goal, "id", ""))
                    if pending_plan_attention_id and (
                        goal is None
                        or goal.status != GoalStatus.AWAITING_PLAN_APPROVAL
                    ):
                        clear_pending_plan_attention(origin="state_change")
                    if goal is not None and goal.status == GoalStatus.AWAITING_PLAN_APPROVAL:
                        view = runtime.dashboard()
                        plan_key = f"{goal_id}:r{view.plan_revision}"
                        if (
                            pending_plan_attention_id
                            and pending_plan_key
                            and pending_plan_key != plan_key
                        ):
                            clear_pending_plan_attention(origin="plan_revision_changed")
                        if pending_plan_attention_id:
                            resolution = store.take_attention_result(
                                pending_plan_attention_id
                            )
                            if resolution is not None:
                                resolved_request = pending_plan_attention_id
                                pending_plan_attention_id = ""
                                pending_plan_key = ""
                                if resolution.value == "start":
                                    start(
                                        internal_action(
                                            InternalActionKind.APPROVE,
                                            revision=view.plan_revision,
                                        ),
                                        summary=(
                                            f"Approving plan r{view.plan_revision} "
                                            "and starting work"
                                        ),
                                    )
                                elif resolution.value == "open":
                                    try:
                                        document = runtime.plan_document()
                                    except Exception as exc:
                                        document = (
                                            "The saved plan could not be opened here.\n\n"
                                            f"{redact_text(exc, 800)}"
                                        )
                                    app.open_details(
                                        f"Plan r{view.plan_revision}",
                                        document,
                                        kind="plan",
                                    )
                                    reviewed_plans.discard(plan_key)
                                elif resolution.value == "web":
                                    store.append_transcript(
                                        "assistant",
                                        (
                                            f"Opening Plan r{view.plan_revision} in Plan Studio. "
                                            "You can approve the same saved revision there or return to this terminal card."
                                        ),
                                        event_key=f"plan-web:{plan_key}:{resolved_request}",
                                    )
                                    _open_local_web_view(runtime, console, "plan")
                                    reviewed_plans.discard(plan_key)
                                else:
                                    store.set_activity(
                                        ActivityStage.PAUSED,
                                        f"Plan r{view.plan_revision} remains paused",
                                        running=False,
                                    )
                                continue
                        elif plan_key not in reviewed_plans:
                            reviewed_plans.add(plan_key)
                            request = _plan_attention(
                                view,
                                plan_review_reasons(view),
                                plan_only=False,
                            )
                            pending_plan_attention_id = request.id
                            pending_plan_key = plan_key
                            store.set_activity(
                                ActivityStage.PAUSED,
                                f"Plan r{view.plan_revision} needs your approval",
                                running=False,
                            )
                            store.present_attention(request)

                    goal_completed = (
                        goal is not None
                        and str(goal.status.value) == "completed"
                    )
                    # Internal browser verification intentionally runs headless
                    # to avoid a tab storm.  The terminal controller promotes
                    # the first stable managed preview to one visible browser
                    # tab, then persists the handoff receipt across restarts.
                    if _auto_open_browser_enabled() and goal is not None and not bool(
                        goal.metadata.get("preview_browser_opened_at")
                    ) and time.monotonic() - last_preview_probe >= 1.0:
                        last_preview_probe = time.monotonic()
                        preview_url = managed_preview_url()
                        if preview_url:
                            open_managed_preview(preview_url)
                            try:
                                runtime.store.update_goal_metadata(
                                    goal.id,
                                    preview_browser_opened_at=time.time(),
                                    preview_browser_url=preview_url,
                                )
                            except StateStoreError:
                                pass
                    if pending_completion_attention_id and (
                        not goal_completed
                        or goal_id != pending_completion_goal_id
                    ):
                        clear_pending_completion_attention(origin="state_change")
                    if goal_completed and pending_completion_attention_id:
                        resolution = store.take_attention_result(
                            pending_completion_attention_id
                        )
                        if resolution is not None:
                            pending_completion_attention_id = ""
                            pending_completion_goal_id = ""
                            if resolution.value == "explorer":
                                open_live_observer(
                                    internal_action(InternalActionKind.EXPLORER)
                                )
                            elif resolution.value == "preview":
                                open_managed_preview(managed_preview_url())
                            elif resolution.value == "changes":
                                open_live_observer(
                                    internal_action(InternalActionKind.DIFF, target=None)
                                )
                            if resolution.value != "dismiss":
                                view = runtime.dashboard()
                                request = _completion_attention(
                                    view,
                                    preview_available=bool(managed_preview_url()),
                                )
                                pending_completion_attention_id = request.id
                                pending_completion_goal_id = goal_id
                                store.present_attention(request)
                            continue

                    if goal_completed and goal_id not in completed_goals:
                        completed_goals.add(goal_id)
                        if _auto_open_browser_enabled() and not bool(goal.metadata.get("completion_browser_handoff_opened_at")):
                            _open_local_web_view(runtime, console, "live")
                            try:
                                runtime.store.update_goal_metadata(
                                    goal_id,
                                    completion_browser_handoff_opened_at=time.time(),
                                )
                            except StateStoreError:
                                pass
                        view = runtime.dashboard()
                        completed = sum(task.status in {"done", "skipped"} for task in view.tasks)
                        actual_files = tuple(dict.fromkeys(
                            str(path)
                            for change_set in tuple(getattr(goal, "metadata", {}).get("goal_change_sets", ()) or ())
                            if isinstance(change_set, Mapping)
                            for path in tuple(change_set.get("changed_files", ()) or ())
                            if str(path).strip()
                        ))
                        verified = tuple(
                            item.summary
                            for item in runtime.store.list_evidence(goal_id)
                            if getattr(item, "verified", False)
                        )
                        files_receipt = (
                            " Changed files: " + ", ".join(actual_files[:8]) + ("…" if len(actual_files) > 8 else "") + "."
                            if actual_files
                            else " No workspace file changes were recorded."
                        )
                        verification_receipt = (
                            " Verification: " + " | ".join(" ".join(item.split())[:180] for item in verified[-3:]) + "."
                            if verified
                            else " Verification: no verified evidence receipt was recorded."
                        )
                        store.set_activity(ActivityStage.DONE, "Done", completed=completed, total=len(view.tasks), running=False)
                        store.append_transcript(
                            "assistant",
                            (
                                f"Done. {completed}/{len(view.tasks)} planned steps completed. "
                                 + files_receipt
                                 + verification_receipt
                                + " Choose a result action below."
                            ),
                        )
                        request = _completion_attention(
                            view,
                            preview_available=bool(managed_preview_url()),
                        )
                        pending_completion_attention_id = request.id
                        pending_completion_goal_id = goal_id
                        store.present_attention(request)

                    if sync_durable_queue():
                        continue

                try:
                    item = inbox.get(timeout=0.1)
                except Empty:
                    continue
                if item.kind == "api_key":
                    try:
                        variable = save_provider_api_key(
                            APP_ROOT / ".env",
                            item.target,
                            item.text,
                        )
                    except ValueError as exc:
                        store.set_activity(
                            ActivityStage.PROBLEM,
                            "The provider credential was not saved",
                            running=False,
                        )
                        store.append_transcript(
                            "assistant",
                            f"Could not save the API key: {exc}",
                        )
                    else:
                        store.set_activity(
                            (
                                ActivityStage.CHECKING
                                if active_work is not None
                                else ActivityStage.IDLE
                            ),
                            "Provider credential saved",
                            running=active_work is not None,
                        )
                        store.append_transcript(
                            "assistant",
                            (
                                f"{item.target} credential saved as {variable}. "
                                "Use Runtime / Model in Settings at the next checkpoint to reconnect it. "
                                "The key was not added to chat history."
                            ),
                            event_key=f"api-key:{item.target}:{time.monotonic_ns()}",
                        )
                    continue
                text = item.text.strip()
                if item.kind == "command" and text:
                    app.acknowledge_command(text, completed=False)
                if item.kind == "plan_save" and text:
                    if active_work is None:
                        clear_pending_plan_attention(origin="plan_edit")
                        app.close_overlay()
                        start(
                            lambda value=item.text: runtime.replace_plan_document(value),
                            summary="Saving the edited plan as a new revision",
                        )
                    else:
                        store.append_transcript(
                            "assistant",
                            "The edited plan is still in the editor; wait for the current action to reach a checkpoint before saving.",
                        )
                    continue
                if not text:
                    if item.kind == "actions":
                        if active_work is None:
                            handle_actions()
                    elif item.kind == "overlay_refresh" and app.overlay_kind == "swarm":
                        run = _current_ultra_run(runtime)
                        if run is not None:
                            cached_swarm_snapshot = _swarm_inspector_snapshot(runtime, run)
                            store.update_swarm_summary(cached_swarm_snapshot)
                            app.update_swarm(cached_swarm_snapshot)
                    elif item.kind == "model":
                        if active_work is None:
                            start(handle_model, summary="Checking available models")
                        else:
                            pending_controls[:] = [
                                internal_action(
                                    InternalActionKind.MODEL,
                                    model=None,
                                    effort=None,
                                )
                            ]
                            interrupt()
                            store.append_transcript(
                                "assistant",
                                "Model selection is queued for the next saved checkpoint.",
                            )
                    elif item.kind == "permissions":
                        if active_work is None:
                            handle_permissions()
                        else:
                            pending_controls[:] = [
                                internal_action(
                                    InternalActionKind.PERMISSIONS,
                                    level=None,
                                )
                            ]
                            interrupt()
                            store.append_transcript(
                                "assistant",
                                "Permission selection is queued for the next saved checkpoint.",
                            )
                    elif item.kind == "mode":
                        lock = runtime.workflow_mode_lock()
                        if active_work is None and not lock.locked:
                            handle_workflow_mode()
                        else:
                            store.append_transcript(
                                "assistant",
                                lock.reason
                                or "Mode is locked until this workflow completes or is cancelled.",
                            )
                    elif item.kind == "sleep_toggle":
                        console.toggle_sleep_mode()
                    elif item.kind == "diff":
                        start(internal_action(InternalActionKind.DIFF, target=None))
                    elif item.kind == "explorer":
                        start(internal_action(InternalActionKind.EXPLORER))
                    elif item.kind == "agents":
                        start(
                            internal_action(
                                InternalActionKind.AGENTS,
                                target=None,
                                all=True,
                            )
                        )
                    continue
                if item.kind == "actions":
                    if active_work is None:
                        handle_actions()
                    else:
                        store.append_transcript("assistant", "I’m still working. Press Ctrl+C to stop safely, or send guidance here.")
                    continue
                if active_work is None and text and not text.startswith("/"):
                    session_state = runtime.store.get_workflow_session(
                        runtime.session_id
                    ).get("state", {})
                    pending_turn = session_state.get("pending_semantic_turn")
                    if isinstance(pending_turn, Mapping):
                        saved_input = str(pending_turn.get("original_input") or "")
                        if text == saved_input:
                            store.append_transcript(
                                "assistant",
                                "That exact request is already saved. Resuming its current stage now.",
                            )
                            start(parse_command("/resume"), summary="Resuming the saved request")
                            continue
                        choice = store.request_attention(
                            AttentionRequest(
                                id=f"pending-request:{time.monotonic_ns()}",
                                kind=AttentionKind.QUESTION,
                                title="Another request is already saved",
                                message=(
                                    "The current request must be resumed or cancelled before a different "
                                    "request can start. Nothing will be replaced silently."
                                ),
                                options=(
                                    AttentionOption(
                                        "queue", "Queue this request", "queue", shortcut="q",
                                        recommended=True,
                                        description="Run it after the saved workflow reaches a terminal state.",
                                    ),
                                    AttentionOption(
                                        "replace", "Cancel current and start this", "replace", shortcut="c",
                                        description="Explicitly cancel the saved request, then start this one.",
                                    ),
                                    AttentionOption(
                                        "keep", "Keep current request", "keep", shortcut="k",
                                        description="Discard this new submission and leave current state unchanged.",
                                    ),
                                ),
                                default_key="queue",
                                cancel_key="keep",
                            )
                        )
                        if choice.value == "queue":
                            queued_item = runtime.store.enqueue_prompt(
                                runtime.session_id,
                                text,
                                store.snapshot().workflow_mode,
                            )
                            store.set_queued_count(
                                runtime.store.count_queued_prompts(runtime.session_id)
                            )
                            store.append_transcript(
                                "assistant",
                                f"Queued {queued_item.id[-8:]}; the saved request was not changed.",
                            )
                        elif choice.value == "replace":
                            runtime.cancel("CANCEL")
                            store.observe_user_text(text)
                            store.append_transcript("user", text)
                            start(parse_command(text), summary="Starting the replacement request")
                        continue
                # Palette commands are written by the UI before they enter
                # this background queue, giving Enter an immediate receipt.
                if item.kind != "command":
                    store.observe_user_text(text)
                    store.append_transcript("user", text)
                if active_work is not None:
                    try:
                        active_command = parse_command(text)
                    except UnknownCommandParseError as exc:
                        store.append_transcript("assistant", str(exc))
                        continue
                    except CommandParseError as exc:
                        store.append_transcript("assistant", f"I couldn’t understand that: {exc}")
                        continue
                    observer_kinds = {
                        InternalActionKind.STATUS, CommandKind.PLAN, CommandKind.LIVE, CommandKind.OUTPUT, CommandKind.TODO,
                        CommandKind.ADVANCED_TRACING, InternalActionKind.REVIEW, InternalActionKind.DIFF,
                        CommandKind.SETTINGS,
                        InternalActionKind.CHAT, InternalActionKind.EXPLORER,
                        InternalActionKind.PROCESSES, InternalActionKind.THINKING, InternalActionKind.AGENTS,
                        InternalActionKind.AGENT, InternalActionKind.TREE, InternalActionKind.METRICS,
                        InternalActionKind.MEMORY, InternalActionKind.TRACE, InternalActionKind.INSIGHTS,
                        InternalActionKind.HISTORY, InternalActionKind.VERSIONS, CommandKind.HELP,
                        InternalActionKind.KEYMAP, InternalActionKind.SLEEP, InternalActionKind.DETAILS,
                        InternalActionKind.ACTIVITY,
                        InternalActionKind.QUEUE, InternalActionKind.PROJECT_BRAIN,
                        InternalActionKind.EFFECTIVE_PLAN, InternalActionKind.ULTRA_DETAILS,
                        InternalActionKind.SESSIONS,
                    }
                    if active_command.kind is CommandKind.MENU and text == "/":
                        active_command = UserCommand(CommandKind.TEXT, {"text": text}, raw=text)
                    if active_command.kind is CommandKind.ACCESS:
                        # Access is a live permission policy, not a workflow
                        # strategy mutation.  Apply it immediately so `/access
                        # full` can release the approval card the user is
                        # currently looking at instead of queueing it behind
                        # that same blocked worker.
                        try:
                            _execute_access(
                                runtime,
                                console,
                                active_command.args.get("level"),
                            )
                            store.append_transcript(
                                "assistant",
                                f"Access is now {runtime.access_level.upper()} for this session.",
                            )
                            app.acknowledge_command(text, completed=True)
                        except (RuntimeErrorBase, SandboxError, ValueError) as exc:
                            store.append_transcript(
                                "assistant",
                                f"Access could not be changed: {redact_text(exc, 500)}",
                            )
                        continue
                    if active_command.kind in {
                        InternalActionKind.MODE,
                        InternalActionKind.MODEL,
                        InternalActionKind.PERMISSIONS,
                    }:
                        if (
                            active_command.kind is InternalActionKind.MODE
                            and not active_command.args.get("mode")
                        ):
                            selected_mode = handle_workflow_mode(apply=False)
                            if not selected_mode:
                                continue
                            active_command = internal_action(
                                InternalActionKind.MODE,
                                mode=selected_mode,
                            )
                        if active_command.kind is InternalActionKind.MODE:
                            issue = runtime.mode_transition_issue(
                                str(active_command.args.get("mode") or "")
                            )
                            if issue:
                                store.append_transcript("assistant", issue)
                                continue
                        pending_controls[:] = [active_command]
                        interrupt()
                        store.append_transcript(
                            "assistant",
                            "That session change is queued for the next saved checkpoint.",
                        )
                        continue
                    if (
                        active_command.kind is CommandKind.SETTINGS
                        and active_command.args.get("key") == "api_key"
                    ):
                        handle_api_key_settings(active_command.args.get("value"))
                        continue
                    if active_command.kind in observer_kinds:
                        if (
                            active_command.kind is InternalActionKind.SESSIONS
                            and active_command.args.get("target")
                        ):
                            pending_session_switch[:] = [
                                str(active_command.args["target"])
                            ]
                            interrupt()
                            store.append_transcript(
                                "assistant",
                                "Session switch saved; waiting for the current worker checkpoint.",
                            )
                            continue
                        if open_live_observer(active_command):
                            if item.kind == "command":
                                app.acknowledge_command(text, completed=True)
                        elif active_command.kind is InternalActionKind.STATUS:
                            current = store.snapshot()
                            progress = current.progress
                            count = (
                                f"{progress.completed}/{progress.total} complete"
                                if progress.total
                                else "task total unknown"
                            )
                            store.append_transcript(
                                "assistant",
                                f"{progress.phase or current.activity.stage.value}: "
                                f"{progress.current_task or current.activity.summary} · {count}. "
                                "This is the latest presentation snapshot; work is still active.",
                            )
                        elif active_command.kind in {
                            CommandKind.HELP, InternalActionKind.KEYMAP, InternalActionKind.SLEEP,
                        }:
                            execute_command(runtime, console, active_command, preferences)
                        else:
                            deferred_observers.append(active_command)
                            store.append_transcript(
                                "assistant",
                                "That detail view is queued for the next safe checkpoint so it cannot race the active worker.",
                            )
                        continue
                    if active_command.kind is InternalActionKind.ENQUEUE:
                        try:
                            queued_item = runtime.store.enqueue_prompt(
                                runtime.session_id,
                                str(active_command.args["text"]),
                                str(active_command.args["mode"]),
                            )
                        except StateStoreError as exc:
                            store.append_transcript("assistant", str(exc))
                        else:
                            store.set_queued_count(
                                runtime.store.count_queued_prompts(runtime.session_id)
                            )
                            store.append_transcript(
                                "assistant",
                                f"Queued {queued_item.id[-8:]} in {queued_item.mode.upper()} mode.",
                            )
                        continue
                    if active_command.kind is InternalActionKind.GUIDE:
                        try:
                            runtime.add_guidance(str(active_command.args["text"]))
                            store.append_transcript(
                                "assistant",
                                "Guidance saved for the current task.",
                            )
                        except Exception as exc:
                            store.append_transcript(
                                "assistant",
                                f"Guidance could not be saved: {redact_text(exc, 500)}",
                            )
                        continue
                    if active_command.kind is CommandKind.PAUSE:
                        interrupt()
                        continue
                    if active_command.kind is CommandKind.STOP:
                        try:
                            runtime.stop_now(
                                shutdown_ollama=bool(active_command.args.get("shutdown_ollama"))
                            )
                            store.append_transcript(
                                "assistant",
                                "Stopped now. The saved stage is resumable and late provider output will be ignored."
                                + (" Ollama shutdown requested." if active_command.args.get("shutdown_ollama") else ""),
                            )
                        except Exception as exc:
                            store.append_transcript("assistant", f"Stop could not be completed: {redact_text(exc, 500)}")
                        continue
                    if active_command.kind is InternalActionKind.CANCEL:
                        # Ask for confirmation on the input thread; the worker
                        # is only checkpointed, never replayed or force-killed.
                        interrupt()
                        pending_controls[:] = [active_command]
                        store.append_transcript(
                            "assistant",
                            "Cancel request saved; I will ask for confirmation at the safe checkpoint.",
                        )
                        continue
                    if active_command.kind is CommandKind.QUIT:
                        exit_session()
                        continue
                    if active_command.kind is not CommandKind.TEXT:
                        store.append_transcript(
                            "assistant",
                            "That command needs the current action to reach a checkpoint first. Use Ctrl+C to request one.",
                        )
                        continue
                    selected_mode = item.mode or store.snapshot().workflow_mode
                    try:
                        queued_item = runtime.store.enqueue_prompt(
                            runtime.session_id,
                            text,
                            selected_mode,
                        )
                    except StateStoreError as exc:
                        app.restore_composer(text, mode=selected_mode)
                        store.set_activity(
                            ActivityStage.PROBLEM,
                            "Prompt queue is full",
                            running=True,
                        )
                        store.append_transcript("assistant", str(exc))
                    else:
                        store.set_queued_count(
                            runtime.store.count_queued_prompts(runtime.session_id)
                        )
                        store.append_transcript(
                            "assistant",
                            f"Queued {queued_item.id[-8:]} · {queued_item.mode.upper()} · "
                            f"{store.snapshot().queued_count}/10.",
                        )
                    continue
                    goal = runtime.active_goal()
                    resolution = store.request_attention(
                        AttentionRequest(
                            id=f"active-intent:{time.monotonic_ns()}",
                            kind=AttentionKind.QUESTION,
                            title="How should this message be used?",
                            message=f"Current task: {str(getattr(goal, 'objective', 'active task'))[:180]}",
                            options=(
                                AttentionOption(
                                    "update", "Update current task", "update",
                                    description="Save this as guidance at the next safe point.",
                                    shortcut="u", recommended=True,
                                ),
                                AttentionOption(
                                    "new", "Start a new task", "new",
                                    description="Checkpoint and cancel the current goal, then plan this separately.",
                                    shortcut="n",
                                ),
                                AttentionOption("cancel", "Cancel", "cancel", shortcut="c"),
                            ),
                            default_key="cancel",
                            cancel_key="cancel",
                        )
                    )
                    if resolution.value == "new":
                        pending_new_task.append(text)
                        interrupt()
                        store.append_transcript(
                            "assistant",
                            "New task queued. I’ll switch after the current action reaches its checkpoint.",
                        )
                    elif resolution.value == "update":
                        try:
                            runtime.add_guidance(text)
                            store.append_transcript("assistant", "Guidance saved for the current task.")
                        except Exception:
                            queued.append(text)
                            store.set_queued_count(len(queued))
                    continue
                try:
                    command = parse_command(text)
                except UnknownCommandParseError as exc:
                    store.append_transcript("assistant", str(exc))
                    continue
                except CommandParseError as exc:
                    store.append_transcript("assistant", f"I couldn’t understand that: {exc}")
                    continue
                if command.kind is CommandKind.MENU and text == "/":
                    command = UserCommand(CommandKind.TEXT, {"text": text}, raw=text)
                if command.kind is CommandKind.TEXT and item.mode:
                    try:
                        _set_interaction_mode(
                            runtime,
                            console,
                            preferences,
                            item.mode,
                            detailed=False,
                        )
                    except Exception as exc:
                        app.restore_composer(text, mode=item.mode)
                        store.append_transcript(
                            "assistant",
                            f"Prompt mode could not be applied: {redact_text(exc, 500)}",
                        )
                        continue
                if open_live_observer(command):
                    if item.kind == "command":
                        app.acknowledge_command(text, completed=True)
                    continue
                if command.kind is InternalActionKind.MODEL and not command.args.get("model") and not command.args.get("effort"):
                    start(handle_model, summary="Checking available models")
                    continue
                if command.kind is InternalActionKind.PERMISSIONS and not command.args.get("level"):
                    handle_permissions()
                    continue
                if command.kind is InternalActionKind.MODE and not command.args.get("mode"):
                    handle_workflow_mode()
                    continue
                if command.kind is InternalActionKind.MODE:
                    issue = runtime.mode_transition_issue(
                        str(command.args.get("mode") or "")
                    )
                    if issue:
                        store.append_transcript("assistant", issue)
                        continue
                if (
                    command.kind is InternalActionKind.SESSIONS
                    and command.args.get("target")
                ):
                    try:
                        switch_session(str(command.args["target"]))
                        app.open_details(
                            "Sessions",
                            _sessions_text(runtime),
                            kind="sessions",
                        )
                    except Exception as exc:
                        store.append_transcript(
                            "assistant",
                            f"Session recovery could not continue: {redact_text(exc, 800)}",
                        )
                    continue
                if (
                    command.kind is CommandKind.SETTINGS
                    and command.args.get("key") == "api_key"
                ):
                    handle_api_key_settings(command.args.get("value"))
                    continue
                goal = runtime.active_goal()
                if (
                    command.kind is CommandKind.TEXT
                    and goal is not None
                    and goal.status not in {GoalStatus.COMPLETED, GoalStatus.CANCELLED}
                ):
                    resolution = store.request_attention(
                        AttentionRequest(
                            id=f"intent:{time.monotonic_ns()}",
                            kind=AttentionKind.QUESTION,
                            title="How should this affect the current task?",
                            message=f"Current task: {str(getattr(goal, 'objective', 'active task'))[:180]}",
                            options=(
                                AttentionOption(
                                    "update", "Update current task", "update",
                                    description="Treat this message as guidance for the active goal.",
                                    shortcut="u", recommended=True,
                                ),
                                AttentionOption(
                                    "replace", "Start a new task", "replace",
                                    description="Cancel the current goal and plan this request separately.",
                                    shortcut="n",
                                ),
                                AttentionOption("cancel", "Cancel", "cancel", shortcut="c"),
                            ),
                            default_key="cancel",
                            cancel_key="cancel",
                        )
                    )
                    if resolution.value == "cancel":
                        continue
                    if resolution.value == "replace":
                        runtime.cancel("CANCEL")
                start(command)
        except Exception as exc:
            # A presentation/controller defect must never escape a background
            # thread as an unhandled traceback. Keep the workspace alive so
            # the user can inspect diagnostics or leave through Ctrl+Q.
            diagnostic = redact_text(
                "".join(traceback.format_exception(exc)),
                6_000,
            )
            store.append_log(f"controller failure: {diagnostic}")
            store.set_activity(
                ActivityStage.PROBLEM,
                "The terminal controller hit an internal error",
                running=False,
            )
            request_id = f"controller-failure:{time.monotonic_ns()}"
            store.present_attention(
                AttentionRequest(
                    id=request_id,
                    kind=AttentionKind.RECOVERY,
                    title="Terminal controller recovered from an internal error",
                    message="Project state is still saved. Open details or exit safely.",
                    details=diagnostic,
                    options=(
                        AttentionOption("details", "Details", "details", shortcut="d"),
                        AttentionOption("exit", "Exit safely", "exit", shortcut="q"),
                    ),
                    default_key="details",
                    cancel_key="details",
                )
            )
            while not stop.is_set():
                resolution = store.take_attention_result(request_id)
                if resolution is not None:
                    if resolution.value == "details":
                        store.set_mode(ExperienceMode.ADVANCED)
                    elif resolution.value == "exit":
                        stop.set()
                        break
                try:
                    item = inbox.get(timeout=0.1)
                except Empty:
                    try:
                        goal = runtime.active_goal()
                        if (
                            goal is not None
                            and bool(goal.metadata.get("pause_requested"))
                            and active_work is None
                        ):
                            runtime.complete_requested_pause()
                    except Exception as exc:
                        store.append_log(f"pause watchdog: {exc}")
                    continue
                if item.kind == "sleep_toggle":
                    store.toggle_sleep_mode()
                elif item.text.strip() in {"/quit", ":quit"}:
                    stop.set()
                    break
        finally:
            stop.set()
            store.mark_exit()
            app.stop()

    controller_thread = Thread(
        target=controller,
        name="ga3bad-workspace-controller",
        daemon=True,
    )
    controller_thread.start()
    try:
        app.run()
    finally:
        stop.set()
        store.mark_exit()
        controller_thread.join(timeout=5)
        telemetry.stop()
        set_approval_resolver = getattr(runtime, "set_external_tool_approval_resolver", None)
        if callable(set_approval_resolver):
            set_approval_resolver(None)
        console.bind_workspace_store(None)


def _legacy_interactive_loop(
    runtime: AgentRuntime,
    console: ConsoleUI,
    preferences: SessionPreferences,
) -> None:
    _show_runtime_state(runtime, console, force=True)
    active_work: Thread | None = None
    work_done = Event()
    work_errors: list[BaseException] = []
    deferred_picker_question: str | None = None
    deferred_plan_review: str | None = None
    deferred_access: UserCommand | None = None
    queued_guidance: list[str] = []

    def work(command: UserCommand) -> None:
        try:
            execute_command(runtime, console, command, preferences)
        except BaseException as exc:
            work_errors.append(exc)
        finally:
            work_done.set()
            console.wake_prompt()

    background_kinds = {
        CommandKind.TEXT,
        InternalActionKind.GOAL,
        InternalActionKind.RUN,
        InternalActionKind.AUTO,
        InternalActionKind.APPROVE,
        CommandKind.RESUME,
    }
    active_observer_kinds = {
        InternalActionKind.STATUS,
        InternalActionKind.THINKING,
        InternalActionKind.DETAILS,
        InternalActionKind.ACTIVITY,
        InternalActionKind.AGENTS,
        InternalActionKind.AGENT,
        InternalActionKind.TREE,
        CommandKind.PLAN,
        CommandKind.LIVE,
        CommandKind.OUTPUT,
        CommandKind.TODO,
        CommandKind.ADVANCED_TRACING,
        CommandKind.SETTINGS,
        CommandKind.ACCESS,
        InternalActionKind.QUESTIONS,
        InternalActionKind.METRICS,
        InternalActionKind.MEMORY,
        InternalActionKind.TRACE,
        InternalActionKind.INSIGHTS,
        InternalActionKind.HISTORY,
        InternalActionKind.DIFF,
        InternalActionKind.VERSIONS,
        InternalActionKind.PROCESSES,
        CommandKind.HELP,
        InternalActionKind.KEYMAP,
        CommandKind.PAUSE,
        InternalActionKind.SLEEP,
    }
    while True:
        if console.has_pending_approval() is True:
            console.resolve_pending_approval()
            continue
        if active_work is not None and work_done.is_set():
            active_work.join()
            active_work = None
            console.set_background_working(False)
            work_done.clear()
            if work_errors:
                exc = work_errors.pop(0)
                if isinstance(exc, KeyboardInterrupt):
                    runtime.checkpoint_interrupt()
                else:
                    console.write(f"error: {exc}")
            if queued_guidance:
                saved = 0
                for guidance in tuple(queued_guidance):
                    try:
                        runtime.add_guidance(guidance)
                        saved += 1
                    except (RuntimeErrorBase, StateStoreError, ValueError) as exc:
                        console.write(f"Queued guidance could not be saved: {exc}")
                queued_guidance.clear()
                if saved:
                    console.write(
                        f"Saved {saved} queued guidance note(s) at the safe checkpoint."
                    )
            if deferred_access is not None:
                pending_access = deferred_access
                deferred_access = None
                try:
                    execute_command(runtime, console, pending_access, preferences)
                except Exception as exc:
                    console.write(f"Access change could not be applied: {redact_text(exc, 500)}")
        if active_work is None:
            session = question_session(runtime)
            pending_id = (
                f"{session.source}:{session.current.get('id')}"
                if session is not None and session.current is not None
                else None
            )
            if pending_id and pending_id != deferred_picker_question:
                if _answer_pending_question_with_picker(runtime, console):
                    deferred_picker_question = None
                    _show_runtime_state(runtime, console)
                    continue
                deferred_picker_question = pending_id
                _show_questions(runtime, console)
            elif pending_id is None:
                deferred_picker_question = None
            if session is None:
                goal = runtime.active_goal()
                plan_key = (
                    f"{goal.id}:r{runtime.dashboard().plan_revision}"
                    if goal is not None
                    and goal.status == GoalStatus.AWAITING_PLAN_APPROVAL
                    else None
                )
                if (
                    plan_key
                    and plan_key != deferred_plan_review
                    and _auto_open_browser_enabled()
                    and _uses_plan_web_workspace(runtime)
                ):
                    deferred_plan_review = plan_key
                    view = runtime.dashboard()
                    console.write(
                        f"Plan r{view.plan_revision} is ready. Opening Plan Studio…"
                    )
                    _open_local_web_view(runtime, console, "plan")
                    continue
                elif plan_key is None:
                    deferred_plan_review = None
        try:
            line = console.prompt()
        except (ApprovalPromptRequested, WorkspaceRefreshRequested):
            continue
        except EOFError:
            console.write("\nInput closed. Durable goal state is saved.")
            return
        except KeyboardInterrupt:
            runtime.checkpoint_interrupt()
            continue
        try:
            command = parse_command(line)
            if (
                active_work is not None
                and command.kind == CommandKind.TEXT
                and str(command.args.get("text", "")).strip()
            ):
                guidance = str(command.args["text"]).strip()
                queued_guidance.append(guidance)
                console.write(
                    "Guidance queued for the next safe checkpoint. "
                    "Use /pause if it must apply before more work runs."
                )
                continue
            if active_work is not None and command.kind is CommandKind.STOP:
                try:
                    runtime.stop_now(shutdown_ollama=bool(command.args.get("shutdown_ollama")))
                    console.write("Stopped now. The saved stage is resumable; late output will be ignored.")
                except Exception as exc:
                    console.write(f"Stop could not be completed: {redact_text(exc, 500)}")
                continue
            if active_work is not None and command.kind is CommandKind.ACCESS:
                try:
                    execute_command(runtime, console, command, preferences)
                except RuntimeStateError:
                    deferred_access = command
                    runtime.checkpoint_interrupt()
                    console.write(
                        "Access change queued; the active worker is stopping at a safe "
                        "checkpoint, then the selected profile will be applied automatically."
                    )
                continue
            if active_work is not None and command.kind not in active_observer_kinds:
                console.write(
                    "This action waits for a safe checkpoint. Use /live to inspect work "
                    "or /pause to stop cooperatively."
                )
                continue
            if active_work is not None and command.kind == CommandKind.QUIT:
                console.write("Active work needs a checkpoint first; use /pause, then /quit.")
                continue
            if (
                active_work is None
                and command.kind in background_kinds
                and console.live_activity_enabled
            ):
                work_done.clear()
                active_work = Thread(
                    target=work,
                    args=(command,),
                    name="ga3bad-background-work",
                    daemon=False,
                )
                console.set_background_working(True)
                active_work.start()
                continue
            if not execute_command(runtime, console, command, preferences):
                return
        except KeyboardInterrupt:
            runtime.checkpoint_interrupt()
        except UserExitRequested:
            return
        except (
            CommandParseError,
            RuntimeErrorBase,
            StateStoreError,
            SandboxError,
            RuntimeError,
            DomainError,
            ValueError,
        ) as exc:
            console.write(f"error: {exc}")


def interactive_loop(
    runtime: AgentRuntime,
    console: ConsoleUI,
    preferences: SessionPreferences,
) -> None:
    use_persistent = (
        not console.plain
        and console.live_activity_enabled
        and os.getenv("GA3BAD_LEGACY_UI", "").strip().lower() not in {"1", "true", "yes", "on"}
    )
    if not use_persistent:
        _legacy_interactive_loop(runtime, console, preferences)
        return
    try:
        _persistent_interactive_loop(runtime, console, preferences)
    except RuntimeError as exc:
        console.bind_workspace_store(None)
        console.write(f"The simplified workspace could not start ({exc}); using the compatible terminal view.")
        _legacy_interactive_loop(runtime, console, preferences)


def _descriptor_from_saved_snapshot(snapshot: object) -> ModelDescriptor | None:
    """Rehydrate a previously selected model without reopening the picker.

    A project setting is only trusted when it contains a complete provider/model
    identity.  Invalid or legacy snapshots deliberately fall back to the normal
    picker instead of making startup fail with an opaque provider error.
    """

    if not isinstance(snapshot, Mapping):
        return None
    provider = str(snapshot.get("provider") or "").strip()
    model = str(snapshot.get("model") or "").strip()
    if not provider or not model:
        return None
    try:
        return ModelDescriptor(
            provider=provider,
            model=model,
            execution_class=str(snapshot.get("execution_class") or "local"),
            host=snapshot.get("host"),
            capabilities=tuple(snapshot.get("capabilities") or ("tools",)),
            label=snapshot.get("label"),
            source=str(snapshot.get("source") or "project-settings"),
            metadata=dict(snapshot.get("metadata") or {}),
        )
    except (TypeError, ValueError):
        return None


def _load_saved_project_setup(
    workspace: Path,
    *,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Read the durable project profile used to make reopening quiet.

    Model/access/mode/concurrency live in the existing workflow session state;
    Git/GitHub protection is owned by ``version-control.json``.  Keeping those
    sources authoritative avoids a second settings file that can drift from
    the runtime and the terminal/Web status surfaces.
    """

    setup: dict[str, Any] = {
        "state": {},
        "session_mode": "normal",
        "selected_session_found": False,
    }
    state_db = workspace / ".coding-agent" / "state.db"
    if state_db.is_file():
        store: StateStore | None = None
        try:
            store = StateStore(workspace)
            session: Mapping[str, Any] | None = None
            if session_id:
                try:
                    session = store.get_workflow_session(session_id)
                    setup["selected_session_found"] = True
                except (StateStoreError, KeyError):
                    session = None
            if session is None:
                try:
                    session = store.get_workflow_session("workspace-session")
                except (StateStoreError, KeyError):
                    session = None
            if session is None:
                sessions = store.list_workflow_sessions(limit=20)
                session = sessions[0] if sessions else None
            if session is not None:
                setup["state"] = dict(session.get("state") or {})
                setup["session_mode"] = str(session.get("session_mode") or "normal")
                setup["goal_id"] = session.get("goal_id")
                setup["run_state"] = str(session.get("run_state") or "idle")
        except (OSError, StateStoreError, ValueError, RuntimeError):
            # A partially-created or locked state journal must not turn a
            # project picker into a fatal error.  The missing values will be
            # requested once and the next successful launch will persist them.
            setup["state"] = {}
        finally:
            if store is not None:
                store.close()

    config_path = workspace / GitProtectionManager.CONFIG_PATH
    if config_path.is_file():
        try:
            manager = GitProtectionManager(workspace)
            config = manager.load_config()
            provider = str(config.provider or "").strip().casefold()
            if provider in {"github", "local_git", "snapshot"}:
                warning = ""
                auto_checkpoint = bool(config.auto_checkpoint)
                auto_push = bool(config.auto_push)
                if provider in {"github", "local_git"}:
                    try:
                        status = manager.inspect()
                        if provider == "github" and not status.github_connected:
                            fallback = "local_git" if status.dedicated_repository else "snapshot"
                            manager.configure(
                                auto_checkpoint=fallback == "local_git",
                                auto_push=False,
                                provider=fallback,
                            )
                            provider = fallback
                            auto_checkpoint = fallback == "local_git"
                            auto_push = False
                            warning = (
                                "Saved GitHub protection is unavailable; continuing with "
                                + ("local Git." if fallback == "local_git" else "snapshots.")
                            )
                        elif provider == "local_git" and not status.dedicated_repository:
                            manager.configure(auto_checkpoint=False, auto_push=False, provider="snapshot")
                            provider = "snapshot"
                            auto_checkpoint = False
                            auto_push = False
                            warning = "Saved local Git history is unavailable; continuing with snapshots."
                    except (OSError, RuntimeError, VersionControlError):
                        # Keep the saved tier if diagnostics are unavailable;
                        # the settings surface will expose the degraded state.
                        pass
                setup["protection"] = {
                    "provider": provider,
                    "auto_checkpoint": auto_checkpoint,
                    "auto_push": auto_push,
                }
                if warning:
                    setup["protection"]["warning"] = warning
        except (OSError, ValueError, RuntimeError):
            pass
    return setup


def _latest_recoverable_session_id(workspace: Path) -> str | None:
    """Select the newest goal-owning session for an explicit resume command.

    ``workspace-session`` is a valid empty landing thread, but it must not hide
    a durable goal stored in another session. This lookup is intentionally used
    only for explicit recovery; ordinary commands keep their stable default
    thread and ``--new-session`` remains fully isolated.
    """

    recoverable_statuses = {
        "new",
        "discovering",
        "awaiting_plan_approval",
        "running",
        "revising",
        "verifying",
        "reviewing",
        "paused",
        "recovering",
        "blocked",
    }
    recovery_store: StateStore | None = None
    try:
        recovery_store = StateStore(workspace)
        candidates = []
        for session in recovery_store.list_workflow_sessions(limit=100):
            goal_id = str(session.get("goal_id") or "").strip()
            goal_status = str(session.get("goal_status") or "").casefold()
            if not goal_id:
                # Legacy/crash-window rows can lose the denormalized
                # workflow_sessions.goal_id even though goals.session_id still
                # owns the durable goal. Recover from the authoritative Goal
                # relation so an empty default row cannot hide that session.
                legacy_goal = recovery_store.get_latest_goal(str(session["id"]))
                if legacy_goal is not None:
                    goal_id = legacy_goal.id
                    goal_status = legacy_goal.status.value
            if goal_id and goal_status in recoverable_statuses:
                candidates.append(session)
    except (OSError, StateStoreError, ValueError, RuntimeError):
        return None
    finally:
        if recovery_store is not None:
            recovery_store.close()
    return str(candidates[0]["id"]) if candidates else None


def _interactive_setup(
    args: argparse.Namespace,
    console: ConsoleUI,
    selected_provider: str,
) -> tuple[Path, ModelDescriptor, DockerSandbox, AccessLevel, SessionPreferences] | None:
    """Run the visible setup as a reversible, one-decision-per-screen flow."""

    plain_env = os.getenv("GA3BAD_PLAIN_UI", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    rich = not (bool(getattr(console, "plain", False)) or plain_env) and rich_terminal_available(
        input_func=console.input_func,
        output=console.stream,
    )
    if rich:
        play_intro()
    else:
        console.show_brand()

    catalog = ModelCatalog()
    sandbox = DockerSandbox()
    if args.setup_sandbox:
        config = sandbox.setup()
        console.write(f"Full sandbox ready · {config.image} · user {config.container_user}")

    workspace: Path | None = None
    descriptor: ModelDescriptor | None = None
    # Normal is the safe, non-interactive launch default. Full access is a
    # session opt-in through `/access full` (the CLI flag remains available for
    # explicit automation/backward compatibility).
    requested_access: AccessLevel | None = AccessLevel.NORMAL
    # The interactive composer is route-neutral. The semantic gateway selects
    # Chat, Action, or Goal only after seeing the request and model envelope.
    # Explicit --mode remains a compatibility/automation override.
    selected_mode: InteractionMode | None = None
    selected_concurrency: int | None = None
    selected_session_id: str | None = None
    saved_setup: dict[str, Any] = {}

    if args.workspace:
        workspace = _resolve_workspace(
            Path(args.workspace).expanduser(),
            create=args.create_workspace,
        )
    elif args.create_workspace:
        raise ValueError("--create-workspace requires --workspace")

    def hydrate_saved_setup() -> None:
        nonlocal descriptor, selected_mode, selected_concurrency, saved_setup
        if workspace is None:
            return
        saved_setup = _load_saved_project_setup(
            workspace,
            session_id=selected_session_id,
        )
        saved_state = dict(saved_setup.get("state") or {})
        if descriptor is None:
            descriptor = _descriptor_from_saved_snapshot(saved_state.get("model_snapshot"))
        # Workflow presentation is a per-session choice. A fresh thread may
        # reuse the project's model, protection, and permission profile, but
        # it must not silently inherit an old Ultra Plan selection.
        if (
            selected_mode is None
            and not args.new_session
            and (
                not selected_session_id
                or bool(saved_setup.get("selected_session_found"))
            )
        ):
            saved_mode = str(
                saved_state.get("interaction_mode")
                or saved_setup.get("session_mode")
                or ""
            ).casefold()
            if saved_mode in {"plan", "working", "normal"}:
                selected_mode = (
                    InteractionMode.PLAN
                    if saved_mode == "plan"
                    else InteractionMode.NORMAL
                )
        try:
            saved_concurrency = int(saved_state.get("concurrency"))
            if saved_concurrency > 0:
                selected_concurrency = saved_concurrency
        except (TypeError, ValueError):
            selected_concurrency = None
        pending_saved = saved_state.get("pending_semantic_turn")
        pending_status = (
            str(pending_saved.get("status") or "")
            if isinstance(pending_saved, Mapping)
            else ""
        )
        if descriptor is not None and (
            saved_setup.get("protection")
            or saved_setup.get("goal_id")
            or pending_status not in {"", "completed"}
        ):
            console.write(
                "Loaded this project's saved setup · "
                f"{descriptor.provider}/{descriptor.model} · "
                f"{requested_access.value if requested_access else 'normal'} access"
                + (
                    f" · protection {saved_setup['protection']['provider']}"
                    if saved_setup.get("protection")
                    else " · existing workflow settings"
                )
                + (
                    f" · {saved_setup['protection']['warning']}"
                    if saved_setup.get("protection", {}).get("warning")
                    else ""
                )
                + ". Use Project settings/Web or /settings reconfigure to change it."
            )

    hydrate_saved_setup()

    if args.model is not None:
        environment_provider = get_provider(selected_provider)
        selected_model = args.model or str(getattr(environment_provider, "model", ""))
        descriptor = _descriptor_for_explicit_model(
            selected_provider,
            selected_model,
            catalog=catalog if selected_provider == "ollama" else None,
        )
    if args.permissions:
        requested_access = AccessLevel.parse(args.permissions)
    if args.mode:
        selected_mode = InteractionMode.parse(args.mode)

    def build_steps() -> list[tuple[str, str]]:
        steps: list[tuple[str, str]] = []
        if workspace is None:
            steps.append(("workspace", "1. Choose a workspace"))
        if not bool(saved_setup.get("protection")):
            steps.append(("protection", "2. Protect this project"))
        if descriptor is None:
            steps.append(("model", "3. Choose a model"))
        return steps

    steps = build_steps()

    total = len(steps)
    index = 0
    while index < total:
        stage, step_label = steps[index]
        try:
            if stage == "workspace":
                workspace = choose_workspace(
                    args.projects_root,
                    input_func=console.input_func,
                    output=console.stream,
                    rich=rich,
                    initial=workspace,
                    step_label=step_label,
                    no_color=not console.color,
                    reduced_motion=console.reduced_motion,
                )
                selected_session_id = (
                    None
                    if args.new_session
                    else choose_workspace_session(
                        workspace,
                        input_func=console.input_func,
                        output=console.stream,
                        rich=rich,
                        no_color=not console.color,
                        reduced_motion=console.reduced_motion,
                    )
                )
                hydrate_saved_setup()
                # The workspace picker is the first decision.  Once it has
                # resolved, rebuild the remaining steps from that project's
                # durable profile so saved model/protection/access choices do
                # not reappear as duplicate prompts.
                steps = build_steps()
                total = len(steps)
                index = -1
            elif stage == "protection":
                assert workspace is not None
                choose_project_protection(
                    workspace,
                    input_func=console.input_func,
                    output=console.stream,
                    rich=rich,
                    step_label=step_label,
                    no_color=not console.color,
                    reduced_motion=console.reduced_motion,
                )
            elif stage == "model":
                descriptor = choose_model(
                    catalog,
                    input_func=console.input_func,
                    output=console.stream,
                    rich=rich,
                    initial=descriptor.model if descriptor is not None else None,
                    step_label=step_label,
                    no_color=not console.color,
                    reduced_motion=console.reduced_motion,
                )
        except UserExitRequested:
            return None
        except PickerBack:
            if index > 0:
                index -= 1
                continue
            if rich:
                play_intro()
            continue
        index += 1

    assert workspace is not None
    assert descriptor is not None
    assert requested_access is not None
    # Recompute the model/hardware ceiling at launch. The Goal's semantic
    # demand selects 1..safe_max workers after intake; no mode tuning or agent
    # count prompt is required.
    selected_concurrency = probe_concurrency(descriptor).safe_max
    return (
        workspace,
        descriptor,
        sandbox,
        requested_access,
        SessionPreferences(
            mode=selected_mode or InteractionMode.NORMAL,
            concurrency=selected_concurrency,
            selected_session_id=selected_session_id,
        ),
    )


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.session and args.new_session:
        parser.error("--session resumes an existing thread; use --new-session for a fresh thread")
    just_fix_windows_console()
    console = ConsoleUI(
        color=False if args.no_color else None,
        plain=bool(args.plain),
        reduced_motion=bool(args.reduced_motion),
    )
    preferences = SessionPreferences()
    store: StateStore | None = None
    runtime: AgentRuntime | None = None
    owner_lease: SessionOwnerLease | None = None
    # ``workspace-session`` is the durable default used for reopening an
    # existing workspace.  A new request launched from a closed folder must
    # never inherit that thread by accident: give it an isolated session row,
    # timeline, goal, and Web URL while retaining the project files/settings.
    session_id = (
        f"workspace-{uuid.uuid4().hex[:12]}"
        if args.new_session
        else "workspace-session"
    )
    try:
        load_dotenv(APP_ROOT / ".env", override=False)
        console.plain = console.plain or os.getenv("GA3BAD_PLAIN_UI", "").strip().lower() in {
            "1", "true", "yes", "on",
        }
        console.reduced_motion = console.reduced_motion or os.getenv(
            "GA3BAD_REDUCED_MOTION", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        selected_provider = _configure_provider_environment(args.provider, args.model)
        interactive_launch = bool(args.interactive or (not args.command and not args.web_only))
        explicit_resume_requested = False
        for raw in args.command:
            try:
                explicit_resume_requested = (
                    parse_command(raw).kind is CommandKind.RESUME
                    or explicit_resume_requested
                )
            except CommandParseError:
                continue
        if (
            explicit_resume_requested
            and not args.session
            and not args.new_session
            and args.workspace
        ):
            recovery_workspace = _resolve_workspace(
                Path(args.workspace).expanduser(),
                create=False,
            )
            detected_session = _latest_recoverable_session_id(recovery_workspace)
            if detected_session:
                args.session = detected_session
        if args.session:
            if args.provider or args.model:
                console.write(
                    "Note: --session restores the saved provider/model for that thread; "
                    "the --provider/--model values are not applied. Use --new-session for a fresh local run."
                )
            if not args.workspace:
                raise ValueError("--session requires --workspace")
            workspace = _resolve_workspace(
                Path(args.workspace).expanduser(),
                create=False,
            )
            session_id = str(args.session).strip()
            recovery_store = StateStore(workspace)
            try:
                saved_session = recovery_store.get_workflow_session(session_id)
            finally:
                recovery_store.close()
            state = dict(saved_session.get("state", {}))
            model_snapshot = state.get("model_snapshot")
            if not isinstance(model_snapshot, Mapping):
                capability = state.get("model_capability_envelope")
                if not isinstance(capability, Mapping) or not all(
                    str(capability.get(key) or "").strip()
                    for key in ("provider", "model")
                ):
                    raise RuntimeError(
                        "Recovery: this legacy session has no saved model identity. "
                        "Reopen without --session and choose a model; the session data was not changed."
                    )
                capabilities = tuple(
                    name
                    for name, field in (
                        ("tools", "tool_calling"),
                        ("structured_output", "structured_output"),
                        ("thinking", "thinking"),
                        ("vision", "vision"),
                    )
                    if bool(capability.get(field))
                )
                model_snapshot = {
                    "provider": str(capability["provider"]),
                    "model": str(capability["model"]),
                    "execution_class": str(
                        capability.get("execution_class") or "local"
                    ),
                    "capabilities": list(capabilities),
                    "source": "session-capability-recovery",
                    "metadata": {
                        "parameter_count_billions": capability.get(
                            "parameter_count_billions"
                        ),
                        "context_window_tokens": capability.get(
                            "context_window_tokens"
                        ),
                        "maximum_output_tokens": capability.get(
                            "maximum_output_tokens"
                        ),
                        "capability_band": capability.get("capability_band"),
                        "model_fingerprint": capability.get("model_fingerprint"),
                    },
                }
            descriptor = ModelDescriptor(
                provider=str(model_snapshot.get("provider", "")),
                model=str(model_snapshot.get("model", "")),
                execution_class=str(model_snapshot.get("execution_class", "local")),
                host=model_snapshot.get("host"),
                capabilities=tuple(model_snapshot.get("capabilities", ("tools",))),
                label=model_snapshot.get("label"),
                source=str(model_snapshot.get("source", "session-recovery")),
                metadata=dict(model_snapshot.get("metadata", {})),
            )
            sandbox = DockerSandbox()
            requested_access = AccessLevel.parse(
                str(state.get("access_level", AccessLevel.NORMAL.value))
            )
            preferences = SessionPreferences(
                mode=(
                    InteractionMode.PLAN
                    if str(state.get("interaction_mode") or saved_session["session_mode"]) == "plan"
                    else InteractionMode.NORMAL
                ),
                concurrency=max(1, min(8, int(state.get("concurrency", 1)))),
            )
            console.show_brand()
            console.write(
                f"Resuming {session_id[:12]} from its saved checkpoint · "
                f"{descriptor.provider}/{descriptor.model} · "
                f"{'ultra-plan' if preferences.mode is InteractionMode.PLAN else 'execution'} · "
                f"{preferences.concurrency} agent(s)"
            )
        elif args.new_session and not interactive_launch:
            console.write(
                f"Starting a new workspace thread {session_id[-12:]} · "
                "previous prompts and goals are not loaded."
            )
            if args.workspace:
                workspace = _resolve_workspace(
                    Path(args.workspace).expanduser(),
                    create=args.create_workspace,
                )
            else:
                if args.create_workspace:
                    raise ValueError("--create-workspace requires --workspace")
                if not sys.stdin.isatty():
                    raise ValueError(
                        "--workspace is required when no interactive terminal is available"
                    )
                workspace = choose_workspace(
                    args.projects_root,
                    rich=False if args.plain else None,
                )
            # ``--new-session`` deliberately uses the normal setup path so
            # the project profile can be reused, but it must not enter the
            # recovery branch above or load the old session's model identity.
            if args.model is None:
                model_required = args.auto
                for raw in args.command:
                    try:
                        kind = parse_command(raw).kind
                    except CommandParseError:
                        kind = CommandKind.TEXT
                    if kind in {
                        CommandKind.TEXT,
                        InternalActionKind.GOAL,
                        InternalActionKind.APPROVE,
                        InternalActionKind.REJECT,
                        InternalActionKind.REPLAN,
                        InternalActionKind.RUN,
                        InternalActionKind.AUTO,
                        CommandKind.RESUME,
                    }:
                        model_required = True
                if model_required:
                    raise ValueError(
                        "--model is required for non-interactive model work; offline inspection commands are exempt"
                    )
            catalog = ModelCatalog()
            environment_provider = get_provider(selected_provider)
            selected_model = args.model or str(getattr(environment_provider, "model", ""))
            descriptor = _descriptor_for_explicit_model(
                selected_provider,
                selected_model,
                catalog=catalog if selected_provider == "ollama" and args.model is not None else None,
            )
            sandbox = DockerSandbox()
            if args.setup_sandbox:
                sandbox.setup()
                console.write("Full sandbox setup is ready.")
            requested_access = (
                AccessLevel.parse(args.permissions)
                if args.permissions
                else AccessLevel.NORMAL
            )
            preferences = SessionPreferences.from_env(args.mode)
        elif interactive_launch:
            setup = _interactive_setup(args, console, selected_provider)
            if setup is None:
                return 0
            workspace, descriptor, sandbox, requested_access, preferences = setup
            if preferences.selected_session_id:
                session_id = preferences.selected_session_id
        else:
            if args.workspace:
                workspace_path = Path(args.workspace).expanduser()
                workspace = _resolve_workspace(
                    workspace_path,
                    create=args.create_workspace,
                )
            else:
                if args.create_workspace:
                    raise ValueError("--create-workspace requires --workspace")
                if not sys.stdin.isatty():
                    raise ValueError(
                        "--workspace is required when no interactive terminal is available"
                    )
                workspace = choose_workspace(
                    args.projects_root,
                    rich=False if args.plain else None,
                )

            catalog = ModelCatalog()
            if args.model is None:
                model_required = args.auto
                for raw in args.command:
                    try:
                        kind = parse_command(raw).kind
                    except CommandParseError:
                        kind = CommandKind.TEXT
                    if kind in {
                        CommandKind.TEXT,
                        InternalActionKind.GOAL,
                        InternalActionKind.APPROVE,
                        InternalActionKind.REJECT,
                        InternalActionKind.REPLAN,
                        InternalActionKind.RUN,
                        InternalActionKind.AUTO,
                        CommandKind.RESUME,
                    }:
                        model_required = True
                if model_required:
                    raise ValueError(
                        "--model is required for non-interactive model work; offline inspection commands are exempt"
                    )
            environment_provider = get_provider(selected_provider)
            selected_model = args.model or str(getattr(environment_provider, "model", ""))
            descriptor = _descriptor_for_explicit_model(
                selected_provider,
                selected_model,
                catalog=catalog if selected_provider == "ollama" and args.model is not None else None,
            )
            sandbox = DockerSandbox()
            if args.setup_sandbox:
                sandbox.setup()
                console.write("Full sandbox setup is ready.")
            requested_access = (
                AccessLevel.parse(args.permissions)
                if args.permissions
                else AccessLevel.NORMAL
            )
            preferences = SessionPreferences.from_env(args.mode)

        os.environ["LLM_PROVIDER"] = descriptor.provider
        provider = descriptor.create_provider()
        _validated_model_name(str(getattr(provider, "model", "")))
        permission_adapter = PermissionAdapter(requested_access, sandbox)
        if permission_adapter.selection.reason:
            console.write(permission_adapter.selection.reason)

        console.set_mode(preferences.mode)
        console.set_context_window(getattr(provider, "context_size", None))
        console.set_runtime_identity(
            access_level=permission_adapter.access_level.value,
            execution_class=descriptor.execution_class.value,
            model=descriptor.model,
            workspace=str(workspace),
        )
        bus = EventBus()
        bus.subscribe(console.on_event)
        try:
            record_workspace(workspace)
        except (OSError, RuntimeError, ValueError):
            pass
        # One process owns the durable session, its provider loop, and its
        # authenticated Web server.  A second launcher must attach to the
        # existing endpoint instead of opening a competing server and then
        # failing later with a misleading mode-lock error.
        owner_lease = SessionOwnerLease.acquire(workspace, session_id)
        if owner_lease is None:
            existing = SessionOwnerLease.read_existing(workspace, session_id)
            if existing is not None and existing.web_port and existing.web_token:
                plan_workspace_requested = preferences.mode is InteractionMode.PLAN
                view = "plan" if plan_workspace_requested else "live"
                url = (
                    f"http://127.0.0.1:{existing.web_port}/sessions/"
                    f"{quote(existing.session_id, safe='')}/{view}?token={quote(existing.web_token, safe='')}"
                )
                opened = False
                if plan_workspace_requested:
                    import webbrowser

                    opened = bool(webbrowser.open(url, new=2))
                console.write(
                    "This workspace is already running in another GA3BAD session; "
                    + (
                        "opened its Ultra Plan workspace."
                        if opened
                        else f"open {url} explicitly if you want the Web observer"
                    )
                )
            else:
                console.write(
                    "This workspace is already owned by another GA3BAD process. "
                    "Use its terminal/Web workspace or stop it before launching again."
                )
            return 0
        store = StateStore(workspace)
        runtime = AgentRuntime(
            provider,
            store,
            workspace,
            events=bus,
            approval=console.confirm_action_decision,
            config=replace(
                RuntimeConfig.from_env(),
                **(
                    {"ultra_local_concurrency": preferences.concurrency}
                    if descriptor.execution_class is ExecutionClass.LOCAL
                    else {"ultra_cloud_concurrency": preferences.concurrency}
                ),
            ),
            model_descriptor=descriptor,
            permission_adapter=permission_adapter,
            session_id=session_id,
        )
        runtime.terminal_only = not bool(args.web_only)
        # Full autonomy never survives a fresh launch implicitly. The public
        # contract is Normal by default; only an explicit Full access selection
        # may arm unattended retries and boundary resolution for this session.
        full_access_selected = permission_adapter.access_level is AccessLevel.FULL
        if (
            runtime.sleep_mode_enabled() != full_access_selected
            or (full_access_selected and runtime.sleep_mode_policy() != "full")
        ):
            runtime.set_sleep_mode(full_access_selected, policy="full")
        runtime.set_session_tool_permissions(full_access_selected)
        from .web_views import LocalWebServer

        runtime.local_web_server = LocalWebServer(runtime).start()
        owner_lease.set_web_endpoint(
            runtime.local_web_server.port,
            runtime.local_web_server.security.token,
        )
        console.write(
            f"Local Web Views ready on 127.0.0.1:{runtime.local_web_server.port}."
        )
        # Persist the selected next-workflow profile before semantic intake.
        # Once a request starts, the durable workflow owns its interaction
        # phase. Recovery is determined from that durable state, not merely by
        # the optional --session flag: the normal project picker can reopen the
        # same workspace-session too. Re-applying a setup choice to an active
        # dispatching/planning run would otherwise trip the mode lock and abort
        # startup before the user can retry, inspect, or cancel it.
        startup_lock = runtime.workflow_mode_lock()
        recovering_workflow = startup_lock.locked
        if recovering_workflow:
            saved_mode = (
                InteractionMode.PLAN
                if runtime.interaction_mode is InteractionModeV2.PLAN
                else InteractionMode.NORMAL
            )
            if not args.session and preferences.mode is not saved_mode:
                saved_mode_label = (
                    "plan" if saved_mode is InteractionMode.PLAN else "working"
                )
                console.write(
                    "Recovered the active workflow with its saved "
                    f"{saved_mode_label} mode; the startup mode choice was not "
                    f"applied while {startup_lock.stage.replace('_', ' ')} is active."
            )
            preferences.mode = saved_mode
        elif not args.session and (interactive_launch or args.mode is not None):
            try:
                runtime.transition_mode(preferences.mode.value)
            except RuntimeErrorBase:
                # A different launcher may have persisted the first semantic
                # turn between our initial lock read and this transition. The
                # durable lock is authoritative; recover the saved mode and
                # keep the live Web workspace open instead of surfacing a
                # misleading startup-fatal error.
                concurrent_lock = runtime.workflow_mode_lock()
                if not concurrent_lock.locked:
                    raise
                saved_mode = (
                    InteractionMode.PLAN
                    if runtime.interaction_mode is InteractionModeV2.PLAN
                    else InteractionMode.NORMAL
                )
                preferences.mode = saved_mode
                recovering_workflow = True
                console.set_mode(saved_mode)
                console.write(
                    "Another launcher started this workflow while the session was "
                    f"opening; recovered its saved mode ({saved_mode.value}) and "
                    "kept the durable request unchanged."
                )
        elif not args.session:
            preferences.mode = (
                InteractionMode.PLAN
                if runtime.interaction_mode is InteractionModeV2.PLAN
                else InteractionMode.NORMAL
            )
        console.set_mode(preferences.mode)
        if not interactive_launch:
            console.write(
                f"Ready · {runtime.provider_name}/{runtime.model_name} · "
                f"{runtime.execution_class} · {runtime.access_level} · state .coding-agent/state.db"
            )

        if (
            _auto_open_browser_enabled()
            and
            interactive_launch
            and preferences.mode is InteractionMode.PLAN
            and not recovering_workflow
            and runtime.active_goal() is None
            and not args.command
        ):
            console.write("Ultra Plan is opening in your browser.")
            _open_local_web_view(runtime, console, "plan")

        for raw in args.command:
            try:
                if not execute_command(runtime, console, parse_command(raw), preferences):
                    return 0
            except KeyboardInterrupt:
                runtime.checkpoint_interrupt()
                return 130
            except UserExitRequested:
                return 0
        if args.web_only:
            # Internal project switching launches a detached process whose only
            # job is to keep the authenticated local Web workspace alive.
            while True:
                server = getattr(runtime, "local_web_server", None)
                if server is None or not bool(getattr(server, "running", False)):
                    break
                time.sleep(1)
        if not interactive_launch and preferences.mode == InteractionMode.ULTRA:
            goal = runtime.active_goal()
            if (
                goal is not None
                and goal.status is GoalStatus.RUNNING
                and goal.metadata.get("ultra_run_id")
            ):
                console.write(
                    "Execution approval accepted; waiting for autonomous execution "
                    "to reach completion or a real boundary."
                )
                runtime.continue_until_boundary()
                _show_runtime_state(runtime, console)
        if args.auto:
            try:
                if preferences.mode == InteractionMode.ULTRA:
                    if runtime.ultra_session is not None and runtime.ultra_session.running:
                        console.write(
                            "Execution convergence is active. Quality-only specialist revisions "
                            "will continue inside the approved scope until product acceptance "
                            "or a real external/scope blocker."
                        )
                        runtime.converge_ultra()
                        _show_runtime_state(runtime, console)
                else:
                    _run_auto(runtime, console)
            except KeyboardInterrupt:
                runtime.checkpoint_interrupt()
                return 130
        if (
            _auto_open_browser_enabled()
            and
            (args.interactive or not args.command)
            and recovering_workflow
            and _uses_plan_web_workspace(runtime)
        ):
            # A restarted local server owns a new port. Open its live execution
            # view so the user cannot remain stranded on a stale browser tab
            # while the terminal has already recovered the durable workflow.
            _open_local_web_view(runtime, console, "plan")
        if args.interactive or not args.command:
            interactive_loop(runtime, console, preferences)
        return 0
    except KeyboardInterrupt:
        if runtime is not None:
            runtime.checkpoint_interrupt()
        return 130
    except (
        StateCorruptionError,
        StateStoreError,
        RuntimeErrorBase,
        RuntimeError,
        DomainError,
        OSError,
        ValueError,
        SandboxError,
    ) as exc:
        if args.debug:
            raise
        console.write(f"fatal: {exc}")
        return 2
    finally:
        if runtime is not None:
            runtime.close()
        if owner_lease is not None:
            owner_lease.release()
        if store is not None:
            store.close()
        console.close()


if __name__ == "__main__":
    raise SystemExit(main())
