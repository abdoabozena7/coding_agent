"""Transactional SQLite state store for persistent, crash-recoverable goals."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import struct
import zlib
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Iterable, Iterator, Mapping

from .models import (
    CompletionDisposition,
    Delegation,
    DelegationStatus,
    Evidence,
    Goal,
    GoalStatus,
    IN_FLIGHT_TASK_STATUSES,
    Plan,
    PlanApproval,
    PlanStatus,
    QueuedPrompt,
    QueuedPromptStatus,
    RecoveryReport,
    RoleProfile,
    RuntimeEvent,
    Task,
    TaskStatus,
    TERMINAL_GOAL_STATUSES,
    ensure_delegation_transition,
    ensure_goal_transition,
    ensure_plan_transition,
    ensure_task_transition,
    new_id,
    utc_now,
    validate_task_dag,
)
from .ultra_models import (
    AccessLevel,
    AgentRun,
    AgentRunStatus,
    ArchitectureSpecV1,
    Artifact,
    BrainEntry,
    BrainSection,
    ContractScopeError,
    ExecutionClass,
    GoalSpecV1,
    InsightV1,
    LeaseStatus,
    PromptTraceV1,
    ResourceLease,
    ResultPackageV1,
    TaskContractV1,
    UltraPhase,
    UltraRecoveryReport,
    UltraRun,
    UltraRunStatus,
    WorkNode,
    WorkNodeKind,
    WorkNodeStatus,
    assert_child_contract,
    normalize_contract_path,
)
from .quality import (
    ChangeSetStatus,
    ChangeSetV1,
    FindingSeverity,
    FindingStatus,
    QualityCategory,
    QualityCycleKind,
    QualityCycleV1,
    QualityFindingV1,
    QualityPolicyV1,
)
from .swarm_protocol import (
    ConsensusRoundV1,
    ConsensusStatus,
    ConsensusVoteV1,
    SwarmMessageType,
    SwarmMessageV1,
)
from .workflow import AgentRegistryEntryV1, AgentState
from .reasoning import (
    ReasoningCycleState,
    ReasoningCycleV1,
    RecoveryAttemptOutcome,
    RecoveryAttemptV1,
)
from .goal_outcome import (
    FinalAcceptanceEvidenceV1,
    FinalAcceptanceGate,
    GoalOutcomeContractV1,
    GoalOutcomeState,
    OptimizationExperimentV1,
)
from .durable_memory import (
    AgentMemorySnapshotV1,
    NextActionPacketV1,
    NextActionStatus,
)
from .orchestration import (
    AdaptiveOrchestrationPolicyV1,
    OrchestrationArm,
    OrchestrationExperimentV1,
    WorkerImpactOutcome,
    WorkerImpactV1,
    WorkerRole,
    should_reprobe_suppressed_role,
)


SCHEMA_VERSION = 18
DEFAULT_SESSION_ID = "workspace-session"
MAX_PENDING_PROMPTS = 10

DEFAULT_TRACE_MAX_BYTES = 256_000
MAX_TRACE_MAX_BYTES = 2_000_000
MAX_PROMPT_TRACES_PER_RUN = 2_000


class StateStoreError(RuntimeError):
    pass


class WorkflowSessionConflictError(StateStoreError):
    """Raised when a stale workflow-session writer tries to overwrite state."""

    pass


class StateCorruptionError(StateStoreError):
    pass


class ActiveGoalError(StateStoreError):
    pass


class NotFoundError(StateStoreError):
    pass


class StalePlanError(StateStoreError):
    pass


class CompletionGateError(StateStoreError):
    pass


class LeaseConflictError(StateStoreError):
    pass


class ConcurrentBrainUpdateError(StateStoreError):
    pass


class MasterApprovalError(StateStoreError):
    pass


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _loads(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise StateCorruptionError("invalid JSON in agent state database") from exc


_TRACE_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b"),
    re.compile(
        r"(?i)\b(authorization\s*[:=]\s*(?:bearer\s+)?)([^\s,;\"']+)"
    ),
    re.compile(
        r"(?i)\b((?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*[\"']?)([^\s,;\"']+)"
    ),
)


def _redact_trace_text(value: Any) -> tuple[str, bool]:
    text = str(value)
    changed = False
    for index, pattern in enumerate(_TRACE_SECRET_PATTERNS):
        if index < 2:
            text, count = pattern.subn("[REDACTED]", text)
        else:
            text, count = pattern.subn(lambda match: match.group(1) + "[REDACTED]", text)
        changed = changed or bool(count)
    return text, changed


def _redact_trace_value(value: Any) -> tuple[Any, bool]:
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        changed = False
        for key, item in value.items():
            key_text = str(key)
            if re.search(r"(?i)(?:api[_-]?key|token|password|secret|authorization)", key_text):
                result[key_text] = "[REDACTED]"
                changed = True
            else:
                result[key_text], item_changed = _redact_trace_value(item)
                changed = changed or item_changed
        return result, changed
    if isinstance(value, (list, tuple)):
        result_list: list[Any] = []
        changed = False
        for item in value:
            safe, item_changed = _redact_trace_value(item)
            result_list.append(safe)
            changed = changed or item_changed
        return result_list, changed
    if isinstance(value, str):
        return _redact_trace_text(value)
    return value, False


def _truncate_utf8(value: str, maximum: int) -> tuple[str, bool]:
    encoded = value.encode("utf-8")
    if len(encoded) <= maximum:
        return value, False
    suffix = "\n...[trace truncated by harness]"
    budget = max(0, maximum - len(suffix.encode("utf-8")))
    shortened = encoded[:budget].decode("utf-8", errors="ignore") + suffix
    return shortened, True


def _paths_overlap(first: str, second: str) -> bool:
    left = normalize_contract_path(first).casefold()
    right = normalize_contract_path(second).casefold()
    return (
        left == "."
        or right == "."
        or left == right
        or left.startswith(right + "/")
        or right.startswith(left + "/")
    )


def _plan_fingerprint(
    summary: str,
    tasks: Iterable[Task],
    applicability_evidence: Iterable[Mapping[str, Any]],
    execution_strategy: str,
    expected_changes: Iterable[Mapping[str, Any]],
) -> str:
    payload = {
        "summary": summary,
        "applicability_evidence": list(applicability_evidence),
        "execution_strategy": execution_strategy,
        "expected_changes": list(expected_changes),
        "tasks": [
            {
                "id": task.id,
                "title": task.title,
                "description": task.description,
                "parent_id": task.parent_id,
                "depends_on": list(task.depends_on),
                "acceptance_criteria": list(task.acceptance_criteria),
                "verification": list(task.verification),
                "role": task.role.to_dict(),
                "mode": task.mode,
                "risk": task.risk,
                "priority": task.priority,
                "origin": task.origin,
            }
            for task in tasks
        ],
    }
    return hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()


def _validate_plan_basis(
    tasks: Iterable[Task],
    applicability: Iterable[Mapping[str, Any]],
    strategy: str,
    changes: Iterable[Mapping[str, Any]],
) -> None:
    task_ids = {task.id for task in tasks}
    evidence_coverage: set[str] = set()
    for item in applicability:
        fact = str(item.get("fact", "")).strip()
        source = str(item.get("source", "")).strip()
        supports = {str(value).strip().upper() for value in item.get("supports_tasks", ())}
        if not fact or not source or not supports:
            raise ValueError("applicability evidence requires fact, source, and supported tasks")
        if supports - task_ids:
            raise ValueError("applicability evidence references a task outside this plan")
        evidence_coverage.update(supports)
    if evidence_coverage != task_ids:
        raise ValueError("applicability evidence must cover every plan task")
    if len(strategy) > 8_000:
        raise ValueError("execution strategy exceeds 8,000 characters")
    change_coverage: set[str] = set()
    for item in changes:
        path = str(item.get("path", "")).strip()
        intent = str(item.get("intent", "")).strip()
        supports = {str(value).strip().upper() for value in item.get("supports_tasks", ())}
        if not path or not intent or not supports:
            raise ValueError("expected changes require path, intent, and supported tasks")
        if supports - task_ids:
            raise ValueError("expected changes reference a task outside this plan")
        change_coverage.update(supports)
    # Analysis-only and test-only plans are valid without a mutation claim.
    # The store must never invent a path merely to satisfy persistence.


class StateStore:
    """One coordinator-owned SQLite journal, safe across restarts and threads."""

    def __init__(self, workspace: str | os.PathLike[str], path: str | os.PathLike[str] | None = None) -> None:
        self.workspace = Path(workspace).resolve(strict=True)
        if not self.workspace.is_dir():
            raise StateStoreError("workspace must be a directory")
        if path is None:
            state_dir = self.workspace / ".coding-agent"
            state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                state_dir.resolve(strict=True).relative_to(self.workspace)
            except (ValueError, OSError) as exc:
                raise StateStoreError("agent state directory escapes the workspace") from exc
            self.path = state_dir / "state.db"
            self._install_git_exclude()
        else:
            self.path = Path(path).resolve(strict=False)
        self._lock = RLock()
        try:
            self._connection = sqlite3.connect(
                self.path,
                timeout=30,
                isolation_level=None,
                check_same_thread=False,
            )
        except sqlite3.DatabaseError as exc:
            raise StateCorruptionError(f"cannot open state database: {exc}") from exc
        self._connection.row_factory = sqlite3.Row
        try:
            self._initialize()
            self._remove_legacy_recovery_baselines()
        except Exception:
            self._connection.close()
            raise

    def _install_git_exclude(self) -> None:
        """Keep local state out of git status without editing tracked files."""
        git_dir = self.workspace / ".git"
        try:
            if not git_dir.is_dir():
                return  # Includes linked worktrees where .git is a file.
            git_dir.resolve(strict=True).relative_to(self.workspace)
            info_dir = git_dir / "info"
            info_dir.mkdir(parents=True, exist_ok=True)
            info_dir.resolve(strict=True).relative_to(self.workspace)
            exclude = info_dir / "exclude"
            if exclude.exists():
                exclude.resolve(strict=True).relative_to(self.workspace)
                original = exclude.read_text(encoding="utf-8")
            else:
                original = ""
            pattern = "/.coding-agent/"
            if pattern in {line.strip() for line in original.splitlines()}:
                return
            separator = "" if not original or original.endswith(("\n", "\r")) else "\n"
            updated = original + separator + pattern + "\n"
            temporary = exclude.with_name(f".exclude.agent-{os.getpid()}-{new_id('tmp')}")
            try:
                with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                    handle.write(updated)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, exclude)
            finally:
                try:
                    temporary.unlink()
                except FileNotFoundError:
                    pass
        except (OSError, UnicodeError, ValueError):
            # Git integration is a UX convenience, never a reason to lose state.
            return

    def _initialize(self) -> None:
        try:
            with self._lock:
                self._connection.execute("PRAGMA foreign_keys=ON")
                self._connection.execute("PRAGMA busy_timeout=30000")
                self._connection.execute("PRAGMA journal_mode=WAL")
                self._connection.execute("PRAGMA synchronous=FULL")
                existing = self._connection.execute("PRAGMA user_version").fetchone()[0]
                if existing > SCHEMA_VERSION:
                    raise StateStoreError(
                        f"state schema {existing} is newer than supported schema {SCHEMA_VERSION}"
                    )
                if existing < 1:
                    self._migrate_v1()
                    existing = 1
                if existing < 2:
                    self._migrate_v2()
                    existing = 2
                if existing < 3:
                    self._migrate_v3()
                    existing = 3
                if existing < 4:
                    self._migrate_v4()
                    existing = 4
                if existing < 5:
                    self._migrate_v5()
                    existing = 5
                if existing < 6:
                    self._migrate_v6()
                    existing = 6
                if existing < 7:
                    self._migrate_v7()
                    existing = 7
                if existing < 8:
                    self._migrate_v8()
                    existing = 8
                if existing < 9:
                    self._migrate_v9()
                    existing = 9
                if existing < 10:
                    self._migrate_v10()
                    existing = 10
                if existing < 11:
                    self._migrate_v11()
                    existing = 11
                if existing < 12:
                    self._migrate_v12()
                    existing = 12
                if existing < 13:
                    self._migrate_v13()
                    existing = 13
                if existing < 14:
                    self._migrate_v14()
                    existing = 14
                if existing < 15:
                    self._migrate_v15()
                    existing = 15
                if existing < 16:
                    self._migrate_v16()
                    existing = 16
                if existing < 17:
                    self._migrate_v17()
                    existing = 17
                if existing < 18:
                    self._migrate_v18()
                journal_columns = {
                    str(row[1])
                    for row in self._connection.execute(
                        "PRAGMA table_info(mutation_journal)"
                    ).fetchall()
                }
                if journal_columns and "post_hash" not in journal_columns:
                    self._connection.execute(
                        "ALTER TABLE mutation_journal ADD COLUMN post_hash TEXT"
                    )
                self._connection.execute(
                    "UPDATE managed_resources SET status='stale',updated_at=? WHERE status IN ('running','ready')",
                    (_iso(utc_now()),),
                )
                self._connection.execute(
                    "UPDATE session_actions SET status='uncertain',result_summary=?,completed_at=? WHERE status='running'",
                    ("Interrupted before the harness recorded a terminal result; inspect workspace state before retrying.", _iso(utc_now())),
                )
                self._connection.execute(
                    "UPDATE queued_prompts SET status='pending',started_at=NULL "
                    "WHERE status='running' AND goal_id IS NULL"
                )
                # General Sleep (``on``) is a durable, narrowly governed
                # preference for AUTO/session-safe checks.  Legacy
                # ``running`` states and deeper Ultra profiles carried broader
                # assumptions and must be reset on restart.
                self._connection.execute(
                    "UPDATE workflow_sessions SET ultra_profile='standard',"
                    "sleep_state=CASE WHEN sleep_state IN ('off','on') THEN sleep_state ELSE 'off' END "
                    "WHERE ultra_profile<>'standard' OR sleep_state NOT IN ('off','on')"
                )
                # Local reasoning/tool calls can legitimately take several
                # minutes.  Ten minutes still detects abandoned processes
                # promptly without misclassifying an active Gemma generation.
                stale_before = utc_now() - timedelta(seconds=600)
                self._connection.execute(
                    "UPDATE scheduled_agent_actions AS action SET status=?,lease_token='',"
                    "lease_expires_at=NULL,error=CASE WHEN error='' THEN ? ELSE error END,"
                    "updated_at=? WHERE status=? AND NOT EXISTS ("
                    "SELECT 1 FROM ultra_runs AS run "
                    "JOIN goal_outcome_contracts AS outcome ON outcome.goal_id=run.goal_id "
                    "WHERE run.id=action.ultra_run_id AND outcome.state=? "
                    "AND outcome.heartbeat_at IS NOT NULL AND outcome.heartbeat_at>=?)",
                    (
                        NextActionStatus.RECOVERING.value,
                        "Process stopped before the durable action reached a terminal checkpoint.",
                        _iso(utc_now()),
                        NextActionStatus.RUNNING.value,
                        GoalOutcomeState.RUNNING.value,
                        _iso(stale_before),
                    ),
                )
                self._connection.execute(
                    "UPDATE goal_outcome_contracts SET state=?,recovery_count=recovery_count+1,"
                    "updated_at=? WHERE state=? AND (heartbeat_at IS NULL OR heartbeat_at<?)",
                    (
                        GoalOutcomeState.RECOVERING.value,
                        _iso(utc_now()),
                        GoalOutcomeState.RUNNING.value,
                        _iso(stale_before),
                    ),
                )
                self._fts5_available = self._ensure_brain_fts()
                self._repository_fts5_available = self._ensure_repository_fts()
                check = self._connection.execute("PRAGMA quick_check").fetchone()[0]
                if check != "ok":
                    raise StateCorruptionError(f"state database integrity check failed: {check}")
        except sqlite3.DatabaseError as exc:
            raise StateCorruptionError(f"state database initialization failed: {exc}") from exc

    def _migrate_v1(self) -> None:
        schema = """
        CREATE TABLE IF NOT EXISTS goals (
            id TEXT PRIMARY KEY,
            objective TEXT NOT NULL,
            success_criteria_json TEXT NOT NULL,
            constraints_json TEXT NOT NULL,
            status TEXT NOT NULL,
            active_plan_revision INTEGER,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS plans (
            id TEXT PRIMARY KEY,
            goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
            revision INTEGER NOT NULL,
            summary TEXT NOT NULL,
            status TEXT NOT NULL,
            proposed_by TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            accepted_by TEXT,
            accepted_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(goal_id, revision)
        );
        CREATE TABLE IF NOT EXISTS tasks (
            plan_id TEXT NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
            task_id TEXT NOT NULL,
            goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
            plan_revision INTEGER NOT NULL,
            parent_id TEXT,
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            status TEXT NOT NULL,
            depends_on_json TEXT NOT NULL,
            acceptance_json TEXT NOT NULL,
            verification_json TEXT NOT NULL,
            role_json TEXT NOT NULL,
            mode TEXT NOT NULL,
            risk TEXT NOT NULL,
            priority INTEGER NOT NULL,
            attempts INTEGER NOT NULL,
            origin TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY(plan_id, task_id)
        );
        CREATE TABLE IF NOT EXISTS evidence (
            id TEXT PRIMARY KEY,
            goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
            plan_revision INTEGER,
            task_id TEXT,
            kind TEXT NOT NULL,
            summary TEXT NOT NULL,
            artifact_uri TEXT,
            data_json TEXT NOT NULL,
            created_by TEXT NOT NULL,
            verified INTEGER NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS delegations (
            id TEXT PRIMARY KEY,
            goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
            task_id TEXT NOT NULL,
            plan_revision INTEGER NOT NULL,
            parent_id TEXT,
            worker_id TEXT,
            brief TEXT NOT NULL,
            role_json TEXT NOT NULL,
            status TEXT NOT NULL,
            attempt INTEGER NOT NULL,
            result_summary TEXT,
            error TEXT,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS approvals (
            id TEXT PRIMARY KEY,
            goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
            plan_id TEXT NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
            revision INTEGER NOT NULL,
            fingerprint TEXT NOT NULL,
            approved_by TEXT NOT NULL,
            approved_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS actions (
            id TEXT PRIMARY KEY,
            goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
            task_id TEXT,
            tool_name TEXT NOT NULL,
            args_hash TEXT NOT NULL,
            args_json TEXT NOT NULL,
            risk TEXT NOT NULL,
            mutating INTEGER NOT NULL,
            status TEXT NOT NULL,
            result_summary TEXT,
            started_at TEXT NOT NULL,
            completed_at TEXT
        );
        CREATE TABLE IF NOT EXISTS events (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT NOT NULL UNIQUE,
            event_type TEXT NOT NULL,
            goal_id TEXT,
            entity_type TEXT,
            entity_id TEXT,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_goals_status ON goals(status, updated_at);
        CREATE INDEX IF NOT EXISTS idx_plans_goal_revision ON plans(goal_id, revision);
        CREATE INDEX IF NOT EXISTS idx_tasks_goal_revision ON tasks(goal_id, plan_revision);
        CREATE INDEX IF NOT EXISTS idx_evidence_goal ON evidence(goal_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_delegations_goal ON delegations(goal_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_actions_status ON actions(status, started_at);
        CREATE INDEX IF NOT EXISTS idx_events_goal_sequence ON events(goal_id, sequence);
        PRAGMA user_version=1;
        """
        self._connection.executescript("BEGIN IMMEDIATE;" + schema + "COMMIT;")

    def _migrate_v2(self) -> None:
        schema = """
        BEGIN IMMEDIATE;
        ALTER TABLE plans ADD COLUMN applicability_json TEXT NOT NULL DEFAULT '[]';
        ALTER TABLE plans ADD COLUMN execution_strategy TEXT NOT NULL DEFAULT '';
        ALTER TABLE plans ADD COLUMN expected_changes_json TEXT NOT NULL DEFAULT '[]';
        PRAGMA user_version=2;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _migrate_v3(self) -> None:
        """Install ULTRA state alongside the stable v1/v2 goal journal."""
        schema = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS ultra_runs (
            id TEXT PRIMARY KEY,
            goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            execution_class TEXT NOT NULL,
            access_level TEXT NOT NULL,
            concurrency INTEGER NOT NULL,
            phase TEXT NOT NULL,
            status TEXT NOT NULL,
            goal_spec_json TEXT,
            architecture_spec_json TEXT,
            plan_revision INTEGER,
            master_plan_fingerprint TEXT NOT NULL DEFAULT '',
            master_approved INTEGER NOT NULL DEFAULT 0,
            master_approved_by TEXT,
            master_approved_at TEXT,
            config_json TEXT NOT NULL,
            error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS work_nodes (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            parent_id TEXT REFERENCES work_nodes(id) ON DELETE CASCADE,
            master_task_id TEXT,
            kind TEXT NOT NULL,
            title TEXT NOT NULL,
            objective TEXT NOT NULL,
            status TEXT NOT NULL,
            depth INTEGER NOT NULL,
            position INTEGER NOT NULL,
            depends_on_json TEXT NOT NULL,
            contract_json TEXT NOT NULL,
            assigned_role TEXT NOT NULL,
            attempts INTEGER NOT NULL,
            max_attempts INTEGER NOT NULL,
            result_json TEXT,
            error TEXT,
            checkpoint TEXT NOT NULL DEFAULT '',
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS agent_runs (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT REFERENCES work_nodes(id) ON DELETE SET NULL,
            role TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            phase TEXT NOT NULL,
            status TEXT NOT NULL,
            attempt INTEGER NOT NULL,
            usage_json TEXT NOT NULL,
            result_json TEXT,
            error TEXT,
            prompt_trace_id TEXT,
            side_effects INTEGER NOT NULL DEFAULT 0,
            started_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            finished_at TEXT
        );
        CREATE TABLE IF NOT EXISTS brain_entries (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
            work_node_id TEXT REFERENCES work_nodes(id) ON DELETE SET NULL,
            agent_run_id TEXT REFERENCES agent_runs(id) ON DELETE SET NULL,
            section TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            data_json TEXT NOT NULL,
            role TEXT,
            version INTEGER NOT NULL,
            supersedes_id TEXT REFERENCES brain_entries(id) ON DELETE SET NULL,
            expires_at TEXT,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(ultra_run_id, section, title, role, version)
        );
        CREATE TABLE IF NOT EXISTS artifacts (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT REFERENCES work_nodes(id) ON DELETE SET NULL,
            agent_run_id TEXT REFERENCES agent_runs(id) ON DELETE SET NULL,
            kind TEXT NOT NULL,
            uri TEXT NOT NULL,
            path TEXT,
            content_hash TEXT,
            pre_write_hash TEXT,
            evidence_json TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS prompt_traces (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT REFERENCES work_nodes(id) ON DELETE SET NULL,
            agent_run_id TEXT REFERENCES agent_runs(id) ON DELETE SET NULL,
            role TEXT NOT NULL,
            system_prompt_blob BLOB NOT NULL,
            context_blob BLOB NOT NULL,
            self_prompt_blob BLOB NOT NULL,
            compression TEXT NOT NULL,
            raw_size INTEGER NOT NULL,
            stored_size INTEGER NOT NULL,
            redacted INTEGER NOT NULL,
            truncated INTEGER NOT NULL,
            reasoning_summary TEXT NOT NULL,
            insights_json TEXT NOT NULL,
            omitted_json TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS memory_access (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT REFERENCES work_nodes(id) ON DELETE SET NULL,
            agent_run_id TEXT REFERENCES agent_runs(id) ON DELETE SET NULL,
            brain_entry_id TEXT REFERENCES brain_entries(id) ON DELETE SET NULL,
            direction TEXT NOT NULL,
            query TEXT NOT NULL,
            score REAL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS resource_leases (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT NOT NULL REFERENCES work_nodes(id) ON DELETE CASCADE,
            agent_run_id TEXT REFERENCES agent_runs(id) ON DELETE SET NULL,
            normalized_path TEXT NOT NULL,
            pre_write_hash TEXT,
            status TEXT NOT NULL,
            acquired_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            released_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_ultra_runs_goal ON ultra_runs(goal_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_ultra_runs_status ON ultra_runs(status, updated_at);
        CREATE INDEX IF NOT EXISTS idx_work_nodes_run_parent ON work_nodes(ultra_run_id, parent_id, position);
        CREATE INDEX IF NOT EXISTS idx_work_nodes_run_status ON work_nodes(ultra_run_id, status, position);
        CREATE INDEX IF NOT EXISTS idx_agent_runs_run_status ON agent_runs(ultra_run_id, status, updated_at);
        CREATE INDEX IF NOT EXISTS idx_brain_entries_lookup ON brain_entries(ultra_run_id, section, role, updated_at);
        CREATE INDEX IF NOT EXISTS idx_artifacts_node ON artifacts(ultra_run_id, work_node_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_traces_run ON prompt_traces(ultra_run_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_memory_access_run ON memory_access(ultra_run_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_leases_active ON resource_leases(ultra_run_id, status, normalized_path, expires_at);
        PRAGMA user_version=3;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _migrate_v4(self) -> None:
        """Add quality/change-set state without rewriting legacy Plan/Goal rows."""

        schema = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS workflow_sessions (
            id TEXT PRIMARY KEY,
            goal_id TEXT REFERENCES goals(id) ON DELETE CASCADE,
            session_mode TEXT NOT NULL,
            plan_state TEXT NOT NULL,
            run_state TEXT NOT NULL,
            ultra_profile TEXT NOT NULL,
            sleep_state TEXT NOT NULL,
            state_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS quality_policies (
            ultra_run_id TEXT PRIMARY KEY REFERENCES ultra_runs(id) ON DELETE CASCADE,
            version INTEGER NOT NULL,
            master_plan_fingerprint TEXT NOT NULL,
            policy_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS agent_registry (
            runtime_id TEXT PRIMARY KEY,
            ultra_run_id TEXT REFERENCES ultra_runs(id) ON DELETE CASCADE,
            display_index INTEGER NOT NULL,
            role TEXT NOT NULL,
            assigned_id TEXT,
            state TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            parent_runtime_id TEXT REFERENCES agent_registry(runtime_id) ON DELETE SET NULL,
            message_stream_json TEXT NOT NULL,
            prompt_trace_refs_json TEXT NOT NULL,
            tool_call_refs_json TEXT NOT NULL,
            evidence_refs_json TEXT NOT NULL,
            blocker TEXT,
            failure_reason TEXT,
            usage_json TEXT NOT NULL,
            started_at TEXT,
            ended_at TEXT,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS change_sets (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            responsible_agent_id TEXT NOT NULL,
            parent_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            status TEXT NOT NULL,
            changed_files_json TEXT NOT NULL,
            pre_hashes_json TEXT NOT NULL,
            post_hashes_json TEXT NOT NULL,
            diff TEXT NOT NULL,
            mutation_commands_json TEXT NOT NULL,
            shell_created_files_json TEXT NOT NULL,
            verification_evidence_json TEXT NOT NULL,
            review_status_json TEXT NOT NULL,
            integration_status TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS mutation_ledger (
            id TEXT PRIMARY KEY,
            change_set_id TEXT NOT NULL REFERENCES change_sets(id) ON DELETE CASCADE,
            mutation_kind TEXT NOT NULL,
            path TEXT,
            command TEXT,
            pre_hash TEXT,
            post_hash TEXT,
            status TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS quality_findings (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            version INTEGER NOT NULL,
            principle_id TEXT NOT NULL,
            category TEXT NOT NULL,
            severity TEXT NOT NULL,
            path TEXT NOT NULL,
            location TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            evidence_json TEXT NOT NULL,
            remediation TEXT NOT NULL,
            acceptance_json TEXT NOT NULL,
            verification_json TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            status TEXT NOT NULL,
            repair_node_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(ultra_run_id, fingerprint)
        );
        CREATE TABLE IF NOT EXISTS quality_cycles (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            version INTEGER NOT NULL,
            kind TEXT NOT NULL,
            attempt INTEGER NOT NULL,
            approach_fingerprint TEXT NOT NULL,
            inputs_json TEXT NOT NULL,
            outputs_json TEXT NOT NULL,
            metrics_json TEXT NOT NULL,
            result TEXT NOT NULL,
            blocker TEXT,
            started_at TEXT NOT NULL,
            ended_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_change_sets_run_status ON change_sets(ultra_run_id,status,updated_at);
        CREATE INDEX IF NOT EXISTS idx_agent_registry_run_state ON agent_registry(ultra_run_id,state,display_index);
        CREATE INDEX IF NOT EXISTS idx_mutation_change_set ON mutation_ledger(change_set_id,created_at);
        CREATE INDEX IF NOT EXISTS idx_findings_run_status ON quality_findings(ultra_run_id,status,severity);
        CREATE INDEX IF NOT EXISTS idx_cycles_run_kind ON quality_cycles(ultra_run_id,kind,started_at);
        PRAGMA user_version=4;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _migrate_v5(self) -> None:
        """Add durable ordinary-Chat messages, artifacts, actions, and resources."""

        schema = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS chat_messages (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL REFERENCES workflow_sessions(id) ON DELETE CASCADE,
            message_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id,sequence);
        CREATE TABLE IF NOT EXISTS chat_artifacts (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES workflow_sessions(id) ON DELETE CASCADE,
            kind TEXT NOT NULL,
            language TEXT NOT NULL,
            suggested_name TEXT NOT NULL,
            content_blob BLOB NOT NULL,
            compression TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            byte_size INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(session_id,content_hash)
        );
        CREATE INDEX IF NOT EXISTS idx_chat_artifacts_session ON chat_artifacts(session_id,created_at);
        CREATE TABLE IF NOT EXISTS session_actions (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES workflow_sessions(id) ON DELETE CASCADE,
            tool_name TEXT NOT NULL,
            args_hash TEXT NOT NULL,
            args_json TEXT NOT NULL,
            risk TEXT NOT NULL,
            mutating INTEGER NOT NULL,
            status TEXT NOT NULL,
            result_summary TEXT,
            changed_paths_json TEXT NOT NULL,
            started_at TEXT NOT NULL,
            completed_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_session_actions ON session_actions(session_id,started_at);
        CREATE TABLE IF NOT EXISTS managed_resources (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES workflow_sessions(id) ON DELETE CASCADE,
            kind TEXT NOT NULL,
            status TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        PRAGMA user_version=5;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _migrate_v6(self) -> None:
        """Add project-wide learning memory and first-class benchmark records."""

        schema = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS project_memories (
            id TEXT PRIMARY KEY,
            source_ultra_run_id TEXT REFERENCES ultra_runs(id) ON DELETE SET NULL,
            source_brain_entry_id TEXT REFERENCES brain_entries(id) ON DELETE SET NULL,
            goal_fingerprint TEXT NOT NULL,
            section TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            confidence REAL NOT NULL,
            evidence_refs_json TEXT NOT NULL,
            reuse_count INTEGER NOT NULL DEFAULT 0,
            superseded_by TEXT REFERENCES project_memories(id) ON DELETE SET NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(section,title,goal_fingerprint)
        );
        CREATE INDEX IF NOT EXISTS idx_project_memories_lookup ON project_memories(section,updated_at);
        CREATE INDEX IF NOT EXISTS idx_project_memories_confidence ON project_memories(confidence,reuse_count,updated_at);
        CREATE TABLE IF NOT EXISTS benchmark_runs (
            id TEXT PRIMARY KEY,
            suite_name TEXT NOT NULL,
            scenario_name TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            ultra_run_id TEXT REFERENCES ultra_runs(id) ON DELETE SET NULL,
            inputs_json TEXT NOT NULL,
            metrics_json TEXT NOT NULL,
            scores_json TEXT NOT NULL,
            result TEXT NOT NULL,
            artifact_refs_json TEXT NOT NULL,
            blocker TEXT,
            started_at TEXT NOT NULL,
            ended_at TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_benchmark_runs_suite ON benchmark_runs(suite_name,scenario_name,created_at);
        CREATE INDEX IF NOT EXISTS idx_benchmark_runs_model ON benchmark_runs(provider,model,created_at);
        PRAGMA user_version=6;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _migrate_v7(self) -> None:
        """Add formal swarm messaging, voting, and consensus records."""

        schema = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS swarm_messages (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            protocol_version INTEGER NOT NULL,
            sender_agent_id TEXT NOT NULL,
            recipient_agent_id TEXT NOT NULL,
            message_type TEXT NOT NULL,
            topic TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            confidence REAL NOT NULL,
            correlation_id TEXT NOT NULL,
            parent_message_id TEXT REFERENCES swarm_messages(id) ON DELETE SET NULL,
            created_at TEXT NOT NULL,
            consumed_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_swarm_messages_inbox ON swarm_messages(ultra_run_id,recipient_agent_id,created_at);
        CREATE INDEX IF NOT EXISTS idx_swarm_messages_topic ON swarm_messages(ultra_run_id,topic,created_at);
        CREATE TABLE IF NOT EXISTS consensus_rounds (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            topic TEXT NOT NULL,
            leader_agent_id TEXT NOT NULL,
            quorum INTEGER NOT NULL,
            status TEXT NOT NULL,
            decision_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            closed_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_consensus_rounds_run ON consensus_rounds(ultra_run_id,status,created_at);
        CREATE TABLE IF NOT EXISTS consensus_votes (
            round_id TEXT NOT NULL REFERENCES consensus_rounds(id) ON DELETE CASCADE,
            voter_agent_id TEXT NOT NULL,
            verdict TEXT NOT NULL,
            confidence REAL NOT NULL,
            rationale TEXT NOT NULL,
            evidence_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY(round_id,voter_agent_id)
        );
        PRAGMA user_version=7;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _migrate_v8(self) -> None:
        """Install the shared intake and recursive component-package journal."""

        existing_swarm_columns = {
            str(row[1]) for row in self._connection.execute("PRAGMA table_info(swarm_messages)")
        }
        swarm_column_definitions = {
            "fencing_token": "INTEGER NOT NULL DEFAULT 0",
            "deadline": "TEXT",
            "evidence_json": "TEXT NOT NULL DEFAULT '[]'",
            "schema_name": "TEXT NOT NULL DEFAULT 'SwarmMessageV1'",
        }
        missing_swarm_alters = "\n".join(
            f"ALTER TABLE swarm_messages ADD COLUMN {name} {definition};"
            for name, definition in swarm_column_definitions.items()
            if name not in existing_swarm_columns
        )
        schema = f"""
        BEGIN IMMEDIATE;
        {missing_swarm_alters}
        CREATE TABLE IF NOT EXISTS intake_sessions (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES workflow_sessions(id) ON DELETE CASCADE,
            original_input TEXT NOT NULL,
            brief_json TEXT NOT NULL,
            complexity_json TEXT NOT NULL,
            requested_mode TEXT NOT NULL,
            routed_mode TEXT NOT NULL,
            route_reason TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_intake_session_status
            ON intake_sessions(session_id,status,updated_at);
        CREATE TABLE IF NOT EXISTS intake_questions (
            id TEXT NOT NULL,
            intake_id TEXT NOT NULL REFERENCES intake_sessions(id) ON DELETE CASCADE,
            position INTEGER NOT NULL,
            header TEXT NOT NULL,
            question TEXT NOT NULL,
            options_json TEXT NOT NULL,
            allow_freeform INTEGER NOT NULL,
            reason TEXT NOT NULL,
            answer TEXT,
            answer_source TEXT,
            answered_at TEXT,
            PRIMARY KEY(intake_id,id)
        );
        CREATE INDEX IF NOT EXISTS idx_intake_questions_pending
            ON intake_questions(intake_id,position,answered_at);
        CREATE TABLE IF NOT EXISTS specialist_profiles (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT REFERENCES work_nodes(id) ON DELETE CASCADE,
            parent_profile_id TEXT REFERENCES specialist_profiles(id) ON DELETE SET NULL,
            mission TEXT NOT NULL,
            expertise_json TEXT NOT NULL,
            context_json TEXT NOT NULL,
            owned_interfaces_json TEXT NOT NULL,
            deliverable TEXT NOT NULL,
            quality_rubric_json TEXT NOT NULL,
            dependencies_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_specialist_profiles_run
            ON specialist_profiles(ultra_run_id,work_node_id,created_at);
        CREATE TABLE IF NOT EXISTS component_packages (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT NOT NULL REFERENCES work_nodes(id) ON DELETE CASCADE,
            parent_package_id TEXT REFERENCES component_packages(id) ON DELETE SET NULL,
            version INTEGER NOT NULL,
            status TEXT NOT NULL,
            implementation_json TEXT NOT NULL,
            interface_json TEXT NOT NULL,
            tests_json TEXT NOT NULL,
            preview_json TEXT NOT NULL,
            dependencies_json TEXT NOT NULL,
            evidence_json TEXT NOT NULL,
            quality_json TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(ultra_run_id,work_node_id,version)
        );
        CREATE INDEX IF NOT EXISTS idx_component_packages_node
            ON component_packages(ultra_run_id,work_node_id,version);
        CREATE TABLE IF NOT EXISTS node_quality_targets (
            work_node_id TEXT PRIMARY KEY REFERENCES work_nodes(id) ON DELETE CASCADE,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            target_json TEXT NOT NULL,
            cycle_scores_json TEXT NOT NULL,
            status TEXT NOT NULL,
            best_score REAL NOT NULL,
            plateau_count INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS coordinator_leases (
            ultra_run_id TEXT PRIMARY KEY REFERENCES ultra_runs(id) ON DELETE CASCADE,
            leader_agent_id TEXT NOT NULL,
            fencing_token INTEGER NOT NULL,
            expires_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS repository_files (
            workspace_id TEXT NOT NULL,
            path TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            parser_confidence REAL NOT NULL,
            provenance_json TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY(workspace_id,path)
        );
        CREATE TABLE IF NOT EXISTS repository_symbols (
            workspace_id TEXT NOT NULL,
            path TEXT NOT NULL,
            kind TEXT NOT NULL,
            name TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            file_hash TEXT NOT NULL,
            text TEXT NOT NULL,
            confidence REAL NOT NULL,
            provenance TEXT NOT NULL,
            PRIMARY KEY(workspace_id,path,kind,name,start_line)
        );
        CREATE INDEX IF NOT EXISTS idx_repository_symbols_name
            ON repository_symbols(workspace_id,name,kind);
        CREATE TABLE IF NOT EXISTS repository_edges (
            workspace_id TEXT NOT NULL,
            path TEXT NOT NULL,
            kind TEXT NOT NULL,
            source TEXT NOT NULL,
            target TEXT NOT NULL,
            line INTEGER NOT NULL,
            text TEXT NOT NULL,
            confidence REAL NOT NULL,
            provenance TEXT NOT NULL,
            PRIMARY KEY(workspace_id,path,kind,source,target,line)
        );
        CREATE INDEX IF NOT EXISTS idx_repository_edges_graph
            ON repository_edges(workspace_id,kind,source,target);
        CREATE TABLE IF NOT EXISTS repository_owners (
            workspace_id TEXT NOT NULL,
            path TEXT NOT NULL,
            owner TEXT NOT NULL,
            source TEXT NOT NULL,
            confidence REAL NOT NULL,
            PRIMARY KEY(workspace_id,path,owner,source)
        );
        CREATE TABLE IF NOT EXISTS repository_embeddings (
            workspace_id TEXT NOT NULL,
            path TEXT NOT NULL,
            kind TEXT NOT NULL,
            name TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            model TEXT NOT NULL,
            dimensions INTEGER NOT NULL,
            vector_blob BLOB NOT NULL,
            file_hash TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY(workspace_id,path,kind,name,start_line,model)
        );
        UPDATE workflow_sessions
           SET session_mode='normal'
         WHERE session_mode IN ('chat','plan','goal','manual','default','auto','agent');
        PRAGMA user_version=8;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _migrate_v9(self) -> None:
        """Install materialized packages and truthful visual-evaluation evidence."""

        component_columns = {
            str(row[1])
            for row in self._connection.execute("PRAGMA table_info(component_packages)")
        }
        alters = []
        if "schema_name" not in component_columns:
            alters.append(
                "ALTER TABLE component_packages ADD COLUMN schema_name TEXT "
                "NOT NULL DEFAULT 'ComponentPackageV1';"
            )
        if "revision_lineage_json" not in component_columns:
            alters.append(
                "ALTER TABLE component_packages ADD COLUMN revision_lineage_json TEXT "
                "NOT NULL DEFAULT '[]';"
            )
        benchmark_columns = {
            str(row[1])
            for row in self._connection.execute("PRAGMA table_info(benchmark_runs)")
        }
        if "evaluation_authority" not in benchmark_columns:
            alters.append(
                "ALTER TABLE benchmark_runs ADD COLUMN evaluation_authority TEXT "
                "NOT NULL DEFAULT 'legacy_heuristic';"
            )
        schema = f"""
        BEGIN IMMEDIATE;
        {' '.join(alters)}
        CREATE TABLE IF NOT EXISTS prompt_completeness (
            intake_id TEXT PRIMARY KEY REFERENCES intake_sessions(id) ON DELETE CASCADE,
            completeness_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS component_files (
            package_id TEXT NOT NULL REFERENCES component_packages(id) ON DELETE CASCADE,
            path TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            size INTEGER NOT NULL,
            media_type TEXT NOT NULL,
            role TEXT NOT NULL,
            staging_root TEXT NOT NULL,
            PRIMARY KEY(package_id,path)
        );
        CREATE INDEX IF NOT EXISTS idx_component_files_hash
            ON component_files(content_hash,package_id);
        CREATE TABLE IF NOT EXISTS interface_contracts (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT NOT NULL REFERENCES work_nodes(id) ON DELETE CASCADE,
            version INTEGER NOT NULL,
            contract_json TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(ultra_run_id,work_node_id,version)
        );
        CREATE TABLE IF NOT EXISTS visual_evaluations (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT REFERENCES work_nodes(id) ON DELETE CASCADE,
            package_id TEXT REFERENCES component_packages(id) ON DELETE CASCADE,
            evaluator TEXT NOT NULL,
            model TEXT NOT NULL,
            status TEXT NOT NULL,
            verdict_json TEXT NOT NULL,
            screenshot_hash TEXT NOT NULL,
            context_fingerprint TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_visual_evaluations_target
            ON visual_evaluations(ultra_run_id,work_node_id,package_id,created_at);
        CREATE TABLE IF NOT EXISTS pairwise_visual_comparisons (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT REFERENCES work_nodes(id) ON DELETE CASCADE,
            evaluator TEXT NOT NULL,
            model TEXT NOT NULL,
            candidate_hash TEXT NOT NULL,
            baseline_hash TEXT NOT NULL,
            preferred TEXT NOT NULL,
            comparison_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS package_consumption_evidence (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            assembler_node_id TEXT NOT NULL REFERENCES work_nodes(id) ON DELETE CASCADE,
            package_id TEXT NOT NULL REFERENCES component_packages(id) ON DELETE CASCADE,
            passed INTEGER NOT NULL,
            evidence_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_package_consumption_assembler
            ON package_consumption_evidence(ultra_run_id,assembler_node_id,passed);
        PRAGMA user_version=9;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _migrate_v10(self) -> None:
        """Add outcome-level acceptance, heartbeats, and controlled optimization."""

        schema = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS goal_outcome_contracts (
            goal_id TEXT PRIMARY KEY REFERENCES goals(id) ON DELETE CASCADE,
            ultra_run_id TEXT REFERENCES ultra_runs(id) ON DELETE SET NULL,
            contract_json TEXT NOT NULL,
            state TEXT NOT NULL,
            process_token TEXT NOT NULL,
            heartbeat_at TEXT,
            recovery_count INTEGER NOT NULL DEFAULT 0,
            final_decision_json TEXT NOT NULL DEFAULT '{}',
            accepted_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_goal_outcomes_state
            ON goal_outcome_contracts(state,heartbeat_at,updated_at);
        CREATE TABLE IF NOT EXISTS optimization_experiments (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT REFERENCES work_nodes(id) ON DELETE SET NULL,
            variable TEXT NOT NULL,
            hypothesis TEXT NOT NULL,
            baseline_json TEXT NOT NULL,
            candidate_json TEXT NOT NULL,
            before_score REAL NOT NULL,
            after_score REAL NOT NULL,
            delta REAL NOT NULL,
            outcome TEXT NOT NULL,
            evidence_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_optimization_node
            ON optimization_experiments(ultra_run_id,work_node_id,created_at);
        CREATE TABLE IF NOT EXISTS final_acceptance_evidence (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            kind TEXT NOT NULL,
            authority TEXT NOT NULL,
            passed INTEGER NOT NULL,
            score REAL NOT NULL,
            critical_findings INTEGER NOT NULL,
            artifact_hash TEXT NOT NULL,
            details_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_final_acceptance_evidence
            ON final_acceptance_evidence(ultra_run_id,kind,authority,created_at);
        PRAGMA user_version=10;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _migrate_v11(self) -> None:
        """Persist specialist memory snapshots and resumable next actions."""

        schema = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS agent_memory_snapshots (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT REFERENCES work_nodes(id) ON DELETE CASCADE,
            role TEXT NOT NULL,
            revision INTEGER NOT NULL,
            snapshot_json TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(ultra_run_id,work_node_id,role,revision)
        );
        CREATE INDEX IF NOT EXISTS idx_agent_memory_latest
            ON agent_memory_snapshots(ultra_run_id,work_node_id,role,revision DESC);
        CREATE TABLE IF NOT EXISTS scheduled_agent_actions (
            id TEXT PRIMARY KEY,
            ultra_run_id TEXT NOT NULL REFERENCES ultra_runs(id) ON DELETE CASCADE,
            work_node_id TEXT REFERENCES work_nodes(id) ON DELETE CASCADE,
            agent_run_id TEXT,
            role TEXT NOT NULL,
            phase TEXT NOT NULL,
            sequence INTEGER NOT NULL,
            status TEXT NOT NULL,
            packet_json TEXT NOT NULL,
            context_fingerprint TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            lease_token TEXT NOT NULL DEFAULT '',
            lease_expires_at TEXT,
            error TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            completed_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_scheduled_actions_ready
            ON scheduled_agent_actions(ultra_run_id,status,sequence,created_at);
        CREATE INDEX IF NOT EXISTS idx_scheduled_actions_node
            ON scheduled_agent_actions(ultra_run_id,work_node_id,role,phase,created_at);
        PRAGMA user_version=11;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _migrate_v12(self) -> None:
        """Persist editable plan documents and idempotent timeline metadata."""

        columns = {
            str(row[1])
            for row in self._connection.execute("PRAGMA table_info(chat_messages)").fetchall()
        }
        alters = []
        if "event_key" not in columns:
            alters.append("ALTER TABLE chat_messages ADD COLUMN event_key TEXT")
        if "run_id" not in columns:
            alters.append("ALTER TABLE chat_messages ADD COLUMN run_id TEXT NOT NULL DEFAULT ''")
        if "visibility" not in columns:
            alters.append("ALTER TABLE chat_messages ADD COLUMN visibility TEXT NOT NULL DEFAULT 'transcript'")
        schema = "\n".join(alters)
        with self.transaction() as connection:
            for statement in alters:
                connection.execute(statement)
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_chat_messages_event_key "
                "ON chat_messages(session_id,event_key) WHERE event_key IS NOT NULL"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS plan_documents ("
                "plan_id TEXT PRIMARY KEY REFERENCES plans(id) ON DELETE CASCADE,"
                "goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,"
                "revision INTEGER NOT NULL,format_version INTEGER NOT NULL,"
                "content TEXT NOT NULL,content_hash TEXT NOT NULL,edited_by TEXT NOT NULL,"
                "created_at TEXT NOT NULL,UNIQUE(goal_id,revision))"
            )
            connection.execute("PRAGMA user_version=12")

    def _migrate_v13(self) -> None:
        """Add session-scoped goals and the immutable durable prompt queue."""

        goal_columns = {
            str(row[1])
            for row in self._connection.execute("PRAGMA table_info(goals)").fetchall()
        }
        with self.transaction() as connection:
            if "session_id" not in goal_columns:
                connection.execute(
                    "ALTER TABLE goals ADD COLUMN session_id TEXT "
                    "REFERENCES workflow_sessions(id) ON DELETE SET NULL"
                )
            now = _iso(utc_now())
            connection.execute(
                "INSERT INTO workflow_sessions("
                "id,goal_id,session_mode,plan_state,run_state,ultra_profile,"
                "sleep_state,state_json,updated_at) VALUES(?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO NOTHING",
                (
                    DEFAULT_SESSION_ID,
                    None,
                    "normal",
                    "none",
                    "idle",
                    "standard",
                    "off",
                    "{}",
                    now,
                ),
            )
            connection.execute(
                "UPDATE goals SET session_id=? WHERE session_id IS NULL OR session_id=''",
                (DEFAULT_SESSION_ID,),
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_goals_session_status "
                "ON goals(session_id,status,created_at)"
            )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_goals_one_unfinished_per_session "
                "ON goals(session_id) WHERE status NOT IN "
                "('completed','cancelled')"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS queued_prompts ("
                "id TEXT PRIMARY KEY,"
                "session_id TEXT NOT NULL REFERENCES workflow_sessions(id) ON DELETE CASCADE,"
                "sequence INTEGER NOT NULL,"
                "prompt_text TEXT NOT NULL,"
                "mode TEXT NOT NULL CHECK(mode IN ('plan','normal','ultra')),"
                "status TEXT NOT NULL CHECK(status IN "
                "('pending','running','completed','blocked','cancelled')),"
                "goal_id TEXT REFERENCES goals(id) ON DELETE SET NULL,"
                "error TEXT NOT NULL DEFAULT '',"
                "created_at TEXT NOT NULL,"
                "started_at TEXT,"
                "completed_at TEXT,"
                "UNIQUE(session_id,sequence))"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_queued_prompts_ready "
                "ON queued_prompts(session_id,status,sequence)"
            )
            connection.execute("PRAGMA user_version=13")

    def _migrate_v14(self) -> None:
        """Invalidate unfinished pre-semantic plans and add mutation journals."""

        now = _iso(utc_now())
        with self.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS mutation_journal ("
                "id TEXT PRIMARY KEY,"
                "goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,"
                "task_id TEXT,"
                "path TEXT NOT NULL,"
                "pre_hash TEXT,"
                "post_hash TEXT,"
                "original_bytes BLOB,"
                "status TEXT NOT NULL CHECK(status IN "
                "('prepared','applied','rolled_back','released')),"
                "created_at TEXT NOT NULL,"
                "updated_at TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_mutation_journal_goal "
                "ON mutation_journal(goal_id,status,created_at)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS legacy_recovery_cleanup ("
                "run_id TEXT PRIMARY KEY,"
                "baseline_path TEXT NOT NULL,"
                "size_bytes INTEGER NOT NULL,"
                "recorded_at TEXT NOT NULL,"
                "removed_at TEXT)"
            )
            rows = connection.execute(
                "SELECT id,metadata_json FROM goals WHERE status NOT IN "
                "('completed','cancelled')"
            ).fetchall()
            goal_ids: list[str] = []
            for row in rows:
                metadata = _loads(row["metadata_json"], {})
                metadata.update(
                    {
                        "legacy_semantics_invalidated": True,
                        "semantic_checkpoint": "inspection_required",
                        "waiting_question": (
                            "This unfinished plan predates the repository-grounded "
                            "semantic contract. Resume to inspect and replan."
                        ),
                        "resume_status": GoalStatus.DISCOVERING.value,
                    }
                )
                connection.execute(
                    "UPDATE goals SET status=?,active_plan_revision=NULL,"
                    "metadata_json=?,updated_at=? WHERE id=?",
                    (GoalStatus.PAUSED.value, _json(metadata), now, row["id"]),
                )
                connection.execute(
                    "UPDATE plans SET status=? WHERE goal_id=? AND status IN "
                    "('draft','pending_approval','accepted')",
                    (PlanStatus.SUPERSEDED.value, row["id"]),
                )
                goal_ids.append(str(row["id"]))
            if goal_ids:
                placeholders = ",".join("?" for _ in goal_ids)
                connection.execute(
                    f"UPDATE workflow_sessions SET plan_state='none',"
                    "run_state='blocked',updated_at=? WHERE goal_id IN "
                    f"({placeholders})",
                    (now, *goal_ids),
                )
            connection.execute("PRAGMA user_version=14")

    def _migrate_v15(self) -> None:
        """Add a monotonic revision to workflow-session projections.

        The revision is deliberately additive.  Existing callers can keep
        using ``save_workflow_session`` while new reducers can reject stale
        writes and keep Web/terminal projections on the same durable version.
        """

        columns = {
            str(row[1])
            for row in self._connection.execute(
                "PRAGMA table_info(workflow_sessions)"
            ).fetchall()
        }
        with self.transaction() as connection:
            if "revision" not in columns:
                connection.execute(
                    "ALTER TABLE workflow_sessions ADD COLUMN revision INTEGER NOT NULL DEFAULT 0"
                )
            connection.execute(
                "UPDATE workflow_sessions SET revision=0 WHERE revision IS NULL"
            )
            # Repair the exact stale projection seen in the live local run:
            # the Goal row survived while an older full-row session write
            # cleared ``goal_id``.  Rebind only when there is one unfinished
            # Goal for the session; history and terminal Goals are untouched.
            terminal = tuple(status.value for status in TERMINAL_GOAL_STATUSES)
            placeholders = ",".join("?" for _ in terminal)
            sessions = connection.execute(
                "SELECT id FROM workflow_sessions WHERE goal_id IS NULL"
            ).fetchall()
            for session in sessions:
                candidate = connection.execute(
                    f"SELECT id FROM goals WHERE session_id=? "
                    f"AND status NOT IN ({placeholders}) "
                    "ORDER BY updated_at DESC,id DESC LIMIT 1",
                    (str(session["id"]), *terminal),
                ).fetchone()
                if candidate is not None:
                    connection.execute(
                        "UPDATE workflow_sessions SET goal_id=?,revision=revision+1,updated_at=? WHERE id=?",
                        (str(candidate["id"]), _iso(utc_now()), str(session["id"])),
                    )
                    self._event(
                        connection,
                        "workflow.goal_rebound",
                        goal_id=str(candidate["id"]),
                        entity_type="workflow_session",
                        entity_id=str(session["id"]),
                        payload={"reason": "migration_repaired_stale_goal_projection"},
                    )
            connection.execute("PRAGMA user_version=15")

    def _migrate_v16(self) -> None:
        """Add immutable, revisioned post-run Advanced Tracing snapshots."""

        schema = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS advanced_trace_snapshots (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES workflow_sessions(id) ON DELETE CASCADE,
            goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
            ultra_run_id TEXT REFERENCES ultra_runs(id) ON DELETE SET NULL,
            revision INTEGER NOT NULL,
            terminal_status TEXT NOT NULL,
            cutoff_sequence INTEGER NOT NULL,
            payload_blob BLOB NOT NULL,
            compression TEXT NOT NULL,
            payload_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(goal_id, revision)
        );
        CREATE INDEX IF NOT EXISTS idx_advanced_trace_goal
            ON advanced_trace_snapshots(goal_id,revision,created_at);
        PRAGMA user_version=16;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _migrate_v17(self) -> None:
        """Add cross-workflow orchestration experiments and worker attribution."""

        schema = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS orchestration_experiments (
            id TEXT PRIMARY KEY,
            goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
            ultra_run_id TEXT REFERENCES ultra_runs(id) ON DELETE SET NULL,
            unit_id TEXT NOT NULL,
            arm TEXT NOT NULL,
            model_fingerprint TEXT NOT NULL,
            policy_fingerprint TEXT NOT NULL,
            task_class TEXT NOT NULL,
            baseline_score REAL NOT NULL,
            candidate_score REAL NOT NULL,
            score_delta REAL NOT NULL,
            success INTEGER NOT NULL,
            false_completion INTEGER NOT NULL,
            model_calls INTEGER NOT NULL,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            latency_ms INTEGER NOT NULL,
            gpu_ms INTEGER NOT NULL,
            causal INTEGER NOT NULL,
            matched_benchmark INTEGER NOT NULL,
            metrics_json TEXT NOT NULL,
            evidence_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_orchestration_goal
            ON orchestration_experiments(goal_id,unit_id,created_at);
        CREATE INDEX IF NOT EXISTS idx_orchestration_comparison
            ON orchestration_experiments(model_fingerprint,task_class,arm,created_at);
        CREATE TABLE IF NOT EXISTS worker_contributions (
            id TEXT PRIMARY KEY,
            experiment_id TEXT NOT NULL REFERENCES orchestration_experiments(id) ON DELETE CASCADE,
            worker_id TEXT NOT NULL,
            delegation_id TEXT REFERENCES delegations(id) ON DELETE SET NULL,
            agent_run_id TEXT REFERENCES agent_runs(id) ON DELETE SET NULL,
            role TEXT NOT NULL,
            task_class TEXT NOT NULL,
            model_fingerprint TEXT NOT NULL,
            outcome TEXT NOT NULL,
            approach_fingerprint TEXT NOT NULL,
            evidence_novelty REAL NOT NULL,
            verified_findings INTEGER NOT NULL,
            false_findings INTEGER NOT NULL,
            accepted_fixes INTEGER NOT NULL,
            score_delta REAL NOT NULL,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            latency_ms INTEGER NOT NULL,
            claims_json TEXT NOT NULL,
            evidence_json TEXT NOT NULL,
            reason TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_worker_contribution_experiment
            ON worker_contributions(experiment_id,created_at);
        CREATE INDEX IF NOT EXISTS idx_worker_contribution_learning
            ON worker_contributions(model_fingerprint,task_class,role,outcome,created_at);
        CREATE INDEX IF NOT EXISTS idx_worker_contribution_approach
            ON worker_contributions(experiment_id,approach_fingerprint);
        PRAGMA user_version=17;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _migrate_v18(self) -> None:
        """Add durable public reasoning, deduplicated recovery, and owner state."""

        schema = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS reasoning_cycles (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES workflow_sessions(id) ON DELETE CASCADE,
            goal_id TEXT REFERENCES goals(id) ON DELETE CASCADE,
            plan_revision INTEGER,
            task_id TEXT,
            parent_cycle_id TEXT REFERENCES reasoning_cycles(id) ON DELETE SET NULL,
            actor_kind TEXT NOT NULL,
            actor_id TEXT NOT NULL,
            intent TEXT NOT NULL,
            basis TEXT NOT NULL,
            expected_evidence TEXT NOT NULL,
            verification_strategy TEXT NOT NULL,
            execution_mode TEXT NOT NULL,
            target TEXT NOT NULL,
            state TEXT NOT NULL,
            action_count INTEGER NOT NULL,
            observed_result TEXT NOT NULL,
            evidence_refs_json TEXT NOT NULL,
            verdict TEXT NOT NULL,
            next_decision TEXT NOT NULL,
            version INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            completed_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_reasoning_cycle_session
            ON reasoning_cycles(session_id,created_at,id);
        CREATE INDEX IF NOT EXISTS idx_reasoning_cycle_goal_actor
            ON reasoning_cycles(goal_id,actor_id,state,updated_at);
        CREATE TABLE IF NOT EXISTS reasoning_cycle_links (
            cycle_id TEXT NOT NULL REFERENCES reasoning_cycles(id) ON DELETE CASCADE,
            entity_kind TEXT NOT NULL,
            entity_id TEXT NOT NULL,
            relation TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY(cycle_id,entity_kind,entity_id,relation)
        );
        CREATE INDEX IF NOT EXISTS idx_reasoning_cycle_link_entity
            ON reasoning_cycle_links(entity_kind,entity_id);
        CREATE TABLE IF NOT EXISTS recovery_attempts (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES workflow_sessions(id) ON DELETE CASCADE,
            goal_id TEXT REFERENCES goals(id) ON DELETE CASCADE,
            stage TEXT NOT NULL,
            checkpoint_fingerprint TEXT NOT NULL,
            input_fingerprint TEXT NOT NULL,
            output_fingerprint TEXT NOT NULL,
            model_fingerprint TEXT NOT NULL,
            strategy TEXT NOT NULL,
            strategy_fingerprint TEXT NOT NULL,
            source_run_id TEXT NOT NULL,
            mutation_sequence INTEGER NOT NULL,
            outcome TEXT NOT NULL,
            error TEXT NOT NULL,
            retry_not_before REAL,
            external_state_fingerprint TEXT NOT NULL,
            version INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            UNIQUE(
                session_id,checkpoint_fingerprint,input_fingerprint,
                model_fingerprint,strategy_fingerprint,external_state_fingerprint
            )
        );
        CREATE INDEX IF NOT EXISTS idx_recovery_attempt_stage
            ON recovery_attempts(session_id,stage,created_at);
        CREATE TABLE IF NOT EXISTS workflow_execution_leases (
            session_id TEXT PRIMARY KEY REFERENCES workflow_sessions(id) ON DELETE CASCADE,
            goal_id TEXT REFERENCES goals(id) ON DELETE CASCADE,
            owner_id TEXT NOT NULL,
            process_id INTEGER NOT NULL,
            host TEXT NOT NULL,
            stage TEXT NOT NULL,
            action_id TEXT NOT NULL,
            lease_state TEXT NOT NULL,
            heartbeat_at REAL NOT NULL,
            expires_at REAL NOT NULL,
            resume_metadata_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chat_attachments (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES workflow_sessions(id) ON DELETE CASCADE,
            filename TEXT NOT NULL,
            mime_type TEXT NOT NULL,
            byte_size INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            storage_path TEXT NOT NULL,
            model_fingerprint TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            consumed_at TEXT,
            UNIQUE(session_id,sha256,model_fingerprint)
        );
        CREATE INDEX IF NOT EXISTS idx_chat_attachments_session
            ON chat_attachments(session_id,status,created_at);
        PRAGMA user_version=18;
        COMMIT;
        """
        self._connection.executescript(schema)

    def _remove_legacy_recovery_baselines(self) -> None:
        """Remove only recorded full-copy baselines under agent-owned state."""

        recovery_root = (self.workspace / ".coding-agent" / "recovery").resolve(strict=False)
        if not recovery_root.is_dir():
            return
        try:
            recovery_root.relative_to(self.workspace)
        except ValueError:
            return
        for baseline in recovery_root.rglob("baseline"):
            if not baseline.is_dir():
                continue
            resolved = baseline.resolve(strict=True)
            try:
                resolved.relative_to(recovery_root)
            except ValueError:
                continue
            size = sum(
                path.stat().st_size
                for path in resolved.rglob("*")
                if path.is_file()
            )
            run_id = resolved.parent.name
            with self.transaction() as connection:
                connection.execute(
                    "INSERT INTO legacy_recovery_cleanup("
                    "run_id,baseline_path,size_bytes,recorded_at,removed_at"
                    ") VALUES(?,?,?,?,NULL) ON CONFLICT(run_id) DO NOTHING",
                    (
                        run_id,
                        resolved.relative_to(self.workspace).as_posix(),
                        size,
                        _iso(utc_now()),
                    ),
                )
            def clear_readonly_and_retry(
                function: Any,
                path: str,
                _error: BaseException,
            ) -> None:
                os.chmod(path, stat.S_IWRITE)
                function(path)

            try:
                shutil.rmtree(resolved, onexc=clear_readonly_and_retry)
            except OSError:
                # The audit row remains with removed_at=NULL, so a later open
                # resumes this exact target without blocking all durable state.
                continue
            with self.transaction() as connection:
                connection.execute(
                    "UPDATE legacy_recovery_cleanup SET removed_at=? WHERE run_id=?",
                    (_iso(utc_now()), run_id),
                )

    def _ensure_brain_fts(self) -> bool:
        """Enable FTS5 when SQLite provides it; LIKE search remains portable."""
        try:
            self._connection.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS brain_entries_fts USING fts5("
                "entry_id UNINDEXED,title,content,section,role)"
            )
            count = self._connection.execute("SELECT COUNT(*) FROM brain_entries_fts").fetchone()[0]
            if not count:
                self._connection.execute(
                    "INSERT INTO brain_entries_fts(entry_id,title,content,section,role) "
                    "SELECT id,title,content,section,COALESCE(role,'') FROM brain_entries"
                )
            return True
        except sqlite3.OperationalError:
            return False

    def _ensure_repository_fts(self) -> bool:
        try:
            self._connection.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS repository_symbols_fts USING fts5("
                "workspace_id UNINDEXED,path UNINDEXED,kind,name,text)"
            )
            return True
        except sqlite3.OperationalError:
            return False

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                yield self._connection
                self._connection.execute("COMMIT")
            except BaseException:
                # KeyboardInterrupt/SystemExit can arrive while Ctrl+C is
                # checkpointing a live workflow. SQLite must still leave the
                # explicit transaction before the outer shutdown handler makes
                # its second best-effort checkpoint.
                try:
                    self._connection.execute("ROLLBACK")
                except sqlite3.DatabaseError:
                    pass
                raise

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> "StateStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _event(
        self,
        connection: sqlite3.Connection,
        event_type: str,
        *,
        goal_id: str | None = None,
        entity_type: str | None = None,
        entity_id: str | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> RuntimeEvent:
        event = RuntimeEvent(
            event_type=event_type,
            goal_id=goal_id,
            entity_type=entity_type,
            entity_id=entity_id,
            payload=dict(payload or {}),
        )
        cursor = connection.execute(
            "INSERT INTO events(event_id,event_type,goal_id,entity_type,entity_id,payload_json,created_at) VALUES(?,?,?,?,?,?,?)",
            (event.id, event.event_type, goal_id, entity_type, entity_id, _json(event.payload), _iso(event.created_at)),
        )
        return replace(event, sequence=cursor.lastrowid)

    def append_event(
        self,
        event_type: str,
        *,
        goal_id: str | None = None,
        entity_type: str | None = None,
        entity_id: str | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> RuntimeEvent:
        with self.transaction() as connection:
            return self._event(
                connection,
                event_type,
                goal_id=goal_id,
                entity_type=entity_type,
                entity_id=entity_id,
                payload=payload,
            )

    @staticmethod
    def _reasoning_cycle_from_row(row: sqlite3.Row) -> ReasoningCycleV1:
        return ReasoningCycleV1(
            id=row["id"],
            session_id=row["session_id"],
            goal_id=row["goal_id"],
            plan_revision=row["plan_revision"],
            task_id=row["task_id"],
            parent_cycle_id=row["parent_cycle_id"],
            actor_kind=row["actor_kind"],
            actor_id=row["actor_id"],
            intent=row["intent"],
            basis=row["basis"],
            expected_evidence=row["expected_evidence"],
            verification_strategy=row["verification_strategy"],
            execution_mode=row["execution_mode"],
            target=row["target"],
            state=ReasoningCycleState(row["state"]),
            action_count=int(row["action_count"]),
            observed_result=row["observed_result"],
            evidence_refs=tuple(_loads(row["evidence_refs_json"], [])),
            verdict=row["verdict"],
            next_decision=row["next_decision"],
            version=int(row["version"]),
            created_at=_dt(row["created_at"]),
            updated_at=_dt(row["updated_at"]),
            completed_at=_dt(row["completed_at"]),
        )

    def create_reasoning_cycle(
        self,
        *,
        session_id: str,
        actor_id: str,
        intent: str,
        basis: str,
        expected_evidence: str,
        verification_strategy: str,
        goal_id: str | None = None,
        plan_revision: int | None = None,
        task_id: str | None = None,
        parent_cycle_id: str | None = None,
        actor_kind: str = "coordinator",
        execution_mode: str = "direct",
        target: str = "",
    ) -> ReasoningCycleV1:
        item = ReasoningCycleV1(
            id=new_id("reasoning-cycle"),
            session_id=str(session_id),
            goal_id=goal_id,
            plan_revision=plan_revision,
            task_id=task_id,
            parent_cycle_id=parent_cycle_id,
            actor_kind=str(actor_kind),
            actor_id=str(actor_id),
            intent=intent,
            basis=basis,
            expected_evidence=expected_evidence,
            verification_strategy=verification_strategy,
            execution_mode=execution_mode,
            target=str(target),
        )
        with self.transaction() as connection:
            open_row = connection.execute(
                "SELECT id,state FROM reasoning_cycles WHERE session_id=? AND actor_id=? "
                "AND state NOT IN ('confirmed','partial','failed','superseded') "
                "ORDER BY created_at DESC,id DESC LIMIT 1",
                (item.session_id, item.actor_id),
            ).fetchone()
            if open_row is not None:
                raise StateStoreError(
                    f"actor {item.actor_id} already has open reasoning cycle {open_row['id']}"
                )
            connection.execute(
                "INSERT INTO reasoning_cycles("
                "id,session_id,goal_id,plan_revision,task_id,parent_cycle_id,actor_kind,actor_id,"
                "intent,basis,expected_evidence,verification_strategy,execution_mode,target,state,"
                "action_count,observed_result,evidence_refs_json,verdict,next_decision,version,"
                "created_at,updated_at,completed_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    item.id, item.session_id, item.goal_id, item.plan_revision, item.task_id,
                    item.parent_cycle_id, item.actor_kind, item.actor_id, item.intent, item.basis,
                    item.expected_evidence, item.verification_strategy, item.execution_mode,
                    item.target, item.state.value, item.action_count, item.observed_result,
                    _json(item.evidence_refs), item.verdict, item.next_decision, item.version,
                    _iso(item.created_at), _iso(item.updated_at), None,
                ),
            )
            self._event(
                connection,
                "reasoning_cycle.started",
                goal_id=item.goal_id,
                entity_type="reasoning_cycle",
                entity_id=item.id,
                payload={
                    "cycle_id": item.id,
                    "actor": item.actor_id,
                    "actor_kind": item.actor_kind,
                    "intent": item.intent,
                    "basis": item.basis,
                    "expected_evidence": item.expected_evidence,
                    "verification_strategy": item.verification_strategy,
                    "execution_mode": item.execution_mode,
                    "target": item.target,
                    "state": item.state.value,
                    "task_id": item.task_id,
                },
            )
        return item

    def get_reasoning_cycle(self, cycle_id: str) -> ReasoningCycleV1:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM reasoning_cycles WHERE id=?", (str(cycle_id),)
            ).fetchone()
        if row is None:
            raise NotFoundError(f"reasoning cycle not found: {cycle_id}")
        return self._reasoning_cycle_from_row(row)

    def get_open_reasoning_cycle(
        self,
        session_id: str,
        actor_id: str,
    ) -> ReasoningCycleV1 | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM reasoning_cycles WHERE session_id=? AND actor_id=? "
                "AND state NOT IN ('confirmed','partial','failed','superseded') "
                "ORDER BY created_at DESC,id DESC LIMIT 1",
                (str(session_id), str(actor_id)),
            ).fetchone()
        return self._reasoning_cycle_from_row(row) if row is not None else None

    def list_reasoning_cycles(
        self,
        session_id: str,
        *,
        goal_id: str | None = None,
        limit: int = 500,
    ) -> tuple[ReasoningCycleV1, ...]:
        sql = "SELECT * FROM reasoning_cycles WHERE session_id=?"
        params: list[Any] = [str(session_id)]
        if goal_id is not None:
            sql += " AND goal_id=?"
            params.append(str(goal_id))
        sql += " ORDER BY created_at,id LIMIT ?"
        params.append(max(1, min(int(limit), 5_000)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._reasoning_cycle_from_row(row) for row in rows)

    def transition_reasoning_cycle(
        self,
        cycle_id: str,
        state: ReasoningCycleState | str,
        *,
        observed_result: str | None = None,
        evidence_refs: Iterable[str] | None = None,
        verdict: str | None = None,
        next_decision: str | None = None,
        increment_actions: bool = False,
    ) -> ReasoningCycleV1:
        target = ReasoningCycleState(state)
        allowed = {
            ReasoningCycleState.ANNOUNCED: {
                ReasoningCycleState.EXECUTING,
                ReasoningCycleState.FAILED,
                ReasoningCycleState.SUPERSEDED,
            },
            ReasoningCycleState.EXECUTING: {
                ReasoningCycleState.EXECUTING,
                ReasoningCycleState.VERIFYING,
                ReasoningCycleState.PARTIAL,
                ReasoningCycleState.FAILED,
            },
            ReasoningCycleState.VERIFYING: {
                ReasoningCycleState.VERIFYING,
                ReasoningCycleState.CONFIRMED,
                ReasoningCycleState.PARTIAL,
                ReasoningCycleState.FAILED,
            },
        }
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM reasoning_cycles WHERE id=?", (str(cycle_id),)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"reasoning cycle not found: {cycle_id}")
            current = self._reasoning_cycle_from_row(row)
            if target not in allowed.get(current.state, set()):
                raise StateStoreError(
                    f"reasoning cycle cannot transition from {current.state.value} to {target.value}"
                )
            action_count = current.action_count + (1 if increment_actions else 0)
            if action_count > 3:
                raise StateStoreError("a logical reasoning cycle cannot execute more than three actions")
            now = utc_now()
            refs = (
                tuple(dict.fromkeys(str(item).strip() for item in evidence_refs if str(item).strip()))
                if evidence_refs is not None
                else current.evidence_refs
            )
            terminal = target in {
                ReasoningCycleState.CONFIRMED,
                ReasoningCycleState.PARTIAL,
                ReasoningCycleState.FAILED,
                ReasoningCycleState.SUPERSEDED,
            }
            connection.execute(
                "UPDATE reasoning_cycles SET state=?,action_count=?,observed_result=?,"
                "evidence_refs_json=?,verdict=?,next_decision=?,updated_at=?,completed_at=? WHERE id=?",
                (
                    target.value,
                    action_count,
                    str(observed_result if observed_result is not None else current.observed_result)[:8_000],
                    _json(refs),
                    str(verdict if verdict is not None else current.verdict)[:100],
                    str(next_decision if next_decision is not None else current.next_decision)[:2_000],
                    _iso(now),
                    _iso(now) if terminal else None,
                    current.id,
                ),
            )
            event_type = "reasoning_cycle.completed" if terminal else "reasoning_cycle.advanced"
            self._event(
                connection,
                event_type,
                goal_id=current.goal_id,
                entity_type="reasoning_cycle",
                entity_id=current.id,
                payload={
                    "cycle_id": current.id,
                    "actor": current.actor_id,
                    "from": current.state.value,
                    "state": target.value,
                    "action_count": action_count,
                    "observed_result": str(observed_result or "")[:2_000],
                    "evidence_refs": list(refs),
                    "verdict": str(verdict or ""),
                    "next_decision": str(next_decision or "")[:1_000],
                },
            )
        return self.get_reasoning_cycle(cycle_id)

    def link_reasoning_cycle(
        self,
        cycle_id: str,
        entity_kind: str,
        entity_id: str,
        *,
        relation: str,
    ) -> None:
        with self.transaction() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO reasoning_cycle_links("
                "cycle_id,entity_kind,entity_id,relation,created_at) VALUES(?,?,?,?,?)",
                (str(cycle_id), str(entity_kind), str(entity_id), str(relation), _iso(utc_now())),
            )

    def list_reasoning_cycle_links(self, cycle_id: str) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM reasoning_cycle_links WHERE cycle_id=? ORDER BY created_at,entity_kind,entity_id",
                (str(cycle_id),),
            ).fetchall()
        return tuple(dict(row) for row in rows)

    @staticmethod
    def _recovery_attempt_from_row(row: sqlite3.Row) -> RecoveryAttemptV1:
        return RecoveryAttemptV1(
            id=row["id"],
            session_id=row["session_id"],
            goal_id=row["goal_id"],
            stage=row["stage"],
            checkpoint_fingerprint=row["checkpoint_fingerprint"],
            input_fingerprint=row["input_fingerprint"],
            output_fingerprint=row["output_fingerprint"],
            model_fingerprint=row["model_fingerprint"],
            strategy=row["strategy"],
            strategy_fingerprint=row["strategy_fingerprint"],
            source_run_id=row["source_run_id"],
            mutation_sequence=int(row["mutation_sequence"]),
            outcome=RecoveryAttemptOutcome(row["outcome"]),
            error=row["error"],
            retry_not_before=row["retry_not_before"],
            external_state_fingerprint=row["external_state_fingerprint"],
            version=int(row["version"]),
            created_at=_dt(row["created_at"]),
            completed_at=_dt(row["completed_at"]),
        )

    def begin_recovery_attempt(
        self,
        *,
        session_id: str,
        stage: str,
        checkpoint_fingerprint: str,
        input_fingerprint: str,
        model_fingerprint: str,
        strategy: str,
        goal_id: str | None = None,
        source_run_id: str = "",
        mutation_sequence: int = 0,
        retry_not_before: float | None = None,
        external_state_fingerprint: str = "",
    ) -> RecoveryAttemptV1:
        strategy_fingerprint = RecoveryAttemptV1.fingerprint_for(
            checkpoint_fingerprint=checkpoint_fingerprint,
            input_fingerprint=input_fingerprint,
            model_fingerprint=model_fingerprint,
            strategy=strategy,
            external_state_fingerprint=external_state_fingerprint,
        )
        item = RecoveryAttemptV1(
            id=new_id("recovery-attempt"),
            session_id=str(session_id),
            goal_id=goal_id,
            stage=stage,
            checkpoint_fingerprint=str(checkpoint_fingerprint),
            input_fingerprint=str(input_fingerprint),
            model_fingerprint=str(model_fingerprint),
            strategy=strategy,
            strategy_fingerprint=strategy_fingerprint,
            source_run_id=str(source_run_id),
            mutation_sequence=int(mutation_sequence),
            retry_not_before=retry_not_before,
            external_state_fingerprint=str(external_state_fingerprint),
        )
        with self.transaction() as connection:
            duplicate = connection.execute(
                "SELECT id,outcome FROM recovery_attempts WHERE session_id=? "
                "AND checkpoint_fingerprint=? AND input_fingerprint=? AND model_fingerprint=? "
                "AND strategy_fingerprint=? AND external_state_fingerprint=?",
                (
                    item.session_id, item.checkpoint_fingerprint, item.input_fingerprint,
                    item.model_fingerprint, item.strategy_fingerprint,
                    item.external_state_fingerprint,
                ),
            ).fetchone()
            if duplicate is not None:
                raise StateStoreError(
                    "duplicate recovery attempt rejected; change packet, model, strategy, or external state "
                    f"(prior={duplicate['id']}, outcome={duplicate['outcome']})"
                )
            connection.execute(
                "INSERT INTO recovery_attempts("
                "id,session_id,goal_id,stage,checkpoint_fingerprint,input_fingerprint,"
                "output_fingerprint,model_fingerprint,strategy,strategy_fingerprint,source_run_id,"
                "mutation_sequence,outcome,error,retry_not_before,external_state_fingerprint,version,"
                "created_at,completed_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    item.id, item.session_id, item.goal_id, item.stage,
                    item.checkpoint_fingerprint, item.input_fingerprint, "",
                    item.model_fingerprint, item.strategy, item.strategy_fingerprint,
                    item.source_run_id, item.mutation_sequence, item.outcome.value, "",
                    item.retry_not_before, item.external_state_fingerprint, item.version,
                    _iso(item.created_at), None,
                ),
            )
            self._event(
                connection,
                "recovery.attempt_started",
                goal_id=item.goal_id,
                entity_type="recovery_attempt",
                entity_id=item.id,
                payload=item.to_dict(),
            )
        return item

    def complete_recovery_attempt(
        self,
        attempt_id: str,
        outcome: RecoveryAttemptOutcome | str,
        *,
        output_fingerprint: str = "",
        error: str = "",
        retry_not_before: float | None = None,
    ) -> RecoveryAttemptV1:
        target = RecoveryAttemptOutcome(outcome)
        now = utc_now()
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM recovery_attempts WHERE id=?", (str(attempt_id),)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"recovery attempt not found: {attempt_id}")
            connection.execute(
                "UPDATE recovery_attempts SET outcome=?,output_fingerprint=?,error=?,"
                "retry_not_before=?,completed_at=? WHERE id=?",
                (
                    target.value, str(output_fingerprint), str(error)[:4_000],
                    retry_not_before, _iso(now), str(attempt_id),
                ),
            )
            self._event(
                connection,
                "recovery.attempt_completed",
                goal_id=row["goal_id"],
                entity_type="recovery_attempt",
                entity_id=str(attempt_id),
                payload={
                    "attempt_id": str(attempt_id),
                    "stage": row["stage"],
                    "strategy": row["strategy"],
                    "outcome": target.value,
                    "retry_not_before": retry_not_before,
                    "workspace_mutated": int(row["mutation_sequence"]) > 0,
                },
            )
        with self._lock:
            updated = self._connection.execute(
                "SELECT * FROM recovery_attempts WHERE id=?", (str(attempt_id),)
            ).fetchone()
        return self._recovery_attempt_from_row(updated)

    def list_recovery_attempts(
        self,
        session_id: str,
        *,
        stage: str | None = None,
        limit: int = 500,
    ) -> tuple[RecoveryAttemptV1, ...]:
        sql = "SELECT * FROM recovery_attempts WHERE session_id=?"
        params: list[Any] = [str(session_id)]
        if stage is not None:
            sql += " AND stage=?"
            params.append(str(stage))
        sql += " ORDER BY created_at,id LIMIT ?"
        params.append(max(1, min(int(limit), 5_000)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._recovery_attempt_from_row(row) for row in rows)

    def get_workflow_execution_lease(
        self, session_id: str
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM workflow_execution_leases WHERE session_id=?",
                (str(session_id),),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["worker_id"] = result.pop("owner_id")
        result["resume_metadata"] = _loads(
            str(result.pop("resume_metadata_json") or "{}"), {}
        )
        result["lease_kind"] = "workflow"
        return result

    def claim_workflow_execution_lease(
        self,
        *,
        session_id: str,
        owner_id: str,
        process_id: int,
        host: str,
        stage: str,
        heartbeat_at: float,
        expires_at: float,
        goal_id: str | None = None,
        action_id: str = "",
        resume_metadata: Mapping[str, Any] | None = None,
        allow_unexpired_takeover: bool = False,
    ) -> bool:
        """Atomically acquire an absent, expired, released, or self-owned lease."""

        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM workflow_execution_leases WHERE session_id=?",
                (str(session_id),),
            ).fetchone()
            if row is not None:
                foreign_live = bool(
                    str(row["owner_id"]) != str(owner_id)
                    and str(row["lease_state"]) == "active"
                    and float(row["expires_at"] or 0.0) > float(heartbeat_at)
                )
                if foreign_live and not allow_unexpired_takeover:
                    return False
            connection.execute(
                "INSERT INTO workflow_execution_leases("
                "session_id,goal_id,owner_id,process_id,host,stage,action_id,lease_state,"
                "heartbeat_at,expires_at,resume_metadata_json) VALUES(?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(session_id) DO UPDATE SET goal_id=excluded.goal_id,"
                "owner_id=excluded.owner_id,process_id=excluded.process_id,host=excluded.host,"
                "stage=excluded.stage,action_id=excluded.action_id,lease_state='active',"
                "heartbeat_at=excluded.heartbeat_at,expires_at=excluded.expires_at,"
                "resume_metadata_json=excluded.resume_metadata_json",
                (
                    str(session_id), goal_id, str(owner_id), int(process_id), str(host),
                    str(stage), str(action_id), "active", float(heartbeat_at),
                    float(expires_at), _json(dict(resume_metadata or {})),
                ),
            )
            self._event(
                connection,
                "execution_lease.claimed",
                goal_id=goal_id,
                entity_type="execution_lease",
                entity_id=str(session_id),
                payload={
                    "owner_id": str(owner_id),
                    "stage": str(stage),
                    "heartbeat_at": float(heartbeat_at),
                    "expires_at": float(expires_at),
                },
            )
        return True

    def renew_workflow_execution_lease(
        self,
        *,
        session_id: str,
        owner_id: str,
        stage: str,
        heartbeat_at: float,
        expires_at: float,
        action_id: str = "",
        goal_id: str | None = None,
        resume_metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT owner_id FROM workflow_execution_leases WHERE session_id=?",
                (str(session_id),),
            ).fetchone()
            if row is None or str(row["owner_id"]) != str(owner_id):
                return False
            connection.execute(
                "UPDATE workflow_execution_leases SET goal_id=?,stage=?,action_id=?,"
                "lease_state='active',heartbeat_at=?,expires_at=?,resume_metadata_json=? "
                "WHERE session_id=? AND owner_id=?",
                (
                    goal_id, str(stage), str(action_id), float(heartbeat_at),
                    float(expires_at), _json(dict(resume_metadata or {})),
                    str(session_id), str(owner_id),
                ),
            )
        return True

    def release_workflow_execution_lease(
        self,
        *,
        session_id: str,
        owner_id: str,
        stage: str,
        lease_state: str = "released",
        heartbeat_at: float,
        resume_metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT goal_id,owner_id FROM workflow_execution_leases WHERE session_id=?",
                (str(session_id),),
            ).fetchone()
            if row is None or str(row["owner_id"]) != str(owner_id):
                return False
            connection.execute(
                "UPDATE workflow_execution_leases SET stage=?,lease_state=?,heartbeat_at=?,"
                "expires_at=?,resume_metadata_json=? WHERE session_id=? AND owner_id=?",
                (
                    str(stage), str(lease_state), float(heartbeat_at),
                    float(heartbeat_at), _json(dict(resume_metadata or {})),
                    str(session_id), str(owner_id),
                ),
            )
            self._event(
                connection,
                "execution_lease.released",
                goal_id=row["goal_id"],
                entity_type="execution_lease",
                entity_id=str(session_id),
                payload={
                    "owner_id": str(owner_id),
                    "stage": str(stage),
                    "lease_state": str(lease_state),
                },
            )
        return True

    def save_chat_attachment(
        self,
        *,
        attachment_id: str,
        session_id: str,
        filename: str,
        mime_type: str,
        byte_size: int,
        sha256: str,
        storage_path: str,
        model_fingerprint: str,
        status: str = "ready",
    ) -> dict[str, Any]:
        now = utc_now()
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO chat_attachments("
                "id,session_id,filename,mime_type,byte_size,sha256,storage_path,"
                "model_fingerprint,status,created_at,consumed_at) VALUES(?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(session_id,sha256,model_fingerprint) DO UPDATE SET "
                "filename=excluded.filename,mime_type=excluded.mime_type,"
                "byte_size=excluded.byte_size,storage_path=excluded.storage_path,"
                "status=excluded.status",
                (
                    str(attachment_id), str(session_id), str(filename),
                    str(mime_type), int(byte_size), str(sha256), str(storage_path),
                    str(model_fingerprint), str(status), _iso(now), None,
                ),
            )
            row = connection.execute(
                "SELECT * FROM chat_attachments WHERE session_id=? AND sha256=? "
                "AND model_fingerprint=?",
                (str(session_id), str(sha256), str(model_fingerprint)),
            ).fetchone()
            self._event(
                connection,
                "chat_attachment.saved",
                entity_type="chat_attachment",
                entity_id=str(row["id"]),
                payload={
                    "session_id": str(session_id),
                    "mime_type": str(mime_type),
                    "byte_size": int(byte_size),
                    "sha256": str(sha256),
                    "model_fingerprint": str(model_fingerprint),
                },
            )
        return dict(row)

    def list_chat_attachments(
        self,
        session_id: str,
        *,
        status: str | None = None,
        limit: int = 100,
    ) -> tuple[dict[str, Any], ...]:
        sql = "SELECT * FROM chat_attachments WHERE session_id=?"
        params: list[Any] = [str(session_id)]
        if status is not None:
            sql += " AND status=?"
            params.append(str(status))
        sql += " ORDER BY created_at,id LIMIT ?"
        params.append(max(1, min(int(limit), 500)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(dict(row) for row in rows)

    def consume_chat_attachments(
        self,
        session_id: str,
        attachment_ids: Iterable[str],
    ) -> None:
        ids = tuple(dict.fromkeys(str(item) for item in attachment_ids if str(item)))
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self.transaction() as connection:
            connection.execute(
                f"UPDATE chat_attachments SET status='consumed',consumed_at=? "
                f"WHERE session_id=? AND id IN ({placeholders})",
                (_iso(utc_now()), str(session_id), *ids),
            )

    def create_goal(
        self,
        objective: str,
        *,
        session_id: str = DEFAULT_SESSION_ID,
        success_criteria: Iterable[str] = (),
        constraints: Iterable[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> Goal:
        objective = str(objective)
        if not objective.strip():
            raise ValueError("goal objective must not be empty")
        if "\x00" in objective:
            raise ValueError("goal objective must not contain NUL bytes")
        if len(objective) > 20_000:
            raise ValueError("goal objective exceeds 20,000 characters")
        with self.transaction() as connection:
            terminal = tuple(status.value for status in TERMINAL_GOAL_STATUSES)
            placeholders = ",".join("?" for _ in terminal)
            active = connection.execute(
                f"SELECT id FROM goals WHERE session_id=? "
                f"AND status NOT IN ({placeholders}) LIMIT 1",
                (str(session_id), *terminal),
            ).fetchone()
            if active:
                raise ActiveGoalError(
                    f"unfinished goal already exists in session {session_id}: {active['id']}"
                )
            goal = Goal(
                id=new_id("goal"),
                objective=objective,
                success_criteria=tuple(str(item) for item in success_criteria),
                constraints=tuple(str(item) for item in constraints),
                metadata=dict(metadata or {}),
            )
            connection.execute(
                "INSERT INTO goals("
                "id,objective,success_criteria_json,constraints_json,status,"
                "active_plan_revision,metadata_json,created_at,updated_at,session_id"
                ") VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    goal.id,
                    goal.objective,
                    _json(goal.success_criteria),
                    _json(goal.constraints),
                    goal.status.value,
                    goal.active_plan_revision,
                    _json(goal.metadata),
                    _iso(goal.created_at),
                    _iso(goal.updated_at),
                    str(session_id),
                ),
            )
            self._event(connection, "goal.created", goal_id=goal.id, entity_type="goal", entity_id=goal.id, payload={"objective": goal.objective})
            return goal

    def create_goal_and_bind_workflow_session(
        self,
        objective: str,
        *,
        session_id: str = DEFAULT_SESSION_ID,
        success_criteria: Iterable[str] = (),
        constraints: Iterable[str] = (),
        metadata: Mapping[str, Any] | None = None,
        session_mode: str = "normal",
        plan_state: str = "inspecting",
        run_state: str = "planning",
        ultra_profile: str = "standard",
        sleep_state: str = "off",
        state: Mapping[str, Any] | None = None,
        expected_revision: int | None = None,
        complete_semantic_turn_id: str | None = None,
        initial_status: GoalStatus = GoalStatus.DISCOVERING,
    ) -> tuple[Goal, dict[str, Any]]:
        """Create a Goal and publish its workflow-session binding atomically.

        Semantic dispatch used to create the Goal, save the session, and then
        complete the pending turn in three independent transactions.  A stale
        writer could consequently put ``goal_id`` back to NULL or expose an
        older phase.  This boundary owns the durable hand-off and optionally
        closes the exact semantic turn in the same transaction.
        """

        objective = str(objective)
        if not objective.strip():
            raise ValueError("goal objective must not be empty")
        if "\x00" in objective:
            raise ValueError("goal objective must not contain NUL bytes")
        if len(objective) > 20_000:
            raise ValueError("goal objective exceeds 20,000 characters")
        target_status = GoalStatus(initial_status)
        with self.transaction() as connection:
            session_row = connection.execute(
                "SELECT * FROM workflow_sessions WHERE id=?", (str(session_id),)
            ).fetchone()
            if session_row is None:
                raise NotFoundError(f"workflow session not found: {session_id}")
            current_revision = int(session_row["revision"] or 0)
            if (
                expected_revision is not None
                and current_revision != int(expected_revision)
            ):
                raise WorkflowSessionConflictError(
                    f"workflow session {session_id} changed from revision "
                    f"{expected_revision} to {current_revision}"
                )
            terminal = tuple(status.value for status in TERMINAL_GOAL_STATUSES)
            placeholders = ",".join("?" for _ in terminal)
            active = connection.execute(
                f"SELECT id FROM goals WHERE session_id=? "
                f"AND status NOT IN ({placeholders}) LIMIT 1",
                (str(session_id), *terminal),
            ).fetchone()
            if active:
                raise ActiveGoalError(
                    f"unfinished goal already exists in session {session_id}: {active['id']}"
                )
            now = utc_now()
            goal = Goal(
                id=new_id("goal"),
                objective=objective,
                success_criteria=tuple(str(item) for item in success_criteria),
                constraints=tuple(str(item) for item in constraints),
                status=target_status,
                metadata=dict(metadata or {}),
                created_at=now,
                updated_at=now,
            )
            connection.execute(
                "INSERT INTO goals("
                "id,objective,success_criteria_json,constraints_json,status,"
                "active_plan_revision,metadata_json,created_at,updated_at,session_id"
                ") VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    goal.id,
                    goal.objective,
                    _json(goal.success_criteria),
                    _json(goal.constraints),
                    goal.status.value,
                    goal.active_plan_revision,
                    _json(goal.metadata),
                    _iso(goal.created_at),
                    _iso(goal.updated_at),
                    str(session_id),
                ),
            )
            state_value = (
                dict(state)
                if state is not None
                else _loads(session_row["state_json"], {})
            )
            if complete_semantic_turn_id:
                pending = state_value.get("pending_semantic_turn")
                if isinstance(pending, Mapping) and str(
                    pending.get("turn_id") or ""
                ) == str(complete_semantic_turn_id):
                    completed = dict(pending)
                    completed.update(
                        {
                            "status": "completed",
                            "result_status": "goal_created",
                            "attempt_state": "completed",
                        }
                    )
                    state_value["last_semantic_turn"] = completed
                    state_value.pop("pending_semantic_turn", None)
            next_revision = current_revision + 1
            connection.execute(
                "UPDATE workflow_sessions SET goal_id=?,session_mode=?,plan_state=?,run_state=?,"
                "ultra_profile=?,sleep_state=?,state_json=?,revision=?,updated_at=? WHERE id=?",
                (
                    goal.id,
                    str(session_mode),
                    str(plan_state),
                    str(run_state),
                    str(ultra_profile),
                    str(sleep_state),
                    _json(state_value),
                    next_revision,
                    _iso(now),
                    str(session_id),
                ),
            )
            self._event(
                connection,
                "goal.created",
                goal_id=goal.id,
                entity_type="goal",
                entity_id=goal.id,
                payload={
                    "objective": goal.objective,
                    "status": goal.status.value,
                    "session_id": str(session_id),
                    "atomic_session_binding": True,
                },
            )
            self._event(
                connection,
                "workflow.goal_bound",
                goal_id=goal.id,
                entity_type="workflow_session",
                entity_id=str(session_id),
                payload={
                    "session_revision": next_revision,
                    "phase": "planning",
                    "semantic_turn_id": str(complete_semantic_turn_id or ""),
                },
            )
        return goal, self.get_workflow_session(str(session_id))

    @staticmethod
    def _goal_from_row(row: sqlite3.Row) -> Goal:
        return Goal(
            id=row["id"],
            objective=row["objective"],
            success_criteria=tuple(_loads(row["success_criteria_json"], [])),
            constraints=tuple(_loads(row["constraints_json"], [])),
            status=GoalStatus(row["status"]),
            active_plan_revision=row["active_plan_revision"],
            metadata=_loads(row["metadata_json"], {}),
            created_at=_dt(row["created_at"]),
            updated_at=_dt(row["updated_at"]),
        )

    def get_goal(self, goal_id: str) -> Goal:
        with self._lock:
            row = self._connection.execute("SELECT * FROM goals WHERE id=?", (goal_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"goal not found: {goal_id}")
        return self._goal_from_row(row)

    def goal_session_id(self, goal_id: str) -> str:
        """Return the owning session for a goal without exposing it on the domain model."""
        with self._lock:
            row = self._connection.execute(
                "SELECT session_id FROM goals WHERE id=?", (str(goal_id),)
            ).fetchone()
        if row is None:
            raise NotFoundError(f"goal not found: {goal_id}")
        return str(row[0])

    def load_active_goal(self, session_id: str = DEFAULT_SESSION_ID) -> Goal | None:
        terminal = tuple(status.value for status in TERMINAL_GOAL_STATUSES)
        placeholders = ",".join("?" for _ in terminal)
        with self._lock:
            rows = self._connection.execute(
                f"SELECT * FROM goals WHERE session_id=? "
                f"AND status NOT IN ({placeholders}) ORDER BY created_at DESC",
                (str(session_id), *terminal),
            ).fetchall()
        if len(rows) > 1:
            raise StateCorruptionError(
                f"multiple unfinished goals exist in session {session_id}"
            )
        return self._goal_from_row(rows[0]) if rows else None

    def get_latest_goal(self, session_id: str | None = None) -> Goal | None:
        """Return the most recently created goal, including terminal goals."""
        with self._lock:
            if session_id is None:
                row = self._connection.execute(
                    "SELECT * FROM goals ORDER BY created_at DESC,id DESC LIMIT 1"
                ).fetchone()
            else:
                row = self._connection.execute(
                    "SELECT * FROM goals WHERE session_id=? "
                    "ORDER BY created_at DESC,id DESC LIMIT 1",
                    (str(session_id),),
                ).fetchone()
        return self._goal_from_row(row) if row else None

    def list_goals(
        self,
        session_id: str | None = None,
        *,
        after_created_at: str | None = None,
        limit: int = 50,
    ) -> tuple[Goal, ...]:
        """List durable workflow goals for history without changing the schema."""
        sql = "SELECT * FROM goals"
        params: list[Any] = []
        clauses: list[str] = []
        if session_id is not None:
            clauses.append("session_id=?")
            params.append(str(session_id))
        if after_created_at:
            clauses.append("created_at<?")
            params.append(str(after_created_at))
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC,id DESC LIMIT ?"
        params.append(max(1, min(int(limit), 500)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._goal_from_row(row) for row in rows)

    def transition_goal(
        self,
        goal_id: str,
        status: GoalStatus | str,
        *,
        reason: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> Goal:
        target = GoalStatus(status)
        with self.transaction() as connection:
            row = connection.execute("SELECT * FROM goals WHERE id=?", (goal_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"goal not found: {goal_id}")
            current = self._goal_from_row(row)
            ensure_goal_transition(current.status, target)
            merged = dict(current.metadata)
            merged.update(metadata or {})
            now = utc_now()
            connection.execute(
                "UPDATE goals SET status=?,metadata_json=?,updated_at=? WHERE id=?",
                (target.value, _json(merged), _iso(now), goal_id),
            )
            # Keep the session projection transactionally aligned with the
            # durable Goal.  UI snapshots still treat Goal status as the
            # highest authority, but the cached row must not retain states
            # such as ``executing`` or ``awaiting_approval`` after a terminal
            # transition.
            session_projection = {
                GoalStatus.NEW: ("idle", "none"),
                GoalStatus.DISCOVERING: ("planning", "inspecting"),
                GoalStatus.AWAITING_PLAN_APPROVAL: ("planning", "awaiting_approval"),
                GoalStatus.RUNNING: ("executing", "approved"),
                GoalStatus.REVISING: ("planning", "reviewing"),
                GoalStatus.VERIFYING: ("verifying", "approved"),
                GoalStatus.REVIEWING: ("reviewing", "approved"),
                GoalStatus.PAUSED: ("blocked", None),
                GoalStatus.RECOVERING: ("executing", "approved"),
                GoalStatus.BLOCKED: ("blocked", None),
                GoalStatus.COMPLETED: ("completed", "approved"),
                GoalStatus.CANCELLED: ("cancelled", "none"),
            }
            run_state, plan_state = session_projection[target]
            if plan_state is None:
                connection.execute(
                    "UPDATE workflow_sessions SET run_state=?,revision=revision+1,updated_at=? WHERE goal_id=?",
                    (run_state, _iso(now), goal_id),
                )
            else:
                connection.execute(
                    "UPDATE workflow_sessions SET run_state=?,plan_state=?,revision=revision+1,updated_at=? WHERE goal_id=?",
                    (run_state, plan_state, _iso(now), goal_id),
                )
            self._event(
                connection,
                "goal.status_changed",
                goal_id=goal_id,
                entity_type="goal",
                entity_id=goal_id,
                payload={"from": current.status.value, "to": target.value, "reason": reason},
            )
            return replace(current, status=target, metadata=merged, updated_at=now)

    def cancel_goal_and_session(
        self,
        goal_id: str,
        session_id: str,
        *,
        reason: str,
    ) -> Goal:
        """Atomically cancel the goal and make its workflow session agree."""

        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM goals WHERE id=?", (goal_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"goal not found: {goal_id}")
            current = self._goal_from_row(row)
            ensure_goal_transition(current.status, GoalStatus.CANCELLED)
            session = connection.execute(
                "SELECT state_json FROM workflow_sessions WHERE id=?",
                (session_id,),
            ).fetchone()
            state = _loads(session["state_json"], {}) if session else {}
            state.update(
                {
                    "terminal_goal_id": goal_id,
                    "terminal_goal_status": GoalStatus.CANCELLED.value,
                    "terminal_reason": reason,
                }
            )
            now = utc_now()
            connection.execute(
                "UPDATE goals SET status=?,updated_at=? WHERE id=?",
                (GoalStatus.CANCELLED.value, _iso(now), goal_id),
            )
            connection.execute(
                "UPDATE workflow_sessions SET goal_id=NULL,plan_state='none',"
                "run_state='cancelled',state_json=?,revision=revision+1,updated_at=? WHERE id=?",
                (_json(state), _iso(now), session_id),
            )
            connection.execute(
                "UPDATE queued_prompts SET status='cancelled',completed_at=? "
                "WHERE session_id=? AND goal_id=? AND status IN ('pending','running')",
                (_iso(now), session_id, goal_id),
            )
            self._event(
                connection,
                "goal.status_changed",
                goal_id=goal_id,
                entity_type="goal",
                entity_id=goal_id,
                payload={
                    "from": current.status.value,
                    "to": GoalStatus.CANCELLED.value,
                    "reason": reason,
                },
            )
            return replace(
                current,
                status=GoalStatus.CANCELLED,
                updated_at=now,
            )

    def update_goal_metadata(self, goal_id: str, **metadata: Any) -> Goal:
        current = self.get_goal(goal_id)
        merged = dict(current.metadata)
        merged.update(metadata)
        with self.transaction() as connection:
            now = utc_now()
            connection.execute(
                "UPDATE goals SET metadata_json=?,updated_at=? WHERE id=?",
                (_json(merged), _iso(now), goal_id),
            )
            self._event(connection, "goal.metadata_updated", goal_id=goal_id, entity_type="goal", entity_id=goal_id, payload={"keys": sorted(metadata)})
        return replace(current, metadata=merged, updated_at=now)

    def lease_resource_claims(
        self,
        goal_id: str,
        task_id: str | None,
    ) -> tuple[str, ...]:
        """Resolve accepted resource claims into short-lived write leases."""

        with self.transaction() as connection:
            row = connection.execute(
                "SELECT metadata_json FROM goals WHERE id=?", (goal_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"goal not found: {goal_id}")
            metadata = _loads(row["metadata_json"], {})
            claims = [
                dict(item)
                for item in metadata.get("resource_claims", ())
                if isinstance(item, Mapping)
            ]
            leased: list[str] = []
            for claim in claims:
                supports = {
                    str(value).strip().upper()
                    for value in claim.get("supports_tasks", ())
                }
                if task_id and str(task_id).strip().upper() not in supports:
                    continue
                paths = tuple(
                    str(value).strip().replace("\\", "/")
                    for value in claim.get("resolved_paths", ())
                    if str(value).strip()
                )
                if paths:
                    claim["state"] = "leased"
                    leased.extend(paths)
            metadata["resource_claims"] = claims
            connection.execute(
                "UPDATE goals SET metadata_json=?,updated_at=? WHERE id=?",
                (_json(metadata), _iso(utc_now()), goal_id),
            )
            return tuple(dict.fromkeys(leased))

    def release_resource_claims(
        self,
        goal_id: str,
        task_id: str | None,
    ) -> None:
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT metadata_json FROM goals WHERE id=?", (goal_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"goal not found: {goal_id}")
            metadata = _loads(row["metadata_json"], {})
            claims = [
                dict(item)
                for item in metadata.get("resource_claims", ())
                if isinstance(item, Mapping)
            ]
            for claim in claims:
                supports = {
                    str(value).strip().upper()
                    for value in claim.get("supports_tasks", ())
                }
                if task_id and str(task_id).strip().upper() not in supports:
                    continue
                if claim.get("state") == "leased":
                    claim["state"] = "released"
            metadata["resource_claims"] = claims
            connection.execute(
                "UPDATE goals SET metadata_json=?,updated_at=? WHERE id=?",
                (_json(metadata), _iso(utc_now()), goal_id),
            )

    @staticmethod
    def _journal_path_allowed(path: str) -> bool:
        normalized = str(path).strip().replace("\\", "/")
        parts = tuple(part.casefold() for part in Path(normalized).parts)
        name = parts[-1] if parts else ""
        blocked_parts = {
            ".git", ".hg", ".svn", ".coding-agent", "node_modules",
            "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
            ".venv", "venv", "dist", "build", "coverage", ".coverage",
        }
        blocked_names = {
            ".env", "credentials", "credentials.json", "secrets.json",
            "id_rsa", "id_ed25519",
        }
        return bool(parts) and not any(part in blocked_parts for part in parts) and (
            name not in blocked_names
            and not name.startswith(".env.")
            and not name.endswith((".pem", ".key", ".p12", ".pfx"))
        )

    def prepare_mutation_journal(
        self,
        goal_id: str,
        task_id: str | None,
        leased_paths: Iterable[str],
    ) -> tuple[str, ...]:
        """Capture original bytes only for safe, evidence-resolved leased files."""

        journal_ids: list[str] = []
        with self.transaction() as connection:
            for raw_path in dict.fromkeys(str(item) for item in leased_paths):
                normalized = raw_path.strip().replace("\\", "/")
                if not self._journal_path_allowed(normalized):
                    continue
                candidate = (self.workspace / normalized).resolve(strict=False)
                try:
                    candidate.relative_to(self.workspace)
                except ValueError:
                    continue
                original: bytes | None = None
                pre_hash: str | None = None
                if candidate.is_file():
                    original = candidate.read_bytes()
                    pre_hash = hashlib.sha256(original).hexdigest()
                journal_id = new_id("journal")
                connection.execute(
                    "INSERT INTO mutation_journal("
                    "id,goal_id,task_id,path,pre_hash,original_bytes,status,"
                    "created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        journal_id,
                        goal_id,
                        task_id,
                        normalized,
                        pre_hash,
                        original,
                        "prepared",
                        _iso(utc_now()),
                        _iso(utc_now()),
                    ),
                )
                journal_ids.append(journal_id)
        return tuple(journal_ids)

    def finish_mutation_journal(
        self,
        journal_ids: Iterable[str],
        *,
        applied: bool,
    ) -> None:
        ids = tuple(dict.fromkeys(str(item) for item in journal_ids if str(item)))
        if not ids:
            return
        with self.transaction() as connection:
            for journal_id in ids:
                row = connection.execute(
                    "SELECT path FROM mutation_journal WHERE id=?",
                    (journal_id,),
                ).fetchone()
                if row is None:
                    continue
                post_hash: str | None = None
                if applied:
                    candidate = (self.workspace / row["path"]).resolve(strict=False)
                    if candidate.is_file() and candidate.is_relative_to(self.workspace):
                        post_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
                connection.execute(
                    "UPDATE mutation_journal SET status=?,post_hash=?,updated_at=? "
                    "WHERE id=?",
                    (
                        "applied" if applied else "released",
                        post_hash,
                        _iso(utc_now()),
                        journal_id,
                    ),
                )

    def rollback_mutation_journal(self, goal_id: str) -> tuple[str, ...]:
        """Rollback only agent-owned changes whose current hash still matches."""

        rows = self._connection.execute(
            "SELECT * FROM mutation_journal WHERE goal_id=? AND status='applied' "
            "ORDER BY created_at DESC,id DESC",
            (goal_id,),
        ).fetchall()
        restored: list[str] = []
        for row in rows:
            candidate = (self.workspace / row["path"]).resolve(strict=False)
            try:
                candidate.relative_to(self.workspace)
            except ValueError:
                continue
            current_hash = (
                hashlib.sha256(candidate.read_bytes()).hexdigest()
                if candidate.is_file()
                else None
            )
            if current_hash != row["post_hash"]:
                continue
            original = row["original_bytes"]
            if original is None:
                if candidate.is_file():
                    candidate.unlink()
            else:
                candidate.parent.mkdir(parents=True, exist_ok=True)
                temporary = candidate.with_name(
                    f".{candidate.name}.rollback-{new_id('tmp')}"
                )
                temporary.write_bytes(bytes(original))
                os.replace(temporary, candidate)
            with self.transaction() as connection:
                connection.execute(
                    "UPDATE mutation_journal SET status='rolled_back',updated_at=? "
                    "WHERE id=?",
                    (_iso(utc_now()), row["id"]),
                )
            restored.append(str(row["path"]))
        return tuple(restored)

    @staticmethod
    def coerce_task(value: Task | Mapping[str, Any], goal_id: str, revision: int, origin: str) -> Task:
        if isinstance(value, Task):
            task_id = value.id.strip().upper()
            if not re.fullmatch(r"[A-Z0-9][A-Z0-9_.-]{0,23}", task_id):
                raise ValueError(f"invalid task id: {value.id!r}")
            return replace(
                value,
                id=task_id,
                goal_id=goal_id,
                plan_revision=revision,
                parent_id=value.parent_id.strip().upper() if value.parent_id else None,
                depends_on=tuple(item.strip().upper() for item in value.depends_on),
            )
        role_value = value.get("role")
        role = RoleProfile.from_dict(role_value if isinstance(role_value, Mapping) else None)
        task_id = str(value.get("id") or new_id("task")[:24]).strip().upper()
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9_.-]{0,23}", task_id):
            raise ValueError(f"invalid task id: {task_id!r}")
        return Task(
            id=task_id,
            title=str(value.get("title") or "Untitled task"),
            description=str(value.get("description") or value.get("title") or ""),
            goal_id=goal_id,
            plan_revision=revision,
            parent_id=str(value["parent_id"]).strip().upper() if value.get("parent_id") else None,
            status=TaskStatus(value.get("status", TaskStatus.PENDING.value)),
            depends_on=tuple(str(item).strip().upper() for item in value.get("depends_on", ())),
            acceptance_criteria=tuple(str(item) for item in value.get("acceptance_criteria", ())),
            verification=tuple(str(item) for item in value.get("verification", ())),
            role=role,
            mode=str(value.get("mode", "auto")),
            risk=str(value.get("risk", "medium")).lower(),
            priority=int(value.get("priority", 0)),
            attempts=int(value.get("attempts", 0)),
            origin=str(value.get("origin", origin)),
            metadata={
                **dict(value.get("metadata") or {}),
                **(
                    {"requirement_refs": tuple(str(item).upper() for item in value.get("requirement_refs", ())) }
                    if value.get("requirement_refs")
                    else {}
                ),
            },
        )

    def create_plan(
        self,
        goal_id: str,
        summary: str,
        tasks: Iterable[Task | Mapping[str, Any]],
        *,
        applicability_evidence: Iterable[Mapping[str, Any]],
        execution_strategy: str,
        expected_changes: Iterable[Mapping[str, Any]],
        proposed_by: str = "agent",
        submit: bool = True,
        source_document: str | None = None,
        source_format_version: int = 1,
        edited_by: str = "",
        expected_parent_revision: int | None = None,
    ) -> Plan:
        summary = str(summary).strip()
        if not summary:
            raise ValueError("a plan requires a non-empty summary")
        if len(summary) > 20_000:
            raise ValueError("plan summary exceeds 20,000 characters")
        applicability = tuple(dict(item) for item in applicability_evidence)
        strategy = str(execution_strategy).strip()
        changes = tuple(dict(item) for item in expected_changes)
        if not applicability:
            raise ValueError("a plan requires inspected applicability evidence")
        if not strategy:
            raise ValueError("a plan requires an executable strategy")
        with self.transaction() as connection:
            if connection.execute("SELECT 1 FROM goals WHERE id=?", (goal_id,)).fetchone() is None:
                raise NotFoundError(f"goal not found: {goal_id}")
            current_revision = int(connection.execute(
                "SELECT COALESCE(MAX(revision),0) FROM plans WHERE goal_id=?", (goal_id,)
            ).fetchone()[0])
            if (
                expected_parent_revision is not None
                and current_revision != int(expected_parent_revision)
            ):
                raise StalePlanError(
                    f"cannot create a revision from stale plan r{expected_parent_revision}; "
                    f"latest is r{current_revision}"
                )
            revision = current_revision + 1
            normalized = tuple(self.coerce_task(item, goal_id, revision, proposed_by) for item in tasks)
            if not normalized:
                raise ValueError("a plan requires at least one task")
            validate_task_dag(normalized)
            _validate_plan_basis(normalized, applicability, strategy, changes)
            now = utc_now()
            plan = Plan(
                id=new_id("plan"),
                goal_id=goal_id,
                revision=revision,
                summary=summary,
                status=PlanStatus.PENDING_APPROVAL if submit else PlanStatus.DRAFT,
                tasks=normalized,
                applicability_evidence=applicability,
                execution_strategy=strategy,
                expected_changes=changes,
                proposed_by=proposed_by,
                fingerprint=_plan_fingerprint(summary, normalized, applicability, strategy, changes),
                created_at=now,
                updated_at=now,
            )
            connection.execute(
                "UPDATE plans SET status=?,updated_at=? WHERE goal_id=? AND status IN (?,?)",
                (PlanStatus.SUPERSEDED.value, _iso(now), goal_id, PlanStatus.DRAFT.value, PlanStatus.PENDING_APPROVAL.value),
            )
            connection.execute(
                "INSERT INTO plans(id,goal_id,revision,summary,status,proposed_by,fingerprint,accepted_by,accepted_at,created_at,updated_at,applicability_json,execution_strategy,expected_changes_json) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    plan.id, goal_id, revision, plan.summary, plan.status.value,
                    proposed_by, plan.fingerprint, None, None, _iso(now), _iso(now),
                    _json(applicability), strategy, _json(changes),
                ),
            )
            for task in normalized:
                connection.execute(
                    "INSERT INTO tasks VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        plan.id, task.id, goal_id, revision, task.parent_id, task.title,
                        task.description, task.status.value, _json(task.depends_on),
                        _json(task.acceptance_criteria), _json(task.verification),
                        _json(task.role.to_dict()), task.mode, task.risk, task.priority,
                        task.attempts, task.origin, _json(task.metadata), _iso(task.created_at),
                        _iso(task.updated_at),
                    ),
                )
            if source_document is not None:
                document = str(source_document)
                connection.execute(
                    "INSERT INTO plan_documents(plan_id,goal_id,revision,format_version,content,content_hash,edited_by,created_at) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (
                        plan.id,
                        goal_id,
                        revision,
                        max(1, int(source_format_version)),
                        document,
                        hashlib.sha256(document.encode("utf-8")).hexdigest(),
                        str(edited_by or proposed_by),
                        _iso(now),
                    ),
                )
            self._event(
                connection,
                "plan.submitted" if submit else "plan.created",
                goal_id=goal_id,
                entity_type="plan",
                entity_id=plan.id,
                payload={"revision": revision, "fingerprint": plan.fingerprint, "proposed_by": proposed_by},
            )
            return plan

    def get_plan_document(self, plan_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM plan_documents WHERE plan_id=?", (str(plan_id),)
            ).fetchone()
        return dict(row) if row is not None else None

    revise_plan = create_plan

    @staticmethod
    def _task_from_row(row: sqlite3.Row) -> Task:
        return Task(
            id=row["task_id"], title=row["title"], description=row["description"],
            goal_id=row["goal_id"], plan_revision=row["plan_revision"], parent_id=row["parent_id"],
            status=TaskStatus(row["status"]), depends_on=tuple(_loads(row["depends_on_json"], [])),
            acceptance_criteria=tuple(_loads(row["acceptance_json"], [])),
            verification=tuple(_loads(row["verification_json"], [])),
            role=RoleProfile.from_dict(_loads(row["role_json"], {})), mode=row["mode"], risk=row["risk"],
            priority=row["priority"], attempts=row["attempts"], origin=row["origin"],
            metadata=_loads(row["metadata_json"], {}), created_at=_dt(row["created_at"]), updated_at=_dt(row["updated_at"]),
        )

    def _plan_from_row(self, row: sqlite3.Row) -> Plan:
        with self._lock:
            task_rows = self._connection.execute(
                "SELECT * FROM tasks WHERE plan_id=? ORDER BY priority DESC,rowid", (row["id"],)
            ).fetchall()
        return Plan(
            id=row["id"], goal_id=row["goal_id"], revision=row["revision"], summary=row["summary"],
            status=PlanStatus(row["status"]), tasks=tuple(self._task_from_row(item) for item in task_rows),
            applicability_evidence=tuple(_loads(row["applicability_json"], [])),
            execution_strategy=row["execution_strategy"],
            expected_changes=tuple(_loads(row["expected_changes_json"], [])),
            proposed_by=row["proposed_by"], fingerprint=row["fingerprint"], accepted_by=row["accepted_by"],
            accepted_at=_dt(row["accepted_at"]), created_at=_dt(row["created_at"]), updated_at=_dt(row["updated_at"]),
        )

    def get_plan(self, goal_id: str, revision: int) -> Plan:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM plans WHERE goal_id=? AND revision=?", (goal_id, revision)
            ).fetchone()
        if row is None:
            raise NotFoundError(f"plan r{revision} not found")
        return self._plan_from_row(row)

    def get_latest_plan(self, goal_id: str) -> Plan | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM plans WHERE goal_id=? ORDER BY revision DESC LIMIT 1", (goal_id,)
            ).fetchone()
        return self._plan_from_row(row) if row else None

    def list_plan_revisions(self, goal_id: str) -> tuple[Plan, ...]:
        """Return every saved revision in stable revision order."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM plans WHERE goal_id=? ORDER BY revision ASC",
                (goal_id,),
            ).fetchall()
        return tuple(self._plan_from_row(row) for row in rows)

    def get_accepted_plan(self, goal_id: str) -> Plan | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM plans WHERE goal_id=? AND status=? ORDER BY revision DESC LIMIT 1",
                (goal_id, PlanStatus.ACCEPTED.value),
            ).fetchone()
        return self._plan_from_row(row) if row else None

    def list_tasks(self, goal_id: str, revision: int | None = None) -> tuple[Task, ...]:
        plan = self.get_plan(goal_id, revision) if revision is not None else self.get_latest_plan(goal_id)
        return plan.tasks if plan else ()

    def approve_plan(
        self,
        goal_id: str,
        revision: int,
        *,
        approved_by: str = "user",
        expected_fingerprint: str | None = None,
    ) -> tuple[Plan, PlanApproval]:
        with self.transaction() as connection:
            latest = connection.execute("SELECT MAX(revision) FROM plans WHERE goal_id=?", (goal_id,)).fetchone()[0]
            if latest != revision:
                raise StalePlanError(f"cannot approve stale plan r{revision}; latest is r{latest}")
            row = connection.execute(
                "SELECT * FROM plans WHERE goal_id=? AND revision=?", (goal_id, revision)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"plan r{revision} not found")
            if (
                not _loads(row["applicability_json"], [])
                or not str(row["execution_strategy"]).strip()
            ):
                raise StalePlanError(
                    "plan lacks fingerprinted applicability evidence; choose Replan before approval"
                )
            current_status = PlanStatus(row["status"])
            ensure_plan_transition(current_status, PlanStatus.ACCEPTED)
            if expected_fingerprint and expected_fingerprint != row["fingerprint"]:
                raise StalePlanError("plan content changed after it was displayed")
            goal_row = connection.execute("SELECT * FROM goals WHERE id=?", (goal_id,)).fetchone()
            goal = self._goal_from_row(goal_row)
            ensure_goal_transition(goal.status, GoalStatus.RUNNING)
            now = utc_now()
            connection.execute(
                "UPDATE plans SET status=?,updated_at=? WHERE goal_id=? AND status=?",
                (PlanStatus.SUPERSEDED.value, _iso(now), goal_id, PlanStatus.ACCEPTED.value),
            )
            connection.execute(
                "UPDATE plans SET status=?,accepted_by=?,accepted_at=?,updated_at=? WHERE id=?",
                (PlanStatus.ACCEPTED.value, approved_by, _iso(now), _iso(now), row["id"]),
            )
            connection.execute(
                "UPDATE goals SET status=?,active_plan_revision=?,updated_at=? WHERE id=?",
                (GoalStatus.RUNNING.value, revision, _iso(now), goal_id),
            )
            approval = PlanApproval(new_id("approval"), goal_id, row["id"], revision, row["fingerprint"], approved_by, now)
            connection.execute(
                "INSERT INTO approvals VALUES(?,?,?,?,?,?,?)",
                (approval.id, approval.goal_id, approval.plan_id, approval.revision, approval.fingerprint, approval.approved_by, _iso(approval.approved_at)),
            )
            self._event(connection, "plan.approved", goal_id=goal_id, entity_type="plan", entity_id=row["id"], payload={"revision": revision, "fingerprint": row["fingerprint"], "approved_by": approved_by})
        return self.get_plan(goal_id, revision), approval

    def reject_plan(self, goal_id: str, revision: int, feedback: str, *, rejected_by: str = "user") -> Plan:
        with self.transaction() as connection:
            row = connection.execute("SELECT * FROM plans WHERE goal_id=? AND revision=?", (goal_id, revision)).fetchone()
            if row is None:
                raise NotFoundError(f"plan r{revision} not found")
            ensure_plan_transition(PlanStatus(row["status"]), PlanStatus.REJECTED)
            goal = self._goal_from_row(connection.execute("SELECT * FROM goals WHERE id=?", (goal_id,)).fetchone())
            ensure_goal_transition(goal.status, GoalStatus.REVISING)
            now = utc_now()
            connection.execute("UPDATE plans SET status=?,updated_at=? WHERE id=?", (PlanStatus.REJECTED.value, _iso(now), row["id"]))
            connection.execute("UPDATE goals SET status=?,updated_at=? WHERE id=?", (GoalStatus.REVISING.value, _iso(now), goal_id))
            self._event(connection, "plan.rejected", goal_id=goal_id, entity_type="plan", entity_id=row["id"], payload={"revision": revision, "feedback": feedback, "rejected_by": rejected_by})
        return self.get_plan(goal_id, revision)

    def transition_task(
        self,
        goal_id: str,
        revision: int,
        task_id: str,
        status: TaskStatus | str,
        *,
        note: str = "",
        evidence: Iterable[str] = (),
        actor: str = "agent",
    ) -> Task:
        target = TaskStatus(status)
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT t.* FROM tasks t JOIN plans p ON p.id=t.plan_id WHERE t.goal_id=? AND t.plan_revision=? AND t.task_id=?",
                (goal_id, revision, task_id),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"task not found: {task_id}")
            task = self._task_from_row(row)
            ensure_task_transition(task.status, target)
            if target in {TaskStatus.READY, TaskStatus.IN_PROGRESS, TaskStatus.VERIFYING, TaskStatus.COMPLETED}:
                for dependency in task.depends_on:
                    dep = connection.execute(
                        "SELECT status FROM tasks WHERE plan_id=? AND task_id=?", (row["plan_id"], dependency)
                    ).fetchone()
                    if dep is None or TaskStatus(dep["status"]) not in {TaskStatus.COMPLETED, TaskStatus.OBSOLETE}:
                        raise CompletionGateError(f"task {task_id} has unfinished dependency {dependency}")
            now = utc_now()
            for summary in evidence:
                item = Evidence(
                    goal_id=goal_id, plan_revision=revision, task_id=task_id,
                    kind="task", summary=str(summary), created_by=actor,
                )
                connection.execute(
                    "INSERT INTO evidence VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (item.id, item.goal_id, item.plan_revision, item.task_id, item.kind, item.summary, item.artifact_uri, _json(item.data), item.created_by, int(item.verified), _iso(item.created_at)),
                )
            if target == TaskStatus.COMPLETED:
                count = connection.execute(
                    "SELECT COUNT(*) FROM evidence WHERE goal_id=? AND plan_revision=? AND task_id=?",
                    (goal_id, revision, task_id),
                ).fetchone()[0]
                if not count:
                    raise CompletionGateError("completed tasks require recorded evidence")
            if target == TaskStatus.BLOCKED and not note.strip():
                raise CompletionGateError("blocked tasks require a concrete blocker note")
            attempts = task.attempts + (1 if target == TaskStatus.IN_PROGRESS and task.status != target else 0)
            metadata = dict(task.metadata)
            if note:
                metadata["last_note"] = note
            connection.execute(
                "UPDATE tasks SET status=?,attempts=?,metadata_json=?,updated_at=? WHERE plan_id=? AND task_id=?",
                (target.value, attempts, _json(metadata), _iso(now), row["plan_id"], task_id),
            )
            self._event(connection, "task.status_changed", goal_id=goal_id, entity_type="task", entity_id=task_id, payload={"revision": revision, "from": task.status.value, "to": target.value, "note": note, "actor": actor})
            return replace(task, status=target, attempts=attempts, metadata=metadata, updated_at=now)

    def add_evidence(self, evidence: Evidence | None = None, **kwargs: Any) -> Evidence:
        item = evidence or Evidence(**kwargs)
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO evidence VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (item.id, item.goal_id, item.plan_revision, item.task_id, item.kind, item.summary, item.artifact_uri, _json(item.data), item.created_by, int(item.verified), _iso(item.created_at)),
            )
            self._event(connection, "evidence.added", goal_id=item.goal_id, entity_type="evidence", entity_id=item.id, payload={"task_id": item.task_id, "kind": item.kind, "summary": item.summary})
        return item

    @staticmethod
    def _evidence_from_row(row: sqlite3.Row) -> Evidence:
        return Evidence(
            id=row["id"], goal_id=row["goal_id"], plan_revision=row["plan_revision"], task_id=row["task_id"],
            kind=row["kind"], summary=row["summary"], artifact_uri=row["artifact_uri"], data=_loads(row["data_json"], {}),
            created_by=row["created_by"], verified=bool(row["verified"]), created_at=_dt(row["created_at"]),
        )

    def list_evidence(self, goal_id: str, *, task_id: str | None = None, kind: str | None = None) -> tuple[Evidence, ...]:
        sql, params = "SELECT * FROM evidence WHERE goal_id=?", [goal_id]
        if task_id is not None:
            sql += " AND task_id=?"; params.append(task_id)
        if kind is not None:
            sql += " AND kind=?"; params.append(kind)
        sql += " ORDER BY created_at,id"
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._evidence_from_row(row) for row in rows)

    def create_delegation(self, delegation: Delegation | None = None, **kwargs: Any) -> Delegation:
        item = delegation or Delegation(**kwargs)
        with self.transaction() as connection:
            task_exists = connection.execute(
                "SELECT 1 FROM tasks t JOIN plans p ON p.id=t.plan_id "
                "WHERE t.goal_id=? AND t.plan_revision=? AND t.task_id=? AND p.status=?",
                (
                    item.goal_id,
                    item.plan_revision,
                    item.task_id,
                    PlanStatus.ACCEPTED.value,
                ),
            ).fetchone()
            if task_exists is None:
                raise NotFoundError(
                    f"delegation task is not in accepted plan r{item.plan_revision}: {item.task_id}"
                )
            if item.parent_id is not None:
                parent = connection.execute(
                    "SELECT 1 FROM delegations WHERE id=? AND goal_id=?",
                    (item.parent_id, item.goal_id),
                ).fetchone()
                if parent is None:
                    raise NotFoundError(
                        f"parent delegation not found in this goal: {item.parent_id}"
                    )
            connection.execute(
                "INSERT INTO delegations VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    item.id, item.goal_id, item.task_id, item.plan_revision, item.parent_id, item.worker_id,
                    item.brief, _json(item.role.to_dict()), item.status.value, item.attempt, item.result_summary,
                    item.error, _json(item.metadata), _iso(item.created_at), _iso(item.updated_at),
                ),
            )
            self._event(connection, "delegation.created", goal_id=item.goal_id, entity_type="delegation", entity_id=item.id, payload={"task_id": item.task_id, "role": item.role.to_dict()})
        return item

    @staticmethod
    def _delegation_from_row(row: sqlite3.Row) -> Delegation:
        return Delegation(
            id=row["id"], goal_id=row["goal_id"], task_id=row["task_id"], plan_revision=row["plan_revision"],
            parent_id=row["parent_id"], worker_id=row["worker_id"], brief=row["brief"],
            role=RoleProfile.from_dict(_loads(row["role_json"], {})), status=DelegationStatus(row["status"]),
            attempt=row["attempt"], result_summary=row["result_summary"], error=row["error"],
            metadata=_loads(row["metadata_json"], {}), created_at=_dt(row["created_at"]), updated_at=_dt(row["updated_at"]),
        )

    def transition_delegation(
        self,
        delegation_id: str,
        status: DelegationStatus | str,
        *,
        result_summary: str | None = None,
        error: str | None = None,
    ) -> Delegation:
        target = DelegationStatus(status)
        with self.transaction() as connection:
            row = connection.execute("SELECT * FROM delegations WHERE id=?", (delegation_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"delegation not found: {delegation_id}")
            item = self._delegation_from_row(row)
            ensure_delegation_transition(item.status, target)
            now = utc_now()
            attempt = item.attempt + (1 if target == DelegationStatus.IN_PROGRESS else 0)
            connection.execute(
                "UPDATE delegations SET status=?,attempt=?,result_summary=?,error=?,updated_at=? WHERE id=?",
                (target.value, attempt, result_summary, error, _iso(now), delegation_id),
            )
            self._event(connection, "delegation.status_changed", goal_id=item.goal_id, entity_type="delegation", entity_id=item.id, payload={"from": item.status.value, "to": target.value})
            return replace(item, status=target, attempt=attempt, result_summary=result_summary, error=error, updated_at=now)

    def list_delegations(self, goal_id: str) -> tuple[Delegation, ...]:
        with self._lock:
            rows = self._connection.execute("SELECT * FROM delegations WHERE goal_id=? ORDER BY created_at,id", (goal_id,)).fetchall()
        return tuple(self._delegation_from_row(row) for row in rows)

    def begin_action(
        self,
        goal_id: str,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        task_id: str | None = None,
        risk: str = "unknown",
        mutating: bool = False,
    ) -> str:
        action_id, now = new_id("action"), utc_now()
        encoded = _json(dict(args))
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (action_id, goal_id, task_id, tool_name, hashlib.sha256(encoded.encode()).hexdigest(), encoded, risk, int(mutating), "running", None, _iso(now), None),
            )
            self._event(connection, "action.started", goal_id=goal_id, entity_type="action", entity_id=action_id, payload={"tool": tool_name, "task_id": task_id, "risk": risk, "mutating": mutating})
        return action_id

    def complete_action(self, action_id: str, result_summary: str, *, status: str = "completed") -> None:
        if status not in {"completed", "denied", "failed"}:
            raise ValueError("invalid action terminal status")
        with self.transaction() as connection:
            row = connection.execute("SELECT * FROM actions WHERE id=?", (action_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"action not found: {action_id}")
            if row["status"] != "running":
                raise StateStoreError(f"action is already {row['status']}")
            now = utc_now()
            connection.execute("UPDATE actions SET status=?,result_summary=?,completed_at=? WHERE id=?", (status, result_summary, _iso(now), action_id))
            self._event(connection, f"action.{status}", goal_id=row["goal_id"], entity_type="action", entity_id=action_id, payload={"tool": row["tool_name"], "result": result_summary})

    def mark_action_uncertain(self, action_id: str, result_summary: str) -> None:
        """Escalate a completed action when post-state exceeds its lease."""

        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM actions WHERE id=?", (action_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"action not found: {action_id}")
            if row["status"] not in {"running", "completed"}:
                raise StateStoreError(
                    f"action is already {row['status']}"
                )
            now = utc_now()
            connection.execute(
                "UPDATE actions SET status='uncertain',result_summary=?,"
                "completed_at=? WHERE id=?",
                (result_summary, _iso(now), action_id),
            )
            self._event(
                connection,
                "action.uncertain",
                goal_id=row["goal_id"],
                entity_type="action",
                entity_id=action_id,
                payload={"tool": row["tool_name"], "result": result_summary},
            )

    def list_actions(self, goal_id: str, *, status: str | None = None) -> tuple[dict[str, Any], ...]:
        sql, params = "SELECT * FROM actions WHERE goal_id=?", [goal_id]
        if status:
            sql += " AND status=?"; params.append(status)
        sql += " ORDER BY started_at,id"
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(dict(row) for row in rows)

    def count_recent_identical_actions(
        self,
        goal_id: str,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        scan_limit: int = 20,
    ) -> int:
        """Count consecutive identical journaled actions, newest first."""
        encoded = _json(dict(args))
        expected_hash = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        with self._lock:
            rows = self._connection.execute(
                "SELECT tool_name,args_hash FROM actions WHERE goal_id=? "
                "ORDER BY started_at DESC,id DESC LIMIT ?",
                (goal_id, max(1, min(scan_limit, 1_000))),
            ).fetchall()
        count = 0
        for row in rows:
            if row["tool_name"] != tool_name or row["args_hash"] != expected_hash:
                break
            count += 1
        return count

    def list_events(self, goal_id: str | None = None, *, after_sequence: int = 0, limit: int = 1_000) -> tuple[RuntimeEvent, ...]:
        sql, params = "SELECT * FROM events WHERE sequence>?", [after_sequence]
        if goal_id:
            sql += " AND goal_id=?"; params.append(goal_id)
        sql += " ORDER BY sequence LIMIT ?"; params.append(max(1, min(limit, 10_000)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(
            RuntimeEvent(
                id=row["event_id"], sequence=row["sequence"], event_type=row["event_type"], goal_id=row["goal_id"],
                entity_type=row["entity_type"], entity_id=row["entity_id"], payload=_loads(row["payload_json"], {}), created_at=_dt(row["created_at"]),
            )
            for row in rows
        )

    def list_recent_events(self, goal_id: str | None = None, *, limit: int = 100) -> tuple[RuntimeEvent, ...]:
        """Return the newest events in chronological display order."""
        sql, params = "SELECT * FROM events", []
        if goal_id:
            sql += " WHERE goal_id=?"; params.append(goal_id)
        sql += " ORDER BY sequence DESC LIMIT ?"; params.append(max(1, min(limit, 10_000)))
        with self._lock:
            rows = list(reversed(self._connection.execute(sql, tuple(params)).fetchall()))
        return tuple(
            RuntimeEvent(
                id=row["event_id"], sequence=row["sequence"], event_type=row["event_type"], goal_id=row["goal_id"],
                entity_type=row["entity_type"], entity_id=row["entity_id"], payload=_loads(row["payload_json"], {}), created_at=_dt(row["created_at"]),
            )
            for row in rows
        )

    def resolve_action(self, action_id: str, resolution: str, note: str, *, actor: str = "user") -> dict[str, Any]:
        """Reconcile an uncertain crash-window action after explicit inspection."""
        resolution = resolution.lower().replace("-", "_")
        if resolution not in {"applied", "not_run"}:
            raise ValueError("resolution must be 'applied' or 'not-run'")
        if not note.strip():
            raise ValueError("action resolution requires an inspection note")
        with self.transaction() as connection:
            row = connection.execute("SELECT * FROM actions WHERE id=?", (action_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"action not found: {action_id}")
            if row["status"] != "uncertain":
                raise StateStoreError(f"action is {row['status']}, not uncertain")
            status = f"resolved_{resolution}"
            now = utc_now()
            summary = f"{resolution}: {note.strip()}"
            connection.execute(
                "UPDATE actions SET status=?,result_summary=?,completed_at=? WHERE id=?",
                (status, summary, _iso(now), action_id),
            )
            if row["task_id"]:
                task_rows = connection.execute(
                    "SELECT t.plan_id,t.task_id,t.status,t.metadata_json FROM tasks t JOIN plans p ON p.id=t.plan_id "
                    "WHERE t.goal_id=? AND t.task_id=? AND t.status=? AND p.status IN (?,?)",
                    (
                        row["goal_id"], row["task_id"], TaskStatus.UNCERTAIN.value,
                        PlanStatus.ACCEPTED.value, PlanStatus.PENDING_APPROVAL.value,
                    ),
                ).fetchall()
                for task_row in task_rows:
                    task_metadata = _loads(task_row["metadata_json"], {})
                    task_metadata["last_note"] = f"uncertain action reconciled by {actor}: {note.strip()}"
                    connection.execute(
                        "UPDATE tasks SET status=?,metadata_json=?,updated_at=? "
                        "WHERE plan_id=? AND task_id=?",
                        (
                            TaskStatus.IN_PROGRESS.value,
                            _json(task_metadata),
                            _iso(now), task_row["plan_id"], task_row["task_id"],
                        ),
                    )
                    self._event(
                        connection, "task.status_changed", goal_id=row["goal_id"], entity_type="task",
                        entity_id=task_row["task_id"], payload={"from": "uncertain", "to": "in_progress", "actor": actor, "note": note.strip()},
                    )
            self._event(
                connection, "action.resolved", goal_id=row["goal_id"], entity_type="action", entity_id=action_id,
                payload={"resolution": resolution, "note": note.strip(), "actor": actor},
            )
        result = dict(row)
        result.update({"status": status, "result_summary": summary, "completed_at": _iso(now)})
        return result

    def resolve_delegation(
        self,
        delegation_id: str,
        resolution: str,
        note: str,
        *,
        actor: str = "user",
    ) -> Delegation:
        """Reconcile an interrupted worker after inspecting its real effects."""
        resolution = resolution.lower().replace("-", "_")
        if resolution not in {"applied", "not_run"}:
            raise ValueError("resolution must be 'applied' or 'not-run'")
        if not note.strip():
            raise ValueError("delegation resolution requires an inspection note")
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM delegations WHERE id=?", (delegation_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"delegation not found: {delegation_id}")
            item = self._delegation_from_row(row)
            if item.status != DelegationStatus.UNCERTAIN:
                raise StateStoreError(
                    f"delegation is {item.status.value}, not uncertain"
                )
            target = (
                DelegationStatus.COMPLETED
                if resolution == "applied"
                else DelegationStatus.FAILED
            )
            ensure_delegation_transition(item.status, target)
            now = utc_now()
            connection.execute(
                "UPDATE delegations SET status=?,result_summary=?,error=?,updated_at=? WHERE id=?",
                (
                    target.value,
                    note.strip() if target == DelegationStatus.COMPLETED else None,
                    note.strip() if target == DelegationStatus.FAILED else None,
                    _iso(now),
                    delegation_id,
                ),
            )
            task_rows = connection.execute(
                "SELECT t.plan_id,t.task_id,t.metadata_json FROM tasks t "
                "JOIN plans p ON p.id=t.plan_id WHERE t.goal_id=? AND t.task_id=? "
                "AND t.status=? AND p.status IN (?,?)",
                (
                    item.goal_id,
                    item.task_id,
                    TaskStatus.UNCERTAIN.value,
                    PlanStatus.ACCEPTED.value,
                    PlanStatus.PENDING_APPROVAL.value,
                ),
            ).fetchall()
            for task_row in task_rows:
                metadata = _loads(task_row["metadata_json"], {})
                metadata["last_note"] = (
                    f"uncertain delegation reconciled by {actor}: {note.strip()}"
                )
                connection.execute(
                    "UPDATE tasks SET status=?,metadata_json=?,updated_at=? "
                    "WHERE plan_id=? AND task_id=?",
                    (
                        TaskStatus.IN_PROGRESS.value,
                        _json(metadata),
                        _iso(now),
                        task_row["plan_id"],
                        task_row["task_id"],
                    ),
                )
                self._event(
                    connection,
                    "task.status_changed",
                    goal_id=item.goal_id,
                    entity_type="task",
                    entity_id=task_row["task_id"],
                    payload={
                        "from": "uncertain",
                        "to": "in_progress",
                        "actor": actor,
                        "note": note.strip(),
                    },
                )
            self._event(
                connection,
                "delegation.resolved",
                goal_id=item.goal_id,
                entity_type="delegation",
                entity_id=delegation_id,
                payload={
                    "resolution": resolution,
                    "note": note.strip(),
                    "actor": actor,
                },
            )
        return replace(
            item,
            status=target,
            result_summary=note.strip() if target == DelegationStatus.COMPLETED else None,
            error=note.strip() if target == DelegationStatus.FAILED else None,
            updated_at=now,
        )

    def recover_inflight(self) -> RecoveryReport:
        """Mark crash-window work uncertain; never replay a side effect automatically."""
        with self.transaction() as connection:
            task_rows = connection.execute(
                "SELECT DISTINCT t.plan_id,t.task_id,t.goal_id FROM tasks t "
                "JOIN plans p ON p.id=t.plan_id "
                "WHERE t.status IN (?,?) AND p.status IN (?,?) AND ("
                "EXISTS(SELECT 1 FROM actions a WHERE a.goal_id=t.goal_id "
                "       AND a.task_id=t.task_id AND a.status='running') OR "
                "EXISTS(SELECT 1 FROM delegations d WHERE d.goal_id=t.goal_id "
                "       AND d.task_id=t.task_id AND d.plan_revision=t.plan_revision "
                "       AND d.status=?))",
                (
                    *(status.value for status in IN_FLIGHT_TASK_STATUSES),
                    PlanStatus.ACCEPTED.value,
                    PlanStatus.PENDING_APPROVAL.value,
                    DelegationStatus.IN_PROGRESS.value,
                ),
            ).fetchall()
            delegation_rows = connection.execute(
                "SELECT id,goal_id FROM delegations WHERE status=?",
                (DelegationStatus.IN_PROGRESS.value,),
            ).fetchall()
            action_rows = connection.execute("SELECT id,goal_id FROM actions WHERE status='running'").fetchall()
            affected_goals = {row["goal_id"] for row in task_rows} | {row["goal_id"] for row in delegation_rows} | {row["goal_id"] for row in action_rows}
            now = utc_now()
            for row in task_rows:
                connection.execute("UPDATE tasks SET status=?,updated_at=? WHERE plan_id=? AND task_id=?", (TaskStatus.UNCERTAIN.value, _iso(now), row["plan_id"], row["task_id"]))
            for row in delegation_rows:
                connection.execute("UPDATE delegations SET status=?,updated_at=? WHERE id=?", (DelegationStatus.UNCERTAIN.value, _iso(now), row["id"]))
            for row in action_rows:
                connection.execute("UPDATE actions SET status='uncertain',completed_at=? WHERE id=?", (_iso(now), row["id"]))
            recovered_goals: list[str] = []
            for goal_id in sorted(affected_goals):
                goal_row = connection.execute("SELECT * FROM goals WHERE id=?", (goal_id,)).fetchone()
                if goal_row is None:
                    continue
                status = GoalStatus(goal_row["status"])
                try:
                    ensure_goal_transition(status, GoalStatus.RECOVERING)
                except Exception:
                    continue
                connection.execute("UPDATE goals SET status=?,updated_at=? WHERE id=?", (GoalStatus.RECOVERING.value, _iso(now), goal_id))
                recovered_goals.append(goal_id)
            if task_rows or delegation_rows or action_rows:
                payload = {"tasks": [row["task_id"] for row in task_rows], "delegations": [row["id"] for row in delegation_rows], "actions": [row["id"] for row in action_rows], "goals": recovered_goals}
                if affected_goals:
                    for goal_id in sorted(affected_goals):
                        self._event(connection, "recovery.performed", goal_id=goal_id, payload=payload)
                else:
                    self._event(connection, "recovery.performed", payload=payload)
            return RecoveryReport(
                task_ids=tuple(row["task_id"] for row in task_rows),
                delegation_ids=tuple(row["id"] for row in delegation_rows),
                action_ids=tuple(row["id"] for row in action_rows),
                goal_ids=tuple(recovered_goals),
            )

    # ------------------------------------------------------------------
    # ULTRA v3 state.  These APIs are additive: legacy goals/plans remain the
    # approval authority while dynamic decomposition lives in work_nodes.

    def create_ultra_run(
        self,
        run: UltraRun | None = None,
        **kwargs: Any,
    ) -> UltraRun:
        item = run or UltraRun(**kwargs)
        with self.transaction() as connection:
            if connection.execute("SELECT 1 FROM goals WHERE id=?", (item.goal_id,)).fetchone() is None:
                raise NotFoundError(f"goal not found: {item.goal_id}")
            active = connection.execute(
                "SELECT id FROM ultra_runs WHERE goal_id=? AND status NOT IN (?,?,?) LIMIT 1",
                (
                    item.goal_id,
                    UltraRunStatus.COMPLETED.value,
                    UltraRunStatus.CANCELLED.value,
                    UltraRunStatus.BLOCKED.value,
                ),
            ).fetchone()
            if active:
                raise ActiveGoalError(f"unfinished ULTRA run already exists: {active['id']}")
            connection.execute(
                "INSERT INTO ultra_runs("
                "id,goal_id,provider,model,execution_class,access_level,concurrency,phase,status,"
                "goal_spec_json,architecture_spec_json,plan_revision,master_plan_fingerprint,"
                "master_approved,config_json,error,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    item.id,
                    item.goal_id,
                    item.provider,
                    item.model,
                    item.execution_class.value,
                    item.access_level.value,
                    item.concurrency,
                    item.phase.value,
                    item.status.value,
                    _json(item.goal_spec.to_dict()) if item.goal_spec else None,
                    _json(item.architecture_spec.to_dict()) if item.architecture_spec else None,
                    item.plan_revision,
                    item.master_plan_fingerprint,
                    int(item.master_approved),
                    _json(item.config),
                    item.error,
                    _iso(item.created_at),
                    _iso(item.updated_at),
                ),
            )
            self._event(
                connection,
                "ultra.run_created",
                goal_id=item.goal_id,
                entity_type="ultra_run",
                entity_id=item.id,
                payload={
                    "provider": item.provider,
                    "model": item.model,
                    "execution_class": item.execution_class.value,
                    "concurrency": item.concurrency,
                },
            )
        return item

    @staticmethod
    def _ultra_run_from_row(row: sqlite3.Row) -> UltraRun:
        goal_spec = _loads(row["goal_spec_json"], None)
        architecture = _loads(row["architecture_spec_json"], None)
        return UltraRun(
            id=row["id"],
            goal_id=row["goal_id"],
            provider=row["provider"],
            model=row["model"],
            execution_class=ExecutionClass(row["execution_class"]),
            access_level=AccessLevel(row["access_level"]),
            concurrency=row["concurrency"],
            phase=UltraPhase(row["phase"]),
            status=UltraRunStatus(row["status"]),
            goal_spec=GoalSpecV1.from_dict(goal_spec) if goal_spec else None,
            architecture_spec=ArchitectureSpecV1.from_dict(architecture) if architecture else None,
            plan_revision=row["plan_revision"],
            master_plan_fingerprint=row["master_plan_fingerprint"],
            master_approved=bool(row["master_approved"]),
            config=_loads(row["config_json"], {}),
            error=row["error"],
            created_at=_dt(row["created_at"]),
            updated_at=_dt(row["updated_at"]),
        )

    def get_ultra_run(self, run_id: str) -> UltraRun:
        with self._lock:
            row = self._connection.execute("SELECT * FROM ultra_runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"ULTRA run not found: {run_id}")
        return self._ultra_run_from_row(row)

    def get_active_ultra_run(self, goal_id: str | None = None) -> UltraRun | None:
        sql = "SELECT * FROM ultra_runs WHERE status NOT IN (?,?,?)"
        params: list[Any] = [
            UltraRunStatus.COMPLETED.value,
            UltraRunStatus.CANCELLED.value,
            UltraRunStatus.BLOCKED.value,
        ]
        if goal_id:
            sql += " AND goal_id=?"
            params.append(goal_id)
        sql += " ORDER BY updated_at DESC LIMIT 1"
        with self._lock:
            row = self._connection.execute(sql, tuple(params)).fetchone()
        return self._ultra_run_from_row(row) if row else None

    def list_ultra_runs(self, goal_id: str | None = None) -> tuple[UltraRun, ...]:
        sql, params = "SELECT * FROM ultra_runs", []
        if goal_id:
            sql += " WHERE goal_id=?"
            params.append(goal_id)
        sql += " ORDER BY created_at,id"
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._ultra_run_from_row(row) for row in rows)

    def update_ultra_run(
        self,
        run_id: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        execution_class: ExecutionClass | str | None = None,
        access_level: AccessLevel | str | None = None,
        concurrency: int | None = None,
        phase: UltraPhase | str | None = None,
        status: UltraRunStatus | str | None = None,
        goal_spec: GoalSpecV1 | Mapping[str, Any] | None = None,
        architecture_spec: ArchitectureSpecV1 | Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        error: str | None = None,
    ) -> UltraRun:
        current = self.get_ultra_run(run_id)
        next_provider = str(provider).strip() if provider is not None else current.provider
        next_model = str(model).strip() if model is not None else current.model
        next_execution = (
            ExecutionClass(execution_class)
            if execution_class is not None
            else current.execution_class
        )
        next_access = AccessLevel(access_level) if access_level is not None else current.access_level
        next_concurrency = int(concurrency) if concurrency is not None else current.concurrency
        if not next_provider or not next_model or not 1 <= next_concurrency <= 8:
            raise ValueError("invalid ULTRA provider/model/concurrency update")
        next_phase = UltraPhase(phase) if phase is not None else current.phase
        next_status = UltraRunStatus(status) if status is not None else current.status
        next_goal_spec = (
            GoalSpecV1.from_dict(goal_spec) if isinstance(goal_spec, Mapping) else goal_spec
        ) if goal_spec is not None else current.goal_spec
        next_architecture = (
            ArchitectureSpecV1.from_dict(architecture_spec)
            if isinstance(architecture_spec, Mapping)
            else architecture_spec
        ) if architecture_spec is not None else current.architecture_spec
        next_config = dict(current.config)
        if config is not None:
            next_config.update(config)
        now = utc_now()
        with self.transaction() as connection:
            cursor = connection.execute(
                "UPDATE ultra_runs SET provider=?,model=?,execution_class=?,access_level=?,concurrency=?,"
                "phase=?,status=?,goal_spec_json=?,architecture_spec_json=?,config_json=?,error=?,updated_at=? "
                "WHERE id=? AND updated_at=?",
                (
                    next_provider,
                    next_model,
                    next_execution.value,
                    next_access.value,
                    next_concurrency,
                    next_phase.value,
                    next_status.value,
                    _json(next_goal_spec.to_dict()) if next_goal_spec else None,
                    _json(next_architecture.to_dict()) if next_architecture else None,
                    _json(next_config),
                    error,
                    _iso(now),
                    run_id,
                    _iso(current.updated_at),
                ),
            )
            if not cursor.rowcount:
                raise StateStoreError("ULTRA run changed concurrently")
            self._event(
                connection,
                "ultra.run_updated",
                goal_id=current.goal_id,
                entity_type="ultra_run",
                entity_id=run_id,
                payload={"phase": next_phase.value, "status": next_status.value},
            )
        return replace(
            current,
            provider=next_provider,
            model=next_model,
            execution_class=next_execution,
            access_level=next_access,
            concurrency=next_concurrency,
            phase=next_phase,
            status=next_status,
            goal_spec=next_goal_spec,
            architecture_spec=next_architecture,
            config=next_config,
            error=error,
            updated_at=now,
        )

    def approve_ultra_master(
        self,
        run_id: str,
        plan_revision: int,
        fingerprint: str,
        *,
        approved_by: str = "user",
    ) -> UltraRun:
        """Bind ULTRA execution to the already accepted legacy master plan."""
        run = self.get_ultra_run(run_id)
        with self.transaction() as connection:
            plan = connection.execute(
                "SELECT * FROM plans WHERE goal_id=? AND revision=?",
                (run.goal_id, plan_revision),
            ).fetchone()
            if plan is None:
                raise MasterApprovalError("master plan revision does not exist")
            if plan["status"] != PlanStatus.ACCEPTED.value:
                raise MasterApprovalError("master plan must be accepted first")
            if not fingerprint or plan["fingerprint"] != fingerprint:
                raise MasterApprovalError("master plan fingerprint does not match")
            now = utc_now()
            connection.execute(
                "UPDATE ultra_runs SET plan_revision=?,master_plan_fingerprint=?,master_approved=1,"
                "master_approved_by=?,master_approved_at=?,phase=?,status=?,updated_at=? WHERE id=?",
                (
                    plan_revision,
                    fingerprint,
                    approved_by,
                    _iso(now),
                    UltraPhase.MODULE_WAVES.value,
                    UltraRunStatus.RUNNING.value,
                    _iso(now),
                    run_id,
                ),
            )
            self._event(
                connection,
                "ultra.master_approved",
                goal_id=run.goal_id,
                entity_type="ultra_run",
                entity_id=run_id,
                payload={"revision": plan_revision, "fingerprint": fingerprint},
            )
        return replace(
            run,
            plan_revision=plan_revision,
            master_plan_fingerprint=fingerprint,
            master_approved=True,
            phase=UltraPhase.MODULE_WAVES,
            status=UltraRunStatus.RUNNING,
            updated_at=now,
        )

    @staticmethod
    def _work_node_from_row(row: sqlite3.Row) -> WorkNode:
        result = _loads(row["result_json"], None)
        return WorkNode(
            id=row["id"],
            ultra_run_id=row["ultra_run_id"],
            parent_id=row["parent_id"],
            master_task_id=row["master_task_id"],
            kind=WorkNodeKind(row["kind"]),
            title=row["title"],
            objective=row["objective"],
            status=WorkNodeStatus(row["status"]),
            depth=row["depth"],
            position=row["position"],
            depends_on=tuple(_loads(row["depends_on_json"], [])),
            contract=TaskContractV1.from_dict(_loads(row["contract_json"], {})),
            assigned_role=row["assigned_role"],
            attempts=row["attempts"],
            max_attempts=row["max_attempts"],
            result=ResultPackageV1.from_dict(result) if result else None,
            error=row["error"],
            checkpoint=row["checkpoint"],
            metadata=_loads(row["metadata_json"], {}),
            created_at=_dt(row["created_at"]),
            updated_at=_dt(row["updated_at"]),
        )

    def create_work_node(self, node: WorkNode | None = None, **kwargs: Any) -> WorkNode:
        item = node or WorkNode(**kwargs)
        run = self.get_ultra_run(item.ultra_run_id)
        config = dict(run.config)
        max_depth = max(1, min(int(config.get("max_depth", 5)), 12))
        max_nodes = max(1, min(int(config.get("max_nodes", 500)), 5_000))
        with self.transaction() as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM work_nodes WHERE ultra_run_id=?", (item.ultra_run_id,)
            ).fetchone()[0]
            if count >= max_nodes:
                raise StateStoreError(f"ULTRA work-node cap reached ({max_nodes})")
            parent: WorkNode | None = None
            depth = 0
            master_task_id = item.master_task_id
            if item.parent_id:
                row = connection.execute("SELECT * FROM work_nodes WHERE id=?", (item.parent_id,)).fetchone()
                if row is None:
                    raise NotFoundError(f"parent work node not found: {item.parent_id}")
                parent = self._work_node_from_row(row)
                if parent.ultra_run_id != item.ultra_run_id:
                    raise StateStoreError("parent work node belongs to another ULTRA run")
                depth = parent.depth + 1
                if depth > max_depth:
                    raise StateStoreError(f"ULTRA decomposition depth exceeds {max_depth}")
                assert_child_contract(parent.contract, item.contract)
                if item.master_task_id and item.master_task_id != parent.master_task_id:
                    raise ContractScopeError(("child changes its approved master-module binding",))
                master_task_id = parent.master_task_id
            elif item.kind == WorkNodeKind.MODULE:
                if not run.master_approved or not item.master_task_id:
                    raise MasterApprovalError("a master module requires approved plan-task binding")
                task = connection.execute(
                    "SELECT 1 FROM tasks t JOIN plans p ON p.id=t.plan_id "
                    "WHERE t.goal_id=? AND t.plan_revision=? AND t.task_id=? AND p.status=?",
                    (
                        run.goal_id,
                        run.plan_revision,
                        item.master_task_id,
                        PlanStatus.ACCEPTED.value,
                    ),
                ).fetchone()
                if task is None:
                    raise MasterApprovalError("master module is not present in the accepted plan")
            for dependency in item.depends_on:
                row = connection.execute(
                    "SELECT ultra_run_id FROM work_nodes WHERE id=?", (dependency,)
                ).fetchone()
                if row is None or row["ultra_run_id"] != item.ultra_run_id:
                    raise StateStoreError(f"work-node dependency is missing or foreign: {dependency}")
                if dependency == item.id:
                    raise StateStoreError("a work node cannot depend on itself")
            stored = replace(item, depth=depth, master_task_id=master_task_id)
            connection.execute(
                "INSERT INTO work_nodes("
                "id,ultra_run_id,parent_id,master_task_id,kind,title,objective,status,depth,position,"
                "depends_on_json,contract_json,assigned_role,attempts,max_attempts,result_json,error,"
                "checkpoint,metadata_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    stored.id,
                    stored.ultra_run_id,
                    stored.parent_id,
                    stored.master_task_id,
                    stored.kind.value,
                    stored.title,
                    stored.objective,
                    stored.status.value,
                    stored.depth,
                    stored.position,
                    _json(stored.depends_on),
                    _json(stored.contract.to_dict()),
                    stored.assigned_role,
                    stored.attempts,
                    stored.max_attempts,
                    _json(stored.result.to_dict()) if stored.result else None,
                    stored.error,
                    stored.checkpoint,
                    _json(stored.metadata),
                    _iso(stored.created_at),
                    _iso(stored.updated_at),
                ),
            )
            self._event(
                connection,
                "ultra.node_created",
                goal_id=run.goal_id,
                entity_type="work_node",
                entity_id=stored.id,
                payload={"kind": stored.kind.value, "parent_id": stored.parent_id, "depth": stored.depth},
            )
        return stored

    def get_work_node(self, node_id: str) -> WorkNode:
        with self._lock:
            row = self._connection.execute("SELECT * FROM work_nodes WHERE id=?", (node_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"work node not found: {node_id}")
        return self._work_node_from_row(row)

    def list_work_nodes(
        self,
        run_id: str,
        *,
        parent_id: str | None = None,
        status: WorkNodeStatus | str | None = None,
        recursive: bool = True,
    ) -> tuple[WorkNode, ...]:
        sql, params = "SELECT * FROM work_nodes WHERE ultra_run_id=?", [run_id]
        if not recursive:
            if parent_id is None:
                sql += " AND parent_id IS NULL"
            else:
                sql += " AND parent_id=?"
                params.append(parent_id)
        elif parent_id is not None:
            # A recursive CTE keeps hierarchy reads deterministic and bounded.
            sql = (
                "WITH RECURSIVE subtree(id) AS (SELECT id FROM work_nodes WHERE id=? AND ultra_run_id=? "
                "UNION ALL SELECT w.id FROM work_nodes w JOIN subtree s ON w.parent_id=s.id) "
                "SELECT * FROM work_nodes WHERE id IN (SELECT id FROM subtree)"
            )
            params = [parent_id, run_id]
        if status is not None:
            sql += " AND status=?"
            params.append(WorkNodeStatus(status).value)
        sql += " ORDER BY depth,position,created_at,id"
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._work_node_from_row(row) for row in rows)

    def work_node_ancestors(self, node_id: str) -> tuple[WorkNode, ...]:
        node = self.get_work_node(node_id)
        result: list[WorkNode] = []
        current = node
        seen = {node.id}
        while current.parent_id:
            current = self.get_work_node(current.parent_id)
            if current.id in seen or current.ultra_run_id != node.ultra_run_id:
                raise StateCorruptionError("invalid work-node parent hierarchy")
            seen.add(current.id)
            result.append(current)
        result.reverse()
        return tuple(result)

    def transition_work_node(
        self,
        node_id: str,
        status: WorkNodeStatus | str,
        *,
        result: ResultPackageV1 | Mapping[str, Any] | None = None,
        error: str | None = None,
        checkpoint: str | None = None,
        increment_attempt: bool = False,
    ) -> WorkNode:
        node = self.get_work_node(node_id)
        target = WorkNodeStatus(status)
        package = ResultPackageV1.from_dict(result) if isinstance(result, Mapping) else result
        if target == WorkNodeStatus.IN_PROGRESS and node.depends_on:
            with self._lock:
                rows = self._connection.execute(
                    "SELECT id,status FROM work_nodes WHERE id IN (%s)" % ",".join("?" for _ in node.depends_on),
                    tuple(node.depends_on),
                ).fetchall()
            states = {row["id"]: row["status"] for row in rows}
            incomplete = [dep for dep in node.depends_on if states.get(dep) != WorkNodeStatus.COMPLETED.value]
            if incomplete:
                raise CompletionGateError(f"work-node dependencies are incomplete: {incomplete!r}")
        if target == WorkNodeStatus.COMPLETED and package is None and node.result is None:
            raise CompletionGateError("completing a work node requires a result package")
        attempts = node.attempts + int(increment_attempt)
        if attempts > node.max_attempts and target in {WorkNodeStatus.IN_PROGRESS, WorkNodeStatus.FIXING}:
            target = WorkNodeStatus.REVISION_REQUIRED
            error = error or "bounded fix attempts exhausted"
        now = utc_now()
        final_result = package or node.result
        with self.transaction() as connection:
            cursor = connection.execute(
                "UPDATE work_nodes SET status=?,attempts=?,result_json=?,error=?,checkpoint=?,updated_at=? "
                "WHERE id=? AND updated_at=?",
                (
                    target.value,
                    attempts,
                    _json(final_result.to_dict()) if final_result else None,
                    error,
                    checkpoint if checkpoint is not None else node.checkpoint,
                    _iso(now),
                    node_id,
                    _iso(node.updated_at),
                ),
            )
            if not cursor.rowcount:
                raise StateStoreError("work node changed concurrently")
            run = self._ultra_run_from_row(
                connection.execute("SELECT * FROM ultra_runs WHERE id=?", (node.ultra_run_id,)).fetchone()
            )
            self._event(
                connection,
                "ultra.node_status_changed",
                goal_id=run.goal_id,
                entity_type="work_node",
                entity_id=node_id,
                payload={"from": node.status.value, "to": target.value, "attempts": attempts},
            )
        return replace(
            node,
            status=target,
            attempts=attempts,
            result=final_result,
            error=error,
            checkpoint=checkpoint if checkpoint is not None else node.checkpoint,
            updated_at=now,
        )

    def update_work_node_definition(
        self,
        node_id: str,
        *,
        contract: TaskContractV1,
        depends_on: Iterable[str],
        assigned_role: str,
        checkpoint: str,
        metadata: Mapping[str, Any],
    ) -> WorkNode:
        """Persist the resumable structural snapshot of an existing node.

        Dynamic expansion updates a parent's children and dependency contract
        after the row is first created.  Those fields are checkpoint state, not
        merely status, and must survive a process restart.
        """

        node = self.get_work_node(node_id)
        dependencies = tuple(dict.fromkeys(str(value) for value in depends_on if str(value)))
        with self._lock:
            rows = self._connection.execute(
                "SELECT id,ultra_run_id FROM work_nodes WHERE id IN (%s)"
                % (",".join("?" for _ in dependencies) or "NULL"),
                dependencies,
            ).fetchall()
        found = {row["id"] for row in rows if row["ultra_run_id"] == node.ultra_run_id}
        missing = [value for value in dependencies if value not in found]
        if missing:
            raise StateStoreError(f"work-node dependency is missing or foreign: {missing!r}")
        now = utc_now()
        with self.transaction() as connection:
            cursor = connection.execute(
                "UPDATE work_nodes SET depends_on_json=?,contract_json=?,assigned_role=?,"
                "checkpoint=?,metadata_json=?,updated_at=? WHERE id=? AND updated_at=?",
                (
                    _json(dependencies),
                    _json(contract.to_dict()),
                    str(assigned_role),
                    str(checkpoint),
                    _json(dict(metadata)),
                    _iso(now),
                    node_id,
                    _iso(node.updated_at),
                ),
            )
            if not cursor.rowcount:
                raise StateStoreError("work node changed concurrently")
        return replace(
            node,
            contract=contract,
            depends_on=dependencies,
            assigned_role=str(assigned_role),
            checkpoint=str(checkpoint),
            metadata=dict(metadata),
            updated_at=now,
        )

    def sync_master_modules(self, run_id: str) -> tuple[WorkNode, ...]:
        """Materialize approved plan tasks without changing their fingerprint."""
        run = self.get_ultra_run(run_id)
        if not run.master_approved or run.plan_revision is None:
            raise MasterApprovalError("ULTRA master plan is not approved")
        plan = self.get_plan(run.goal_id, run.plan_revision)
        existing = {node.master_task_id: node for node in self.list_work_nodes(run_id) if node.is_master_module}
        modules: list[WorkNode] = []
        architecture_interfaces = run.architecture_spec.interfaces if run.architecture_spec else {}
        for position, task in enumerate(plan.tasks):
            if task.id in existing:
                modules.append(existing[task.id])
                continue
            write_paths = tuple(
                str(change.get("path"))
                for change in plan.expected_changes
                if task.id in {str(value).strip().upper() for value in change.get("supports_tasks", ())}
            )
            contract = TaskContractV1(
                objective=task.description or task.title,
                success_criteria=task.acceptance_criteria,
                write_paths=write_paths or (".",),
                forbidden_changes=tuple(self.get_goal(run.goal_id).constraints),
                interfaces=architecture_interfaces,
                metadata={"plan_revision": plan.revision, "task_id": task.id},
            )
            modules.append(
                self.create_work_node(
                    WorkNode(
                        ultra_run_id=run_id,
                        title=task.title,
                        objective=task.description or task.title,
                        contract=contract,
                        kind=WorkNodeKind.MODULE,
                        master_task_id=task.id,
                        position=position,
                        depends_on=tuple(
                            existing[dep].id for dep in task.depends_on if dep in existing
                        ),
                        assigned_role=task.role.name,
                    )
                )
            )
            existing[task.id] = modules[-1]
        return tuple(modules)

    @staticmethod
    def _agent_run_from_row(row: sqlite3.Row) -> AgentRun:
        result = _loads(row["result_json"], None)
        return AgentRun(
            id=row["id"],
            ultra_run_id=row["ultra_run_id"],
            work_node_id=row["work_node_id"],
            role=row["role"],
            provider=row["provider"],
            model=row["model"],
            phase=row["phase"],
            status=AgentRunStatus(row["status"]),
            attempt=row["attempt"],
            usage=_loads(row["usage_json"], {}),
            result=ResultPackageV1.from_dict(result) if result else None,
            error=row["error"],
            prompt_trace_id=row["prompt_trace_id"],
            side_effects=bool(row["side_effects"]),
            started_at=_dt(row["started_at"]),
            updated_at=_dt(row["updated_at"]),
            finished_at=_dt(row["finished_at"]),
        )

    def create_agent_run(self, agent_run: AgentRun | None = None, **kwargs: Any) -> AgentRun:
        item = agent_run or AgentRun(**kwargs)
        with self.transaction() as connection:
            run = connection.execute("SELECT goal_id FROM ultra_runs WHERE id=?", (item.ultra_run_id,)).fetchone()
            if run is None:
                raise NotFoundError(f"ULTRA run not found: {item.ultra_run_id}")
            if item.work_node_id:
                node = connection.execute(
                    "SELECT ultra_run_id FROM work_nodes WHERE id=?", (item.work_node_id,)
                ).fetchone()
                if node is None or node["ultra_run_id"] != item.ultra_run_id:
                    raise StateStoreError("agent work node is missing or belongs to another run")
            connection.execute(
                "INSERT INTO agent_runs("
                "id,ultra_run_id,work_node_id,role,provider,model,phase,status,attempt,usage_json,"
                "result_json,error,prompt_trace_id,side_effects,started_at,updated_at,finished_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    item.id,
                    item.ultra_run_id,
                    item.work_node_id,
                    item.role,
                    item.provider,
                    item.model,
                    item.phase,
                    item.status.value,
                    item.attempt,
                    _json(item.usage),
                    _json(item.result.to_dict()) if item.result else None,
                    item.error,
                    item.prompt_trace_id,
                    int(item.side_effects),
                    _iso(item.started_at),
                    _iso(item.updated_at),
                    _iso(item.finished_at),
                ),
            )
            self._event(
                connection,
                "ultra.agent_created",
                goal_id=run["goal_id"],
                entity_type="agent_run",
                entity_id=item.id,
                payload={"role": item.role, "node_id": item.work_node_id, "phase": item.phase},
            )
        return item

    def get_agent_run(self, agent_run_id: str) -> AgentRun:
        with self._lock:
            row = self._connection.execute("SELECT * FROM agent_runs WHERE id=?", (agent_run_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"agent run not found: {agent_run_id}")
        return self._agent_run_from_row(row)

    def list_agent_runs(
        self,
        run_id: str,
        *,
        work_node_id: str | None = None,
        status: AgentRunStatus | str | None = None,
    ) -> tuple[AgentRun, ...]:
        sql, params = "SELECT * FROM agent_runs WHERE ultra_run_id=?", [run_id]
        if work_node_id:
            sql += " AND work_node_id=?"
            params.append(work_node_id)
        if status is not None:
            sql += " AND status=?"
            params.append(AgentRunStatus(status).value)
        sql += " ORDER BY started_at,id"
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._agent_run_from_row(row) for row in rows)

    def update_agent_run(
        self,
        agent_run_id: str,
        status: AgentRunStatus | str,
        *,
        usage: Mapping[str, Any] | None = None,
        result: ResultPackageV1 | Mapping[str, Any] | None = None,
        error: str | None = None,
        prompt_trace_id: str | None = None,
        side_effects: bool | None = None,
    ) -> AgentRun:
        item = self.get_agent_run(agent_run_id)
        target = AgentRunStatus(status)
        package = ResultPackageV1.from_dict(result) if isinstance(result, Mapping) else result
        terminal = target in {
            AgentRunStatus.COMPLETED,
            AgentRunStatus.FAILED,
            AgentRunStatus.CANCELLED,
            AgentRunStatus.UNCERTAIN,
        }
        now = utc_now()
        next_usage = dict(item.usage)
        if usage:
            next_usage.update(usage)
        with self.transaction() as connection:
            cursor = connection.execute(
                "UPDATE agent_runs SET status=?,usage_json=?,result_json=?,error=?,prompt_trace_id=?,"
                "side_effects=?,updated_at=?,finished_at=? WHERE id=? AND updated_at=?",
                (
                    target.value,
                    _json(next_usage),
                    _json(package.to_dict()) if package else (
                        _json(item.result.to_dict()) if item.result else None
                    ),
                    error,
                    prompt_trace_id if prompt_trace_id is not None else item.prompt_trace_id,
                    int(side_effects if side_effects is not None else item.side_effects),
                    _iso(now),
                    _iso(now) if terminal else None,
                    agent_run_id,
                    _iso(item.updated_at),
                ),
            )
            if not cursor.rowcount:
                raise StateStoreError("agent run changed concurrently")
            goal_id = connection.execute(
                "SELECT goal_id FROM ultra_runs WHERE id=?", (item.ultra_run_id,)
            ).fetchone()[0]
            self._event(
                connection,
                "ultra.agent_status_changed",
                goal_id=goal_id,
                entity_type="agent_run",
                entity_id=agent_run_id,
                payload={"from": item.status.value, "to": target.value, "role": item.role},
            )
        return replace(
            item,
            status=target,
            usage=next_usage,
            result=package or item.result,
            error=error,
            prompt_trace_id=prompt_trace_id if prompt_trace_id is not None else item.prompt_trace_id,
            side_effects=side_effects if side_effects is not None else item.side_effects,
            updated_at=now,
            finished_at=now if terminal else None,
        )

    @staticmethod
    def _brain_entry_from_row(row: sqlite3.Row) -> BrainEntry:
        return BrainEntry(
            id=row["id"],
            ultra_run_id=row["ultra_run_id"],
            goal_id=row["goal_id"],
            work_node_id=row["work_node_id"],
            agent_run_id=row["agent_run_id"],
            section=BrainSection(row["section"]),
            title=row["title"],
            content=row["content"],
            data=_loads(row["data_json"], {}),
            role=row["role"],
            version=row["version"],
            supersedes_id=row["supersedes_id"],
            expires_at=_dt(row["expires_at"]),
            metadata=_loads(row["metadata_json"], {}),
            created_at=_dt(row["created_at"]),
            updated_at=_dt(row["updated_at"]),
        )

    def put_brain_entry(
        self,
        entry: BrainEntry | None = None,
        *,
        expected_version: int | None = None,
        **kwargs: Any,
    ) -> BrainEntry:
        proposed = entry or BrainEntry(**kwargs)
        with self.transaction() as connection:
            run = connection.execute(
                "SELECT goal_id FROM ultra_runs WHERE id=?", (proposed.ultra_run_id,)
            ).fetchone()
            if run is None or run["goal_id"] != proposed.goal_id:
                raise StateStoreError("brain entry goal does not match its ULTRA run")
            if proposed.work_node_id:
                node = connection.execute(
                    "SELECT ultra_run_id FROM work_nodes WHERE id=?", (proposed.work_node_id,)
                ).fetchone()
                if node is None or node["ultra_run_id"] != proposed.ultra_run_id:
                    raise StateStoreError("brain entry work node is missing or foreign")
            latest = connection.execute(
                "SELECT * FROM brain_entries WHERE ultra_run_id=? AND section=? AND title=? "
                "AND COALESCE(role,'')=COALESCE(?, '') ORDER BY version DESC LIMIT 1",
                (
                    proposed.ultra_run_id,
                    proposed.section.value,
                    proposed.title,
                    proposed.role,
                ),
            ).fetchone()
            current_version = latest["version"] if latest else 0
            if expected_version is not None and expected_version != current_version:
                raise ConcurrentBrainUpdateError(
                    f"brain entry expected version {expected_version}, found {current_version}"
                )
            now = utc_now()
            stored = replace(
                proposed,
                version=current_version + 1,
                supersedes_id=latest["id"] if latest else None,
                created_at=now,
                updated_at=now,
            )
            connection.execute(
                "INSERT INTO brain_entries("
                "id,ultra_run_id,goal_id,work_node_id,agent_run_id,section,title,content,data_json,role,"
                "version,supersedes_id,expires_at,metadata_json,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    stored.id,
                    stored.ultra_run_id,
                    stored.goal_id,
                    stored.work_node_id,
                    stored.agent_run_id,
                    stored.section.value,
                    stored.title,
                    stored.content,
                    _json(stored.data),
                    stored.role,
                    stored.version,
                    stored.supersedes_id,
                    _iso(stored.expires_at),
                    _json(stored.metadata),
                    _iso(stored.created_at),
                    _iso(stored.updated_at),
                ),
            )
            if self._fts5_available:
                connection.execute(
                    "INSERT INTO brain_entries_fts(entry_id,title,content,section,role) VALUES(?,?,?,?,?)",
                    (stored.id, stored.title, stored.content, stored.section.value, stored.role or ""),
                )
            self._event(
                connection,
                "ultra.brain_updated",
                goal_id=stored.goal_id,
                entity_type="brain_entry",
                entity_id=stored.id,
                payload={"section": stored.section.value, "title": stored.title, "version": stored.version},
            )
        return stored

    def get_brain_entry(self, entry_id: str) -> BrainEntry:
        with self._lock:
            row = self._connection.execute("SELECT * FROM brain_entries WHERE id=?", (entry_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"brain entry not found: {entry_id}")
        return self._brain_entry_from_row(row)

    def list_brain_entries(
        self,
        run_id: str,
        *,
        section: BrainSection | str | None = None,
        role: str | None = None,
        work_node_id: str | None = None,
        latest_only: bool = True,
        include_expired: bool = False,
        limit: int = 1_000,
    ) -> tuple[BrainEntry, ...]:
        filters, params = ["b.ultra_run_id=?"], [run_id]
        if section is not None:
            filters.append("b.section=?")
            params.append(BrainSection(section).value)
        if role is not None:
            filters.append("b.role=?")
            params.append(role)
        if work_node_id is not None:
            filters.append("b.work_node_id=?")
            params.append(work_node_id)
        if not include_expired:
            filters.append("(b.expires_at IS NULL OR b.expires_at>?)")
            params.append(_iso(utc_now()))
        if latest_only:
            filters.append(
                "NOT EXISTS(SELECT 1 FROM brain_entries newer WHERE newer.supersedes_id=b.id)"
            )
        sql = "SELECT b.* FROM brain_entries b WHERE " + " AND ".join(filters)
        sql += " ORDER BY b.updated_at DESC,b.id DESC LIMIT ?"
        params.append(max(1, min(limit, 10_000)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._brain_entry_from_row(row) for row in rows)

    def search_brain(
        self,
        run_id: str,
        query: str,
        *,
        section: BrainSection | str | None = None,
        role: str | None = None,
        limit: int = 20,
    ) -> tuple[BrainEntry, ...]:
        query = str(query).strip()
        if not query:
            return self.list_brain_entries(run_id, section=section, role=role, limit=limit)
        rows: list[sqlite3.Row] = []
        if self._fts5_available:
            # Treat model-authored focus text as literal content rather than
            # FTS5 syntax. Paths and prose commonly contain dots or slashes.
            fts_query = '"' + query.replace('"', '""') + '"'
            filters, params = ["b.ultra_run_id=?", "brain_entries_fts MATCH ?"], [run_id, fts_query]
            if section is not None:
                filters.append("b.section=?")
                params.append(BrainSection(section).value)
            if role is not None:
                filters.append("b.role=?")
                params.append(role)
            sql = (
                "SELECT b.* FROM brain_entries_fts f JOIN brain_entries b ON b.id=f.entry_id WHERE "
                + " AND ".join(filters)
                + " AND (b.expires_at IS NULL OR b.expires_at>?) "
                "ORDER BY bm25(brain_entries_fts),b.updated_at DESC LIMIT ?"
            )
            params.extend((_iso(utc_now()), max(1, min(limit, 100))))
            try:
                with self._lock:
                    rows = self._connection.execute(sql, tuple(params)).fetchall()
            except sqlite3.DatabaseError:
                rows = []
        if not rows:
            filters, params = ["ultra_run_id=?", "(title LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\')"], [run_id]
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            params.extend((f"%{escaped}%", f"%{escaped}%"))
            if section is not None:
                filters.append("section=?")
                params.append(BrainSection(section).value)
            if role is not None:
                filters.append("role=?")
                params.append(role)
            filters.append("(expires_at IS NULL OR expires_at>?)")
            params.append(_iso(utc_now()))
            sql = "SELECT * FROM brain_entries WHERE " + " AND ".join(filters)
            sql += " ORDER BY updated_at DESC LIMIT ?"
            params.append(max(1, min(limit, 100)))
            with self._lock:
                rows = self._connection.execute(sql, tuple(params)).fetchall()
        # Search returns the latest logical version of a matching entry.
        seen: set[tuple[str, str, str]] = set()
        result: list[BrainEntry] = []
        for row in rows:
            item = self._brain_entry_from_row(row)
            key = (item.section.value, item.title, item.role or "")
            if key not in seen:
                seen.add(key)
                result.append(item)
        return tuple(result[:limit])

    def record_memory_access(
        self,
        run_id: str,
        *,
        direction: str,
        query: str = "",
        work_node_id: str | None = None,
        agent_run_id: str | None = None,
        brain_entry_id: str | None = None,
        score: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        if direction not in {"read", "write"}:
            raise ValueError("memory direction must be 'read' or 'write'")
        access_id = new_id("memory")
        with self.transaction() as connection:
            if connection.execute("SELECT 1 FROM ultra_runs WHERE id=?", (run_id,)).fetchone() is None:
                raise NotFoundError(f"ULTRA run not found: {run_id}")
            connection.execute(
                "INSERT INTO memory_access("
                "id,ultra_run_id,work_node_id,agent_run_id,brain_entry_id,direction,query,score,metadata_json,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    access_id,
                    run_id,
                    work_node_id,
                    agent_run_id,
                    brain_entry_id,
                    direction,
                    str(query)[:4_000],
                    score,
                    _json(metadata or {}),
                    _iso(utc_now()),
                ),
            )
        return access_id

    def list_memory_access(self, run_id: str, *, limit: int = 100) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM memory_access WHERE ultra_run_id=? ORDER BY created_at DESC,id DESC LIMIT ?",
                (run_id, max(1, min(limit, 10_000))),
            ).fetchall()
        return tuple(
            {
                **dict(row),
                "metadata": _loads(row["metadata_json"], {}),
            }
            for row in rows
        )

    def _goal_fingerprint_for_run(self, run: UltraRun) -> str:
        if run.goal_spec is not None:
            return run.goal_spec.fingerprint
        goal = self.get_goal(run.goal_id)
        return hashlib.sha256(
            _json(
                {
                    "objective": goal.objective,
                    "constraints": list(goal.constraints),
                    "success_criteria": list(goal.success_criteria),
                }
            ).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _bounded_project_confidence(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    @classmethod
    def _effective_project_confidence(
        cls,
        confidence: float,
        reuse_count: int,
        metadata: Mapping[str, Any],
    ) -> float:
        positive = int(metadata.get("positive_outcomes") or 0)
        negative = int(metadata.get("negative_outcomes") or 0)
        reuse_boost = min(max(0, reuse_count), 20) * 0.01
        outcome_signal = min(positive, 20) * 0.015 - min(negative, 20) * 0.05
        return cls._bounded_project_confidence(float(confidence) + reuse_boost + outcome_signal)

    def _project_memory_payload(
        self,
        row: sqlite3.Row,
        *,
        relevance_score: float | None = None,
    ) -> dict[str, Any]:
        metadata = _loads(row["metadata_json"], {})
        effective_confidence = self._effective_project_confidence(
            float(row["confidence"]),
            int(row["reuse_count"]),
            metadata,
        )
        payload = {
            **dict(row),
            "evidence_refs": _loads(row["evidence_refs_json"], ()),
            "metadata": metadata,
            "effective_confidence": effective_confidence,
        }
        if relevance_score is not None:
            payload["relevance_score"] = relevance_score
        return payload

    def promote_brain_entry_to_project_memory(
        self,
        brain_entry_id: str,
        *,
        confidence: float,
        evidence_refs: Iterable[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Promote a run-local lesson into project-wide reusable memory."""

        entry = self.get_brain_entry(brain_entry_id)
        run = self.get_ultra_run(entry.ultra_run_id)
        confidence_value = self._bounded_project_confidence(confidence)
        evidence = tuple(str(item) for item in evidence_refs if str(item).strip())
        now = utc_now()
        memory_id = new_id("pmem")
        goal_fingerprint = self._goal_fingerprint_for_run(run)
        with self.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM project_memories WHERE section=? AND title=? AND goal_fingerprint=?",
                (entry.section.value, entry.title, goal_fingerprint),
            ).fetchone()
            if existing is None:
                memory_metadata = {
                    **dict(metadata or {}),
                    "promotion_count": 1,
                    "confidence_history": [
                        {
                            "event": "promoted",
                            "confidence": confidence_value,
                            "evidence_refs": list(evidence),
                            "at": _iso(now),
                        }
                    ],
                }
                connection.execute(
                    "INSERT INTO project_memories("
                    "id,source_ultra_run_id,source_brain_entry_id,goal_fingerprint,section,title,content,"
                    "confidence,evidence_refs_json,reuse_count,superseded_by,metadata_json,created_at,updated_at"
                    ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        memory_id,
                        entry.ultra_run_id,
                        entry.id,
                        goal_fingerprint,
                        entry.section.value,
                        entry.title,
                        entry.content,
                        confidence_value,
                        _json(evidence),
                        0,
                        None,
                        _json(memory_metadata),
                        _iso(now),
                        _iso(now),
                    ),
                )
            else:
                existing_metadata = _loads(existing["metadata_json"], {})
                merged_evidence = tuple(
                    dict.fromkeys(
                        [
                            *(_loads(existing["evidence_refs_json"], ()) or ()),
                            *evidence,
                        ]
                    )
                )
                history = list(existing_metadata.get("confidence_history") or ())
                promotion_count = int(existing_metadata.get("promotion_count") or 1) + 1
                reinforced_confidence = max(float(existing["confidence"]), confidence_value)
                if confidence_value >= float(existing["confidence"]):
                    reinforced_confidence = self._bounded_project_confidence(
                        reinforced_confidence + min(0.04, 0.01 * promotion_count)
                    )
                history.append(
                    {
                        "event": "reinforced",
                        "input_confidence": confidence_value,
                        "confidence": reinforced_confidence,
                        "evidence_refs": list(evidence),
                        "at": _iso(now),
                    }
                )
                merged_metadata = {
                    **existing_metadata,
                    **dict(metadata or {}),
                    "promotion_count": promotion_count,
                    "confidence_history": history[-50:],
                    "last_reinforced_at": _iso(now),
                }
                connection.execute(
                    "UPDATE project_memories SET "
                    "source_ultra_run_id=?,source_brain_entry_id=?,content=?,confidence=?,"
                    "evidence_refs_json=?,metadata_json=?,updated_at=? "
                    "WHERE id=?",
                    (
                        entry.ultra_run_id,
                        entry.id,
                        entry.content,
                        reinforced_confidence,
                        _json(merged_evidence),
                        _json(merged_metadata),
                        _iso(now),
                        existing["id"],
                    ),
                )
            row = connection.execute(
                "SELECT * FROM project_memories WHERE section=? AND title=? AND goal_fingerprint=?",
                (entry.section.value, entry.title, goal_fingerprint),
            ).fetchone()
        assert row is not None
        return self._project_memory_payload(row)

    def search_project_memory(
        self,
        query: str,
        *,
        section: BrainSection | str | None = None,
        min_confidence: float = 0.0,
        limit: int = 20,
    ) -> tuple[dict[str, Any], ...]:
        query_text = str(query or "").strip()
        terms = [term.casefold() for term in re.findall(r"[\w-]+", query_text)]
        confidence_floor = self._bounded_project_confidence(min_confidence)
        filters = ["confidence>=?", "superseded_by IS NULL"]
        params: list[Any] = [max(0.0, confidence_floor - 0.25)]
        if section is not None:
            filters.append("section=?")
            params.append(BrainSection(section).value)
        sql = "SELECT * FROM project_memories WHERE " + " AND ".join(filters)
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        scored: list[tuple[float, sqlite3.Row]] = []
        for row in rows:
            metadata = _loads(row["metadata_json"], {})
            effective_confidence = self._effective_project_confidence(
                float(row["confidence"]),
                int(row["reuse_count"]),
                metadata,
            )
            if effective_confidence < confidence_floor:
                continue
            haystack = f"{row['title']} {row['content']}".casefold()
            term_score = sum(1.0 for term in terms if term in haystack) if terms else 0.0
            if terms and term_score == 0:
                continue
            evidence_score = min(len(_loads(row["evidence_refs_json"], ()) or ()), 10) * 0.01
            score = term_score + effective_confidence + evidence_score
            scored.append((score, row))
        result = []
        for _score, row in sorted(
            scored,
            key=lambda item: (
                -item[0],
                -self._effective_project_confidence(
                    float(item[1]["confidence"]),
                    int(item[1]["reuse_count"]),
                    _loads(item[1]["metadata_json"], {}),
                ),
                -int(item[1]["reuse_count"]),
                item[1]["updated_at"],
            ),
        )[: max(1, min(limit, 100))]:
            result.append(self._project_memory_payload(row, relevance_score=_score))
        return tuple(result)

    def record_project_memory_use(self, memory_id: str) -> None:
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM project_memories WHERE id=?",
                (memory_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"project memory not found: {memory_id}")
            metadata = _loads(row["metadata_json"], {})
            now = utc_now()
            metadata["last_used_at"] = _iso(now)
            metadata["use_count_observed"] = int(metadata.get("use_count_observed") or 0) + 1
            cursor = connection.execute(
                "UPDATE project_memories SET reuse_count=reuse_count+1,metadata_json=?,updated_at=? WHERE id=?",
                (_json(metadata), _iso(now), memory_id),
            )
            if not cursor.rowcount:
                raise NotFoundError(f"project memory not found: {memory_id}")

    def record_project_memory_outcome(
        self,
        memory_id: str,
        *,
        succeeded: bool,
        evidence_ref: str = "",
        reason: str = "",
        weight: float = 1.0,
    ) -> dict[str, Any]:
        """Update project-memory confidence from downstream evidence.

        Success nudges confidence upward slowly; failures penalize more strongly
        because stale or harmful lessons are dangerous for weak-model orchestration.
        """

        bounded_weight = max(0.1, min(3.0, float(weight)))
        now = utc_now()
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM project_memories WHERE id=?",
                (memory_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"project memory not found: {memory_id}")
            metadata = _loads(row["metadata_json"], {})
            old_confidence = float(row["confidence"])
            delta = (0.035 if succeeded else -0.12) * bounded_weight
            new_confidence = self._bounded_project_confidence(old_confidence + delta)
            positive = int(metadata.get("positive_outcomes") or 0)
            negative = int(metadata.get("negative_outcomes") or 0)
            if succeeded:
                positive += 1
            else:
                negative += 1
            history = list(metadata.get("confidence_history") or ())
            event = {
                "event": "outcome",
                "succeeded": bool(succeeded),
                "delta": delta,
                "old_confidence": old_confidence,
                "confidence": new_confidence,
                "evidence_ref": str(evidence_ref or ""),
                "reason": str(reason or "")[:1_000],
                "at": _iso(now),
            }
            history.append(event)
            metadata.update(
                {
                    "positive_outcomes": positive,
                    "negative_outcomes": negative,
                    "last_outcome": event,
                    "confidence_history": history[-50:],
                }
            )
            evidence = list(_loads(row["evidence_refs_json"], ()) or ())
            if evidence_ref and evidence_ref not in evidence:
                evidence.append(str(evidence_ref))
            connection.execute(
                "UPDATE project_memories SET confidence=?,evidence_refs_json=?,metadata_json=?,updated_at=? WHERE id=?",
                (
                    new_confidence,
                    _json(tuple(evidence)),
                    _json(metadata),
                    _iso(now),
                    memory_id,
                ),
            )
            updated = connection.execute(
                "SELECT * FROM project_memories WHERE id=?",
                (memory_id,),
            ).fetchone()
        assert updated is not None
        return self._project_memory_payload(updated)

    def record_benchmark_result(
        self,
        *,
        suite_name: str,
        scenario_name: str,
        provider: str,
        model: str,
        inputs: Mapping[str, Any] | None = None,
        metrics: Mapping[str, Any] | None = None,
        scores: Mapping[str, Any] | None = None,
        result: str = "unknown",
        artifact_refs: Iterable[str] = (),
        ultra_run_id: str | None = None,
        blocker: str | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
    ) -> dict[str, Any]:
        if not suite_name.strip() or not scenario_name.strip():
            raise ValueError("benchmark requires suite and scenario names")
        benchmark_id = new_id("bench")
        started = started_at or utc_now()
        ended = ended_at or utc_now()
        created = utc_now()
        evaluation_authority = str(
            (inputs or {}).get("evaluation_authority")
            or (
                "legacy_heuristic"
                if suite_name == "weak-model-html"
                else "deterministic_harness"
            )
        )
        with self.transaction() as connection:
            if ultra_run_id and connection.execute("SELECT 1 FROM ultra_runs WHERE id=?", (ultra_run_id,)).fetchone() is None:
                raise NotFoundError(f"ULTRA run not found: {ultra_run_id}")
            connection.execute(
                "INSERT INTO benchmark_runs("
                "id,suite_name,scenario_name,provider,model,ultra_run_id,inputs_json,metrics_json,"
                "scores_json,result,artifact_refs_json,blocker,started_at,ended_at,created_at,"
                "evaluation_authority) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    benchmark_id,
                    suite_name,
                    scenario_name,
                    provider,
                    model,
                    ultra_run_id,
                    _json(inputs or {}),
                    _json(metrics or {}),
                    _json(scores or {}),
                    str(result),
                    _json(tuple(str(item) for item in artifact_refs)),
                    blocker,
                    _iso(started),
                    _iso(ended),
                    _iso(created),
                    evaluation_authority,
                ),
            )
        return self.list_benchmark_results(limit=1)[0]

    def list_benchmark_results(
        self,
        *,
        suite_name: str | None = None,
        scenario_name: str | None = None,
        limit: int = 100,
    ) -> tuple[dict[str, Any], ...]:
        filters: list[str] = []
        params: list[Any] = []
        if suite_name is not None:
            filters.append("suite_name=?")
            params.append(suite_name)
        if scenario_name is not None:
            filters.append("scenario_name=?")
            params.append(scenario_name)
        sql = "SELECT * FROM benchmark_runs"
        if filters:
            sql += " WHERE " + " AND ".join(filters)
        sql += " ORDER BY created_at DESC,id DESC LIMIT ?"
        params.append(max(1, min(limit, 10_000)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(
            {
                **dict(row),
                "inputs": _loads(row["inputs_json"], {}),
                "metrics": _loads(row["metrics_json"], {}),
                "scores": _loads(row["scores_json"], {}),
                "artifact_refs": _loads(row["artifact_refs_json"], ()),
            }
            for row in rows
        )

    def post_swarm_message(self, message: SwarmMessageV1 | None = None, **kwargs: Any) -> dict[str, Any]:
        item = message or SwarmMessageV1(**kwargs)
        with self.transaction() as connection:
            if connection.execute("SELECT 1 FROM ultra_runs WHERE id=?", (item.ultra_run_id,)).fetchone() is None:
                raise NotFoundError(f"ULTRA run not found: {item.ultra_run_id}")
            connection.execute(
                "INSERT INTO swarm_messages("
                "id,ultra_run_id,protocol_version,sender_agent_id,recipient_agent_id,message_type,topic,"
                "payload_json,confidence,correlation_id,parent_message_id,fencing_token,deadline,evidence_json,"
                "schema_name,created_at,consumed_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    item.id,
                    item.ultra_run_id,
                    item.protocol_version,
                    item.sender_agent_id,
                    item.recipient_agent_id,
                    item.message_type.value,
                    item.topic,
                    _json(item.payload),
                    item.confidence,
                    item.correlation_id,
                    item.parent_message_id,
                    item.fencing_token,
                    item.deadline,
                    _json(item.evidence),
                    item.schema_name,
                    _iso(item.created_at),
                    None,
                ),
            )
        return self.get_swarm_message(item.id)

    def get_swarm_message(self, message_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute("SELECT * FROM swarm_messages WHERE id=?", (message_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"swarm message not found: {message_id}")
        return {
            **dict(row),
            "payload": _loads(row["payload_json"], {}),
            "evidence": _loads(row["evidence_json"], []),
            "message_type": SwarmMessageType(row["message_type"]).value,
        }

    def list_swarm_messages(
        self,
        ultra_run_id: str,
        *,
        recipient_agent_id: str | None = None,
        topic: str | None = None,
        include_consumed: bool = False,
        limit: int = 100,
    ) -> tuple[dict[str, Any], ...]:
        filters = ["ultra_run_id=?"]
        params: list[Any] = [ultra_run_id]
        if recipient_agent_id is not None:
            filters.append("recipient_agent_id=?")
            params.append(recipient_agent_id)
        if topic is not None:
            filters.append("topic=?")
            params.append(topic)
        if not include_consumed:
            filters.append("consumed_at IS NULL")
        sql = "SELECT id FROM swarm_messages WHERE " + " AND ".join(filters)
        sql += " ORDER BY created_at,id LIMIT ?"
        params.append(max(1, min(limit, 10_000)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self.get_swarm_message(row["id"]) for row in rows)

    def mark_swarm_message_consumed(self, message_id: str) -> dict[str, Any]:
        with self.transaction() as connection:
            cursor = connection.execute(
                "UPDATE swarm_messages SET consumed_at=COALESCE(consumed_at, ?) WHERE id=?",
                (_iso(utc_now()), message_id),
            )
            if not cursor.rowcount:
                raise NotFoundError(f"swarm message not found: {message_id}")
        return self.get_swarm_message(message_id)

    def elect_consensus_leader(
        self,
        ultra_run_id: str,
        *,
        candidates: Iterable[str] = (),
    ) -> str:
        candidate_set = {str(item) for item in candidates if str(item).strip()}
        registry = [
            item for item in self.list_agent_registry(ultra_run_id)
            if item.state not in {AgentState.CANCELLED, AgentState.FAILED}
            and (not candidate_set or item.runtime_id in candidate_set)
        ]
        if not registry:
            if candidate_set:
                return sorted(candidate_set)[0]
            raise NotFoundError(f"no eligible agents for consensus leader in run {ultra_run_id}")
        return sorted(registry, key=lambda item: (item.display_index, item.runtime_id))[0].runtime_id

    def acquire_coordinator_lease(
        self,
        ultra_run_id: str,
        *,
        candidates: Iterable[str] = (),
        ttl_seconds: int = 30,
    ) -> dict[str, Any]:
        """Acquire or renew one deterministic leader lease with a fencing token."""

        now = utc_now()
        expires = now + timedelta(seconds=max(5, min(int(ttl_seconds), 3_600)))
        candidate_ids = tuple(dict.fromkeys(str(item) for item in candidates if str(item).strip()))
        selected = self.elect_consensus_leader(ultra_run_id, candidates=candidate_ids)
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM coordinator_leases WHERE ultra_run_id=?", (ultra_run_id,)
            ).fetchone()
            active = row is not None and (_dt(row["expires_at"]) or now) > now
            if active and (not candidate_ids or str(row["leader_agent_id"]) in candidate_ids):
                selected = str(row["leader_agent_id"])
                fencing = int(row["fencing_token"])
            else:
                fencing = int(row["fencing_token"] if row is not None else 0) + 1
            connection.execute(
                "INSERT INTO coordinator_leases(ultra_run_id,leader_agent_id,fencing_token,expires_at,updated_at) "
                "VALUES(?,?,?,?,?) ON CONFLICT(ultra_run_id) DO UPDATE SET leader_agent_id=excluded.leader_agent_id,"
                "fencing_token=excluded.fencing_token,expires_at=excluded.expires_at,updated_at=excluded.updated_at",
                (ultra_run_id, selected, fencing, _iso(expires), _iso(now)),
            )
        return {
            "ultra_run_id": ultra_run_id,
            "leader_agent_id": selected,
            "fencing_token": fencing,
            "expires_at": _iso(expires),
        }

    def open_consensus_round(
        self,
        *,
        ultra_run_id: str,
        topic: str,
        quorum: int,
        leader_agent_id: str | None = None,
        candidates: Iterable[str] = (),
    ) -> dict[str, Any]:
        leader = leader_agent_id or self.elect_consensus_leader(ultra_run_id, candidates=candidates)
        item = ConsensusRoundV1(
            ultra_run_id=ultra_run_id,
            topic=topic,
            leader_agent_id=leader,
            quorum=quorum,
        )
        with self.transaction() as connection:
            if connection.execute("SELECT 1 FROM ultra_runs WHERE id=?", (ultra_run_id,)).fetchone() is None:
                raise NotFoundError(f"ULTRA run not found: {ultra_run_id}")
            connection.execute(
                "INSERT INTO consensus_rounds("
                "id,ultra_run_id,topic,leader_agent_id,quorum,status,decision_json,created_at,updated_at,closed_at"
                ") VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    item.id,
                    item.ultra_run_id,
                    item.topic,
                    item.leader_agent_id,
                    item.quorum,
                    item.status.value,
                    _json(item.decision),
                    _iso(item.created_at),
                    _iso(item.updated_at),
                    None,
                ),
            )
        return self.get_consensus_round(item.id)

    def get_consensus_round(self, round_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute("SELECT * FROM consensus_rounds WHERE id=?", (round_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"consensus round not found: {round_id}")
        return {
            **dict(row),
            "decision": _loads(row["decision_json"], {}),
            "votes": self.list_consensus_votes(round_id),
        }

    def list_consensus_rounds(
        self,
        ultra_run_id: str,
        *,
        status: ConsensusStatus | str | None = None,
        topic_prefix: str | None = None,
        limit: int = 1_000,
    ) -> tuple[dict[str, Any], ...]:
        filters = ["ultra_run_id=?"]
        params: list[Any] = [ultra_run_id]
        if status is not None:
            filters.append("status=?")
            params.append(ConsensusStatus(status).value)
        if topic_prefix:
            filters.append("topic LIKE ?")
            params.append(f"{topic_prefix}%")
        sql = "SELECT id FROM consensus_rounds WHERE " + " AND ".join(filters)
        sql += " ORDER BY created_at,id LIMIT ?"
        params.append(max(1, min(limit, 10_000)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self.get_consensus_round(row["id"]) for row in rows)

    def list_consensus_votes(self, round_id: str) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM consensus_votes WHERE round_id=? ORDER BY created_at,voter_agent_id",
                (round_id,),
            ).fetchall()
        return tuple(
            {
                **dict(row),
                "evidence": _loads(row["evidence_json"], {}),
            }
            for row in rows
        )

    def record_consensus_vote(self, vote: ConsensusVoteV1 | None = None, **kwargs: Any) -> dict[str, Any]:
        item = vote or ConsensusVoteV1(**kwargs)
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT status FROM consensus_rounds WHERE id=?",
                (item.round_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"consensus round not found: {item.round_id}")
            if ConsensusStatus(row["status"]) is not ConsensusStatus.OPEN:
                raise StateStoreError("cannot vote on a closed consensus round")
            connection.execute(
                "INSERT INTO consensus_votes(round_id,voter_agent_id,verdict,confidence,rationale,evidence_json,created_at) "
                "VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(round_id,voter_agent_id) DO UPDATE SET "
                "verdict=excluded.verdict,confidence=excluded.confidence,rationale=excluded.rationale,"
                "evidence_json=excluded.evidence_json,created_at=excluded.created_at",
                (
                    item.round_id,
                    item.voter_agent_id,
                    item.verdict,
                    item.confidence,
                    item.rationale,
                    _json(item.evidence),
                    _iso(item.created_at),
                ),
            )
        return self.tally_consensus_round(item.round_id)

    def tally_consensus_round(self, round_id: str) -> dict[str, Any]:
        round_item = self.get_consensus_round(round_id)
        if ConsensusStatus(round_item["status"]) is not ConsensusStatus.OPEN:
            return round_item
        votes = round_item["votes"]
        quorum = int(round_item["quorum"])
        decisive = [item for item in votes if item["verdict"] in {"accept", "reject"}]
        if len(decisive) < quorum:
            return round_item
        accept_score = sum(float(item["confidence"]) for item in decisive if item["verdict"] == "accept")
        reject_score = sum(float(item["confidence"]) for item in decisive if item["verdict"] == "reject")
        if accept_score > reject_score:
            status = ConsensusStatus.ACCEPTED
            verdict = "accept"
        elif reject_score > accept_score:
            status = ConsensusStatus.REJECTED
            verdict = "reject"
        else:
            status = ConsensusStatus.TIED
            verdict = "tie"
        decision = {
            "verdict": verdict,
            "accept_score": accept_score,
            "reject_score": reject_score,
            "quorum": quorum,
            "votes": len(decisive),
        }
        now = utc_now()
        with self.transaction() as connection:
            connection.execute(
                "UPDATE consensus_rounds SET status=?,decision_json=?,updated_at=?,closed_at=? WHERE id=?",
                (status.value, _json(decision), _iso(now), _iso(now), round_id),
            )
        return self.get_consensus_round(round_id)

    def resolve_consensus_tie(
        self,
        round_id: str,
        *,
        judge_agent_id: str,
        verdict: str,
        confidence: float = 1.0,
        rationale: str = "",
        evidence: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        normalized = str(verdict).strip().casefold()
        if normalized not in {"accept", "reject"}:
            raise ValueError("judge verdict must be accept or reject")
        current = self.get_consensus_round(round_id)
        if ConsensusStatus(current["status"]) is not ConsensusStatus.TIED:
            raise StateStoreError("an independent judge may resolve only a tied consensus round")
        decision = {
            **dict(current.get("decision", {})),
            "verdict": normalized,
            "resolved_from": "tie",
            "judge_agent_id": str(judge_agent_id),
            "judge_confidence": max(0.0, min(1.0, float(confidence))),
            "judge_rationale": str(rationale),
            "judge_evidence": dict(evidence or {}),
        }
        status = ConsensusStatus.ACCEPTED if normalized == "accept" else ConsensusStatus.REJECTED
        now = utc_now()
        with self.transaction() as connection:
            connection.execute(
                "UPDATE consensus_rounds SET status=?,decision_json=?,updated_at=?,closed_at=? WHERE id=?",
                (status.value, _json(decision), _iso(now), _iso(now), round_id),
            )
        return self.get_consensus_round(round_id)

    @staticmethod
    def _artifact_from_row(row: sqlite3.Row) -> Artifact:
        return Artifact(
            id=row["id"],
            ultra_run_id=row["ultra_run_id"],
            work_node_id=row["work_node_id"],
            agent_run_id=row["agent_run_id"],
            kind=row["kind"],
            uri=row["uri"],
            path=row["path"],
            content_hash=row["content_hash"],
            pre_write_hash=row["pre_write_hash"],
            evidence=_loads(row["evidence_json"], {}),
            metadata=_loads(row["metadata_json"], {}),
            created_at=_dt(row["created_at"]),
        )

    def add_artifact(self, artifact: Artifact | None = None, **kwargs: Any) -> Artifact:
        item = artifact or Artifact(**kwargs)
        with self.transaction() as connection:
            run = connection.execute(
                "SELECT goal_id FROM ultra_runs WHERE id=?", (item.ultra_run_id,)
            ).fetchone()
            if run is None:
                raise NotFoundError(f"ULTRA run not found: {item.ultra_run_id}")
            if item.work_node_id:
                node = connection.execute(
                    "SELECT ultra_run_id FROM work_nodes WHERE id=?", (item.work_node_id,)
                ).fetchone()
                if node is None or node["ultra_run_id"] != item.ultra_run_id:
                    raise StateStoreError("artifact work node is missing or foreign")
            connection.execute(
                "INSERT INTO artifacts("
                "id,ultra_run_id,work_node_id,agent_run_id,kind,uri,path,content_hash,pre_write_hash,"
                "evidence_json,metadata_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    item.id,
                    item.ultra_run_id,
                    item.work_node_id,
                    item.agent_run_id,
                    item.kind,
                    item.uri,
                    item.path,
                    item.content_hash,
                    item.pre_write_hash,
                    _json(item.evidence),
                    _json(item.metadata),
                    _iso(item.created_at),
                ),
            )
            self._event(
                connection,
                "ultra.artifact_added",
                goal_id=run["goal_id"],
                entity_type="artifact",
                entity_id=item.id,
                payload={"kind": item.kind, "uri": item.uri, "node_id": item.work_node_id},
            )
        return item

    def list_artifacts(
        self,
        run_id: str,
        *,
        work_node_id: str | None = None,
        kind: str | None = None,
        limit: int = 1_000,
    ) -> tuple[Artifact, ...]:
        sql, params = "SELECT * FROM artifacts WHERE ultra_run_id=?", [run_id]
        if work_node_id:
            sql += " AND work_node_id=?"
            params.append(work_node_id)
        if kind:
            sql += " AND kind=?"
            params.append(kind)
        sql += " ORDER BY created_at,id LIMIT ?"
        params.append(max(1, min(limit, 10_000)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._artifact_from_row(row) for row in rows)

    def add_prompt_trace(
        self,
        trace: PromptTraceV1 | None = None,
        *,
        max_bytes: int = DEFAULT_TRACE_MAX_BYTES,
        **kwargs: Any,
    ) -> PromptTraceV1:
        """Persist a compressed, redacted trace without hidden reasoning."""
        proposed = trace or PromptTraceV1(**kwargs)
        max_bytes = max(4_096, min(int(max_bytes), MAX_TRACE_MAX_BYTES))
        safe_system, changed_system = _redact_trace_text(proposed.system_prompt)
        safe_context_value, changed_context = _redact_trace_value(proposed.context_package)
        safe_self, changed_self = _redact_trace_text(proposed.self_prompt)
        safe_reasoning, changed_reasoning = _redact_trace_text(proposed.reasoning_summary)
        safe_metadata, changed_metadata = _redact_trace_value(proposed.metadata)
        safe_insights: list[InsightV1] = []
        changed_insights = False
        for insight in proposed.insights:
            value, changed = _redact_trace_value(insight.to_dict())
            safe_insights.append(InsightV1.from_dict(value))
            changed_insights = changed_insights or changed
        context_text = _json(safe_context_value)
        original_size = sum(
            len(value.encode("utf-8")) for value in (safe_system, context_text, safe_self)
        )
        # Context gets half the budget because it normally carries the useful
        # retrieval evidence; the two prompts split the remaining half.
        safe_system, cut_system = _truncate_utf8(safe_system, max_bytes // 4)
        context_text, cut_context = _truncate_utf8(context_text, max_bytes // 2)
        safe_self, cut_self = _truncate_utf8(safe_self, max_bytes - 3 * (max_bytes // 4))
        try:
            safe_context = json.loads(context_text)
        except json.JSONDecodeError:
            safe_context = {"truncated_serialized_context": context_text}
        blobs = tuple(zlib.compress(value.encode("utf-8"), level=9) for value in (safe_system, context_text, safe_self))
        redacted = (
            proposed.redacted
            or changed_system
            or changed_context
            or changed_self
            or changed_reasoning
            or changed_metadata
            or changed_insights
        )
        truncated = proposed.truncated or cut_system or cut_context or cut_self
        stored = replace(
            proposed,
            system_prompt=safe_system,
            context_package=safe_context,
            self_prompt=safe_self,
            reasoning_summary=safe_reasoning[:20_000],
            insights=tuple(safe_insights),
            redacted=redacted,
            truncated=truncated,
            metadata=dict(safe_metadata),
        )
        with self.transaction() as connection:
            run = connection.execute(
                "SELECT goal_id FROM ultra_runs WHERE id=?", (stored.ultra_run_id,)
            ).fetchone()
            if run is None:
                raise NotFoundError(f"ULTRA run not found: {stored.ultra_run_id}")
            connection.execute(
                "INSERT INTO prompt_traces("
                "id,ultra_run_id,work_node_id,agent_run_id,role,system_prompt_blob,context_blob,"
                "self_prompt_blob,compression,raw_size,stored_size,redacted,truncated,reasoning_summary,"
                "insights_json,omitted_json,metadata_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "work_node_id=excluded.work_node_id,agent_run_id=excluded.agent_run_id,"
                "role=excluded.role,system_prompt_blob=excluded.system_prompt_blob,"
                "context_blob=excluded.context_blob,self_prompt_blob=excluded.self_prompt_blob,"
                "compression=excluded.compression,raw_size=excluded.raw_size,"
                "stored_size=excluded.stored_size,redacted=excluded.redacted,"
                "truncated=excluded.truncated,reasoning_summary=excluded.reasoning_summary,"
                "insights_json=excluded.insights_json,omitted_json=excluded.omitted_json,"
                "metadata_json=excluded.metadata_json",
                (
                    stored.id,
                    stored.ultra_run_id,
                    stored.work_node_id,
                    stored.agent_run_id,
                    stored.role,
                    blobs[0],
                    blobs[1],
                    blobs[2],
                    "zlib",
                    original_size,
                    sum(len(blob) for blob in blobs),
                    int(stored.redacted),
                    int(stored.truncated),
                    stored.reasoning_summary,
                    _json([item.to_dict() for item in stored.insights]),
                    _json(stored.omitted_sections),
                    _json(stored.metadata),
                    _iso(stored.created_at),
                ),
            )
            connection.execute(
                "DELETE FROM prompt_traces WHERE ultra_run_id=? AND id NOT IN ("
                "SELECT id FROM prompt_traces WHERE ultra_run_id=? "
                "ORDER BY created_at DESC,id DESC LIMIT ?)",
                (
                    stored.ultra_run_id,
                    stored.ultra_run_id,
                    MAX_PROMPT_TRACES_PER_RUN,
                ),
            )
            self._event(
                connection,
                "ultra.trace_added",
                goal_id=run["goal_id"],
                entity_type="prompt_trace",
                entity_id=stored.id,
                payload={"role": stored.role, "redacted": redacted, "truncated": truncated},
            )
        return stored

    @staticmethod
    def _prompt_trace_from_row(row: sqlite3.Row) -> PromptTraceV1:
        try:
            if row["compression"] != "zlib":
                raise StateCorruptionError("unsupported prompt-trace compression")
            system_prompt = zlib.decompress(row["system_prompt_blob"]).decode("utf-8")
            context_text = zlib.decompress(row["context_blob"]).decode("utf-8")
            self_prompt = zlib.decompress(row["self_prompt_blob"]).decode("utf-8")
            try:
                context = json.loads(context_text)
            except json.JSONDecodeError:
                context = {"truncated_serialized_context": context_text}
        except (ValueError, TypeError, zlib.error, UnicodeDecodeError) as exc:
            raise StateCorruptionError("invalid compressed prompt trace") from exc
        return PromptTraceV1(
            id=row["id"],
            ultra_run_id=row["ultra_run_id"],
            work_node_id=row["work_node_id"],
            agent_run_id=row["agent_run_id"],
            role=row["role"],
            system_prompt=system_prompt,
            context_package=context,
            self_prompt=self_prompt,
            reasoning_summary=row["reasoning_summary"],
            insights=tuple(InsightV1.from_dict(item) for item in _loads(row["insights_json"], [])),
            omitted_sections=tuple(_loads(row["omitted_json"], [])),
            redacted=bool(row["redacted"]),
            truncated=bool(row["truncated"]),
            metadata=_loads(row["metadata_json"], {}),
            created_at=_dt(row["created_at"]),
        )

    def get_prompt_trace(self, trace_id: str) -> PromptTraceV1:
        with self._lock:
            row = self._connection.execute("SELECT * FROM prompt_traces WHERE id=?", (trace_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"prompt trace not found: {trace_id}")
        return self._prompt_trace_from_row(row)

    def list_prompt_traces(
        self,
        run_id: str,
        *,
        work_node_id: str | None = None,
        agent_run_id: str | None = None,
        limit: int = 100,
    ) -> tuple[PromptTraceV1, ...]:
        sql, params = "SELECT * FROM prompt_traces WHERE ultra_run_id=?", [run_id]
        if work_node_id:
            sql += " AND work_node_id=?"
            params.append(work_node_id)
        if agent_run_id:
            sql += " AND agent_run_id=?"
            params.append(agent_run_id)
        sql += " ORDER BY created_at DESC,id DESC LIMIT ?"
        params.append(max(1, min(limit, 1_000)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._prompt_trace_from_row(row) for row in rows)

    def latest_prompt_trace(self, run_id: str) -> PromptTraceV1 | None:
        traces = self.list_prompt_traces(run_id, limit=1)
        return traces[0] if traces else None

    @staticmethod
    def _resource_lease_from_row(row: sqlite3.Row) -> ResourceLease:
        return ResourceLease(
            id=row["id"],
            ultra_run_id=row["ultra_run_id"],
            work_node_id=row["work_node_id"],
            agent_run_id=row["agent_run_id"],
            normalized_path=row["normalized_path"],
            pre_write_hash=row["pre_write_hash"],
            status=LeaseStatus(row["status"]),
            acquired_at=_dt(row["acquired_at"]),
            updated_at=_dt(row["updated_at"]),
            expires_at=_dt(row["expires_at"]),
            released_at=_dt(row["released_at"]),
        )

    def acquire_resource_lease(
        self,
        run_id: str,
        work_node_id: str,
        path: str,
        *,
        agent_run_id: str | None = None,
        pre_write_hash: str | None = None,
        ttl_seconds: int = 300,
    ) -> ResourceLease:
        normalized = normalize_contract_path(path)
        ttl_seconds = max(5, min(int(ttl_seconds), 3_600))
        now = utc_now()
        expires = now + timedelta(seconds=ttl_seconds)
        with self.transaction() as connection:
            node = connection.execute(
                "SELECT ultra_run_id FROM work_nodes WHERE id=?", (work_node_id,)
            ).fetchone()
            if node is None or node["ultra_run_id"] != run_id:
                raise StateStoreError("lease work node is missing or belongs to another run")
            connection.execute(
                "UPDATE resource_leases SET status=?,updated_at=?,released_at=? "
                "WHERE status=? AND expires_at<=?",
                (
                    LeaseStatus.EXPIRED.value,
                    _iso(now),
                    _iso(now),
                    LeaseStatus.ACTIVE.value,
                    _iso(now),
                ),
            )
            active = connection.execute(
                "SELECT * FROM resource_leases WHERE status=? ORDER BY acquired_at,id",
                (LeaseStatus.ACTIVE.value,),
            ).fetchall()
            for row in active:
                current = self._resource_lease_from_row(row)
                if not _paths_overlap(current.normalized_path, normalized):
                    continue
                same_owner = (
                    current.ultra_run_id == run_id
                    and current.work_node_id == work_node_id
                    and current.agent_run_id == agent_run_id
                    and current.normalized_path.casefold() == normalized.casefold()
                )
                if same_owner:
                    connection.execute(
                        "UPDATE resource_leases SET expires_at=?,updated_at=?,pre_write_hash=? WHERE id=?",
                        (_iso(expires), _iso(now), pre_write_hash, current.id),
                    )
                    return replace(
                        current,
                        expires_at=expires,
                        updated_at=now,
                        pre_write_hash=pre_write_hash,
                    )
                raise LeaseConflictError(
                    f"path scope {normalized!r} overlaps active lease {current.normalized_path!r}"
                )
            lease = ResourceLease(
                ultra_run_id=run_id,
                work_node_id=work_node_id,
                agent_run_id=agent_run_id,
                normalized_path=normalized,
                pre_write_hash=pre_write_hash,
                expires_at=expires,
                acquired_at=now,
                updated_at=now,
            )
            connection.execute(
                "INSERT INTO resource_leases("
                "id,ultra_run_id,work_node_id,agent_run_id,normalized_path,pre_write_hash,status,"
                "acquired_at,updated_at,expires_at,released_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    lease.id,
                    lease.ultra_run_id,
                    lease.work_node_id,
                    lease.agent_run_id,
                    lease.normalized_path,
                    lease.pre_write_hash,
                    lease.status.value,
                    _iso(lease.acquired_at),
                    _iso(lease.updated_at),
                    _iso(lease.expires_at),
                    None,
                ),
            )
        return lease

    def renew_resource_lease(self, lease_id: str, *, ttl_seconds: int = 300) -> ResourceLease:
        ttl_seconds = max(5, min(int(ttl_seconds), 3_600))
        now = utc_now()
        expires = now + timedelta(seconds=ttl_seconds)
        with self.transaction() as connection:
            row = connection.execute("SELECT * FROM resource_leases WHERE id=?", (lease_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"resource lease not found: {lease_id}")
            item = self._resource_lease_from_row(row)
            if item.status != LeaseStatus.ACTIVE or item.expires_at <= now:
                raise LeaseConflictError("resource lease is no longer active")
            connection.execute(
                "UPDATE resource_leases SET expires_at=?,updated_at=? WHERE id=?",
                (_iso(expires), _iso(now), lease_id),
            )
        return replace(item, expires_at=expires, updated_at=now)

    def release_resource_lease(
        self,
        lease_id: str,
        *,
        status: LeaseStatus | str = LeaseStatus.RELEASED,
    ) -> ResourceLease:
        target = LeaseStatus(status)
        if target not in {LeaseStatus.RELEASED, LeaseStatus.EXPIRED, LeaseStatus.UNCERTAIN}:
            raise ValueError("lease release status must be released, expired, or uncertain")
        now = utc_now()
        with self.transaction() as connection:
            row = connection.execute("SELECT * FROM resource_leases WHERE id=?", (lease_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"resource lease not found: {lease_id}")
            item = self._resource_lease_from_row(row)
            if item.status != LeaseStatus.ACTIVE:
                if item.status == LeaseStatus.UNCERTAIN and target == LeaseStatus.RELEASED:
                    connection.execute(
                        "UPDATE resource_leases SET status=?,updated_at=?,released_at=? WHERE id=?",
                        (target.value, _iso(now), _iso(now), lease_id),
                    )
                    return replace(
                        item,
                        status=target,
                        updated_at=now,
                        released_at=now,
                    )
                return item
            connection.execute(
                "UPDATE resource_leases SET status=?,updated_at=?,released_at=? WHERE id=?",
                (target.value, _iso(now), _iso(now), lease_id),
            )
        return replace(item, status=target, updated_at=now, released_at=now)

    def assert_lease_hash(self, lease_id: str, current_hash: str | None) -> ResourceLease:
        """Turn a stale pre-write snapshot into an explicit integration conflict."""
        with self.transaction() as connection:
            row = connection.execute("SELECT * FROM resource_leases WHERE id=?", (lease_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"resource lease not found: {lease_id}")
            item = self._resource_lease_from_row(row)
            if item.status != LeaseStatus.ACTIVE:
                raise LeaseConflictError("resource lease is not active")
            if item.pre_write_hash == current_hash:
                return item
            now = utc_now()
            connection.execute(
                "UPDATE resource_leases SET status=?,updated_at=?,released_at=? WHERE id=?",
                (LeaseStatus.UNCERTAIN.value, _iso(now), _iso(now), lease_id),
            )
            connection.execute(
                "UPDATE work_nodes SET status=?,error=?,updated_at=? WHERE id=?",
                (
                    WorkNodeStatus.UNCERTAIN.value,
                    "pre-write hash changed; integration conflict requires inspection",
                    _iso(now),
                    item.work_node_id,
                ),
            )
            run = connection.execute(
                "SELECT goal_id FROM ultra_runs WHERE id=?", (item.ultra_run_id,)
            ).fetchone()
            self._event(
                connection,
                "ultra.lease_conflict",
                goal_id=run["goal_id"] if run else None,
                entity_type="resource_lease",
                entity_id=lease_id,
                payload={"path": item.normalized_path, "expected_hash": item.pre_write_hash},
            )
        raise LeaseConflictError(
            f"stale pre-write hash for {item.normalized_path!r}; work node marked uncertain"
        )

    def list_resource_leases(
        self,
        run_id: str | None = None,
        *,
        status: LeaseStatus | str | None = None,
    ) -> tuple[ResourceLease, ...]:
        sql, params = "SELECT * FROM resource_leases", []
        filters: list[str] = []
        if run_id:
            filters.append("ultra_run_id=?")
            params.append(run_id)
        if status is not None:
            filters.append("status=?")
            params.append(LeaseStatus(status).value)
        if filters:
            sql += " WHERE " + " AND ".join(filters)
        sql += " ORDER BY acquired_at,id"
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._resource_lease_from_row(row) for row in rows)

    def reap_expired_leases(self) -> tuple[str, ...]:
        now = utc_now()
        with self.transaction() as connection:
            rows = connection.execute(
                "SELECT id FROM resource_leases WHERE status=? AND expires_at<=?",
                (LeaseStatus.ACTIVE.value, _iso(now)),
            ).fetchall()
            if rows:
                connection.execute(
                    "UPDATE resource_leases SET status=?,updated_at=?,released_at=? "
                    "WHERE status=? AND expires_at<=?",
                    (
                        LeaseStatus.EXPIRED.value,
                        _iso(now),
                        _iso(now),
                        LeaseStatus.ACTIVE.value,
                        _iso(now),
                    ),
                )
        return tuple(row["id"] for row in rows)

    def recover_ultra_inflight(self) -> UltraRecoveryReport:
        """Checkpoint interrupted ULTRA workers without replaying side effects."""
        now = utc_now()
        in_flight_nodes = (
            WorkNodeStatus.IN_PROGRESS.value,
            WorkNodeStatus.REVIEWING.value,
            WorkNodeStatus.TESTING.value,
            WorkNodeStatus.FIXING.value,
            WorkNodeStatus.INTEGRATING.value,
        )
        with self.transaction() as connection:
            agent_rows = connection.execute(
                "SELECT id,ultra_run_id,work_node_id FROM agent_runs WHERE status IN (?,?)",
                (AgentRunStatus.RUNNING.value, AgentRunStatus.RATE_LIMITED.value),
            ).fetchall()
            placeholders = ",".join("?" for _ in in_flight_nodes)
            node_rows = connection.execute(
                f"SELECT id,ultra_run_id FROM work_nodes WHERE status IN ({placeholders})",
                in_flight_nodes,
            ).fetchall()
            lease_rows = connection.execute(
                "SELECT id FROM resource_leases WHERE status=? AND expires_at<=?",
                (LeaseStatus.ACTIVE.value, _iso(now)),
            ).fetchall()
            run_ids = sorted(
                {row["ultra_run_id"] for row in agent_rows}
                | {row["ultra_run_id"] for row in node_rows}
            )
            if agent_rows:
                connection.execute(
                    "UPDATE agent_runs SET status=?,error=COALESCE(error,?),updated_at=?,finished_at=? "
                    "WHERE status IN (?,?)",
                    (
                        AgentRunStatus.UNCERTAIN.value,
                        "interrupted before a durable completion checkpoint",
                        _iso(now),
                        _iso(now),
                        AgentRunStatus.RUNNING.value,
                        AgentRunStatus.RATE_LIMITED.value,
                    ),
                )
            if node_rows:
                connection.execute(
                    f"UPDATE work_nodes SET status=?,error=COALESCE(error,?),updated_at=? "
                    f"WHERE status IN ({placeholders})",
                    (
                        WorkNodeStatus.UNCERTAIN.value,
                        "interrupted work requires inspection before resume",
                        _iso(now),
                        *in_flight_nodes,
                    ),
                )
            if lease_rows:
                connection.execute(
                    "UPDATE resource_leases SET status=?,updated_at=?,released_at=? "
                    "WHERE status=? AND expires_at<=?",
                    (
                        LeaseStatus.EXPIRED.value,
                        _iso(now),
                        _iso(now),
                        LeaseStatus.ACTIVE.value,
                        _iso(now),
                    ),
                )
            for run_id in run_ids:
                connection.execute(
                    "UPDATE ultra_runs SET status=?,updated_at=? WHERE id=? AND status NOT IN (?,?)",
                    (
                        UltraRunStatus.RECOVERING.value,
                        _iso(now),
                        run_id,
                        UltraRunStatus.COMPLETED.value,
                        UltraRunStatus.CANCELLED.value,
                    ),
                )
                goal = connection.execute(
                    "SELECT goal_id FROM ultra_runs WHERE id=?", (run_id,)
                ).fetchone()
                self._event(
                    connection,
                    "ultra.recovery_performed",
                    goal_id=goal["goal_id"] if goal else None,
                    entity_type="ultra_run",
                    entity_id=run_id,
                    payload={
                        "agents": [row["id"] for row in agent_rows if row["ultra_run_id"] == run_id],
                        "nodes": [row["id"] for row in node_rows if row["ultra_run_id"] == run_id],
                        "expired_leases": [row["id"] for row in lease_rows],
                    },
                )
        return UltraRecoveryReport(
            ultra_run_ids=tuple(run_ids),
            work_node_ids=tuple(row["id"] for row in node_rows),
            agent_run_ids=tuple(row["id"] for row in agent_rows),
            lease_ids=tuple(row["id"] for row in lease_rows),
        )

    # ------------------------------------------------------------------
    # Schema v4: workflow, Change Sets, mutation ledger, and quality state

    def save_quality_policy(
        self,
        ultra_run_id: str,
        policy: QualityPolicyV1,
        *,
        master_plan_fingerprint: str,
    ) -> None:
        if not master_plan_fingerprint.strip():
            raise ValueError("quality policy must be bound to a Master Plan fingerprint")
        now = utc_now()
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO quality_policies(ultra_run_id,version,master_plan_fingerprint,policy_json,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?) ON CONFLICT(ultra_run_id) DO UPDATE SET "
                "version=excluded.version,master_plan_fingerprint=excluded.master_plan_fingerprint,"
                "policy_json=excluded.policy_json,updated_at=excluded.updated_at",
                (ultra_run_id, policy.version, master_plan_fingerprint, _json(policy.to_dict()), _iso(now), _iso(now)),
            )

    def get_quality_policy(self, ultra_run_id: str) -> tuple[QualityPolicyV1, str]:
        row = self._connection.execute(
            "SELECT policy_json,master_plan_fingerprint FROM quality_policies WHERE ultra_run_id=?",
            (ultra_run_id,),
        ).fetchone()
        if row is None:
            raise NotFoundError(f"quality policy not found for run {ultra_run_id}")
        value = _loads(row["policy_json"], {})
        return QualityPolicyV1(
            version=int(value.get("version", 1)),
            principles=tuple(value.get("principles", ())),
            blocking_severities=tuple(value.get("blocking_severities", ())),
            required_reviews=tuple(value.get("required_reviews", ())),
            performance_requires_measurement=bool(value.get("performance_requires_measurement", True)),
        ), str(row["master_plan_fingerprint"])

    def save_change_set(self, item: ChangeSetV1) -> ChangeSetV1:
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO change_sets(id,ultra_run_id,responsible_agent_id,parent_id,version,status,"
                "changed_files_json,pre_hashes_json,post_hashes_json,diff,mutation_commands_json,"
                "shell_created_files_json,verification_evidence_json,review_status_json,integration_status,"
                "metadata_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET status=excluded.status,changed_files_json=excluded.changed_files_json,"
                "pre_hashes_json=excluded.pre_hashes_json,post_hashes_json=excluded.post_hashes_json,diff=excluded.diff,"
                "mutation_commands_json=excluded.mutation_commands_json,shell_created_files_json=excluded.shell_created_files_json,"
                "verification_evidence_json=excluded.verification_evidence_json,review_status_json=excluded.review_status_json,"
                "integration_status=excluded.integration_status,metadata_json=excluded.metadata_json,updated_at=excluded.updated_at",
                (
                    item.id, item.ultra_run_id, item.responsible_agent_id, item.parent_id, item.version,
                    item.status.value, _json(item.changed_files), _json(item.pre_hashes), _json(item.post_hashes),
                    item.diff, _json(item.mutation_commands), _json(item.shell_created_files),
                    _json(item.verification_evidence_ids), _json(item.review_status), item.integration_status,
                    _json(item.metadata), _iso(item.created_at), _iso(item.updated_at),
                ),
            )
        return item

    @staticmethod
    def _change_set_from_row(row: sqlite3.Row) -> ChangeSetV1:
        return ChangeSetV1(
            id=row["id"], ultra_run_id=row["ultra_run_id"], responsible_agent_id=row["responsible_agent_id"],
            parent_id=row["parent_id"], version=int(row["version"]), status=ChangeSetStatus(row["status"]),
            changed_files=tuple(_loads(row["changed_files_json"], [])), pre_hashes=_loads(row["pre_hashes_json"], {}),
            post_hashes=_loads(row["post_hashes_json"], {}), diff=row["diff"],
            mutation_commands=tuple(_loads(row["mutation_commands_json"], [])),
            shell_created_files=tuple(_loads(row["shell_created_files_json"], [])),
            verification_evidence_ids=tuple(_loads(row["verification_evidence_json"], [])),
            review_status=_loads(row["review_status_json"], {}), integration_status=row["integration_status"],
            metadata=_loads(row["metadata_json"], {}), created_at=_dt(row["created_at"]) or utc_now(),
            updated_at=_dt(row["updated_at"]) or utc_now(),
        )

    def list_change_sets(self, ultra_run_id: str) -> tuple[ChangeSetV1, ...]:
        rows = self._connection.execute(
            "SELECT * FROM change_sets WHERE ultra_run_id=? ORDER BY created_at,id", (ultra_run_id,)
        ).fetchall()
        return tuple(self._change_set_from_row(row) for row in rows)

    def record_mutation(
        self,
        change_set_id: str,
        mutation_kind: str,
        *,
        path: str | None = None,
        command: str | None = None,
        pre_hash: str | None = None,
        post_hash: str | None = None,
        status: str = "applied",
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        mutation_id = new_id("mutation")
        with self.transaction() as connection:
            if connection.execute("SELECT 1 FROM change_sets WHERE id=?", (change_set_id,)).fetchone() is None:
                raise NotFoundError(f"Change Set not found: {change_set_id}")
            connection.execute(
                "INSERT INTO mutation_ledger(id,change_set_id,mutation_kind,path,command,pre_hash,post_hash,status,metadata_json,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (mutation_id, change_set_id, mutation_kind, path, command, pre_hash, post_hash, status, _json(metadata or {}), _iso(utc_now())),
            )
        return mutation_id

    def list_mutations(self, change_set_id: str) -> tuple[dict[str, Any], ...]:
        rows = self._connection.execute(
            "SELECT * FROM mutation_ledger WHERE change_set_id=? ORDER BY created_at,id", (change_set_id,)
        ).fetchall()
        return tuple({**dict(row), "metadata": _loads(row["metadata_json"], {})} for row in rows)

    def put_quality_finding(self, item: QualityFindingV1) -> QualityFindingV1:
        """Insert or return the existing fingerprint-equivalent finding."""
        with self.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM quality_findings WHERE ultra_run_id=? AND fingerprint=?",
                (item.ultra_run_id, item.fingerprint),
            ).fetchone()
            if existing is not None:
                return self._quality_finding_from_row(existing)
            connection.execute(
                "INSERT INTO quality_findings(id,ultra_run_id,version,principle_id,category,severity,path,location,"
                "file_hash,evidence_json,remediation,acceptance_json,verification_json,fingerprint,status,repair_node_id,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (item.id, item.ultra_run_id, item.version, item.principle_id, item.category.value, item.severity.value,
                 item.path, item.location, item.file_hash, _json(item.evidence), item.remediation,
                 _json(item.acceptance_criteria), _json(item.verification), item.fingerprint, item.status.value,
                 item.repair_node_id, _iso(item.created_at), _iso(item.updated_at)),
            )
        return item

    @staticmethod
    def _quality_finding_from_row(row: sqlite3.Row) -> QualityFindingV1:
        return QualityFindingV1(
            id=row["id"], ultra_run_id=row["ultra_run_id"], version=int(row["version"]),
            principle_id=row["principle_id"], category=QualityCategory(row["category"]),
            severity=FindingSeverity(row["severity"]), path=row["path"], location=row["location"],
            file_hash=row["file_hash"], evidence=_loads(row["evidence_json"], {}), remediation=row["remediation"],
            acceptance_criteria=tuple(_loads(row["acceptance_json"], [])), verification=tuple(_loads(row["verification_json"], [])),
            fingerprint=row["fingerprint"], status=FindingStatus(row["status"]), repair_node_id=row["repair_node_id"],
            created_at=_dt(row["created_at"]) or utc_now(), updated_at=_dt(row["updated_at"]) or utc_now(),
        )

    def list_quality_findings(self, ultra_run_id: str) -> tuple[QualityFindingV1, ...]:
        rows = self._connection.execute(
            "SELECT * FROM quality_findings WHERE ultra_run_id=? ORDER BY created_at,id", (ultra_run_id,)
        ).fetchall()
        return tuple(self._quality_finding_from_row(row) for row in rows)

    def transition_quality_finding(
        self,
        finding_id: str,
        status: FindingStatus | str,
        *,
        repair_node_id: str | None = None,
        remediation_change_set_id: str | None = None,
        verification_evidence_ids: Iterable[str] = (),
    ) -> QualityFindingV1:
        row = self._connection.execute("SELECT * FROM quality_findings WHERE id=?", (finding_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"quality finding not found: {finding_id}")
        item = self._quality_finding_from_row(row)
        target = FindingStatus(status)
        evidence_ids = tuple(verification_evidence_ids)
        if target is FindingStatus.RESOLVED:
            if not repair_node_id or not remediation_change_set_id or not evidence_ids:
                raise CompletionGateError(
                    "resolving a finding requires a repair node, remediation Change Set, and fresh verification evidence"
                )
            change = self._connection.execute(
                "SELECT status FROM change_sets WHERE id=? AND ultra_run_id=?",
                (remediation_change_set_id, item.ultra_run_id),
            ).fetchone()
            if change is None or change["status"] not in {
                ChangeSetStatus.APPROVED.value,
                ChangeSetStatus.INTEGRATED.value,
            }:
                raise CompletionGateError("finding remediation Change Set has not passed fresh reviews")
        now = utc_now()
        with self.transaction() as connection:
            connection.execute(
                "UPDATE quality_findings SET status=?,repair_node_id=?,updated_at=? WHERE id=?",
                (target.value, repair_node_id or item.repair_node_id, _iso(now), finding_id),
            )
            self._event(
                connection,
                "quality.finding_status_changed",
                entity_type="quality_finding",
                entity_id=finding_id,
                payload={
                    "from": item.status.value,
                    "to": target.value,
                    "remediation_change_set_id": remediation_change_set_id,
                    "verification_evidence_ids": list(evidence_ids),
                },
            )
        return replace(item, status=target, repair_node_id=repair_node_id or item.repair_node_id, updated_at=now)

    def save_quality_cycle(self, item: QualityCycleV1) -> QualityCycleV1:
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO quality_cycles(id,ultra_run_id,version,kind,attempt,approach_fingerprint,inputs_json,outputs_json,"
                "metrics_json,result,blocker,started_at,ended_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET outputs_json=excluded.outputs_json,metrics_json=excluded.metrics_json,"
                "result=excluded.result,blocker=excluded.blocker,ended_at=excluded.ended_at",
                (item.id, item.ultra_run_id, item.version, item.kind.value, item.attempt, item.approach_fingerprint,
                 _json(item.inputs), _json(item.outputs), _json(item.metrics), item.result, item.blocker,
                 _iso(item.started_at), _iso(item.ended_at)),
            )
        return item

    def list_quality_cycles(self, ultra_run_id: str) -> tuple[QualityCycleV1, ...]:
        rows = self._connection.execute(
            "SELECT * FROM quality_cycles WHERE ultra_run_id=? ORDER BY started_at,id", (ultra_run_id,)
        ).fetchall()
        return tuple(
            QualityCycleV1(
                id=row["id"], ultra_run_id=row["ultra_run_id"], version=int(row["version"]),
                kind=QualityCycleKind(row["kind"]), attempt=int(row["attempt"]),
                approach_fingerprint=row["approach_fingerprint"], inputs=_loads(row["inputs_json"], {}),
                outputs=_loads(row["outputs_json"], {}), metrics=_loads(row["metrics_json"], {}),
                result=row["result"], blocker=row["blocker"], started_at=_dt(row["started_at"]) or utc_now(),
                ended_at=_dt(row["ended_at"]),
            )
            for row in rows
        )

    def create_intake_session(
        self,
        session_id: str,
        *,
        original_input: str,
        brief: Mapping[str, Any],
        complexity: Mapping[str, Any],
        requested_mode: str,
        routed_mode: str,
        route_reason: str,
        status: str,
        questions: Iterable[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        intake_id = new_id("intake")
        now = _iso(utc_now())
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO intake_sessions(id,session_id,original_input,brief_json,complexity_json,"
                "requested_mode,routed_mode,route_reason,status,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    intake_id, session_id, original_input, _json(brief), _json(complexity),
                    requested_mode, routed_mode, route_reason, status, now, now,
                ),
            )
            for position, item in enumerate(questions, 1):
                connection.execute(
                    "INSERT INTO intake_questions(id,intake_id,position,header,question,options_json,"
                    "allow_freeform,reason) VALUES(?,?,?,?,?,?,?,?)",
                    (
                        str(item.get("id") or f"Q{position}"), intake_id, position,
                        str(item.get("header") or "Decision"), str(item.get("question") or ""),
                        _json(item.get("options", ())), 1,
                        str(item.get("reason") or "Required to finalize the execution brief."),
                    ),
                )
        return self.get_intake_session(intake_id)

    def get_intake_session(self, intake_id: str) -> dict[str, Any]:
        row = self._connection.execute(
            "SELECT * FROM intake_sessions WHERE id=?", (intake_id,)
        ).fetchone()
        if row is None:
            raise NotFoundError(f"intake session not found: {intake_id}")
        return {
            **dict(row),
            "brief": _loads(row["brief_json"], {}),
            "complexity": _loads(row["complexity_json"], {}),
            "questions": self.list_intake_questions(intake_id),
        }

    def get_pending_intake(self, session_id: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            "SELECT id FROM intake_sessions WHERE session_id=? AND status='awaiting_answers' "
            "ORDER BY updated_at DESC,id DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        return self.get_intake_session(str(row["id"])) if row is not None else None

    def list_intake_questions(self, intake_id: str) -> tuple[dict[str, Any], ...]:
        rows = self._connection.execute(
            "SELECT * FROM intake_questions WHERE intake_id=? ORDER BY position,id", (intake_id,)
        ).fetchall()
        return tuple(
            {
                **dict(row),
                "options": _loads(row["options_json"], []),
                "allow_freeform": bool(row["allow_freeform"]),
            }
            for row in rows
        )

    def answer_intake_question(
        self,
        intake_id: str,
        question_id: str,
        answer: str,
        *,
        source: str,
    ) -> dict[str, Any]:
        now = _iso(utc_now())
        with self.transaction() as connection:
            cursor = connection.execute(
                "UPDATE intake_questions SET answer=?,answer_source=?,answered_at=? "
                "WHERE intake_id=? AND id=?",
                (answer, source, now, intake_id, question_id),
            )
            if cursor.rowcount != 1:
                raise NotFoundError(f"intake question not found: {question_id}")
            remaining = connection.execute(
                "SELECT COUNT(*) FROM intake_questions WHERE intake_id=? AND answered_at IS NULL",
                (intake_id,),
            ).fetchone()[0]
            status = "ready" if not remaining else "awaiting_answers"
            connection.execute(
                "UPDATE intake_sessions SET status=?,updated_at=? WHERE id=?",
                (status, now, intake_id),
            )
        return self.get_intake_session(intake_id)

    def complete_intake_session(
        self,
        intake_id: str,
        *,
        brief: Mapping[str, Any],
        routed_mode: str,
        route_reason: str,
    ) -> dict[str, Any]:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE intake_sessions SET brief_json=?,routed_mode=?,route_reason=?,status='routed',updated_at=? "
                "WHERE id=?",
                (_json(brief), routed_mode, route_reason, _iso(utc_now()), intake_id),
            )
        return self.get_intake_session(intake_id)

    def cancel_intake_session(self, intake_id: str, *, reason: str = "") -> dict[str, Any]:
        """Close an intake without routing it into a goal.

        The original request and answered choices remain durable for the chat
        timeline/recovery view; only the pending-decision status is cleared.
        """

        with self.transaction() as connection:
            cursor = connection.execute(
                "UPDATE intake_sessions SET status='cancelled',route_reason=?,updated_at=? WHERE id=?",
                (str(reason), _iso(utc_now()), intake_id),
            )
            if cursor.rowcount != 1:
                raise NotFoundError(f"intake session not found: {intake_id}")
        return self.get_intake_session(intake_id)

    def save_specialist_profile(self, item: Mapping[str, Any]) -> dict[str, Any]:
        profile_id = str(item.get("id") or new_id("specialist"))
        now = _iso(utc_now())
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO specialist_profiles(id,ultra_run_id,work_node_id,parent_profile_id,mission,"
                "expertise_json,context_json,owned_interfaces_json,deliverable,quality_rubric_json,"
                "dependencies_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET mission=excluded.mission,expertise_json=excluded.expertise_json,"
                "context_json=excluded.context_json,owned_interfaces_json=excluded.owned_interfaces_json,"
                "deliverable=excluded.deliverable,quality_rubric_json=excluded.quality_rubric_json,"
                "dependencies_json=excluded.dependencies_json,updated_at=excluded.updated_at",
                (
                    profile_id, str(item["ultra_run_id"]), item.get("work_node_id"),
                    item.get("parent_profile_id"), str(item.get("mission") or ""),
                    _json(item.get("expertise", ())), _json(item.get("context", {})),
                    _json(item.get("owned_interfaces", ())), str(item.get("deliverable") or ""),
                    _json(item.get("quality_rubric", {})), _json(item.get("dependencies", ())),
                    now, now,
                ),
            )
        row = self._connection.execute(
            "SELECT * FROM specialist_profiles WHERE id=?", (profile_id,)
        ).fetchone()
        assert row is not None
        return {
            **dict(row),
            "expertise": _loads(row["expertise_json"], []),
            "context": _loads(row["context_json"], {}),
            "owned_interfaces": _loads(row["owned_interfaces_json"], []),
            "quality_rubric": _loads(row["quality_rubric_json"], {}),
            "dependencies": _loads(row["dependencies_json"], []),
        }

    def list_specialist_profiles(self, ultra_run_id: str) -> tuple[dict[str, Any], ...]:
        rows = self._connection.execute(
            "SELECT * FROM specialist_profiles WHERE ultra_run_id=? ORDER BY created_at,id",
            (ultra_run_id,),
        ).fetchall()
        return tuple(
            {
                **dict(row),
                "expertise": _loads(row["expertise_json"], []),
                "context": _loads(row["context_json"], {}),
                "owned_interfaces": _loads(row["owned_interfaces_json"], []),
                "quality_rubric": _loads(row["quality_rubric_json"], {}),
                "dependencies": _loads(row["dependencies_json"], []),
            }
            for row in rows
        )

    def put_component_package(self, item: Mapping[str, Any]) -> dict[str, Any]:
        run_id = str(item["ultra_run_id"])
        node_id = str(item["work_node_id"])
        latest = self._connection.execute(
            "SELECT COALESCE(MAX(version),0) FROM component_packages WHERE ultra_run_id=? AND work_node_id=?",
            (run_id, node_id),
        ).fetchone()[0]
        version = int(item.get("version") or int(latest) + 1)
        package_id = str(item.get("id") or new_id("component"))
        payload = {
            "implementation": dict(item.get("implementation", {})),
            "interface": dict(item.get("interface", {})),
            "tests": list(item.get("tests", ())),
            "preview": dict(item.get("preview", {})),
            "dependencies": list(item.get("dependencies", ())),
            "evidence": list(item.get("evidence", ())),
            "quality": dict(item.get("quality", {})),
        }
        content_hash = hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()
        now = _iso(utc_now())
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO component_packages(id,ultra_run_id,work_node_id,parent_package_id,version,status,"
                "implementation_json,interface_json,tests_json,preview_json,dependencies_json,evidence_json,"
                "quality_json,content_hash,created_at,updated_at,schema_name,revision_lineage_json) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    package_id, run_id, node_id, item.get("parent_package_id"), version,
                    str(item.get("status") or "published"), _json(payload["implementation"]),
                    _json(payload["interface"]), _json(payload["tests"]), _json(payload["preview"]),
                    _json(payload["dependencies"]), _json(payload["evidence"]), _json(payload["quality"]),
                    content_hash, now, now,
                    str(item.get("schema_name") or "ComponentPackageV1"),
                    _json(list(item.get("revision_lineage", ()))),
                ),
            )
        return self.get_component_package(package_id)

    def get_component_package(self, package_id: str) -> dict[str, Any]:
        row = self._connection.execute(
            "SELECT * FROM component_packages WHERE id=?", (package_id,)
        ).fetchone()
        if row is None:
            raise NotFoundError(f"component package not found: {package_id}")
        return {
            **dict(row),
            "implementation": _loads(row["implementation_json"], {}),
            "interface": _loads(row["interface_json"], {}),
            "tests": _loads(row["tests_json"], []),
            "preview": _loads(row["preview_json"], {}),
            "dependencies": _loads(row["dependencies_json"], []),
            "evidence": _loads(row["evidence_json"], []),
            "quality": _loads(row["quality_json"], {}),
            "revision_lineage": _loads(row["revision_lineage_json"], []),
        }

    def list_component_packages(
        self, ultra_run_id: str, *, work_node_id: str | None = None
    ) -> tuple[dict[str, Any], ...]:
        filters, params = ["ultra_run_id=?"], [ultra_run_id]
        if work_node_id is not None:
            filters.append("work_node_id=?")
            params.append(work_node_id)
        rows = self._connection.execute(
            "SELECT id FROM component_packages WHERE " + " AND ".join(filters)
            + " ORDER BY work_node_id,version",
            tuple(params),
        ).fetchall()
        return tuple(self.get_component_package(str(row["id"])) for row in rows)

    def save_prompt_completeness(
        self,
        intake_id: str,
        completeness: Mapping[str, Any],
    ) -> None:
        now = _iso(utc_now())
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO prompt_completeness(intake_id,completeness_json,created_at,updated_at) "
                "VALUES(?,?,?,?) ON CONFLICT(intake_id) DO UPDATE SET "
                "completeness_json=excluded.completeness_json,updated_at=excluded.updated_at",
                (intake_id, _json(dict(completeness)), now, now),
            )

    def get_prompt_completeness(self, intake_id: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            "SELECT completeness_json FROM prompt_completeness WHERE intake_id=?",
            (intake_id,),
        ).fetchone()
        return (
            dict(_loads(row["completeness_json"], {}))
            if row is not None
            else None
        )

    def put_materialized_component_package(
        self,
        item: Mapping[str, Any],
    ) -> dict[str, Any]:
        files = tuple(
            dict(value)
            for value in item.get("files", ())
            if isinstance(value, Mapping)
        )
        package = self.put_component_package(
            {
                "id": item.get("id"),
                "ultra_run_id": item["run_id"],
                "work_node_id": item["node_id"],
                "version": item.get("revision", 1),
                "status": item.get("status", "published"),
                "implementation": {
                    "root": item.get("root"),
                    "files": files,
                    "content_hash": item.get("content_hash"),
                },
                "interface": item.get("interface", {}),
                "tests": [
                    value for value in files if str(value.get("role")) == "test"
                ],
                "preview": {
                    "entrypoint": item.get("preview_entrypoint"),
                    "files": [
                        value
                        for value in files
                        if str(value.get("role")) == "preview"
                    ],
                },
                "dependencies": item.get("dependencies", ()),
                "evidence": item.get("evidence", ()),
                "quality": item.get("quality", {}),
                "parent_package_id": None,
                "schema_name": "MaterializedComponentPackageV2",
                "revision_lineage": item.get("parent_package_ids", ()),
            }
        )
        with self.transaction() as connection:
            connection.executemany(
                "INSERT INTO component_files(package_id,path,content_hash,size,media_type,role,staging_root) "
                "VALUES(?,?,?,?,?,?,?)",
                (
                    (
                        package["id"],
                        str(value["path"]),
                        str(value["content_hash"]),
                        int(value["size"]),
                        str(value.get("media_type") or "application/octet-stream"),
                        str(value.get("role") or "implementation"),
                        str(item.get("root") or ""),
                    )
                    for value in files
                ),
            )
        self.save_interface_contract(
            str(item["run_id"]),
            str(item["node_id"]),
            dict(item.get("interface") or {}),
            version=int(item.get("revision", 1)),
        )
        return self.get_component_package(str(package["id"]))

    def save_interface_contract(
        self,
        ultra_run_id: str,
        work_node_id: str,
        contract: Mapping[str, Any],
        *,
        version: int = 1,
    ) -> dict[str, Any]:
        payload = dict(contract)
        content_hash = hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()
        identifier = new_id("interface")
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO interface_contracts(id,ultra_run_id,work_node_id,version,"
                "contract_json,content_hash,created_at) VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(ultra_run_id,work_node_id,version) DO UPDATE SET "
                "contract_json=excluded.contract_json,content_hash=excluded.content_hash",
                (
                    identifier,
                    ultra_run_id,
                    work_node_id,
                    max(1, int(version)),
                    _json(payload),
                    content_hash,
                    _iso(utc_now()),
                ),
            )
        return {
            "id": identifier,
            "ultra_run_id": ultra_run_id,
            "work_node_id": work_node_id,
            "version": max(1, int(version)),
            "contract": payload,
            "content_hash": content_hash,
        }

    def save_visual_evaluation(
        self,
        ultra_run_id: str,
        verdict: Mapping[str, Any],
        *,
        work_node_id: str | None = None,
        package_id: str | None = None,
    ) -> str:
        identifier = new_id("visual")
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO visual_evaluations(id,ultra_run_id,work_node_id,package_id,"
                "evaluator,model,status,verdict_json,screenshot_hash,context_fingerprint,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    identifier,
                    ultra_run_id,
                    work_node_id,
                    package_id,
                    str(verdict.get("evaluator") or "unknown"),
                    str(verdict.get("model") or ""),
                    str(verdict.get("status") or "evaluated"),
                    _json(dict(verdict)),
                    str(verdict.get("screenshot_hash") or ""),
                    str(verdict.get("context_fingerprint") or ""),
                    _iso(utc_now()),
                ),
            )
        return identifier

    def list_visual_evaluations(
        self,
        ultra_run_id: str,
        *,
        work_node_id: str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        filters = ["ultra_run_id=?"]
        params: list[Any] = [ultra_run_id]
        if work_node_id is not None:
            filters.append("work_node_id=?")
            params.append(work_node_id)
        rows = self._connection.execute(
            "SELECT * FROM visual_evaluations WHERE "
            + " AND ".join(filters)
            + " ORDER BY created_at,id",
            tuple(params),
        ).fetchall()
        return tuple(
            {
                **dict(row),
                "verdict": _loads(row["verdict_json"], {}),
            }
            for row in rows
        )

    def save_pairwise_visual_comparison(
        self,
        ultra_run_id: str,
        comparison: Mapping[str, Any],
        *,
        work_node_id: str | None = None,
    ) -> str:
        identifier = new_id("pairwise")
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO pairwise_visual_comparisons(id,ultra_run_id,work_node_id,"
                "evaluator,model,candidate_hash,baseline_hash,preferred,comparison_json,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    identifier,
                    ultra_run_id,
                    work_node_id,
                    str(comparison.get("evaluator") or "unknown"),
                    str(comparison.get("model") or ""),
                    str(comparison.get("candidate_hash") or ""),
                    str(comparison.get("baseline_hash") or ""),
                    str(comparison.get("preferred") or "tie"),
                    _json(dict(comparison)),
                    _iso(utc_now()),
                ),
            )
        return identifier

    def list_pairwise_visual_comparisons(
        self,
        ultra_run_id: str,
    ) -> tuple[dict[str, Any], ...]:
        rows = self._connection.execute(
            "SELECT * FROM pairwise_visual_comparisons WHERE ultra_run_id=? "
            "ORDER BY created_at,id",
            (ultra_run_id,),
        ).fetchall()
        return tuple(
            {
                **dict(row),
                "comparison": _loads(row["comparison_json"], {}),
            }
            for row in rows
        )

    def save_agent_memory_snapshot(
        self,
        item: AgentMemorySnapshotV1,
    ) -> AgentMemorySnapshotV1:
        """Append one immutable specialist checkpoint revision."""

        with self.transaction() as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(revision),0) FROM agent_memory_snapshots "
                "WHERE ultra_run_id=? AND work_node_id IS ? AND role=?",
                (item.ultra_run_id, item.work_node_id, item.role),
            ).fetchone()
            revision = int(row[0]) + 1
            stored = replace(item, revision=revision)
            connection.execute(
                "INSERT INTO agent_memory_snapshots(id,ultra_run_id,work_node_id,role,"
                "revision,snapshot_json,fingerprint,created_at) VALUES(?,?,?,?,?,?,?,?)",
                (
                    stored.id,
                    stored.ultra_run_id,
                    stored.work_node_id,
                    stored.role,
                    stored.revision,
                    _json(stored.to_dict()),
                    stored.fingerprint,
                    _iso(stored.created_at),
                ),
            )
        return stored

    def latest_agent_memory_snapshot(
        self,
        ultra_run_id: str,
        *,
        work_node_id: str | None,
        role: str,
    ) -> AgentMemorySnapshotV1 | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT snapshot_json FROM agent_memory_snapshots "
                "WHERE ultra_run_id=? AND work_node_id IS ? AND role=? "
                "ORDER BY revision DESC LIMIT 1",
                (ultra_run_id, work_node_id, str(role)),
            ).fetchone()
        if row is None:
            return None
        return AgentMemorySnapshotV1.from_dict(_loads(row["snapshot_json"], {}))

    def stage_scheduled_agent_action(
        self,
        action_id: str,
        packet: NextActionPacketV1,
        *,
        agent_run_id: str | None = None,
        status: NextActionStatus | str = NextActionStatus.RUNNING,
    ) -> dict[str, Any]:
        """Persist the exact bounded assignment before invoking a model."""

        state = NextActionStatus(status)
        now = utc_now()
        with self.transaction() as connection:
            sequence = int(
                connection.execute(
                    "SELECT COALESCE(MAX(sequence),0)+1 FROM scheduled_agent_actions "
                    "WHERE ultra_run_id=?",
                    (packet.ultra_run_id,),
                ).fetchone()[0]
            )
            normalized = replace(packet, sequence=sequence)
            connection.execute(
                "INSERT INTO scheduled_agent_actions(id,ultra_run_id,work_node_id,"
                "agent_run_id,role,phase,sequence,status,packet_json,context_fingerprint,"
                "attempts,lease_token,lease_expires_at,error,created_at,updated_at,completed_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    action_id,
                    normalized.ultra_run_id,
                    normalized.work_node_id,
                    agent_run_id,
                    normalized.role,
                    normalized.phase,
                    normalized.sequence,
                    state.value,
                    _json(normalized.to_dict()),
                    normalized.fingerprint,
                    1 if state is NextActionStatus.RUNNING else 0,
                    "",
                    None,
                    "",
                    _iso(now),
                    _iso(now),
                    None,
                ),
            )
        return self.get_scheduled_agent_action(action_id)

    def transition_scheduled_agent_action(
        self,
        action_id: str,
        status: NextActionStatus | str,
        *,
        error: str = "",
    ) -> dict[str, Any] | None:
        state = NextActionStatus(status)
        now = utc_now()
        terminal = state in {
            NextActionStatus.COMPLETED,
            NextActionStatus.FAILED,
            NextActionStatus.CANCELLED,
        }
        with self.transaction() as connection:
            cursor = connection.execute(
                "UPDATE scheduled_agent_actions SET status=?,error=?,updated_at=?,"
                "completed_at=? WHERE id=?",
                (
                    state.value,
                    str(error)[:4_000],
                    _iso(now),
                    _iso(now) if terminal else None,
                    action_id,
                ),
            )
        return self.get_scheduled_agent_action(action_id) if cursor.rowcount else None

    def get_scheduled_agent_action(self, action_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM scheduled_agent_actions WHERE id=?",
                (action_id,),
            ).fetchone()
        if row is None:
            raise NotFoundError(f"Scheduled agent action not found: {action_id}")
        value = dict(row)
        value["packet"] = _loads(value.pop("packet_json"), {})
        return value

    def list_scheduled_agent_actions(
        self,
        ultra_run_id: str,
        *,
        status: NextActionStatus | str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        sql = "SELECT * FROM scheduled_agent_actions WHERE ultra_run_id=?"
        params: list[Any] = [ultra_run_id]
        if status is not None:
            sql += " AND status=?"
            params.append(NextActionStatus(status).value)
        sql += " ORDER BY sequence,created_at,id"
        with self._lock:
            rows = self._connection.execute(sql, params).fetchall()
        values: list[dict[str, Any]] = []
        for row in rows:
            value = dict(row)
            value["packet"] = _loads(value.pop("packet_json"), {})
            values.append(value)
        return tuple(values)

    def save_goal_outcome_contract(
        self,
        contract: GoalOutcomeContractV1,
        *,
        ultra_run_id: str | None = None,
        state: GoalOutcomeState = GoalOutcomeState.RUNNING,
        process_token: str = "",
    ) -> dict[str, Any]:
        now = utc_now()
        token = str(process_token or f"pid:{os.getpid()}")
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO goal_outcome_contracts(goal_id,ultra_run_id,contract_json,state,"
                "process_token,heartbeat_at,recovery_count,final_decision_json,accepted_at,"
                "created_at,updated_at) VALUES(?,?,?,?,?,?,0,'{}',NULL,?,?) "
                "ON CONFLICT(goal_id) DO UPDATE SET "
                "ultra_run_id=COALESCE(excluded.ultra_run_id,goal_outcome_contracts.ultra_run_id),"
                "contract_json=excluded.contract_json,state=CASE "
                "WHEN goal_outcome_contracts.state='accepted' THEN goal_outcome_contracts.state "
                "ELSE excluded.state END,process_token=excluded.process_token,"
                "heartbeat_at=excluded.heartbeat_at,updated_at=excluded.updated_at",
                (
                    contract.goal_id,
                    ultra_run_id,
                    _json(contract.to_dict()),
                    state.value,
                    token,
                    _iso(now),
                    _iso(now),
                    _iso(now),
                ),
            )
        return self.get_goal_outcome_contract(contract.goal_id)

    def get_goal_outcome_contract(self, goal_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM goal_outcome_contracts WHERE goal_id=?",
                (goal_id,),
            ).fetchone()
        if row is None:
            raise NotFoundError(f"goal outcome contract not found: {goal_id}")
        return {
            **dict(row),
            "contract": _loads(row["contract_json"], {}),
            "final_decision": _loads(row["final_decision_json"], {}),
            "heartbeat_at": _dt(row["heartbeat_at"]),
            "accepted_at": _dt(row["accepted_at"]),
            "created_at": _dt(row["created_at"]),
            "updated_at": _dt(row["updated_at"]),
        }

    def heartbeat_goal_outcome(
        self,
        goal_id: str,
        *,
        ultra_run_id: str | None = None,
        process_token: str = "",
    ) -> dict[str, Any]:
        current = self.get_goal_outcome_contract(goal_id)
        if current["state"] == GoalOutcomeState.ACCEPTED.value:
            return current
        now = utc_now()
        with self.transaction() as connection:
            connection.execute(
                "UPDATE goal_outcome_contracts SET ultra_run_id=COALESCE(?,ultra_run_id),"
                "state=?,process_token=?,heartbeat_at=?,updated_at=? WHERE goal_id=?",
                (
                    ultra_run_id,
                    GoalOutcomeState.RUNNING.value,
                    str(process_token or f"pid:{os.getpid()}"),
                    _iso(now),
                    _iso(now),
                    goal_id,
                ),
            )
        return self.get_goal_outcome_contract(goal_id)

    def set_goal_outcome_state(
        self,
        goal_id: str,
        state: GoalOutcomeState,
        *,
        decision: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.transaction() as connection:
            connection.execute(
                "UPDATE goal_outcome_contracts SET state=?,final_decision_json=?,"
                "accepted_at=?,updated_at=? WHERE goal_id=?",
                (
                    state.value,
                    _json(dict(decision or {})),
                    _iso(now) if state is GoalOutcomeState.ACCEPTED else None,
                    _iso(now),
                    goal_id,
                ),
            )
        return self.get_goal_outcome_contract(goal_id)

    def record_optimization_experiment(
        self,
        experiment: OptimizationExperimentV1,
    ) -> dict[str, Any]:
        value = experiment.to_dict()
        with self.transaction() as connection:
            node_ref = (
                experiment.node_id
                if connection.execute(
                    "SELECT 1 FROM work_nodes WHERE id=? AND ultra_run_id=?",
                    (experiment.node_id, experiment.ultra_run_id),
                ).fetchone()
                else None
            )
            connection.execute(
                "INSERT INTO optimization_experiments(id,ultra_run_id,work_node_id,variable,"
                "hypothesis,baseline_json,candidate_json,before_score,after_score,delta,outcome,"
                "evidence_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    experiment.id,
                    experiment.ultra_run_id,
                    node_ref,
                    experiment.variable,
                    experiment.hypothesis,
                    _json(dict(experiment.baseline)),
                    _json(dict(experiment.candidate)),
                    experiment.before_score,
                    experiment.after_score,
                    experiment.delta,
                    experiment.outcome.value,
                    _json(list(experiment.evidence)),
                    _iso(experiment.created_at),
                ),
            )
        return value

    def list_optimization_experiments(
        self,
        ultra_run_id: str,
        *,
        work_node_id: str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        sql = "SELECT * FROM optimization_experiments WHERE ultra_run_id=?"
        params: list[Any] = [ultra_run_id]
        if work_node_id is not None:
            sql += " AND work_node_id=?"
            params.append(work_node_id)
        sql += " ORDER BY created_at,id"
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(
            {
                **dict(row),
                "baseline": _loads(row["baseline_json"], {}),
                "candidate": _loads(row["candidate_json"], {}),
                "evidence": _loads(row["evidence_json"], []),
            }
            for row in rows
        )

    @staticmethod
    def _orchestration_experiment_payload(row: sqlite3.Row) -> dict[str, Any]:
        return {
            **dict(row),
            "success": bool(row["success"]),
            "false_completion": bool(row["false_completion"]),
            "causal": bool(row["causal"]),
            "matched_benchmark": bool(row["matched_benchmark"]),
            "metrics": _loads(row["metrics_json"], {}),
            "evidence": _loads(row["evidence_json"], []),
            "created_at": _dt(row["created_at"]),
        }

    def record_orchestration_experiment(
        self,
        experiment: OrchestrationExperimentV1,
    ) -> dict[str, Any]:
        """Persist a measured arm without implying causality for production runs."""

        with self.transaction() as connection:
            goal = connection.execute(
                "SELECT 1 FROM goals WHERE id=?", (experiment.goal_id,)
            ).fetchone()
            if goal is None:
                raise NotFoundError(f"goal not found: {experiment.goal_id}")
            if experiment.ultra_run_id:
                ultra = connection.execute(
                    "SELECT goal_id FROM ultra_runs WHERE id=?",
                    (experiment.ultra_run_id,),
                ).fetchone()
                if ultra is None or str(ultra["goal_id"]) != experiment.goal_id:
                    raise StateStoreError(
                        "orchestration experiment Ultra run is missing or belongs to another goal"
                    )
            connection.execute(
                "INSERT INTO orchestration_experiments("
                "id,goal_id,ultra_run_id,unit_id,arm,model_fingerprint,policy_fingerprint,"
                "task_class,baseline_score,candidate_score,score_delta,success,false_completion,"
                "model_calls,input_tokens,output_tokens,latency_ms,gpu_ms,causal,matched_benchmark,"
                "metrics_json,evidence_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    experiment.id,
                    experiment.goal_id,
                    experiment.ultra_run_id,
                    experiment.unit_id,
                    experiment.arm.value,
                    experiment.model_fingerprint,
                    experiment.policy_fingerprint,
                    experiment.task_class,
                    experiment.baseline_score,
                    experiment.candidate_score,
                    experiment.score_delta,
                    int(experiment.success),
                    int(experiment.false_completion),
                    experiment.model_calls,
                    experiment.input_tokens,
                    experiment.output_tokens,
                    experiment.latency_ms,
                    experiment.gpu_ms,
                    int(experiment.causal),
                    int(experiment.matched_benchmark),
                    _json(dict(experiment.metrics)),
                    _json(list(experiment.evidence)),
                    _iso(experiment.created_at),
                ),
            )
            self._event(
                connection,
                "orchestration.experiment_recorded",
                goal_id=experiment.goal_id,
                entity_type="orchestration_experiment",
                entity_id=experiment.id,
                payload={
                    "unit_id": experiment.unit_id,
                    "arm": experiment.arm.value,
                    "score_delta": experiment.score_delta,
                    "causal": experiment.causal,
                },
            )
        return experiment.to_dict()

    def get_orchestration_experiment(self, experiment_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM orchestration_experiments WHERE id=?",
                (experiment_id,),
            ).fetchone()
        if row is None:
            raise NotFoundError(f"orchestration experiment not found: {experiment_id}")
        return self._orchestration_experiment_payload(row)

    def list_orchestration_experiments(
        self,
        *,
        goal_id: str | None = None,
        ultra_run_id: str | None = None,
        unit_id: str | None = None,
        arm: OrchestrationArm | str | None = None,
        limit: int = 200,
    ) -> tuple[dict[str, Any], ...]:
        filters: list[str] = []
        params: list[Any] = []
        if goal_id:
            filters.append("goal_id=?")
            params.append(goal_id)
        if ultra_run_id:
            filters.append("ultra_run_id=?")
            params.append(ultra_run_id)
        if unit_id:
            filters.append("unit_id=?")
            params.append(unit_id)
        if arm:
            filters.append("arm=?")
            params.append(OrchestrationArm(arm).value)
        sql = "SELECT * FROM orchestration_experiments"
        if filters:
            sql += " WHERE " + " AND ".join(filters)
        sql += " ORDER BY created_at DESC,id DESC LIMIT ?"
        params.append(max(1, min(int(limit), 10_000)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._orchestration_experiment_payload(row) for row in rows)

    @staticmethod
    def _worker_contribution_payload(row: sqlite3.Row) -> dict[str, Any]:
        return {
            **dict(row),
            "claims": _loads(row["claims_json"], []),
            "evidence": _loads(row["evidence_json"], []),
            "total_tokens": int(row["input_tokens"]) + int(row["output_tokens"]),
            "created_at": _dt(row["created_at"]),
        }

    def record_worker_contribution(self, impact: WorkerImpactV1) -> dict[str, Any]:
        """Record only observable contribution; this is not a causal claim."""

        with self.transaction() as connection:
            experiment = connection.execute(
                "SELECT goal_id FROM orchestration_experiments WHERE id=?",
                (impact.experiment_id,),
            ).fetchone()
            if experiment is None:
                raise NotFoundError(
                    f"orchestration experiment not found: {impact.experiment_id}"
                )
            if impact.delegation_id and connection.execute(
                "SELECT 1 FROM delegations WHERE id=?", (impact.delegation_id,)
            ).fetchone() is None:
                raise NotFoundError(f"delegation not found: {impact.delegation_id}")
            if impact.agent_run_id and connection.execute(
                "SELECT 1 FROM agent_runs WHERE id=?", (impact.agent_run_id,)
            ).fetchone() is None:
                raise NotFoundError(f"agent run not found: {impact.agent_run_id}")
            duplicate = connection.execute(
                "SELECT id FROM worker_contributions WHERE experiment_id=? "
                "AND approach_fingerprint=? AND worker_id<>? LIMIT 1",
                (
                    impact.experiment_id,
                    impact.approach_fingerprint,
                    impact.worker_id,
                ),
            ).fetchone()
            if duplicate is not None:
                raise StateStoreError(
                    "duplicate worker approach cannot be counted as an independent contribution"
                )
            connection.execute(
                "INSERT INTO worker_contributions("
                "id,experiment_id,worker_id,delegation_id,agent_run_id,role,task_class,"
                "model_fingerprint,outcome,approach_fingerprint,evidence_novelty,verified_findings,"
                "false_findings,accepted_fixes,score_delta,input_tokens,output_tokens,latency_ms,"
                "claims_json,evidence_json,reason,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    impact.id,
                    impact.experiment_id,
                    impact.worker_id,
                    impact.delegation_id,
                    impact.agent_run_id,
                    impact.role.value,
                    impact.task_class,
                    impact.model_fingerprint,
                    impact.outcome.value,
                    impact.approach_fingerprint,
                    impact.evidence_novelty,
                    impact.verified_findings,
                    impact.false_findings,
                    impact.accepted_fixes,
                    impact.score_delta,
                    impact.input_tokens,
                    impact.output_tokens,
                    impact.latency_ms,
                    _json([item.to_dict() for item in impact.claims]),
                    _json(list(impact.evidence)),
                    str(impact.reason)[:4_000],
                    _iso(impact.created_at),
                ),
            )
            self._event(
                connection,
                "worker.contribution_measured",
                goal_id=str(experiment["goal_id"]),
                entity_type="worker_contribution",
                entity_id=impact.id,
                payload={
                    "worker_id": impact.worker_id,
                    "role": impact.role.value,
                    "outcome": impact.outcome.value,
                    "score_delta": impact.score_delta,
                    "evidence_novelty": impact.evidence_novelty,
                },
            )
        return impact.to_dict()

    def list_worker_contributions(
        self,
        *,
        experiment_id: str | None = None,
        goal_id: str | None = None,
        model_fingerprint: str | None = None,
        task_class: str | None = None,
        role: WorkerRole | str | None = None,
        limit: int = 500,
    ) -> tuple[dict[str, Any], ...]:
        filters: list[str] = []
        params: list[Any] = []
        join = ""
        if experiment_id:
            filters.append("wc.experiment_id=?")
            params.append(experiment_id)
        if goal_id:
            join = " JOIN orchestration_experiments oe ON oe.id=wc.experiment_id"
            filters.append("oe.goal_id=?")
            params.append(goal_id)
        if model_fingerprint:
            filters.append("wc.model_fingerprint=?")
            params.append(model_fingerprint)
        if task_class:
            filters.append("wc.task_class=?")
            params.append(task_class)
        if role is not None:
            filters.append("wc.role=?")
            params.append(WorkerRole(role).value)
        sql = "SELECT wc.* FROM worker_contributions wc" + join
        if filters:
            sql += " WHERE " + " AND ".join(filters)
        sql += " ORDER BY wc.created_at DESC,wc.id DESC LIMIT ?"
        params.append(max(1, min(int(limit), 10_000)))
        with self._lock:
            rows = self._connection.execute(sql, tuple(params)).fetchall()
        return tuple(self._worker_contribution_payload(row) for row in rows)

    def worker_role_utility(
        self,
        *,
        model_fingerprint: str,
        task_class: str,
        role: WorkerRole | str,
        policy: AdaptiveOrchestrationPolicyV1 | None = None,
    ) -> dict[str, Any]:
        selected = policy or AdaptiveOrchestrationPolicyV1()
        role_value = WorkerRole(role).value
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) AS samples,"
                "SUM(CASE WHEN outcome=? THEN 1 ELSE 0 END) AS useful,"
                "AVG(score_delta) AS mean_delta,AVG(evidence_novelty) AS mean_novelty,"
                "AVG(input_tokens+output_tokens) AS mean_tokens,AVG(latency_ms) AS mean_latency "
                "FROM worker_contributions WHERE model_fingerprint=? AND task_class=? AND role=?",
                (
                    WorkerImpactOutcome.USEFUL.value,
                    model_fingerprint,
                    task_class,
                    role_value,
                ),
            ).fetchone()
        samples = int(row["samples"] or 0)
        useful = int(row["useful"] or 0)
        useful_rate = useful / samples if samples else 0.0
        mean_delta = float(row["mean_delta"] or 0.0)
        suppressed = (
            samples >= selected.minimum_learning_samples
            and useful_rate < selected.suppress_below_useful_rate
            and mean_delta <= 0.0
        )
        return {
            "model_fingerprint": model_fingerprint,
            "task_class": task_class,
            "role": role_value,
            "samples": samples,
            "useful": useful,
            "useful_rate": useful_rate,
            "mean_score_delta": mean_delta,
            "mean_evidence_novelty": float(row["mean_novelty"] or 0.0),
            "mean_tokens": float(row["mean_tokens"] or 0.0),
            "mean_latency_ms": float(row["mean_latency"] or 0.0),
            "suppressed": suppressed,
            "causal": False,
        }

    def suppressed_worker_roles(
        self,
        *,
        model_fingerprint: str,
        task_class: str,
        unit_id: str,
        roles: Iterable[WorkerRole | str],
        policy: AdaptiveOrchestrationPolicyV1 | None = None,
    ) -> tuple[WorkerRole, ...]:
        selected = policy or AdaptiveOrchestrationPolicyV1()
        suppressed: list[WorkerRole] = []
        for raw_role in roles:
            role = WorkerRole(raw_role)
            utility = self.worker_role_utility(
                model_fingerprint=model_fingerprint,
                task_class=task_class,
                role=role,
                policy=selected,
            )
            if utility["suppressed"] and not should_reprobe_suppressed_role(
                unit_id=unit_id,
                role=role,
                model_fingerprint=model_fingerprint,
                fraction=selected.reprobe_fraction,
            ):
                suppressed.append(role)
        return tuple(suppressed)

    def record_final_acceptance_evidence(
        self,
        evidence: FinalAcceptanceEvidenceV1,
    ) -> dict[str, Any]:
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO final_acceptance_evidence(id,ultra_run_id,kind,authority,passed,"
                "score,critical_findings,artifact_hash,details_json,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    evidence.id,
                    evidence.ultra_run_id,
                    evidence.kind,
                    evidence.authority,
                    int(evidence.passed),
                    evidence.score,
                    evidence.critical_findings,
                    evidence.artifact_hash,
                    _json(dict(evidence.details)),
                    _iso(evidence.created_at),
                ),
            )
        return evidence.to_dict()

    def list_final_acceptance_evidence(
        self,
        ultra_run_id: str,
    ) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM final_acceptance_evidence WHERE ultra_run_id=? "
                "ORDER BY created_at,id",
                (ultra_run_id,),
            ).fetchall()
        return tuple(
            {
                **dict(row),
                "passed": bool(row["passed"]),
                "details": _loads(row["details_json"], {}),
            }
            for row in rows
        )

    def evaluate_final_acceptance(
        self,
        goal_id: str,
        ultra_run_id: str,
    ) -> dict[str, Any]:
        row = self.get_goal_outcome_contract(goal_id)
        contract = GoalOutcomeContractV1.from_dict(row["contract"])
        evidence = self.list_final_acceptance_evidence(ultra_run_id)
        decision = FinalAcceptanceGate(contract).evaluate(evidence)
        state = (
            GoalOutcomeState.ACCEPTED
            if decision.accepted
            else GoalOutcomeState.QUALITY_BLOCKED
        )
        self.set_goal_outcome_state(goal_id, state, decision=decision.to_dict())
        return decision.to_dict()

    def record_codex_visual_review(
        self,
        goal_id: str,
        ultra_run_id: str,
        *,
        screenshot_path: str,
        passed: bool,
        score: float,
        summary: str,
        limitations: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Record a real external Codex visual verdict and close its boundary.

        The screenshot must be a durable image inside the workspace.  This API
        does not manufacture a visual pass: the caller supplies the inspected
        verdict, and the existing GoalOutcomeContract remains the final
        authority over all other evidence kinds.
        """

        goal = self.get_goal(goal_id)
        run = self.get_ultra_run(ultra_run_id)
        if run.goal_id != goal.id:
            raise StateStoreError("Codex visual review run does not belong to the goal")
        screenshot = Path(screenshot_path).resolve(strict=True)
        try:
            relative = screenshot.relative_to(self.workspace)
        except ValueError as exc:
            raise StateStoreError("Codex visual review screenshot is outside the workspace") from exc
        if screenshot.suffix.casefold() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise StateStoreError("Codex visual review requires a durable image artifact")
        bounded_score = float(score)
        if not 0.0 <= bounded_score <= 1.0:
            raise StateStoreError("Codex visual review score must be between zero and one")
        notes = tuple(dict.fromkeys(str(item).strip() for item in limitations if str(item).strip()))
        evidence = FinalAcceptanceEvidenceV1(
            ultra_run_id=ultra_run_id,
            kind="codex_visual_review",
            authority="codex-supervisor",
            passed=bool(passed),
            score=bounded_score,
            critical_findings=0 if passed else 1,
            artifact_hash=hashlib.sha256(screenshot.read_bytes()).hexdigest(),
            details={
                "critical": True,
                "screenshot_path": relative.as_posix(),
                "summary": str(summary).strip()[:4_000],
                "limitations": list(notes),
                "review_mode": "external_visual_inspection",
            },
        )
        self.record_final_acceptance_evidence(evidence)
        decision = self.evaluate_final_acceptance(goal_id, ultra_run_id)
        self.append_event(
            "codex.visual_review_recorded",
            goal_id=goal_id,
            entity_type="acceptance_evidence",
            entity_id=evidence.id,
            payload={
                "passed": bool(passed),
                "score": bounded_score,
                "screenshot_path": relative.as_posix(),
                "decision_accepted": bool(decision.get("accepted")),
            },
        )
        if decision.get("accepted"):
            current = self.get_goal(goal_id)
            if current.status is GoalStatus.BLOCKED:
                self.transition_goal(
                    goal_id,
                    GoalStatus.RECOVERING,
                    reason="Codex visual review supplied the missing acceptance authority",
                )
            current = self.get_goal(goal_id)
            if current.status is GoalStatus.RECOVERING:
                self.transition_goal(
                    goal_id,
                    GoalStatus.REVIEWING,
                    reason="Final acceptance re-evaluated with Codex visual evidence",
                )
            self.update_goal_metadata(
                goal_id,
                completion_disposition=(
                    CompletionDisposition.COMPLETED_WITH_LIMITATIONS.value
                    if notes
                    else CompletionDisposition.VERIFIED.value
                ),
                limitations=list(notes),
                # Runtime/CLI SliceResult consumers use the explicit
                # completion-prefixed key. Keep the generic field for stored
                # v10 compatibility, but never hide a disclosed limitation at
                # the final handoff.
                completion_limitations=list(notes),
                evaluator_capability="external_codex_visual_inspection",
                passed_operational_checks=[
                    "runtime",
                    "browser_interactions",
                    "console",
                    "network",
                    "independent_review",
                    "codex_visual_review",
                ],
            )
            current = self.get_goal(goal_id)
            if current.status is GoalStatus.REVIEWING:
                self.transition_goal(
                    goal_id,
                    GoalStatus.COMPLETED,
                    reason="GoalOutcomeContract passed after Codex visual review",
                )
        return {"evidence": evidence.to_dict(), "decision": decision}

    def save_package_consumption_evidence(
        self,
        ultra_run_id: str,
        assembler_node_id: str,
        package_id: str,
        evidence: Mapping[str, Any],
    ) -> str:
        identifier = new_id("consumption")
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO package_consumption_evidence(id,ultra_run_id,assembler_node_id,"
                "package_id,passed,evidence_json,created_at) VALUES(?,?,?,?,?,?,?)",
                (
                    identifier,
                    ultra_run_id,
                    assembler_node_id,
                    package_id,
                    1 if evidence.get("passed") else 0,
                    _json(dict(evidence)),
                    _iso(utc_now()),
                ),
            )
        return identifier

    def save_node_quality_target(
        self,
        ultra_run_id: str,
        work_node_id: str,
        target: Mapping[str, Any],
        *,
        score: float = 0.0,
        status: str = "not_evaluated",
        cycle_scores: Iterable[float] = (),
    ) -> dict[str, Any]:
        scores = [max(0.0, min(1.0, float(item))) for item in cycle_scores]
        best = max([max(0.0, min(1.0, float(score))), *scores])
        plateau = 0
        if len(scores) >= 3 and max(scores[-3:]) - min(scores[-3:]) < 0.02:
            plateau = 3
            if best < float(target.get("minimum_overall_score", 0.95)):
                status = "quality_blocked"
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO node_quality_targets(work_node_id,ultra_run_id,target_json,cycle_scores_json,status,"
                "best_score,plateau_count,updated_at) VALUES(?,?,?,?,?,?,?,?) "
                "ON CONFLICT(work_node_id) DO UPDATE SET target_json=excluded.target_json,"
                "cycle_scores_json=excluded.cycle_scores_json,status=excluded.status,best_score=excluded.best_score,"
                "plateau_count=excluded.plateau_count,updated_at=excluded.updated_at",
                (work_node_id, ultra_run_id, _json(target), _json(scores), status, best, plateau, _iso(utc_now())),
            )
        row = self._connection.execute(
            "SELECT * FROM node_quality_targets WHERE work_node_id=?", (work_node_id,)
        ).fetchone()
        assert row is not None
        return {
            **dict(row),
            "target": _loads(row["target_json"], {}),
            "cycle_scores": _loads(row["cycle_scores_json"], []),
        }

    def sync_repository_index(self, workspace: str | Path, index: Any) -> dict[str, int]:
        """Incrementally mirror parsed symbols, graph edges, owners, and vectors into v8."""

        workspace_id = hashlib.sha256(str(Path(workspace).resolve()).encode("utf-8")).hexdigest()
        existing = {
            str(row["path"]): str(row["file_hash"])
            for row in self._connection.execute(
                "SELECT path,file_hash FROM repository_files WHERE workspace_id=?", (workspace_id,)
            ).fetchall()
        }
        current = {
            str(path): str(snapshot.file_hash)
            for path, snapshot in dict(getattr(index, "_file_snapshots", {})).items()
        }
        changed = {path for path, digest in current.items() if existing.get(path) != digest}
        removed = set(existing) - set(current)
        now = _iso(utc_now())
        embedding_model = str(
            getattr(getattr(index, "embedding_provider", None), "model", None)
            or type(getattr(index, "embedding_provider", None)).__name__
        )
        with self.transaction() as connection:
            for path in sorted(changed | removed):
                for table in (
                    "repository_files", "repository_symbols", "repository_edges",
                    "repository_owners", "repository_embeddings",
                ):
                    connection.execute(
                        f"DELETE FROM {table} WHERE workspace_id=? AND path=?", (workspace_id, path)
                    )
                if getattr(self, "_repository_fts5_available", False):
                    connection.execute(
                        "DELETE FROM repository_symbols_fts WHERE workspace_id=? AND path=?",
                        (workspace_id, path),
                    )
            for path in sorted(changed):
                snapshot = index._file_snapshots[path]
                raw_entries = tuple(index.entries.get(path, ()))
                # Multi-layer parsers can legitimately discover the same
                # symbol through AST and framework adapters. Persist one
                # deterministic best record per schema key so incremental
                # indexing never fails on parser overlap.
                unique_entries: dict[tuple[str, str, int], Any] = {}
                for entry in raw_entries:
                    key = (str(entry.kind), str(entry.name), int(entry.start))
                    current_entry = unique_entries.get(key)
                    if current_entry is None or (
                        float(entry.confidence),
                        str(entry.provenance),
                        int(entry.end),
                    ) > (
                        float(current_entry.confidence),
                        str(current_entry.provenance),
                        int(current_entry.end),
                    ):
                        unique_entries[key] = entry
                entries = tuple(
                    unique_entries[key] for key in sorted(unique_entries)
                )
                provenance = tuple(sorted({str(item.provenance) for item in entries}))
                connection.execute(
                    "INSERT INTO repository_files(workspace_id,path,file_hash,size,mtime_ns,parser_confidence,"
                    "provenance_json,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                    (
                        workspace_id, path, snapshot.file_hash, snapshot.size, snapshot.mtime_ns,
                        min((float(item.confidence) for item in entries), default=0.0),
                        _json(provenance), now,
                    ),
                )
                for entry in entries:
                    connection.execute(
                        "INSERT INTO repository_symbols(workspace_id,path,kind,name,start_line,end_line,file_hash,text,"
                        "confidence,provenance) VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (
                            workspace_id, path, entry.kind, entry.name, entry.start, entry.end,
                            entry.file_hash, entry.text, entry.confidence, entry.provenance,
                        ),
                    )
                    if getattr(self, "_repository_fts5_available", False):
                        connection.execute(
                            "INSERT INTO repository_symbols_fts(workspace_id,path,kind,name,text) VALUES(?,?,?,?,?)",
                            (workspace_id, path, entry.kind, entry.name, entry.text),
                        )
                    vector = index._embeddings.get(index._entry_key(entry), ())
                    if vector:
                        connection.execute(
                            "INSERT INTO repository_embeddings(workspace_id,path,kind,name,start_line,model,dimensions,"
                            "vector_blob,file_hash,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (
                                workspace_id, path, entry.kind, entry.name, entry.start, embedding_model,
                                len(vector), sqlite3.Binary(struct.pack(f"<{len(vector)}f", *vector)),
                                entry.file_hash, now,
                            ),
                        )
                for edge in index.relations.get(path, ()):
                    connection.execute(
                        "INSERT OR REPLACE INTO repository_edges(workspace_id,path,kind,source,target,line,text,"
                        "confidence,provenance) VALUES(?,?,?,?,?,?,?,?,?)",
                        (
                            workspace_id, path, edge.kind, edge.source, edge.target, edge.line,
                            edge.text, edge.confidence, edge.provenance,
                        ),
                    )
            connection.execute("DELETE FROM repository_owners WHERE workspace_id=?", (workspace_id,))
            for path, owners in index.ownership_records().items():
                for owner, source, confidence in owners:
                    connection.execute(
                        "INSERT INTO repository_owners(workspace_id,path,owner,source,confidence) VALUES(?,?,?,?,?)",
                        (workspace_id, path, owner, source, confidence),
                    )
        return {"changed": len(changed), "removed": len(removed), "reused": len(current) - len(changed)}

    def search_repository_symbols(
        self,
        workspace: str | Path,
        query: str,
        *,
        limit: int = 50,
    ) -> tuple[dict[str, Any], ...]:
        workspace_id = hashlib.sha256(str(Path(workspace).resolve()).encode("utf-8")).hexdigest()
        if getattr(self, "_repository_fts5_available", False) and str(query).strip():
            try:
                rows = self._connection.execute(
                    "SELECT r.*,bm25(repository_symbols_fts) AS bm25_score FROM repository_symbols_fts f "
                    "JOIN repository_symbols r ON r.workspace_id=f.workspace_id AND r.path=f.path "
                    "AND r.kind=f.kind AND r.name=f.name WHERE repository_symbols_fts MATCH ? "
                    "AND f.workspace_id=? ORDER BY bm25_score LIMIT ?",
                    (query, workspace_id, max(1, min(int(limit), 1_000))),
                ).fetchall()
                return tuple(dict(row) for row in rows)
            except sqlite3.OperationalError:
                pass
        pattern = f"%{str(query).strip()}%"
        rows = self._connection.execute(
            "SELECT * FROM repository_symbols WHERE workspace_id=? AND (name LIKE ? OR text LIKE ?) "
            "ORDER BY confidence DESC,path,start_line LIMIT ?",
            (workspace_id, pattern, pattern, max(1, min(int(limit), 1_000))),
        ).fetchall()
        return tuple(dict(row) for row in rows)

    def save_workflow_session(
        self,
        session_id: str,
        *,
        goal_id: str | None,
        session_mode: str,
        plan_state: str,
        run_state: str,
        ultra_profile: str = "standard",
        sleep_state: str | None = None,
        state: Mapping[str, Any] | None = None,
        expected_revision: int | None = None,
        clear_goal_id: bool = False,
    ) -> int:
        with self.transaction() as connection:
            existing_row = connection.execute(
                "SELECT goal_id,state_json,sleep_state,revision FROM workflow_sessions WHERE id=?",
                (session_id,),
            ).fetchone()
            current_revision = int(
                existing_row["revision"] if existing_row is not None else 0
            )
            if (
                expected_revision is not None
                and current_revision != int(expected_revision)
            ):
                raise WorkflowSessionConflictError(
                    f"workflow session {session_id} changed from revision "
                    f"{expected_revision} to {current_revision}"
                )
            current_goal_id = (
                str(existing_row["goal_id"])
                if existing_row is not None and existing_row["goal_id"]
                else None
            )
            # Older callers pass ``None`` while updating only runtime state.
            # Preserve an already-bound Goal unless the caller explicitly asks
            # to clear it.  Terminal cancellation uses the dedicated atomic
            # cancel transition and therefore remains able to clear the link.
            goal_id_value = (
                goal_id
                if goal_id is not None or clear_goal_id or current_goal_id is None
                else current_goal_id
            )
            # A workflow-session update should not silently turn off an
            # explicitly enabled unattended policy just because an older
            # caller omitted the newer ``sleep_state`` field.  This is
            # especially important while Full Auto is crossing provider,
            # planning, and execution boundaries.  New sessions still start
            # with the safe default.
            if sleep_state is None:
                existing_sleep = connection.execute(
                    "SELECT sleep_state FROM workflow_sessions WHERE id=?",
                    (session_id,),
                ).fetchone()
                sleep_state_value = (
                    str(existing_sleep["sleep_state"] or "off")
                    if existing_sleep is not None
                    else "off"
                )
            else:
                sleep_state_value = str(sleep_state)
            if state is None:
                existing = connection.execute(
                    "SELECT state_json FROM workflow_sessions WHERE id=?",
                    (session_id,),
                ).fetchone()
                state_value = (
                    _loads(existing["state_json"], {})
                    if existing is not None
                    else {}
                )
            else:
                state_value = dict(state)
            next_revision = current_revision + 1
            connection.execute(
                "INSERT INTO workflow_sessions(id,goal_id,session_mode,plan_state,run_state,ultra_profile,sleep_state,state_json,revision,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET goal_id=excluded.goal_id,"
                "session_mode=excluded.session_mode,plan_state=excluded.plan_state,run_state=excluded.run_state,"
                "ultra_profile=excluded.ultra_profile,sleep_state=excluded.sleep_state,state_json=excluded.state_json,"
                "revision=excluded.revision,updated_at=excluded.updated_at",
                (
                    session_id,
                    goal_id_value,
                    session_mode,
                    plan_state,
                    run_state,
                    ultra_profile,
                    sleep_state_value,
                    _json(state_value),
                    next_revision,
                    _iso(utc_now()),
                ),
            )
            return next_revision

    def mutate_workflow_session(
        self,
        session_id: str,
        reducer: Callable[[dict[str, Any]], Mapping[str, Any] | None],
        *,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Apply one revision-checked workflow-session transition atomically."""

        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM workflow_sessions WHERE id=?", (session_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"workflow session not found: {session_id}")
            current = {
                **dict(row),
                "state": _loads(row["state_json"], {}),
            }
            current_revision = int(current.get("revision") or 0)
            if (
                expected_revision is not None
                and current_revision != int(expected_revision)
            ):
                raise WorkflowSessionConflictError(
                    f"workflow session {session_id} changed from revision "
                    f"{expected_revision} to {current_revision}"
                )
            candidate = dict(current)
            candidate.pop("state_json", None)
            result = reducer(candidate)
            if result is not None:
                candidate.update(dict(result))
            state_value = candidate.get("state", {})
            if not isinstance(state_value, Mapping):
                raise StateStoreError("workflow session reducer must return a mapping state")
            next_revision = current_revision + 1
            connection.execute(
                "UPDATE workflow_sessions SET goal_id=?,session_mode=?,plan_state=?,run_state=?,"
                "ultra_profile=?,sleep_state=?,state_json=?,revision=?,updated_at=? WHERE id=?",
                (
                    candidate.get("goal_id"),
                    str(candidate.get("session_mode") or "normal"),
                    str(candidate.get("plan_state") or "none"),
                    str(candidate.get("run_state") or "idle"),
                    str(candidate.get("ultra_profile") or "standard"),
                    str(candidate.get("sleep_state") or "off"),
                    _json(dict(state_value)),
                    next_revision,
                    _iso(utc_now()),
                    session_id,
                ),
            )
        return self.get_workflow_session(session_id)

    def get_workflow_session(self, session_id: str) -> dict[str, Any]:
        # Web polling and a submitted turn can read the same project from
        # different threads. Keep this authority read on the same connection
        # lock used by session mutations so it cannot interleave with a
        # multi-statement transition and report a transient missing row.
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM workflow_sessions WHERE id=?", (session_id,)
            ).fetchone()
        if row is None:
            raise NotFoundError(f"workflow session not found: {session_id}")
        return {**dict(row), "state": _loads(row["state_json"], {})}

    def list_workflow_sessions(self, *, limit: int = 100) -> tuple[dict[str, Any], ...]:
        """Return project sessions with a compact current/latest-goal summary."""

        with self._lock:
            rows = self._connection.execute(
                "SELECT session.*,goal.objective AS goal_objective,"
                "goal.status AS goal_status,goal.updated_at AS goal_updated_at "
                "FROM workflow_sessions AS session "
                "LEFT JOIN goals AS goal ON goal.id=session.goal_id "
                "ORDER BY session.updated_at DESC,session.id LIMIT ?",
                (max(1, min(int(limit), 1_000)),),
            ).fetchall()
        return tuple(
            {
                **dict(row),
                "state": _loads(row["state_json"], {}),
                "queued_count": self.count_queued_prompts(str(row["id"])),
            }
            for row in rows
        )

    def save_advanced_trace_snapshot(
        self,
        *,
        session_id: str,
        goal_id: str,
        ultra_run_id: str | None,
        terminal_status: str,
        cutoff_sequence: int,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Freeze one versioned, integrity-addressed developer trace."""

        raw = json.dumps(
            dict(payload),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            default=str,
        ).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        compressed = zlib.compress(raw, level=9)
        now = utc_now()
        with self.transaction() as connection:
            latest = connection.execute(
                "SELECT * FROM advanced_trace_snapshots WHERE goal_id=? "
                "ORDER BY revision DESC LIMIT 1",
                (goal_id,),
            ).fetchone()
            if latest is not None and str(latest["payload_hash"]) == digest:
                return self._advanced_trace_snapshot_from_row(latest, include_payload=True)
            revision = int(latest["revision"] if latest is not None else 0) + 1
            snapshot_id = new_id("trace-snapshot")
            connection.execute(
                "INSERT INTO advanced_trace_snapshots("
                "id,session_id,goal_id,ultra_run_id,revision,terminal_status,"
                "cutoff_sequence,payload_blob,compression,payload_hash,created_at"
                ") VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    snapshot_id,
                    session_id,
                    goal_id,
                    ultra_run_id,
                    revision,
                    str(terminal_status),
                    max(0, int(cutoff_sequence)),
                    compressed,
                    "zlib-json",
                    digest,
                    _iso(now),
                ),
            )
            row = connection.execute(
                "SELECT * FROM advanced_trace_snapshots WHERE id=?",
                (snapshot_id,),
            ).fetchone()
        assert row is not None
        return self._advanced_trace_snapshot_from_row(row, include_payload=True)

    @staticmethod
    def _advanced_trace_snapshot_from_row(
        row: sqlite3.Row,
        *,
        include_payload: bool,
    ) -> dict[str, Any]:
        value = {
            key: row[key]
            for key in (
                "id", "session_id", "goal_id", "ultra_run_id", "revision",
                "terminal_status", "cutoff_sequence", "compression",
                "payload_hash", "created_at",
            )
        }
        if include_payload:
            try:
                value["payload"] = json.loads(
                    zlib.decompress(bytes(row["payload_blob"])).decode("utf-8")
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                raise StateCorruptionError(
                    f"advanced trace snapshot {row['id']} is unreadable: {exc}"
                ) from exc
        return value

    def list_advanced_trace_snapshots(
        self,
        goal_id: str,
        *,
        include_payload: bool = False,
    ) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM advanced_trace_snapshots WHERE goal_id=? "
                "ORDER BY revision,created_at,id",
                (goal_id,),
            ).fetchall()
        return tuple(
            self._advanced_trace_snapshot_from_row(
                row,
                include_payload=include_payload,
            )
            for row in rows
        )

    def latest_advanced_trace_snapshot(
        self,
        goal_id: str,
        *,
        include_payload: bool = True,
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM advanced_trace_snapshots WHERE goal_id=? "
                "ORDER BY revision DESC LIMIT 1",
                (goal_id,),
            ).fetchone()
        if row is None:
            return None
        return self._advanced_trace_snapshot_from_row(
            row,
            include_payload=include_payload,
        )

    def latest_event_sequence(self, goal_id: str | None = None) -> int:
        sql = "SELECT COALESCE(MAX(sequence),0) FROM events"
        params: tuple[Any, ...] = ()
        if goal_id:
            sql += " WHERE goal_id=?"
            params = (goal_id,)
        with self._lock:
            row = self._connection.execute(sql, params).fetchone()
        return int(row[0] or 0) if row else 0

    def list_history_events(
        self,
        goal_id: str | None = None,
        *,
        after_sequence: int = 0,
        limit: int = 100,
    ) -> tuple[RuntimeEvent, ...]:
        """Named history API; unlike live events this is durable and paged."""
        return self.list_events(goal_id, after_sequence=after_sequence, limit=limit)

    def get_history_event(self, goal_id: str, sequence: int) -> RuntimeEvent:
        items = self.list_events(goal_id, after_sequence=max(0, int(sequence) - 1), limit=2)
        for item in items:
            if item.sequence == int(sequence):
                return item
        raise NotFoundError(f"history event not found: {goal_id}:{sequence}")

    @staticmethod
    def _queued_prompt_from_row(row: sqlite3.Row) -> QueuedPrompt:
        return QueuedPrompt(
            id=str(row["id"]),
            session_id=str(row["session_id"]),
            sequence=int(row["sequence"]),
            text=str(row["prompt_text"]),
            mode=str(row["mode"]),
            status=QueuedPromptStatus(str(row["status"])),
            goal_id=str(row["goal_id"]) if row["goal_id"] else None,
            error=str(row["error"] or ""),
            created_at=_dt(row["created_at"]) or utc_now(),
            started_at=_dt(row["started_at"]),
            completed_at=_dt(row["completed_at"]),
        )

    def enqueue_prompt(
        self,
        session_id: str,
        text: str,
        mode: str,
    ) -> QueuedPrompt:
        """Append one immutable prompt, enforcing the per-session limit atomically."""

        prompt_text = str(text).strip()
        normalized_mode = str(mode).strip().casefold()
        if not prompt_text or len(prompt_text) > 20_000 or "\x00" in prompt_text:
            raise ValueError("queued prompt text must be 1-20,000 characters")
        if normalized_mode not in {"working", "plan", "normal", "ultra"}:
            raise ValueError("queued prompt mode must be working or plan")
        with self.transaction() as connection:
            session = connection.execute(
                "SELECT 1 FROM workflow_sessions WHERE id=?",
                (str(session_id),),
            ).fetchone()
            if session is None:
                raise NotFoundError(f"workflow session not found: {session_id}")
            count = int(connection.execute(
                "SELECT COUNT(*) FROM queued_prompts WHERE session_id=? "
                "AND status IN ('pending','running','blocked')",
                (str(session_id),),
            ).fetchone()[0])
            if count >= MAX_PENDING_PROMPTS:
                raise StateStoreError(
                    f"prompt queue is full ({MAX_PENDING_PROMPTS} pending items)"
                )
            sequence = int(connection.execute(
                "SELECT COALESCE(MAX(sequence),0)+1 FROM queued_prompts WHERE session_id=?",
                (str(session_id),),
            ).fetchone()[0])
            item = QueuedPrompt(
                id=new_id("prompt"),
                session_id=str(session_id),
                sequence=sequence,
                text=prompt_text,
                mode=normalized_mode,
            )
            connection.execute(
                "INSERT INTO queued_prompts("
                "id,session_id,sequence,prompt_text,mode,status,goal_id,error,"
                "created_at,started_at,completed_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    item.id,
                    item.session_id,
                    item.sequence,
                    item.text,
                    item.mode,
                    item.status.value,
                    None,
                    "",
                    _iso(item.created_at),
                    None,
                    None,
                ),
            )
            self._event(
                connection,
                "prompt.queued",
                entity_type="queued_prompt",
                entity_id=item.id,
                payload={"session_id": item.session_id, "mode": item.mode, "sequence": item.sequence},
            )
            return item

    def list_queued_prompts(
        self,
        session_id: str,
        *,
        include_terminal: bool = False,
        limit: int = 100,
    ) -> tuple[QueuedPrompt, ...]:
        where = "" if include_terminal else "AND status IN ('pending','running','blocked')"
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM queued_prompts WHERE session_id=? "
                f"{where} ORDER BY sequence LIMIT ?",
                (str(session_id), max(1, min(int(limit), 1_000))),
            ).fetchall()
        return tuple(self._queued_prompt_from_row(row) for row in rows)

    def count_queued_prompts(self, session_id: str) -> int:
        with self._lock:
            return int(self._connection.execute(
                "SELECT COUNT(*) FROM queued_prompts WHERE session_id=? "
                "AND status IN ('pending','running','blocked')",
                (str(session_id),),
            ).fetchone()[0])

    def reorder_pending_prompts(
        self,
        session_id: str,
        ordered_ids: Iterable[str],
    ) -> tuple[QueuedPrompt, ...]:
        """Atomically reorder only the pending slots in one durable prompt queue."""

        requested = tuple(str(item).strip() for item in ordered_ids)
        if not requested or any(not item for item in requested):
            raise ValueError("pending prompt order must contain at least one id")
        if len(set(requested)) != len(requested):
            raise ValueError("pending prompt order contains duplicate ids")
        with self.transaction() as connection:
            session = connection.execute(
                "SELECT 1 FROM workflow_sessions WHERE id=?",
                (str(session_id),),
            ).fetchone()
            if session is None:
                raise NotFoundError(f"workflow session not found: {session_id}")
            rows = connection.execute(
                "SELECT id,sequence,status FROM queued_prompts WHERE session_id=? "
                "AND status IN ('pending','running','blocked') ORDER BY sequence",
                (str(session_id),),
            ).fetchall()
            pending = tuple(
                str(row["id"])
                for row in rows
                if str(row["status"]) == QueuedPromptStatus.PENDING.value
            )
            if set(requested) != set(pending) or len(requested) != len(pending):
                raise StateStoreError(
                    "prompt queue changed while it was being reordered; reload and try again"
                )
            pending_slots = sorted(
                int(row["sequence"])
                for row in rows
                if str(row["status"]) == QueuedPromptStatus.PENDING.value
            )
            # Move pending entries through distinct temporary values so swaps
            # never collide with the (session_id, sequence) unique index.
            for row in rows:
                if str(row["status"]) == QueuedPromptStatus.PENDING.value:
                    connection.execute(
                        "UPDATE queued_prompts SET sequence=? "
                        "WHERE id=? AND session_id=? AND status='pending'",
                        (-int(row["sequence"]), str(row["id"]), str(session_id)),
                    )
            for prompt_id, sequence in zip(requested, pending_slots):
                connection.execute(
                    "UPDATE queued_prompts SET sequence=? "
                    "WHERE id=? AND session_id=? AND status='pending'",
                    (sequence, prompt_id, str(session_id)),
                )
            self._event(
                connection,
                "prompt.queue_reordered",
                entity_type="workflow_session",
                entity_id=str(session_id),
                payload={"ordered_ids": list(requested)},
            )
            updated = connection.execute(
                "SELECT * FROM queued_prompts WHERE session_id=? "
                "AND status IN ('pending','running','blocked') ORDER BY sequence",
                (str(session_id),),
            ).fetchall()
        return tuple(self._queued_prompt_from_row(row) for row in updated)

    def claim_next_prompt(self, session_id: str) -> QueuedPrompt | None:
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM queued_prompts WHERE session_id=? "
                "AND status IN ('pending','running','blocked') "
                "ORDER BY sequence LIMIT 1",
                (str(session_id),),
            ).fetchone()
            if row is None or str(row["status"]) != QueuedPromptStatus.PENDING.value:
                return None
            started = _iso(utc_now())
            connection.execute(
                "UPDATE queued_prompts SET status='running',started_at=? "
                "WHERE id=? AND status='pending'",
                (started, str(row["id"])),
            )
            updated = connection.execute(
                "SELECT * FROM queued_prompts WHERE id=?",
                (str(row["id"]),),
            ).fetchone()
            assert updated is not None
            self._event(
                connection,
                "prompt.started",
                entity_type="queued_prompt",
                entity_id=str(row["id"]),
                payload={"session_id": str(session_id), "sequence": int(row["sequence"])},
            )
            return self._queued_prompt_from_row(updated)

    def bind_prompt_goal(self, prompt_id: str, goal_id: str) -> QueuedPrompt:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE queued_prompts SET goal_id=? WHERE id=? AND status='running'",
                (str(goal_id), str(prompt_id)),
            )
            row = connection.execute(
                "SELECT * FROM queued_prompts WHERE id=?",
                (str(prompt_id),),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"queued prompt not found: {prompt_id}")
            self._event(
                connection,
                "prompt.goal_bound",
                goal_id=str(goal_id),
                entity_type="queued_prompt",
                entity_id=str(prompt_id),
                payload={"goal_id": str(goal_id)},
            )
            return self._queued_prompt_from_row(row)

    def finish_queued_prompt(
        self,
        prompt_id: str,
        *,
        status: QueuedPromptStatus | str = QueuedPromptStatus.COMPLETED,
        error: str = "",
    ) -> QueuedPrompt:
        target = QueuedPromptStatus(status)
        if target not in {
            QueuedPromptStatus.COMPLETED,
            QueuedPromptStatus.BLOCKED,
            QueuedPromptStatus.CANCELLED,
        }:
            raise ValueError("queued prompt terminal status is invalid")
        with self.transaction() as connection:
            connection.execute(
                "UPDATE queued_prompts SET status=?,error=?,completed_at=? WHERE id=?",
                (target.value, str(error)[:2_000], _iso(utc_now()), str(prompt_id)),
            )
            row = connection.execute(
                "SELECT * FROM queued_prompts WHERE id=?",
                (str(prompt_id),),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"queued prompt not found: {prompt_id}")
            self._event(
                connection,
                f"prompt.{target.value}",
                goal_id=str(row["goal_id"]) if row["goal_id"] else None,
                entity_type="queued_prompt",
                entity_id=str(prompt_id),
                payload={"error": str(error)[:500]},
            )
            return self._queued_prompt_from_row(row)

    def append_chat_message(
        self,
        session_id: str,
        message: Mapping[str, Any],
        *,
        event_key: str | None = None,
        run_id: str = "",
        visibility: str = "transcript",
    ) -> int:
        encoded = _json(dict(message))
        with self.transaction() as connection:
            if event_key:
                existing = connection.execute(
                    "SELECT sequence FROM chat_messages WHERE session_id=? AND event_key=?",
                    (session_id, str(event_key)),
                ).fetchone()
                if existing is not None:
                    return int(existing[0])
            cursor = connection.execute(
                "INSERT INTO chat_messages(session_id,message_json,created_at,event_key,run_id,visibility) "
                "VALUES(?,?,?,?,?,?)",
                (
                    session_id,
                    encoded,
                    _iso(utc_now()),
                    str(event_key) if event_key else None,
                    str(run_id),
                    str(visibility),
                ),
            )
            return int(cursor.lastrowid)

    def list_timeline_entries(self, session_id: str, *, limit: int = 500) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = list(reversed(self._connection.execute(
                "SELECT sequence,message_json,created_at,event_key,run_id,visibility "
                "FROM chat_messages WHERE session_id=? ORDER BY sequence DESC LIMIT ?",
                (session_id, max(1, min(int(limit), 2_000))),
            ).fetchall()))
        return tuple(
            {
                "sequence": int(row["sequence"]),
                "message": _loads(row["message_json"], {}),
                "created_at": row["created_at"],
                "event_key": row["event_key"],
                "run_id": row["run_id"],
                "visibility": row["visibility"],
            }
            for row in rows
        )

    def list_chat_messages(self, session_id: str, *, limit: int = 200) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = list(reversed(self._connection.execute(
                "SELECT message_json FROM chat_messages WHERE session_id=? ORDER BY sequence DESC LIMIT ?",
                (session_id, max(1, min(int(limit), 2_000))),
            ).fetchall()))
        return tuple(_loads(row["message_json"], {}) for row in rows)

    def add_chat_artifact(
        self,
        session_id: str,
        content: str,
        *,
        kind: str = "code",
        language: str = "text",
        suggested_name: str = "generated.txt",
    ) -> dict[str, Any]:
        raw = str(content).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        with self.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM chat_artifacts WHERE session_id=? AND content_hash=?",
                (session_id, digest),
            ).fetchone()
            if existing is None:
                artifact_id = new_id("chat_artifact")
                connection.execute(
                    "INSERT INTO chat_artifacts(id,session_id,kind,language,suggested_name,content_blob,compression,content_hash,byte_size,created_at) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (
                        artifact_id, session_id, str(kind), str(language), str(suggested_name),
                        sqlite3.Binary(zlib.compress(raw, level=9)), "zlib", digest, len(raw), _iso(utc_now()),
                    ),
                )
                row = connection.execute("SELECT * FROM chat_artifacts WHERE id=?", (artifact_id,)).fetchone()
            else:
                row = existing
        assert row is not None
        return self._chat_artifact_from_row(row, include_content=True)

    @staticmethod
    def _chat_artifact_from_row(row: sqlite3.Row, *, include_content: bool) -> dict[str, Any]:
        result = dict(row)
        blob = bytes(result.pop("content_blob"))
        if include_content:
            result["content"] = zlib.decompress(blob).decode("utf-8")
        return result

    def get_chat_artifact(self, artifact_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute("SELECT * FROM chat_artifacts WHERE id=?", (artifact_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"Chat artifact not found: {artifact_id}")
        return self._chat_artifact_from_row(row, include_content=True)

    def list_chat_artifacts(self, session_id: str) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM chat_artifacts WHERE session_id=? ORDER BY created_at,id", (session_id,)
            ).fetchall()
        return tuple(self._chat_artifact_from_row(row, include_content=False) for row in rows)

    def begin_session_action(
        self,
        session_id: str,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        risk: str,
        mutating: bool,
    ) -> str:
        action_id = new_id("session_action")
        encoded = _json(dict(args))
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO session_actions(id,session_id,tool_name,args_hash,args_json,risk,mutating,status,result_summary,changed_paths_json,started_at,completed_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    action_id, session_id, tool_name, hashlib.sha256(encoded.encode()).hexdigest(), encoded,
                    risk, int(mutating), "running", None, "[]", _iso(utc_now()), None,
                ),
            )
        return action_id

    def complete_session_action(
        self,
        action_id: str,
        result_summary: str,
        *,
        status: str,
        changed_paths: Iterable[str] = (),
    ) -> None:
        if status not in {"completed", "failed", "denied"}:
            raise ValueError("invalid session action status")
        with self.transaction() as connection:
            connection.execute(
                "UPDATE session_actions SET status=?,result_summary=?,changed_paths_json=?,completed_at=? WHERE id=? AND status='running'",
                (status, result_summary, _json(list(changed_paths)), _iso(utc_now()), action_id),
            )

    def reconcile_uncertain_session_action(
        self,
        action_id: str,
        result_summary: str,
        *,
        status: str = "failed",
    ) -> None:
        """Resolve an interrupted session action after deterministic recovery."""

        if status not in {"failed", "denied"}:
            raise ValueError("uncertain session actions may only reconcile to failed or denied")
        with self.transaction() as connection:
            cursor = connection.execute(
                "UPDATE session_actions SET status=?,result_summary=?,completed_at=? "
                "WHERE id=? AND status='uncertain'",
                (status, str(result_summary), _iso(utc_now()), str(action_id)),
            )
            if int(cursor.rowcount or 0) != 1:
                raise StateStoreError(
                    f"session action {action_id!r} is not an uncertain action"
                )

    def list_session_actions(self, session_id: str) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM session_actions WHERE session_id=? ORDER BY started_at,id", (session_id,)
            ).fetchall()
        return tuple({**dict(row), "changed_paths": _loads(row["changed_paths_json"], [])} for row in rows)

    def save_managed_resource(
        self,
        resource_id: str,
        session_id: str,
        *,
        kind: str,
        status: str,
        metadata: Mapping[str, Any],
    ) -> None:
        now = _iso(utc_now())
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO managed_resources(id,session_id,kind,status,metadata_json,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET status=excluded.status,"
                "metadata_json=excluded.metadata_json,updated_at=excluded.updated_at",
                (resource_id, session_id, str(kind), str(status), _json(dict(metadata)), now, now),
            )

    def list_managed_resources(self, session_id: str) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM managed_resources WHERE session_id=? ORDER BY created_at,id", (session_id,)
            ).fetchall()
        return tuple({**dict(row), "metadata": _loads(row["metadata_json"], {})} for row in rows)

    def save_agent_registry_entry(self, item: AgentRegistryEntryV1) -> AgentRegistryEntryV1:
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO agent_registry(runtime_id,ultra_run_id,display_index,role,assigned_id,state,provider,model,"
                "parent_runtime_id,message_stream_json,prompt_trace_refs_json,tool_call_refs_json,evidence_refs_json,"
                "blocker,failure_reason,usage_json,started_at,ended_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(runtime_id) DO UPDATE SET state=excluded.state,message_stream_json=excluded.message_stream_json,"
                "prompt_trace_refs_json=excluded.prompt_trace_refs_json,tool_call_refs_json=excluded.tool_call_refs_json,"
                "evidence_refs_json=excluded.evidence_refs_json,blocker=excluded.blocker,failure_reason=excluded.failure_reason,"
                "usage_json=excluded.usage_json,started_at=excluded.started_at,ended_at=excluded.ended_at,updated_at=excluded.updated_at",
                (item.runtime_id, item.ultra_run_id, item.display_index, item.role, item.assigned_id, item.state.value,
                 item.provider, item.model, item.parent_runtime_id, _json(item.message_stream), _json(item.prompt_trace_refs),
                 _json(item.tool_call_refs), _json(item.evidence_refs), item.blocker, item.failure_reason, _json(item.usage),
                 _iso(item.started_at), _iso(item.ended_at), _iso(item.updated_at)),
            )
        return item

    def list_agent_registry(self, ultra_run_id: str | None = None) -> tuple[AgentRegistryEntryV1, ...]:
        if ultra_run_id is None:
            rows = self._connection.execute("SELECT * FROM agent_registry ORDER BY display_index,runtime_id").fetchall()
        else:
            rows = self._connection.execute(
                "SELECT * FROM agent_registry WHERE ultra_run_id=? ORDER BY display_index,runtime_id", (ultra_run_id,)
            ).fetchall()
        return tuple(
            AgentRegistryEntryV1(
                runtime_id=row["runtime_id"], ultra_run_id=row["ultra_run_id"], display_index=int(row["display_index"]),
                role=row["role"], assigned_id=row["assigned_id"], state=AgentState(row["state"]), provider=row["provider"],
                model=row["model"], parent_runtime_id=row["parent_runtime_id"],
                message_stream=tuple(_loads(row["message_stream_json"], [])),
                prompt_trace_refs=tuple(_loads(row["prompt_trace_refs_json"], [])),
                tool_call_refs=tuple(_loads(row["tool_call_refs_json"], [])), evidence_refs=tuple(_loads(row["evidence_refs_json"], [])),
                blocker=row["blocker"], failure_reason=row["failure_reason"], usage=_loads(row["usage_json"], {}),
                started_at=_dt(row["started_at"]), ended_at=_dt(row["ended_at"]), updated_at=_dt(row["updated_at"]) or utc_now(),
            )
            for row in rows
        )
