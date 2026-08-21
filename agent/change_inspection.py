"""Bounded, ledger-backed inspection of changes attributed to one GA3BAD ChangeSet."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .quality import ChangeSetV1
from .safety import redact_text
from .source_validation import latest_receipts_by_path
from .store import NotFoundError, StateStore
from .tools._security import sensitive_path_reason, sensitive_spelling_reason


MAX_DIFF_CHARS_PER_PATH = 4_000
MAX_LEDGER_RECORDS = 1_000
REDACTED_PATH = "[REDACTED]"


def _normalise_path(value: object) -> str:
    text = str(value or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return "" if text in {"", "."} else text.rstrip("/")


def _is_sensitive(workspace: Path, path: str) -> bool:
    if sensitive_spelling_reason(path) is not None:
        return True
    try:
        resolved = (workspace / path).resolve(strict=False)
        return not resolved.is_relative_to(workspace) or sensitive_path_reason(resolved) is not None
    except (OSError, RuntimeError, ValueError):
        return True


def _change_type(pre_hash: str | None, post_hash: str | None) -> str:
    if pre_hash is None and post_hash is not None:
        return "created"
    if pre_hash is not None and post_hash is None:
        return "deleted"
    return "modified"


def _diff_sections(diff: str) -> dict[str, str]:
    """Split a standard unified diff into path-owned sections."""
    sections: dict[str, list[str]] = {}
    current = ""
    old_path = ""
    pending_header = ""
    for line in str(diff or "").splitlines(keepends=True):
        if line.startswith("--- "):
            current = ""
            raw = line[4:].strip().split("\t", 1)[0]
            old_path = "" if raw == "/dev/null" else _normalise_path(raw.removeprefix("a/"))
            pending_header = line
        elif line.startswith("+++ "):
            raw = line[4:].strip().split("\t", 1)[0]
            current = old_path if raw == "/dev/null" else _normalise_path(raw.removeprefix("b/"))
            if current:
                if pending_header:
                    sections.setdefault(current, []).append(pending_header)
                sections.setdefault(current, []).append(line)
            pending_header = ""
            continue
        if current:
            sections.setdefault(current, []).append(line)
    return {path: "".join(lines) for path, lines in sections.items()}


def _line_delta(diff: str) -> tuple[int | None, int | None]:
    if not diff or "@@" not in diff:
        return None, None
    insertions = sum(
        1 for line in diff.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    deletions = sum(
        1 for line in diff.splitlines()
        if line.startswith("-") and not line.startswith("---")
    )
    return insertions, deletions


@dataclass(frozen=True, slots=True)
class _ChangeSetRecord:
    id: str
    responsible_agent: str
    changed_files: tuple[str, ...]
    pre_hashes: Mapping[str, str | None]
    post_hashes: Mapping[str, str | None]
    diff: str
    shell_created_files: tuple[str, ...]
    metadata: Mapping[str, Any]
    source: str
    mutations: tuple[Mapping[str, Any], ...] = ()
    ledger_truncated: bool = False


class ChangeInspectionService:
    """Read-only adapter over durable normal and Ultra ChangeSet state."""

    def __init__(self, store: StateStore, workspace: str | Path) -> None:
        self.store = store
        self.workspace = Path(workspace).resolve(strict=True)

    @staticmethod
    def _from_ultra(item: ChangeSetV1, mutations: Iterable[Mapping[str, Any]]) -> _ChangeSetRecord:
        mutation_records = tuple(mutations)
        return _ChangeSetRecord(
            id=item.id,
            responsible_agent=item.responsible_agent_id,
            changed_files=item.changed_files,
            pre_hashes=item.pre_hashes,
            post_hashes=item.post_hashes,
            diff=item.diff,
            shell_created_files=item.shell_created_files,
            metadata=item.metadata,
            source="change_set+mutation_ledger",
            mutations=mutation_records[-MAX_LEDGER_RECORDS:],
            ledger_truncated=len(mutation_records) > MAX_LEDGER_RECORDS,
        )

    @staticmethod
    def _from_normal(item: Mapping[str, Any]) -> _ChangeSetRecord:
        return _ChangeSetRecord(
            id=str(item.get("id") or ""),
            responsible_agent=str(item.get("responsible_agent") or ""),
            changed_files=tuple(str(path) for path in item.get("changed_files", ())),
            pre_hashes=dict(item.get("pre_hashes") or {}),
            post_hashes=dict(item.get("post_hashes") or {}),
            diff=str(item.get("diff") or ""),
            shell_created_files=tuple(str(path) for path in item.get("shell_created_files", ())),
            metadata={"validation_receipts": list(item.get("validation_receipts", ()))},
            source="goal_change_set",
        )

    def _normal_records(self, goal_id: str) -> tuple[_ChangeSetRecord, ...]:
        try:
            goal = self.store.get_goal(goal_id)
        except NotFoundError:
            return ()
        return tuple(
            self._from_normal(item)
            for item in goal.metadata.get("goal_change_sets", ())
            if isinstance(item, Mapping) and str(item.get("id") or "")
        )

    def _resolve(self, goal_id: str, change_set_id: str | None) -> _ChangeSetRecord:
        try:
            goal = self.store.get_goal(goal_id)
        except NotFoundError as exc:
            raise LookupError("no active goal is available for ChangeSet inspection") from exc
        normal_records = self._normal_records(goal_id)
        if change_set_id:
            normal_match = next((item for item in normal_records if item.id == change_set_id), None)
            if normal_match is not None:
                return normal_match
            try:
                item = self.store.get_change_set(change_set_id)
                run = self.store.get_ultra_run(item.ultra_run_id)
            except NotFoundError as exc:
                raise LookupError(
                    f"Change Set not found for the active goal: {change_set_id}"
                ) from exc
            if run.goal_id != goal_id:
                raise LookupError(f"Change Set not found for the active goal: {change_set_id}")
            return self._from_ultra(
                item,
                self.store.list_recent_mutations(item.id, limit=MAX_LEDGER_RECORDS + 1),
            )

        active_ultra_run_id = str(goal.metadata.get("ultra_run_id") or "").strip()
        if active_ultra_run_id:
            active_items = self.store.list_change_sets(active_ultra_run_id)
            if active_items:
                item = active_items[-1]
                return self._from_ultra(
                    item,
                    self.store.list_recent_mutations(item.id, limit=MAX_LEDGER_RECORDS + 1),
                )
        if normal_records:
            return normal_records[-1]
        ultra_item = self.store.latest_change_set_for_goal(goal_id)
        if ultra_item is not None:
            return self._from_ultra(
                ultra_item,
                self.store.list_recent_mutations(
                    ultra_item.id, limit=MAX_LEDGER_RECORDS + 1
                ),
            )
        raise LookupError("no Change Set is available for the active goal")

    @staticmethod
    def _attributed_paths(record: _ChangeSetRecord) -> tuple[str, ...]:
        paths = [_normalise_path(path) for path in record.changed_files]
        for mutation in record.mutations:
            paths.append(_normalise_path(mutation.get("path")))
            metadata = mutation.get("metadata")
            if isinstance(metadata, Mapping):
                paths.extend(_normalise_path(path) for path in metadata.get("changed_files", ()))
        return tuple(dict.fromkeys(path for path in paths if path))

    @staticmethod
    def _validation_receipts(record: _ChangeSetRecord) -> dict[str, Any]:
        receipts: list[Mapping[str, Any]] = []
        for receipt in record.metadata.get("validation_receipts", ()):
            if isinstance(receipt, Mapping):
                receipts.append(receipt)
        for mutation in record.mutations:
            metadata = mutation.get("metadata")
            if not isinstance(metadata, Mapping):
                continue
            for receipt in metadata.get("validation_receipts", ()):
                if isinstance(receipt, Mapping):
                    receipts.append(receipt)
        return latest_receipts_by_path(receipts)

    def inspect(
        self,
        *,
        goal_id: str,
        change_set_id: str | None,
        path: str | None,
        offset: int,
        limit: int,
    ) -> dict[str, Any]:
        record = self._resolve(goal_id, change_set_id)
        filter_path = _normalise_path(path) if path is not None else ""
        if filter_path and _is_sensitive(self.workspace, filter_path):
            raise PermissionError("access to sensitive paths is denied by tool policy")

        paths = list(self._attributed_paths(record))
        if filter_path:
            paths = [item for item in paths if item == filter_path]
        total_paths = len(paths)
        page_paths = paths[offset : offset + limit]
        next_offset = offset + len(page_paths) if offset + len(page_paths) < total_paths else None
        sections = _diff_sections(record.diff)
        validation = self._validation_receipts(record)
        shell_created = {_normalise_path(item) for item in record.shell_created_files}

        entries: list[dict[str, Any]] = []
        truncated = next_offset is not None or record.ledger_truncated
        for item_path in page_paths:
            if _is_sensitive(self.workspace, item_path):
                entries.append({
                    "path": REDACTED_PATH,
                    "change_type": "redacted",
                    "redacted": True,
                    "shell_created": False,
                    "insertions": None,
                    "deletions": None,
                    "pre_hash": None,
                    "post_hash": None,
                    "diff": None,
                    "validation": None,
                })
                continue

            pre_hash = record.pre_hashes.get(item_path)
            post_hash = record.post_hashes.get(item_path)
            for mutation in record.mutations:
                if _normalise_path(mutation.get("path")) == item_path:
                    pre_hash = mutation.get("pre_hash", pre_hash)
                    post_hash = mutation.get("post_hash", post_hash)
            excerpt = sections.get(item_path, "")
            clipped = len(excerpt) > MAX_DIFF_CHARS_PER_PATH
            if clipped:
                truncated = True
            safe_diff = redact_text(excerpt[:MAX_DIFF_CHARS_PER_PATH]) if excerpt else None
            insertions, deletions = _line_delta(excerpt)
            receipt = validation.get(item_path)
            validation_state = None
            if receipt is not None:
                validation_state = {
                    "status": receipt.status.value,
                    "validator": receipt.validator,
                    "diagnostic_code": receipt.diagnostic_code,
                    "diagnostic_type": receipt.diagnostic_type,
                    "line": receipt.line,
                    "column": receipt.column,
                }
            entries.append({
                "path": item_path,
                "change_type": "created" if item_path in shell_created else _change_type(pre_hash, post_hash),
                "redacted": False,
                "shell_created": item_path in shell_created,
                "insertions": insertions,
                "deletions": deletions,
                "pre_hash": pre_hash,
                "post_hash": post_hash,
                "diff": safe_diff,
                "validation": validation_state,
            })

        return {
            "change_set_id": record.id,
            "authoritative_source": record.source,
            "responsible_agent": redact_text(record.responsible_agent, 240) if record.responsible_agent else None,
            "changed_paths": [entry["path"] for entry in entries],
            "changes": entries,
            "shell_created_files": [
                REDACTED_PATH if _is_sensitive(self.workspace, item) else _normalise_path(item)
                for item in record.shell_created_files
                if _normalise_path(item) in page_paths
            ],
            "offset": offset,
            "limit": limit,
            "total_paths": total_paths,
            "next_offset": next_offset,
            "truncated": truncated,
        }


__all__ = [
    "ChangeInspectionService",
    "MAX_DIFF_CHARS_PER_PATH",
    "MAX_LEDGER_RECORDS",
    "REDACTED_PATH",
]
