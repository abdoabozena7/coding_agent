"""Pure post-mutation source validation registry, parsers, and receipts."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from pathlib import Path
from threading import RLock
import tomllib
from typing import Any, Callable, Iterable, Mapping, Sequence

from .tools._security import (
    MAX_FILE_BYTES,
    ToolSecurityError,
    is_sensitive_path,
    read_text_limited,
)


class ValidationStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    UNSUPPORTED = "unsupported"
    UNAVAILABLE = "unavailable"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_relative_path(value: object) -> str:
    text = str(value or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return "" if text in {"", "."} else text.rstrip("/")


@dataclass(frozen=True, slots=True)
class ValidationReceiptV1:
    """Deterministic typed receipt produced after validating a changed workspace file."""

    path: str
    validator: str
    status: ValidationStatus
    version: int = 1
    diagnostic_code: str | None = None
    diagnostic_type: str | None = None
    line: int | None = None
    column: int | None = None
    message: str | None = None
    file_hash: str | None = None
    action_id: str | None = None
    created_at: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        if self.version != 1:
            raise ValueError("ValidationReceiptV1 requires version 1")
        if not self.path:
            raise ValueError("ValidationReceiptV1 requires a non-empty path")
        norm_path = normalize_relative_path(self.path)
        if norm_path != self.path:
            object.__setattr__(self, "path", norm_path)
        if isinstance(self.status, str) and not isinstance(self.status, ValidationStatus):
            object.__setattr__(self, "status", ValidationStatus(self.status))
        if self.message is not None and len(self.message) > 500:
            object.__setattr__(self, "message", self.message[:500])

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "path": self.path,
            "validator": self.validator,
            "status": self.status.value if isinstance(self.status, ValidationStatus) else str(self.status),
            "diagnostic_code": self.diagnostic_code,
            "diagnostic_type": self.diagnostic_type,
            "line": self.line,
            "column": self.column,
            "message": self.message,
            "file_hash": self.file_hash,
            "action_id": self.action_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ValidationReceiptV1":
        status_val = data.get("status")
        try:
            status_enum = ValidationStatus(str(status_val))
        except ValueError:
            status_enum = ValidationStatus.UNAVAILABLE
        return cls(
            path=str(data.get("path") or ""),
            validator=str(data.get("validator") or ""),
            status=status_enum,
            version=int(data.get("version", 1)),
            diagnostic_code=data.get("diagnostic_code"),
            diagnostic_type=data.get("diagnostic_type"),
            line=data.get("line"),
            column=data.get("column"),
            message=data.get("message"),
            file_hash=data.get("file_hash"),
            action_id=data.get("action_id"),
            created_at=str(data.get("created_at") or _utc_now_iso()),
        )


ValidatorFunc = Callable[[str, str, str | None, str | None], ValidationReceiptV1]


def _validate_python(
    source_text: str,
    relative_path: str,
    file_hash: str | None,
    action_id: str | None,
) -> ValidationReceiptV1:
    validator_id = "python.ast"
    try:
        ast.parse(source_text, filename=relative_path)
        return ValidationReceiptV1(
            path=relative_path,
            validator=validator_id,
            status=ValidationStatus.PASSED,
            file_hash=file_hash,
            action_id=action_id,
        )
    except SyntaxError as exc:
        msg = str(getattr(exc, "msg", None) or str(exc))
        return ValidationReceiptV1(
            path=relative_path,
            validator=validator_id,
            status=ValidationStatus.FAILED,
            diagnostic_code="python.syntax_error",
            diagnostic_type="SyntaxError",
            line=exc.lineno,
            column=exc.offset,
            message=msg[:500],
            file_hash=file_hash,
            action_id=action_id,
        )
    except Exception as exc:
        return ValidationReceiptV1(
            path=relative_path,
            validator=validator_id,
            status=ValidationStatus.UNAVAILABLE,
            diagnostic_code="validator.unavailable",
            diagnostic_type=type(exc).__name__,
            line=None,
            column=None,
            message=f"Validator unexpected error: {exc}"[:500],
            file_hash=file_hash,
            action_id=action_id,
        )


def _validate_json(
    source_text: str,
    relative_path: str,
    file_hash: str | None,
    action_id: str | None,
) -> ValidationReceiptV1:
    validator_id = "json"
    try:
        json.loads(source_text)
        return ValidationReceiptV1(
            path=relative_path,
            validator=validator_id,
            status=ValidationStatus.PASSED,
            file_hash=file_hash,
            action_id=action_id,
        )
    except json.JSONDecodeError as exc:
        msg = str(getattr(exc, "msg", None) or str(exc))
        return ValidationReceiptV1(
            path=relative_path,
            validator=validator_id,
            status=ValidationStatus.FAILED,
            diagnostic_code="json.decode_error",
            diagnostic_type="JSONDecodeError",
            line=exc.lineno,
            column=exc.colno,
            message=msg[:500],
            file_hash=file_hash,
            action_id=action_id,
        )
    except Exception as exc:
        return ValidationReceiptV1(
            path=relative_path,
            validator=validator_id,
            status=ValidationStatus.UNAVAILABLE,
            diagnostic_code="validator.unavailable",
            diagnostic_type=type(exc).__name__,
            line=None,
            column=None,
            message=f"Validator unexpected error: {exc}"[:500],
            file_hash=file_hash,
            action_id=action_id,
        )


def _validate_toml(
    source_text: str,
    relative_path: str,
    file_hash: str | None,
    action_id: str | None,
) -> ValidationReceiptV1:
    validator_id = "toml"
    try:
        tomllib.loads(source_text)
        return ValidationReceiptV1(
            path=relative_path,
            validator=validator_id,
            status=ValidationStatus.PASSED,
            file_hash=file_hash,
            action_id=action_id,
        )
    except tomllib.TOMLDecodeError as exc:
        lineno = getattr(exc, "lineno", None)
        colno = getattr(exc, "colno", None)
        msg = str(getattr(exc, "msg", None) or str(exc))
        return ValidationReceiptV1(
            path=relative_path,
            validator=validator_id,
            status=ValidationStatus.FAILED,
            diagnostic_code="toml.decode_error",
            diagnostic_type="TOMLDecodeError",
            line=lineno,
            column=colno,
            message=msg[:500],
            file_hash=file_hash,
            action_id=action_id,
        )
    except Exception as exc:
        return ValidationReceiptV1(
            path=relative_path,
            validator=validator_id,
            status=ValidationStatus.UNAVAILABLE,
            diagnostic_code="validator.unavailable",
            diagnostic_type=type(exc).__name__,
            line=None,
            column=None,
            message=f"Validator unexpected error: {exc}"[:500],
            file_hash=file_hash,
            action_id=action_id,
        )


class ValidatorRegistry:
    """Thread-safe registry mapping normalized file extensions to pure validators."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._validators: dict[str, ValidatorFunc] = {
            ".py": _validate_python,
            ".json": _validate_json,
            ".toml": _validate_toml,
        }

    def register(self, extension: str, validator: ValidatorFunc) -> None:
        ext = extension.strip().casefold()
        if not ext.startswith("."):
            ext = f".{ext}"
        with self._lock:
            self._validators[ext] = validator

    def unregister(self, extension: str) -> None:
        ext = extension.strip().casefold()
        if not ext.startswith("."):
            ext = f".{ext}"
        with self._lock:
            self._validators.pop(ext, None)

    def get(self, extension: str) -> ValidatorFunc | None:
        ext = extension.strip().casefold()
        if not ext.startswith("."):
            ext = f".{ext}"
        with self._lock:
            return self._validators.get(ext)

    def supported_extensions(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._validators.keys()))


REGISTRY = ValidatorRegistry()


def validate_source_file(
    workspace: Path | str,
    relative_path: str,
    *,
    action_id: str | None = None,
    registry: ValidatorRegistry | None = None,
) -> ValidationReceiptV1 | None:
    """Validate a single workspace file using secure bounded reading without executing code.

    Returns None if the file was deleted/absent on disk.
    """
    root = Path(workspace).resolve()
    normalized = normalize_relative_path(relative_path)
    if not normalized:
        return None

    try:
        resolved = (root / normalized).resolve(strict=False)
        if not resolved.is_relative_to(root):
            return ValidationReceiptV1(
                path=normalized,
                validator="security",
                status=ValidationStatus.UNAVAILABLE,
                diagnostic_code="security.escapes_workspace",
                message="path escapes the active workspace",
                action_id=action_id,
            )
        if not resolved.exists():
            return None
        if not resolved.is_file():
            return ValidationReceiptV1(
                path=normalized,
                validator="security",
                status=ValidationStatus.UNAVAILABLE,
                diagnostic_code="security.not_a_file",
                message="target is not a regular file",
                action_id=action_id,
            )
        if is_sensitive_path(resolved):
            return ValidationReceiptV1(
                path=normalized,
                validator="security",
                status=ValidationStatus.UNAVAILABLE,
                diagnostic_code="security.sensitive_path",
                message="access to sensitive paths is denied by tool policy",
                action_id=action_id,
            )
    except ToolSecurityError as exc:
        return ValidationReceiptV1(
            path=normalized,
            validator="security",
            status=ValidationStatus.UNAVAILABLE,
            diagnostic_code="security.policy_denied",
            message=str(exc)[:500],
            action_id=action_id,
        )
    except Exception as exc:
        return ValidationReceiptV1(
            path=normalized,
            validator="security",
            status=ValidationStatus.UNAVAILABLE,
            diagnostic_code="validator.unavailable",
            diagnostic_type=type(exc).__name__,
            message=f"Path resolution failure: {exc}"[:500],
            action_id=action_id,
        )

    # Secure bounded read once
    try:
        source_text, _stat_info = read_text_limited(resolved, limit=MAX_FILE_BYTES)
        digest = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    except ToolSecurityError as exc:
        msg = str(exc)
        if "not valid UTF-8 text" in msg:
            ext_id = resolved.suffix.casefold().lstrip(".") or "file"
            return ValidationReceiptV1(
                path=normalized,
                validator=ext_id,
                status=ValidationStatus.FAILED,
                diagnostic_code=f"{ext_id}.encoding_error",
                diagnostic_type="UnicodeDecodeError",
                message=msg[:500],
                action_id=action_id,
            )
        if "exceeds the" in msg and "read limit" in msg:
            return ValidationReceiptV1(
                path=normalized,
                validator="security",
                status=ValidationStatus.UNAVAILABLE,
                diagnostic_code="file_too_large",
                message=msg[:500],
                action_id=action_id,
            )
        return ValidationReceiptV1(
            path=normalized,
            validator="security",
            status=ValidationStatus.UNAVAILABLE,
            diagnostic_code="validator.unavailable",
            message=msg[:500],
            action_id=action_id,
        )
    except OSError as exc:
        return ValidationReceiptV1(
            path=normalized,
            validator="security",
            status=ValidationStatus.UNAVAILABLE,
            diagnostic_code="validator.unavailable",
            diagnostic_type=type(exc).__name__,
            message=f"Read failure: {exc}"[:500],
            action_id=action_id,
        )

    reg = registry or REGISTRY
    ext = resolved.suffix.casefold()
    validator = reg.get(ext)
    if validator is None:
        return ValidationReceiptV1(
            path=normalized,
            validator="unsupported",
            status=ValidationStatus.UNSUPPORTED,
            file_hash=digest,
            action_id=action_id,
        )

    try:
        return validator(source_text, normalized, digest, action_id)
    except Exception as exc:
        return ValidationReceiptV1(
            path=normalized,
            validator=ext.lstrip(".") or "unknown",
            status=ValidationStatus.UNAVAILABLE,
            diagnostic_code="validator.unavailable",
            diagnostic_type=type(exc).__name__,
            message=f"Validator crashed unexpectedly: {exc}"[:500],
            file_hash=digest,
            action_id=action_id,
        )


def validate_source_paths(
    workspace: Path | str,
    paths: Sequence[str] | Iterable[str],
    *,
    action_id: str | None = None,
    registry: ValidatorRegistry | None = None,
) -> tuple[ValidationReceiptV1, ...]:
    """Validate a collection of paths, deduplicating them and preserving order."""
    unique_paths = list(dict.fromkeys(
        normalize_relative_path(p) for p in paths if normalize_relative_path(p)
    ))
    receipts: list[ValidationReceiptV1] = []
    for rel_path in unique_paths:
        receipt = validate_source_file(
            workspace,
            rel_path,
            action_id=action_id,
            registry=registry,
        )
        if receipt is not None:
            receipts.append(receipt)
    return tuple(receipts)


def format_validation_summary(receipts: Sequence[ValidationReceiptV1]) -> str:
    """Format a compact, worker-visible summary for tool execution results."""
    if not receipts:
        return ""

    failed = [r for r in receipts if r.status is ValidationStatus.FAILED]
    unavailable = [r for r in receipts if r.status is ValidationStatus.UNAVAILABLE]
    passed = [r for r in receipts if r.status is ValidationStatus.PASSED]
    unsupported = [r for r in receipts if r.status is ValidationStatus.UNSUPPORTED]

    if failed or unavailable:
        issue = (failed + unavailable)[0]
        loc = ""
        if issue.line is not None:
            loc = f":{issue.line}"
            if issue.column is not None:
                loc = f"{loc}:{issue.column}"
        diag = issue.diagnostic_code or issue.diagnostic_type or "error"
        msg = f" {issue.message}" if issue.message else ""
        detail = f"{issue.path}{loc} {diag}:{msg}".strip()
        total_issues = len(failed) + len(unavailable)
        total_files = len(receipts)
        if total_files > 1:
            return f"Validation: failed ({total_issues}/{total_files} files failed) — {detail}"
        status_name = "unavailable" if not failed else "failed"
        return f"Validation: {status_name} — {detail}"

    if passed and not unsupported:
        if len(passed) == 1:
            return f"Validation: passed — {passed[0].path}"
        return f"Validation: passed ({len(passed)}/{len(passed)} files)"

    if unsupported and not passed:
        if len(unsupported) == 1:
            return f"Validation: unsupported — {unsupported[0].path}"
        return f"Validation: unsupported ({len(unsupported)} files)"

    return f"Validation: passed ({len(passed)} passed, {len(unsupported)} unsupported)"


def latest_receipts_by_path(
    receipts: Iterable[ValidationReceiptV1 | Mapping[str, Any]],
) -> dict[str, ValidationReceiptV1]:
    """Group receipts by normalized path, retaining the latest receipt per path."""
    latest: dict[str, ValidationReceiptV1] = {}
    for item in receipts:
        receipt = item if isinstance(item, ValidationReceiptV1) else ValidationReceiptV1.from_dict(item)
        latest[receipt.path] = receipt
    return latest


def validation_completion_blockers(
    receipts: Iterable[ValidationReceiptV1 | Mapping[str, Any]],
    workspace: Path | str | None = None,
) -> tuple[str, ...]:
    """Derive validation completion blockers from receipts, evaluating only the latest receipt for each existing path."""
    latest = latest_receipts_by_path(receipts)
    blockers: list[str] = []
    root = Path(workspace).resolve() if workspace is not None else None

    for path, receipt in latest.items():
        if root is not None:
            target = (root / path).resolve(strict=False)
            if not target.exists() or not target.is_file():
                # Deleted files do not block completion
                continue

        if receipt.status is ValidationStatus.FAILED:
            loc = ""
            if receipt.line is not None:
                loc = f":{receipt.line}"
                if receipt.column is not None:
                    loc = f"{loc}:{receipt.column}"
            diag = receipt.diagnostic_code or receipt.diagnostic_type or "syntax_error"
            msg = f" {receipt.message}" if receipt.message else ""
            blockers.append(f"source validation failed for {receipt.path}{loc} ({diag}:{msg})".strip())
        elif receipt.status is ValidationStatus.UNAVAILABLE:
            diag = receipt.diagnostic_code or receipt.diagnostic_type or "validator_unavailable"
            msg = f": {receipt.message}" if receipt.message else ""
            blockers.append(f"source validation unavailable for {receipt.path} ({diag}{msg})")

    return tuple(blockers)


__all__ = [
    "REGISTRY",
    "ValidationReceiptV1",
    "ValidationStatus",
    "ValidatorFunc",
    "ValidatorRegistry",
    "format_validation_summary",
    "latest_receipts_by_path",
    "normalize_relative_path",
    "validate_source_file",
    "validate_source_paths",
    "validation_completion_blockers",
]
