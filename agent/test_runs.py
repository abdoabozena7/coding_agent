"""Typed, completion-relevant receipts for governed test execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class TestRunStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    TIMED_OUT = "timed_out"
    PARSER_ERROR = "parser_error"


@dataclass(frozen=True, slots=True)
class TestFailureV1:
    node_id: str
    phase: str
    path: str = ""
    line: int | None = None
    message: str = ""
    expected: str | None = None
    actual: str | None = None
    frames: tuple[Mapping[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "phase": self.phase,
            "path": self.path,
            "line": self.line,
            "message": self.message,
            "expected": self.expected,
            "actual": self.actual,
            "frames": [dict(item) for item in self.frames],
        }


@dataclass(frozen=True, slots=True)
class TestRunReceiptV1:
    framework: str
    normalized_command: str
    status: TestRunStatus
    exit_code: int | None
    counts: Mapping[str, int] = field(default_factory=dict)
    phase: str = "call"
    failures: tuple[TestFailureV1, ...] = ()
    duration_seconds: float = 0.0
    timed_out: bool = False
    truncated: bool = False
    raw_output_reference: str = ""
    parser_error: str = ""
    version: int = 1

    @property
    def passed(self) -> bool:
        return (
            self.status is TestRunStatus.PASSED
            and self.exit_code == 0
            and not self.timed_out
            and not self.parser_error
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "framework": self.framework,
            "normalized_command": self.normalized_command,
            "exit_code": self.exit_code,
            "status": self.status.value,
            "passed": self.passed,
            "counts": {key: int(value) for key, value in self.counts.items()},
            "phase": self.phase,
            "failed_node_ids": [item.node_id for item in self.failures if item.node_id],
            "failures": [item.to_dict() for item in self.failures],
            "duration_seconds": round(max(0.0, self.duration_seconds), 3),
            "timed_out": self.timed_out,
            "truncated": self.truncated,
            "raw_output_reference": self.raw_output_reference,
            "parser_error": self.parser_error or None,
        }


def completion_blockers_for_test_runs(receipts: object) -> tuple[str, ...]:
    """Fail closed on the latest typed test run stored on a ChangeSet."""

    values = [item for item in (receipts or ()) if isinstance(item, Mapping)]
    if not values:
        return ()
    latest = values[-1]
    if bool(latest.get("passed")) and latest.get("status") == TestRunStatus.PASSED.value:
        return ()
    status = str(latest.get("status") or "invalid")
    return (f"latest test run receipt is {status}",)


__all__ = [
    "TestFailureV1", "TestRunReceiptV1", "TestRunStatus",
    "completion_blockers_for_test_runs",
]
