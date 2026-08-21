from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from agent.action_policy import ApprovalRequirement, classify_action
from agent.action_workflow import ActionExecutionCoordinatorV1
from agent.quality import ChangeSetStatus, ChangeSetV1, completion_blockers
from agent.runtime import AgentRuntime
from agent.store import StateStore
from agent.providers.base import ToolCall
from agent.ultra_session import _tester_command_receipt
from agent.test_runs import (
    TestRunStatus as RunStatus,
    completion_blockers_for_test_runs as completion_receipt_blockers,
)
from agent import tools
from agent.tools import run_bash, run_tests


def _run(workspace: Path, **args: object):
    tools.configure_workspace(workspace)
    return tools.run_tool_detailed("run_tests", dict(args))


def _payload(result) -> dict:
    return json.loads(result.output)


def test_schema_is_bounded_and_rejects_arbitrary_commands(tmp_path: Path) -> None:
    schema = tools.get_spec("run_tests")
    assert schema is not None
    params = schema.schema["function"]["parameters"]
    assert schema.risk == "critical"
    assert schema.category == "command"
    assert schema.mutates_workspace is True
    assert "command" not in params["properties"]
    assert params["properties"]["timeout_seconds"]["maximum"] == 600
    assert params["properties"]["max_failures"]["maximum"] == 10
    assert tools.requires_approval("run_tests", {}) is True


def test_action_policy_preserves_project_check_approval() -> None:
    normal = classify_action("run_tests", {}, workspace=".", sandboxed=False)
    isolated = classify_action("run_tests", {}, workspace=".", sandboxed=True)
    assert normal.requirement is ApprovalRequirement.SESSION
    assert isolated.requirement is ApprovalRequirement.AUTO


def test_all_tests_pass_and_raw_output_is_not_in_model_result(tmp_path: Path) -> None:
    (tmp_path / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    recorded: list[tuple[dict, str]] = []
    run_tests.register_raw_output_recorder(
        tmp_path,
        lambda receipt, raw: recorded.append((receipt, raw)) or "event:test-pass",
    )
    result = _run(tmp_path, path="test_ok.py")
    payload = _payload(result)
    assert result.ok
    assert payload["status"] == "passed"
    assert payload["counts"]["passed"] == 1
    assert payload["raw_output_reference"] == "event:test-pass"
    assert "1 passed" not in result.output
    assert "1 passed" in recorded[0][1]


def test_runtime_recorder_persists_redacted_raw_output_and_binds_receipt(tmp_path: Path) -> None:
    store = StateStore(tmp_path)
    goal = store.create_goal(
        "verify",
        metadata={"goal_change_sets": [{"id": "goal-changeset-0001", "changed_files": ["x.py"]}]},
    )
    runtime = AgentRuntime.__new__(AgentRuntime)
    runtime.store = store
    receipt = {"status": "passed", "passed": True, "framework": "pytest"}
    try:
        with tools.workspace_context(tmp_path, goal_id=goal.id, task_id="verify-task"):
            reference = runtime._record_test_run_output(
                receipt,
                "1 passed\nkey sk-abcdefghijklmnopqrst",
            )
        assert reference.startswith("event:")
        event = next(item for item in store.list_events(goal.id) if item.event_type == "test_run.completed")
        assert "1 passed" in event.payload["raw_output"]
        assert "sk-abcdefghijklmnopqrst" not in event.payload["raw_output"]
        saved = store.get_goal(goal.id)
        bound = saved.metadata["goal_change_sets"][-1]["test_run_receipts"][-1]
        assert bound["raw_output_reference"] == reference
    finally:
        store.close()


def test_assertion_failure_returns_failed_node_and_location(tmp_path: Path) -> None:
    (tmp_path / "test_bad.py").write_text(
        "def test_bad():\n    value = 2\n    assert value == 3\n", encoding="utf-8"
    )
    result = _run(tmp_path, path="test_bad.py")
    payload = _payload(result)
    assert not result.ok
    assert payload["status"] == "failed"
    assert payload["passed"] is False
    assert payload["counts"]["failed"] == 1
    assert payload["failed_node_ids"] == ["test_bad.py::test_bad"]
    assert payload["failures"][0]["path"].endswith("test_bad.py")
    assert payload["failures"][0]["line"] == 3
    assert payload["failures"][0]["expected"] is None
    assert payload["failures"][0]["actual"] is None


def test_exception_failure_is_bounded(tmp_path: Path) -> None:
    (tmp_path / "test_boom.py").write_text(
        "def test_boom():\n    raise RuntimeError('boom')\n", encoding="utf-8"
    )
    payload = _payload(_run(tmp_path, path="test_boom.py"))
    assert payload["status"] == "failed"
    assert "RuntimeError" in payload["failures"][0]["message"]
    assert len(payload["failures"][0]["frames"]) <= 4


def test_collection_error_cannot_pass(tmp_path: Path) -> None:
    (tmp_path / "test_collect.py").write_text("import package_that_does_not_exist\n", encoding="utf-8")
    payload = _payload(_run(tmp_path, path="test_collect.py"))
    assert payload["passed"] is False
    assert payload["status"] == "error"
    assert payload["phase"] == "collection"
    assert payload["exit_code"] != 0


def test_setup_error_and_skip_counts(tmp_path: Path) -> None:
    (tmp_path / "test_setup.py").write_text(
        "import pytest\n"
        "@pytest.fixture\n"
        "def broken():\n    raise RuntimeError('setup broke')\n"
        "def test_error(broken):\n    pass\n"
        "@pytest.mark.skip(reason='bounded')\n"
        "def test_skip():\n    pass\n",
        encoding="utf-8",
    )
    payload = _payload(_run(tmp_path, path="test_setup.py"))
    assert payload["passed"] is False
    assert payload["counts"]["error"] == 1
    assert payload["counts"]["skipped"] == 1
    assert payload["phase"] == "setup"


def test_focused_node_id_and_max_failures_are_normalized(tmp_path: Path) -> None:
    (tmp_path / "test_focus.py").write_text(
        "def test_one():\n    assert False\n"
        "def test_two():\n    assert True\n",
        encoding="utf-8",
    )
    payload = _payload(_run(
        tmp_path, path="test_focus.py", node_id="test_two", max_failures=2
    ))
    assert payload["status"] == "passed"
    assert "test_focus.py::test_two" in payload["normalized_command"]
    assert "--maxfail=2" in payload["normalized_command"]


def test_complete_node_id_is_workspace_bound(tmp_path: Path) -> None:
    (tmp_path / "test_focus.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    assert _payload(_run(tmp_path, node_id="test_focus.py::test_ok"))["passed"] is True
    outside = tmp_path.parent / "outside_test.py"
    outside.write_text("def test_no(): pass\n", encoding="utf-8")
    try:
        denied = _run(tmp_path, node_id="../outside_test.py::test_no")
        assert not denied.ok
        assert denied.error_code == "security"
    finally:
        outside.unlink(missing_ok=True)


def test_sensitive_path_is_rejected(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("def test_secret(): pass\n", encoding="utf-8")
    result = _run(tmp_path, path=".env")
    assert not result.ok
    assert result.error_code == "security"


def test_secret_environment_is_scrubbed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GA3BAD_TEST_SECRET", "must-not-leak")
    (tmp_path / "test_env.py").write_text(
        "import os\ndef test_env():\n    assert 'GA3BAD_TEST_SECRET' not in os.environ\n",
        encoding="utf-8",
    )
    assert _payload(_run(tmp_path, path="test_env.py"))["passed"] is True


def test_ansi_and_long_traceback_are_compacted(tmp_path: Path) -> None:
    output = "\x1b[31mFAILED test_x.py::test_x\x1b[0m\n" + "E   boom\n" * 20_000 + "1 failed in 0.1s\n"
    capture = run_bash.CommandCapture("pytest", 1, output, "", 0.1, truncated=True)
    with mock.patch.object(run_bash, "capture_with_timeout", return_value=capture):
        payload = _payload(_run(tmp_path))
    assert payload["status"] == "failed"
    assert payload["truncated"] is True
    assert "\x1b" not in json.dumps(payload)
    assert len(json.dumps(payload)) < 10_000


def test_timeout_cannot_pass(tmp_path: Path) -> None:
    capture = run_bash.CommandCapture("pytest", None, "partial", "", 1.0, timed_out=True)
    with mock.patch.object(run_bash, "capture_with_timeout", return_value=capture):
        payload = _payload(_run(tmp_path, timeout_seconds=1))
    assert payload["status"] == RunStatus.TIMED_OUT.value
    assert payload["timed_out"] is True
    assert payload["passed"] is False


def test_parser_failure_cannot_produce_false_pass(tmp_path: Path) -> None:
    capture = run_bash.CommandCapture("pytest", 0, "unrecognized plugin output", "", 0.1)
    with mock.patch.object(run_bash, "capture_with_timeout", return_value=capture):
        result = _run(tmp_path)
    payload = _payload(result)
    assert not result.ok
    assert payload["status"] == RunStatus.PARSER_ERROR.value
    assert payload["passed"] is False


def test_completion_uses_latest_typed_receipt() -> None:
    failed = {"status": "failed", "passed": False}
    passed = {"status": "passed", "passed": True}
    assert completion_receipt_blockers([failed])
    assert completion_receipt_blockers([failed, passed]) == ()
    change = ChangeSetV1(
        "run", "agent", "task", status=ChangeSetStatus.INTEGRATED,
        metadata={"test_run_receipts": [failed]},
    )
    assert "latest test run receipt is failed" in completion_blockers([change], [])


def test_ultra_tester_consumes_typed_receipt_without_model_restatement() -> None:
    call = ToolCall(id="test-run", name="run_tests", args={"path": "tests"})
    passed = {
        "framework": "pytest", "status": "passed", "passed": True,
        "exit_code": 0, "timed_out": False, "parser_error": None,
        "raw_output_reference": "event:receipt",
    }
    response = _tester_command_receipt(call, json.dumps(passed), node_id="tester")
    assert response is not None
    assert response.payload["passed"] is True
    assert response.payload["evidence"][0]["kind"] == "test_run_receipt"
    failed = {**passed, "status": "parser_error", "passed": False}
    rejected = _tester_command_receipt(call, json.dumps(failed), node_id="tester")
    assert rejected is not None
    assert rejected.payload["passed"] is False


def test_phase_visibility_is_verification_scoped() -> None:
    base = set(tools.names())
    flow = ActionExecutionCoordinatorV1.build({"run", "write"}, require_browser=True)
    flow.listed_files = ("package.json",)
    assert "run_tests" not in flow.permitted_tools(base)
    flow.read_files.add("package.json")
    flow.workspace_mutated = True
    assert "run_tests" in flow.permitted_tools(base)
