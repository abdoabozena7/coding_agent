"""Targeted test suite for pure, harness-owned post-mutation source validation."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from agent.events import EventBus
from agent.models import Goal, GoalStatus, Plan, PlanStatus, RoleProfile, Task, TaskStatus
from agent.ultra_models import UltraRun
from agent.providers.base import ToolCall
from agent.quality import ChangeSetStatus, ChangeSetV1, QualityFindingV1, completion_blockers
from agent.runtime import AgentRuntime
from agent.source_validation import (
    REGISTRY,
    ValidationReceiptV1,
    ValidationStatus,
    ValidatorRegistry,
    format_validation_summary,
    latest_receipts_by_path,
    validate_source_file,
    validate_source_paths,
    validation_completion_blockers,
)
from agent.store import StateStore
from agent.testing import ScriptedProvider
from agent.tools import (
    apply_patch,
    configure_workspace,
    edit_file,
    run_tool,
    run_tool_detailed,
    workspace_context,
    write_file,
)
from agent.tools._security import MAX_FILE_BYTES
from agent.ultra import AgentRequest, AgentRole
from agent.ultra_session import UltraSession


class TestPostMutationSourceValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp_dir.name).resolve()
        configure_workspace(self.workspace)

    def tearDown(self) -> None:
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    @staticmethod
    def _grant_write_claim(
        store: StateStore,
        goal_id: str,
        *paths: str,
        task_id: str = "T001",
    ) -> None:
        """Install the same resolved resource lease required by real runtime writes."""
        store.update_goal_metadata(
            goal_id,
            resource_claims=[
                {
                    "supports_tasks": [task_id],
                    "resolved_paths": list(paths),
                    "state": "resolved",
                }
            ],
        )

    @staticmethod
    def _completion_fixture(goal: Goal) -> tuple[Goal, Plan]:
        """Build a completion-ready plan so validation is the only remaining gate."""
        task = Task(
            id="T001",
            title="Task 1",
            status=TaskStatus.OBSOLETE,
            acceptance_criteria=("criterion",),
            verification=("verification",),
        )
        plan = Plan(
            id="p1",
            goal_id=goal.id,
            revision=1,
            status=PlanStatus.ACCEPTED,
            tasks=(task,),
            summary="plan",
        )
        return replace(goal, active_plan_revision=plan.revision), plan

    def test_01_valid_python_through_write_file(self) -> None:
        with workspace_context(self.workspace):
            res = run_tool_detailed("write_file", {"path": "src/module.py", "content": "def hello():\n    return 'world'\n"})
            self.assertTrue(res.ok)
            self.assertIn("validation_receipts", res.data)
            receipts = res.data["validation_receipts"]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["path"], "src/module.py")
            self.assertEqual(receipts[0]["validator"], "python.ast")
            self.assertEqual(receipts[0]["status"], "passed")
            self.assertIn("Validation: passed — src/module.py", res.output)

    def test_02_invalid_python_through_write_file(self) -> None:
        with workspace_context(self.workspace):
            res = run_tool_detailed("write_file", {"path": "src/invalid.py", "content": "def broken(\n"})
            self.assertTrue(res.ok)  # Mutation succeeds without rollback
            self.assertTrue((self.workspace / "src/invalid.py").exists())
            receipts = res.data["validation_receipts"]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["status"], "failed")
            self.assertEqual(receipts[0]["diagnostic_code"], "python.syntax_error")
            self.assertIsNotNone(receipts[0]["line"])
            self.assertLessEqual(len(receipts[0]["message"]), 500)
            self.assertIn("Validation: failed — src/invalid.py", res.output)

    def test_03_valid_python_through_edit_file(self) -> None:
        with workspace_context(self.workspace):
            run_tool("write_file", {"path": "main.py", "content": "x = 1\n"})
            res = run_tool_detailed("edit_file", {"path": "main.py", "old_str": "x = 1\n", "new_str": "x = 2\n"})
            self.assertTrue(res.ok)
            receipts = res.data["validation_receipts"]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["status"], "passed")

    def test_04_invalid_python_through_edit_file(self) -> None:
        with workspace_context(self.workspace):
            run_tool("write_file", {"path": "main.py", "content": "x = 1\n"})
            res = run_tool_detailed("edit_file", {"path": "main.py", "old_str": "x = 1\n", "new_str": "x = (\n"})
            self.assertTrue(res.ok)
            receipts = res.data["validation_receipts"]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["status"], "failed")
            self.assertEqual(receipts[0]["diagnostic_code"], "python.syntax_error")

    def test_05_multi_file_apply_patch(self) -> None:
        with workspace_context(self.workspace):
            run_tool("write_file", {"path": "file1.py", "content": "a = 1\n"})
            run_tool("write_file", {"path": "file2.py", "content": "b = 2\n"})
            patch = (
                "--- a/file1.py\n+++ b/file1.py\n@@ -1,1 +1,1 @@\n-a = 1\n+a = 10\n"
                "--- a/file2.py\n+++ b/file2.py\n@@ -1,1 +1,1 @@\n-b = 2\n+b = (\n"
            )
            res = run_tool_detailed("apply_patch", {"patch": patch})
            self.assertTrue(res.ok)
            receipts = res.data["validation_receipts"]
            self.assertEqual(len(receipts), 2)
            self.assertEqual(receipts[0]["path"], "file1.py")
            self.assertEqual(receipts[0]["status"], "passed")
            self.assertEqual(receipts[1]["path"], "file2.py")
            self.assertEqual(receipts[1]["status"], "failed")

    def test_06_valid_json(self) -> None:
        with workspace_context(self.workspace):
            res = run_tool_detailed("write_file", {"path": "config.json", "content": '{"key": "value", "num": 123}'})
            self.assertTrue(res.ok)
            receipts = res.data["validation_receipts"]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["validator"], "json")
            self.assertEqual(receipts[0]["status"], "passed")

    def test_07_invalid_json(self) -> None:
        with workspace_context(self.workspace):
            res = run_tool_detailed("write_file", {"path": "config.json", "content": '{"key": "value", trailing}'})
            self.assertTrue(res.ok)
            receipts = res.data["validation_receipts"]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["status"], "failed")
            self.assertEqual(receipts[0]["diagnostic_code"], "json.decode_error")

    def test_08_valid_toml(self) -> None:
        with workspace_context(self.workspace):
            res = run_tool_detailed("write_file", {"path": "pyproject.toml", "content": '[tool.agent]\nname = "test"\n'})
            self.assertTrue(res.ok)
            receipts = res.data["validation_receipts"]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["validator"], "toml")
            self.assertEqual(receipts[0]["status"], "passed")

    def test_09_invalid_toml(self) -> None:
        with workspace_context(self.workspace):
            res = run_tool_detailed("write_file", {"path": "pyproject.toml", "content": '[tool.agent\nname = unclosed\n'})
            self.assertTrue(res.ok)
            receipts = res.data["validation_receipts"]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["status"], "failed")
            self.assertEqual(receipts[0]["diagnostic_code"], "toml.decode_error")

    def test_10_unsupported_extension_returns_unsupported(self) -> None:
        with workspace_context(self.workspace):
            res = run_tool_detailed("write_file", {"path": "notes.txt", "content": "Just a text file"})
            self.assertTrue(res.ok)
            receipts = res.data["validation_receipts"]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["status"], "unsupported")
            self.assertEqual(receipts[0]["validator"], "unsupported")

    def test_11_exact_python_diagnostic_line_and_column(self) -> None:
        (self.workspace / "err.py").write_text("x = 1\ndef (\n", encoding="utf-8")
        receipt = validate_source_file(self.workspace, "err.py")
        self.assertIsNotNone(receipt)
        self.assertEqual(receipt.status, ValidationStatus.FAILED)
        self.assertEqual(receipt.line, 2)
        self.assertIsNotNone(receipt.column)

    def test_12_exact_json_diagnostic_line_and_column(self) -> None:
        (self.workspace / "err.json").write_text('{\n  "a": 1,\n  "b": \n}', encoding="utf-8")
        receipt = validate_source_file(self.workspace, "err.json")
        self.assertIsNotNone(receipt)
        self.assertEqual(receipt.status, ValidationStatus.FAILED)
        self.assertEqual(receipt.line, 4)
        self.assertIsNotNone(receipt.column)

    def test_13_exact_toml_diagnostic_location(self) -> None:
        (self.workspace / "err.toml").write_text('a = 1\n[invalid\n', encoding="utf-8")
        receipt = validate_source_file(self.workspace, "err.toml")
        self.assertIsNotNone(receipt)
        self.assertEqual(receipt.status, ValidationStatus.FAILED)
        self.assertIsNotNone(receipt.line)

    def test_14_missing_or_deleted_file_returns_none(self) -> None:
        receipt = validate_source_file(self.workspace, "nonexistent.py")
        self.assertIsNone(receipt)

    def test_15_simulated_validator_crash_returns_unavailable(self) -> None:
        registry = ValidatorRegistry()

        def crashing_validator(src: str, path: str, h: str | None, a: str | None) -> ValidationReceiptV1:
            raise RuntimeError("Parser engine failure")

        registry.register(".py", crashing_validator)
        (self.workspace / "crash.py").write_text("print(1)\n", encoding="utf-8")
        receipt = validate_source_file(self.workspace, "crash.py", registry=registry)
        self.assertIsNotNone(receipt)
        self.assertEqual(receipt.status, ValidationStatus.UNAVAILABLE)
        self.assertEqual(receipt.diagnostic_code, "validator.unavailable")

    def test_16_unavailable_status_blocks_completion(self) -> None:
        receipt = ValidationReceiptV1(
            path="crash.py",
            validator="python.ast",
            status=ValidationStatus.UNAVAILABLE,
            diagnostic_code="validator.unavailable",
            message="Internal crash",
        )
        (self.workspace / "crash.py").write_text("print(1)\n", encoding="utf-8")
        blockers = validation_completion_blockers([receipt], workspace=self.workspace)
        self.assertEqual(len(blockers), 1)
        self.assertIn("unavailable", blockers[0])

    def test_17_worker_visible_tool_result_summary(self) -> None:
        with workspace_context(self.workspace):
            out = run_tool("write_file", {"path": "bad.py", "content": "class (\n"})
            self.assertIn("Wrote", out)
            self.assertIn("Validation: failed — bad.py", out)
            self.assertIn("python.syntax_error", out)

    def test_18_tool_execution_result_data_contains_serialized_receipts(self) -> None:
        with workspace_context(self.workspace):
            res = run_tool_detailed("write_file", {"path": "good.py", "content": "x = 10\n"})
            self.assertIn("validation_receipts", res.data)
            self.assertIsInstance(res.data["validation_receipts"], list)
            self.assertEqual(res.data["validation_receipts"][0]["path"], "good.py")

    def test_19_real_normal_changeset_and_trace_persistence(self) -> None:
        store = StateStore(self.workspace)
        events = EventBus()
        captured_events: list[dict] = []
        events.subscribe(lambda ev: captured_events.append(ev.to_dict()))
        try:
            runtime = AgentRuntime(ScriptedProvider(), store, self.workspace, events=events)
            goal = store.create_goal("Real normal mutation task")
            self._grant_write_claim(store, goal.id, "created.py")
            call = ToolCall(id="c1", name="write_file", args={"path": "created.py", "content": "def ok():\n    return True\n"})
            # Execute real workspace tool through normal AgentRuntime
            runtime._execute_workspace_tool(goal, call, task_id="T001", actor="worker")
            updated_goal = store.get_goal(goal.id)
            change_sets = updated_goal.metadata.get("goal_change_sets", ())
            self.assertEqual(len(change_sets), 1)
            self.assertIn("validation_receipts", change_sets[0])
            receipts = change_sets[0]["validation_receipts"]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["path"], "created.py")
            self.assertEqual(receipts[0]["status"], "passed")
            self.assertTrue(receipts[0]["action_id"])
            # Verify actual runtime-emitted event
            val_events = [e for e in captured_events if e.get("kind") == "source_validation.completed"]
            self.assertEqual(len(val_events), 1)
            self.assertEqual(val_events[0]["payload"]["receipts"][0]["path"], "created.py")
        finally:
            store.close()

    def test_20_receipt_stored_in_ultra_changeset_v1(self) -> None:
        receipt = ValidationReceiptV1(path="ultra_file.py", validator="python.ast", status=ValidationStatus.PASSED)
        cs = ChangeSetV1(
            ultra_run_id="run_1",
            responsible_agent_id="agent_1",
            parent_id="node_1",
            changed_files=("ultra_file.py",),
            metadata={"validation_receipts": [receipt.to_dict()]},
        )
        self.assertEqual(len(cs.metadata["validation_receipts"]), 1)
        self.assertEqual(cs.metadata["validation_receipts"][0]["path"], "ultra_file.py")

    def test_21_receipt_recorded_in_mutation_ledger_metadata(self) -> None:
        store = StateStore(self.workspace)
        try:
            goal = store.create_goal("Ultra ledger test")
            ultra_run = store.create_ultra_run(UltraRun(goal.id, "fake", "model"))
            cs = ChangeSetV1(
                ultra_run_id=ultra_run.id,
                responsible_agent_id="agent_1",
                parent_id="node_1",
            )
            store.save_change_set(cs)
            receipt = ValidationReceiptV1(path="mutated.py", validator="python.ast", status=ValidationStatus.PASSED)
            store.record_mutation(
                cs.id,
                "write_file",
                path="mutated.py",
                metadata={"validation_receipts": [receipt.to_dict()]},
            )
            mutations = store.list_mutations(cs.id)
            self.assertEqual(len(mutations), 1)
            self.assertEqual(mutations[0]["metadata"]["validation_receipts"][0]["path"], "mutated.py")
        finally:
            store.close()

    def test_22_real_ultra_tool_mutation_stores_receipt_in_changeset_and_ledger(self) -> None:
        store = StateStore(self.workspace)
        events = EventBus()
        try:
            goal = store.create_goal("Ultra tool execution")
            ultra_run = store.create_ultra_run(UltraRun(goal.id, "fake", "model"))
            session = UltraSession.__new__(UltraSession)
            session.workspace = self.workspace
            session.store = store
            session.events = events
            session.goal_id = goal.id
            session.adapter = MagicMock()
            session.adapter.run_id = ultra_run.id
            session.adapter.master_task_for_node.return_value = None
            session.adapter.lease_hash.return_value = (False, None)
            session.descriptor = MagicMock(provider="fake", model="fake")
            session.permission_adapter = MagicMock(requires_approval=lambda req: False)
            session.approval = lambda *_args: True
            session.version_control = None
            session._node = MagicMock(
                return_value=MagicMock(
                    write_paths=("ultra_lib.py",),
                    pre_write_hashes={},
                )
            )

            req = AgentRequest(
                run_id=ultra_run.id,
                role=AgentRole.CODER,
                phase="wave_1",
                system_prompt="prompt",
                context={},
                task={"write_paths": ["ultra_lib.py"]},
                node_id="N1",
            )
            call = ToolCall(id="c1", name="write_file", args={"path": "ultra_lib.py", "content": "def ultra_fn(): pass\n"})
            res = session._execute_tool(call, req)
            self.assertIn("Wrote", res)
            change_sets = store.list_change_sets(ultra_run.id)
            self.assertEqual(len(change_sets), 1)
            self.assertIn("validation_receipts", change_sets[0].metadata)
            self.assertEqual(change_sets[0].metadata["validation_receipts"][0]["path"], "ultra_lib.py")
            self.assertTrue(change_sets[0].metadata["validation_receipts"][0]["action_id"])
            mutations = store.list_mutations(change_sets[0].id)
            self.assertEqual(len(mutations), 1)
            self.assertEqual(mutations[0]["metadata"]["validation_receipts"][0]["path"], "ultra_lib.py")
        finally:
            store.close()

    def test_23_real_normal_completion_blocked_on_invalid_source(self) -> None:
        store = StateStore(self.workspace)
        events = EventBus()
        try:
            runtime = AgentRuntime(ScriptedProvider(), store, self.workspace, events=events)
            goal = store.create_goal("Normal completion gate")
            self._grant_write_claim(store, goal.id, "syntax_err.py")
            # Write invalid code through runtime tool execution
            call = ToolCall(id="c1", name="write_file", args={"path": "syntax_err.py", "content": "def invalid(\n"})
            runtime._execute_workspace_tool(goal, call, task_id="T001", actor="worker")
            fresh_goal, plan = self._completion_fixture(store.get_goal(goal.id))
            reason = runtime._completion_precheck(fresh_goal, plan)
            self.assertIsNotNone(reason)
            self.assertIn("source validation failed for syntax_err.py", reason.lower())
        finally:
            store.close()

    def test_24_real_ultra_completion_blocked_on_invalid_source(self) -> None:
        store = StateStore(self.workspace)
        events = EventBus()
        try:
            goal = store.create_goal("Ultra completion gate")
            ultra_run = store.create_ultra_run(UltraRun(goal.id, "fake", "model"))
            store.transition_goal(
                goal.id,
                GoalStatus.AWAITING_PLAN_APPROVAL,
                reason="Prepare Ultra run",
            )
            store.transition_goal(goal.id, GoalStatus.RUNNING, reason="Start")
            session = UltraSession.__new__(UltraSession)
            session.workspace = self.workspace
            session.store = store
            session.events = events
            session.goal_id = goal.id
            session.adapter = MagicMock()
            session.adapter.run_id = ultra_run.id
            session.adapter.master_task_for_node.return_value = None
            session.adapter.lease_hash.return_value = (False, None)
            session.adapter.reconcile_verified_change_sets.side_effect = (
                lambda run_id: store.list_change_sets(run_id)
            )
            session.descriptor = MagicMock(provider="fake", model="fake")
            session.permission_adapter = MagicMock(requires_approval=lambda req: False)
            session.approval = lambda *_args: True
            session.version_control = None
            session._node = MagicMock(
                return_value=MagicMock(
                    write_paths=("bad_module.py",),
                    pre_write_hashes={},
                )
            )

            # Perform invalid mutation through session
            req = AgentRequest(
                run_id=ultra_run.id,
                role=AgentRole.CODER,
                phase="wave_1",
                system_prompt="prompt",
                context={},
                task={"write_paths": ["bad_module.py"]},
                node_id="N1",
            )
            call = ToolCall(id="c1", name="write_file", args={"path": "bad_module.py", "content": "def bad(\n"})
            session._execute_tool(call, req)
            # Finalize a successful orchestrator run result
            fake_result = MagicMock()
            fake_result.successful = True
            session._finalize_result(fake_result)
            updated_goal = store.get_goal(goal.id)
            self.assertEqual(updated_goal.status, GoalStatus.BLOCKED)
            status_reasons = [
                str(event.payload.get("reason") or "").lower()
                for event in store.list_recent_events(goal.id, limit=50)
                if event.event_type == "goal.status_changed"
            ]
            self.assertTrue(
                any("source validation failed for bad_module.py" in reason for reason in status_reasons)
            )
        finally:
            store.close()

    def test_25_repair_supersedes_failure_in_real_completion(self) -> None:
        store = StateStore(self.workspace)
        events = EventBus()
        try:
            runtime = AgentRuntime(ScriptedProvider(), store, self.workspace, events=events)
            goal = store.create_goal("Repair supersession task")
            self._grant_write_claim(store, goal.id, "repair.py")
            # 1. Broken mutation
            call1 = ToolCall(id="c1", name="write_file", args={"path": "repair.py", "content": "def broken(\n"})
            runtime._execute_workspace_tool(goal, call1, task_id="T001", actor="worker")
            g1, plan = self._completion_fixture(store.get_goal(goal.id))
            self.assertIn("source validation failed", (runtime._completion_precheck(g1, plan) or "").lower())

            # 2. Repair mutation
            call2 = ToolCall(id="c2", name="write_file", args={"path": "repair.py", "content": "def broken():\n    return True\n"})
            runtime._execute_workspace_tool(goal, call2, task_id="T001", actor="worker")
            g2, plan = self._completion_fixture(store.get_goal(goal.id))
            # The failure is now superseded and does NOT block completion
            reason = runtime._completion_precheck(g2, plan)
            if reason:
                self.assertNotIn("source validation failed", reason.lower())
        finally:
            store.close()

    def test_26_completion_succeeds_when_validation_passes(self) -> None:
        receipt = ValidationReceiptV1(path="code.py", validator="python.ast", status=ValidationStatus.PASSED)
        cs = ChangeSetV1(
            ultra_run_id="run_1",
            responsible_agent_id="agent_1",
            parent_id="node_1",
            status=ChangeSetStatus.INTEGRATED,
            metadata={"validation_receipts": [receipt.to_dict()]},
        )
        blockers = completion_blockers([cs], [])
        self.assertEqual(blockers, ())

    def test_27_deleted_invalid_file_no_longer_blocks_completion(self) -> None:
        receipt = ValidationReceiptV1(path="deleted.py", validator="python.ast", status=ValidationStatus.FAILED)
        # deleted.py is not created on disk in workspace
        blockers = validation_completion_blockers([receipt], workspace=self.workspace)
        self.assertEqual(blockers, ())

    def test_28_multi_file_results_deterministic_and_deduplicated(self) -> None:
        with workspace_context(self.workspace):
            run_tool("write_file", {"path": "a.py", "content": "a = 1\n"})
            run_tool("write_file", {"path": "b.py", "content": "b = 2\n"})
        receipts1 = validate_source_paths(self.workspace, ["./a.py", "b.py", "a.py"])
        receipts2 = validate_source_paths(self.workspace, ["a.py", "b.py"])
        self.assertEqual([r.path for r in receipts1], ["a.py", "b.py"])
        self.assertEqual([r.path for r in receipts2], ["a.py", "b.py"])

    def test_29_counting_validator_validates_path_exactly_once(self) -> None:
        call_count = {"count": 0}
        orig_validator = REGISTRY.get(".py")
        assert orig_validator is not None

        def counting_validator(src: str, path: str, h: str | None, a: str | None) -> ValidationReceiptV1:
            call_count["count"] += 1
            return orig_validator(src, path, h, a)

        REGISTRY.register(".py", counting_validator)
        try:
            store = StateStore(self.workspace)
            try:
                runtime = AgentRuntime(ScriptedProvider(), store, self.workspace)
                goal = store.create_goal("Counting test")
                self._grant_write_claim(store, goal.id, "single.py")
                call = ToolCall(id="c1", name="write_file", args={"path": "single.py", "content": "x = 1\n"})
                runtime._execute_workspace_tool(goal, call, task_id="T001", actor="worker")
                # Exactly 1 validation parse across tool execution and runtime layers
                self.assertEqual(call_count["count"], 1)
            finally:
                store.close()
        finally:
            REGISTRY.register(".py", orig_validator)

    def test_30_existing_atomic_write_behavior_intact(self) -> None:
        with workspace_context(self.workspace):
            res = run_tool_detailed("write_file", {"path": "atomic.py", "content": "val = 100\n"})
            self.assertTrue(res.ok)
            self.assertEqual((self.workspace / "atomic.py").read_text(encoding="utf-8"), "val = 100\n")

    def test_31_existing_workspace_boundary_protections_intact(self) -> None:
        with workspace_context(self.workspace):
            res = run_tool_detailed("write_file", {"path": "../outside.py", "content": "x = 1\n"})
            self.assertFalse(res.ok)
            self.assertIn("Error:", res.output)

    def test_32_validation_does_not_execute_project_code(self) -> None:
        # If imported or executed, sys.exit(42) or division by zero would terminate process / raise exception
        malicious_content = "import sys\nsys.exit(42)\n1/0\n"
        with workspace_context(self.workspace):
            res = run_tool_detailed("write_file", {"path": "payload.py", "content": malicious_content})
            self.assertTrue(res.ok)
            receipts = res.data["validation_receipts"]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["status"], "passed")

    def test_33_sensitive_file_denial_without_exposing_contents(self) -> None:
        # A sensitive file path should produce unavailable receipt under security policy
        receipt = validate_source_file(self.workspace, "credentials.json")
        # credentials.json doesn't exist yet, so returns None
        self.assertIsNone(receipt)
        (self.workspace / "credentials.json").write_bytes(b'{"api_key": "secret"}')
        receipt = validate_source_file(self.workspace, "credentials.json")
        self.assertIsNotNone(receipt)
        self.assertEqual(receipt.status, ValidationStatus.UNAVAILABLE)
        self.assertEqual(receipt.diagnostic_code, "security.sensitive_path")
        self.assertNotIn("secret", str(receipt.message))

    def test_34_oversized_file_returns_unavailable_without_crash(self) -> None:
        (self.workspace / "huge.py").write_bytes(b"x = 1\n" + b"#" * (MAX_FILE_BYTES + 10))
        receipt = validate_source_file(self.workspace, "huge.py")
        self.assertIsNotNone(receipt)
        self.assertEqual(receipt.status, ValidationStatus.UNAVAILABLE)
        self.assertEqual(receipt.diagnostic_code, "file_too_large")
