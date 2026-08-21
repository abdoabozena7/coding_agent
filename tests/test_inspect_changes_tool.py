"""Tests for bounded, ledger-backed inspect_changes attribution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from agent.action_workflow import ActionExecutionCoordinatorV1, ActionWorkflowPhase
from agent.change_inspection import (
    MAX_DIFF_CHARS_PER_PATH,
    ChangeInspectionService,
    REDACTED_PATH,
)
from agent.quality import ChangeSetV1
from agent.events import EventBus
from agent.providers.base import ToolCall
from agent.runtime import AgentRuntime
from agent.source_validation import ValidationReceiptV1, ValidationStatus
from agent.store import StateStore
from agent.testing import ScriptedProvider
from agent.tools import (
    configure_workspace,
    get_spec,
    inspect_changes,
    names,
    register_change_inspection_source,
    run_tool,
    run_tool_detailed,
    shutdown_workspace_resources,
    workspace_context,
)
from agent.ultra import AgentRequest, AgentRole, InnerPhase
from agent.ultra_models import UltraRun
from agent.ultra_session import UltraSession, WorkspaceUltraAgent


class InspectChangesToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp_dir.name).resolve()
        self.store = StateStore(self.workspace)
        self.goal = self.store.create_goal("Inspect attributed changes")
        self.run = self.store.create_ultra_run(UltraRun(self.goal.id, "fake", "model"))
        configure_workspace(self.workspace)
        register_change_inspection_source(
            self.workspace,
            ChangeInspectionService(self.store, self.workspace),
        )

    def tearDown(self) -> None:
        shutdown_workspace_resources(self.workspace)
        self.store.close()
        self.temp_dir.cleanup()

    def _save(
        self,
        *,
        changed_files: tuple[str, ...] = (),
        pre_hashes: dict[str, str | None] | None = None,
        post_hashes: dict[str, str | None] | None = None,
        diff: str = "",
        shell_created_files: tuple[str, ...] = (),
        metadata: dict | None = None,
        responsible: str = "coder:N1",
    ) -> ChangeSetV1:
        item = ChangeSetV1(
            ultra_run_id=self.run.id,
            responsible_agent_id=responsible,
            parent_id="N1",
            changed_files=changed_files,
            pre_hashes=pre_hashes or {},
            post_hashes=post_hashes or {},
            diff=diff,
            shell_created_files=shell_created_files,
            metadata=metadata or {},
        )
        self.store.save_change_set(item)
        return item

    def _inspect(self, args: dict | None = None) -> dict:
        with workspace_context(self.workspace, goal_id=self.goal.id, task_id="T001"):
            output = run_tool("inspect_changes", args or {})
        self.assertFalse(output.startswith("Error:"), output)
        return json.loads(output)

    def test_created_file_and_responsible_agent(self) -> None:
        item = self._save(
            changed_files=("created.py",),
            pre_hashes={"created.py": None},
            post_hashes={"created.py": "post"},
            diff="--- /dev/null\n+++ b/created.py\n@@ -0,0 +1 @@\n+value = 1\n",
        )
        payload = self._inspect({"change_set_id": item.id})
        self.assertEqual(payload["authoritative_source"], "change_set+mutation_ledger")
        self.assertEqual(payload["responsible_agent"], "coder:N1")
        self.assertEqual(payload["changes"][0]["change_type"], "created")
        self.assertEqual(payload["changes"][0]["insertions"], 1)
        self.assertEqual(payload["changes"][0]["deletions"], 0)

    def test_modified_file(self) -> None:
        self._save(
            changed_files=("module.py",),
            pre_hashes={"module.py": "before"},
            post_hashes={"module.py": "after"},
            diff="--- a/module.py\n+++ b/module.py\n@@ -1 +1 @@\n-old = 1\n+new = 2\n",
        )
        change = self._inspect()["changes"][0]
        self.assertEqual(change["change_type"], "modified")
        self.assertEqual((change["insertions"], change["deletions"]), (1, 1))

    def test_deleted_file(self) -> None:
        self._save(
            changed_files=("removed.py",),
            pre_hashes={"removed.py": "before"},
            post_hashes={"removed.py": None},
            diff="--- a/removed.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-old = 1\n",
        )
        change = self._inspect()["changes"][0]
        self.assertEqual(change["change_type"], "deleted")
        self.assertEqual(change["deletions"], 1)

    def test_multi_file_patch(self) -> None:
        self._save(
            changed_files=("a.py", "b.py"),
            pre_hashes={"a.py": "a0", "b.py": None},
            post_hashes={"a.py": "a1", "b.py": "b1"},
            diff=(
                "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-a=0\n+a=1\n"
                "--- /dev/null\n+++ b/b.py\n@@ -0,0 +1 @@\n+b=1\n"
            ),
        )
        payload = self._inspect()
        self.assertEqual(payload["changed_paths"], ["a.py", "b.py"])
        self.assertEqual([item["change_type"] for item in payload["changes"]], ["modified", "created"])

    def test_shell_created_file_attributed_from_ledger(self) -> None:
        item = self._save(
            changed_files=("generated.json",),
            pre_hashes={"generated.json": None},
            post_hashes={"generated.json": "hash"},
            shell_created_files=("generated.json",),
        )
        self.store.record_mutation(
            item.id,
            "run_bash",
            metadata={"changed_files": ["generated.json"]},
        )
        payload = self._inspect()
        self.assertTrue(payload["changes"][0]["shell_created"])
        self.assertEqual(payload["shell_created_files"], ["generated.json"])

    def test_mutation_ledger_can_supply_attributed_path_and_hashes(self) -> None:
        item = self._save()
        self.store.record_mutation(
            item.id,
            "write_file",
            path="ledger.py",
            pre_hash=None,
            post_hash="ledger-hash",
            metadata={"changed_files": ["ledger.py"]},
        )
        change = self._inspect()["changes"][0]
        self.assertEqual(change["path"], "ledger.py")
        self.assertEqual(change["change_type"], "created")
        self.assertEqual(change["post_hash"], "ledger-hash")

    def test_preexisting_unrelated_user_change_is_excluded(self) -> None:
        (self.workspace / "user-change.py").write_text("user = True\n", encoding="utf-8")
        self._save(
            changed_files=("agent-change.py",),
            pre_hashes={"agent-change.py": None},
            post_hashes={"agent-change.py": "hash"},
        )
        rendered = json.dumps(self._inspect())
        self.assertIn("agent-change.py", rendered)
        self.assertNotIn("user-change.py", rendered)

    def test_non_git_workspace(self) -> None:
        self.assertFalse((self.workspace / ".git").exists())
        self._save(changed_files=("plain.py",), post_hashes={"plain.py": "hash"})
        self.assertEqual(self._inspect()["changed_paths"], ["plain.py"])

    def test_normal_goal_changeset_metadata_is_supported(self) -> None:
        self.store.update_goal_metadata(
            self.goal.id,
            goal_change_sets=[
                {
                    "id": "goal-changeset-0001",
                    "responsible_agent": "normal-worker",
                    "changed_files": ["normal.py"],
                    "pre_hashes": {"normal.py": None},
                    "post_hashes": {"normal.py": "hash"},
                    "diff": "--- /dev/null\n+++ b/normal.py\n@@ -0,0 +1 @@\n+normal=True\n",
                    "validation_receipts": [],
                }
            ],
        )
        payload = self._inspect({"change_set_id": "goal-changeset-0001"})
        self.assertEqual(payload["authoritative_source"], "goal_change_set")
        self.assertEqual(payload["responsible_agent"], "normal-worker")
        self.assertEqual(payload["changes"][0]["change_type"], "created")

    def test_agent_runtime_registers_workspace_bound_source(self) -> None:
        inspect_changes.unregister_source(self.workspace)
        self._save(changed_files=("runtime.py",), post_hashes={"runtime.py": "hash"})
        runtime = AgentRuntime(ScriptedProvider(), self.store, self.workspace)
        try:
            payload = self._inspect()
            self.assertEqual(payload["changed_paths"], ["runtime.py"])
        finally:
            runtime.close()

    def test_exact_path_filter(self) -> None:
        self._save(
            changed_files=("a.py", "b.py"),
            post_hashes={"a.py": "a", "b.py": "b"},
        )
        payload = self._inspect({"path": "b.py"})
        self.assertEqual(payload["changed_paths"], ["b.py"])
        self.assertEqual(payload["total_paths"], 1)

    def test_pagination_and_continuation(self) -> None:
        paths = tuple(f"f{index}.py" for index in range(5))
        self._save(changed_files=paths, post_hashes={path: path for path in paths})
        first = self._inspect({"limit": 2})
        self.assertEqual(first["changed_paths"], ["f0.py", "f1.py"])
        self.assertTrue(first["truncated"])
        self.assertEqual(first["next_offset"], 2)
        second = self._inspect({"offset": first["next_offset"], "limit": 2})
        self.assertEqual(second["changed_paths"], ["f2.py", "f3.py"])

    def test_large_diff_is_clipped_with_valid_json_continuation_state(self) -> None:
        added = "".join(f"+line_{index}\n" for index in range(2_000))
        self._save(
            changed_files=("large.py",),
            pre_hashes={"large.py": "before"},
            post_hashes={"large.py": "after"},
            diff=f"--- a/large.py\n+++ b/large.py\n@@ -0,0 +1,2000 @@\n{added}",
        )
        payload = self._inspect()
        self.assertTrue(payload["truncated"])
        self.assertLessEqual(len(payload["changes"][0]["diff"]), MAX_DIFF_CHARS_PER_PATH)

    def test_latest_validation_receipt_is_included(self) -> None:
        failed = ValidationReceiptV1(
            path="checked.py",
            validator="python.ast",
            status=ValidationStatus.FAILED,
            diagnostic_code="python.syntax_error",
        )
        passed = ValidationReceiptV1(
            path="checked.py",
            validator="python.ast",
            status=ValidationStatus.PASSED,
        )
        self._save(
            changed_files=("checked.py",),
            post_hashes={"checked.py": "hash"},
            metadata={"validation_receipts": [failed.to_dict(), passed.to_dict()]},
        )
        validation = self._inspect()["changes"][0]["validation"]
        self.assertEqual(validation["status"], "passed")
        self.assertEqual(validation["validator"], "python.ast")

    def test_sensitive_path_and_content_are_redacted(self) -> None:
        secret = "sk-123456789012345678901234"
        self._save(
            changed_files=(".env", "safe.py"),
            pre_hashes={".env": None, "safe.py": "a"},
            post_hashes={".env": "secret-hash", "safe.py": "b"},
            diff=(
                f"--- /dev/null\n+++ b/.env\n@@ -0,0 +1 @@\n+OPENAI_API_KEY={secret}\n"
                f"--- a/safe.py\n+++ b/safe.py\n@@ -1 +1 @@\n-old=1\n+token='{secret}'\n"
            ),
        )
        payload = self._inspect()
        self.assertEqual(payload["changes"][0]["path"], REDACTED_PATH)
        self.assertIsNone(payload["changes"][0]["diff"])
        rendered = json.dumps(payload)
        self.assertNotIn(secret, rendered)
        self.assertIn("[REDACTED]", rendered)

    def test_sensitive_path_filter_is_denied(self) -> None:
        self._save(changed_files=(".env",), post_hashes={".env": "hash"})
        with workspace_context(self.workspace, goal_id=self.goal.id, task_id="T001"):
            result = run_tool("inspect_changes", {"path": ".env"})
        self.assertTrue(result.startswith("Error:"))
        self.assertIn("sensitive", result)

    def test_unknown_or_cross_goal_changeset_is_rejected(self) -> None:
        with workspace_context(self.workspace, goal_id=self.goal.id, task_id="T001"):
            result = run_tool("inspect_changes", {"change_set_id": "changeset_unknown"})
        self.assertTrue(result.startswith("Error:"))
        self.assertIn("active goal", result)

    def test_empty_changeset_is_valid(self) -> None:
        self._save()
        payload = self._inspect()
        self.assertEqual(payload["changed_paths"], [])
        self.assertEqual(payload["changes"], [])
        self.assertFalse(payload["truncated"])

    def test_schema_registry_risk_and_argument_validation(self) -> None:
        spec = get_spec("inspect_changes")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.category, "read")
        self.assertEqual(spec.risk, "low")
        self.assertFalse(spec.mutates_workspace)
        self.assertFalse(spec.approval_required({}))
        self.assertIn("inspect_changes", names(categories={"read"}))
        self.assertFalse(run_tool_detailed("inspect_changes", {"offset": -1}).ok)
        self.assertFalse(run_tool_detailed("inspect_changes", {"limit": 21}).ok)

    def test_action_workflow_visibility_only_after_mutation(self) -> None:
        flow = ActionExecutionCoordinatorV1.build(("write", "run"))
        base = {"list_files", "read_file", "write_file", "run_bash", "inspect_changes"}
        self.assertEqual(flow.phase, ActionWorkflowPhase.DISCOVER)
        self.assertNotIn("inspect_changes", flow.permitted_tools(base))
        flow.listed_files = ("main.py",)
        flow.read_files.add("main.py")
        flow.observe("write_file", {"path": "main.py"}, "Wrote main.py", ok=True)
        self.assertEqual(flow.phase, ActionWorkflowPhase.START_RUNTIME)
        self.assertIn("inspect_changes", flow.permitted_tools(base))

    def test_ultra_reviewers_can_inspect_but_research_phase_cannot(self) -> None:
        reviewer = WorkspaceUltraAgent(
            None,
            role=AgentRole.CLEAN_CODE_REVIEWER,
            provider_name="fake",
            model="fake",
            executor=lambda _call, _request: "",
            events=EventBus(),
        )
        self.assertIn("inspect_changes", reviewer._allowed_tools())

        session = UltraSession.__new__(UltraSession)
        session.descriptor = type("Descriptor", (), {"provider": "fake", "model": "fake"})()
        session.events = EventBus()
        request = AgentRequest(
            run_id=self.run.id,
            role=AgentRole.RESEARCHER,
            phase=InnerPhase.RESEARCH.value,
            system_prompt="prompt",
            context={},
            task={},
            node_id="N1",
        )
        result = session._execute_tool(
            ToolCall(id="inspect", name="inspect_changes", args={}),
            request,
        )
        self.assertIn("not available during phase research", result)

    def test_inspection_does_not_mutate_workspace(self) -> None:
        (self.workspace / "stable.py").write_text("stable = True\n", encoding="utf-8")
        self._save(
            changed_files=("stable.py",),
            pre_hashes={"stable.py": "before"},
            post_hashes={"stable.py": "after"},
        )

        def fingerprint() -> dict[str, str]:
            return {
                path.relative_to(self.workspace).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in self.workspace.rglob("*")
                if path.is_file() and ".coding-agent" not in path.parts
            }

        before = fingerprint()
        self._inspect()
        after = fingerprint()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
