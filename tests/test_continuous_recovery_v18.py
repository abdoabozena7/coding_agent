from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from agent.reasoning import (
    ReasoningCycleState,
    RecoveryAttemptOutcome,
)
from agent.store import SCHEMA_VERSION, StateStore, StateStoreError


class ContinuousRecoveryV18Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp.name)
        self.store = StateStore(self.workspace)
        self.session_id = "continuous-v18"
        self.store.save_workflow_session(
            self.session_id,
            goal_id=None,
            session_mode="normal",
            plan_state="none",
            run_state="idle",
            state={},
        )

    def tearDown(self) -> None:
        self.store.close()
        self.temp.cleanup()

    def test_schema_is_v18(self) -> None:
        self.assertEqual(SCHEMA_VERSION, 18)
        self.assertEqual(
            self.store._connection.execute("PRAGMA user_version").fetchone()[0],
            18,
        )

    def test_reasoning_cycle_requires_announce_execute_verify_assess(self) -> None:
        cycle = self.store.create_reasoning_cycle(
            session_id=self.session_id,
            actor_id="coordinator",
            actor_kind="coordinator",
            intent="Inspect the exact saved checkpoint.",
            basis="The checkpoint identifies one unresolved read-only contract.",
            expected_evidence="A stable action receipt.",
            verification_strategy="Compare the receipt to the accepted checkpoint fingerprint.",
        )
        self.store.link_reasoning_cycle(
            cycle.id,
            "action",
            "action-1",
            relation="executed",
        )
        executing = self.store.transition_reasoning_cycle(
            cycle.id,
            ReasoningCycleState.EXECUTING,
            increment_actions=True,
        )
        self.assertEqual(executing.action_count, 1)
        verifying = self.store.transition_reasoning_cycle(
            cycle.id,
            ReasoningCycleState.VERIFYING,
            observed_result="The checkpoint was read without mutation.",
            evidence_refs=("action:action-1",),
        )
        self.assertEqual(verifying.state, ReasoningCycleState.VERIFYING)
        confirmed = self.store.transition_reasoning_cycle(
            cycle.id,
            ReasoningCycleState.CONFIRMED,
            verdict="confirmed",
            next_decision="Continue from this checkpoint.",
        )
        self.assertEqual(confirmed.state, ReasoningCycleState.CONFIRMED)
        self.assertEqual(
            self.store.list_reasoning_cycle_links(cycle.id)[0]["entity_id"],
            "action-1",
        )

    def test_retry_ledger_rejects_an_identical_attempt(self) -> None:
        attempt = self.store.begin_recovery_attempt(
            session_id=self.session_id,
            stage="master_plan",
            checkpoint_fingerprint="checkpoint-a",
            input_fingerprint="input-a",
            model_fingerprint="cloud-a",
            strategy="repair_exact_contract",
            mutation_sequence=7,
        )
        self.store.complete_recovery_attempt(
            attempt.id,
            RecoveryAttemptOutcome.FAILED,
            error="empty typed response",
        )
        with self.assertRaisesRegex(StateStoreError, "duplicate recovery attempt rejected"):
            self.store.begin_recovery_attempt(
                session_id=self.session_id,
                stage="master_plan",
                checkpoint_fingerprint="checkpoint-a",
                input_fingerprint="input-a",
                model_fingerprint="cloud-a",
                strategy="repair_exact_contract",
                mutation_sequence=7,
            )
        changed = self.store.begin_recovery_attempt(
            session_id=self.session_id,
            stage="master_plan",
            checkpoint_fingerprint="checkpoint-a",
            input_fingerprint="input-a",
            model_fingerprint="cloud-b",
            strategy="compatible_cloud_model_failover",
            mutation_sequence=7,
        )
        self.assertEqual(changed.mutation_sequence, 7)

    def test_execution_lease_has_one_owner(self) -> None:
        now = time.time()
        self.assertTrue(self.store.claim_workflow_execution_lease(
            session_id=self.session_id,
            owner_id="owner-a",
            process_id=101,
            host="test-host",
            stage="planning",
            heartbeat_at=now,
            expires_at=now + 60,
        ))
        self.assertFalse(self.store.claim_workflow_execution_lease(
            session_id=self.session_id,
            owner_id="owner-b",
            process_id=202,
            host="test-host",
            stage="planning",
            heartbeat_at=now + 1,
            expires_at=now + 61,
        ))
        lease = self.store.get_workflow_execution_lease(self.session_id)
        self.assertEqual(lease["worker_id"], "owner-a")
        self.assertTrue(self.store.release_workflow_execution_lease(
            session_id=self.session_id,
            owner_id="owner-a",
            stage="closed",
            heartbeat_at=now + 2,
        ))
        self.assertTrue(self.store.claim_workflow_execution_lease(
            session_id=self.session_id,
            owner_id="owner-b",
            process_id=202,
            host="test-host",
            stage="resume",
            heartbeat_at=now + 3,
            expires_at=now + 63,
        ))

    def test_chat_attachment_is_bound_to_selected_model_probe(self) -> None:
        item = self.store.save_chat_attachment(
            attachment_id="image-1",
            session_id=self.session_id,
            filename="reference.png",
            mime_type="image/png",
            byte_size=16,
            sha256="a" * 64,
            storage_path=".coding-agent/chat-attachments/reference.png",
            model_fingerprint="cloud-vision-model",
        )
        self.assertEqual(item["status"], "ready")
        self.store.consume_chat_attachments(self.session_id, (item["id"],))
        consumed = self.store.list_chat_attachments(
            self.session_id,
            status="consumed",
        )
        self.assertEqual(len(consumed), 1)
        self.assertEqual(consumed[0]["model_fingerprint"], "cloud-vision-model")


if __name__ == "__main__":
    unittest.main()
