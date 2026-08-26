"""Harness-owned reasoning scaffolds for weak local models.

The harness never asks for or stores hidden chain-of-thought.  This module
provides a small, auditable frame that tells agents which external reasoning
artifacts must be summarized: assumptions, alternatives, verification, risks,
and short debate-style objections.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _bounded_text(value: Any, *, field_name: str, maximum: int = 4_000) -> str:
    text = " ".join(str(value or "").split()).strip()
    if not text:
        raise ValueError(f"{field_name} must not be empty")
    if len(text) > maximum:
        raise ValueError(f"{field_name} exceeds {maximum} characters")
    return text


class ReasoningCycleState(str, Enum):
    ANNOUNCED = "announced"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    CONFIRMED = "confirmed"
    PARTIAL = "partial"
    FAILED = "failed"
    SUPERSEDED = "superseded"


TERMINAL_REASONING_CYCLE_STATES = frozenset({
    ReasoningCycleState.CONFIRMED,
    ReasoningCycleState.PARTIAL,
    ReasoningCycleState.FAILED,
    ReasoningCycleState.SUPERSEDED,
})


@dataclass(frozen=True, slots=True)
class ReasoningCycleV1:
    """One public decision/action/evidence cycle, never hidden chain-of-thought."""

    id: str
    session_id: str
    actor_id: str
    intent: str
    basis: str
    expected_evidence: str
    verification_strategy: str
    goal_id: str | None = None
    plan_revision: int | None = None
    task_id: str | None = None
    parent_cycle_id: str | None = None
    actor_kind: str = "coordinator"
    execution_mode: str = "direct"
    target: str = ""
    state: ReasoningCycleState = ReasoningCycleState.ANNOUNCED
    action_count: int = 0
    observed_result: str = ""
    evidence_refs: tuple[str, ...] = ()
    verdict: str = ""
    next_decision: str = ""
    created_at: datetime = field(default_factory=_utc_now)
    updated_at: datetime = field(default_factory=_utc_now)
    completed_at: datetime | None = None
    version: int = 1

    def __post_init__(self) -> None:
        if not self.id or not self.session_id or not self.actor_id:
            raise ValueError("reasoning cycle requires id, session id, and actor id")
        object.__setattr__(self, "intent", _bounded_text(self.intent, field_name="intent", maximum=1_000))
        object.__setattr__(self, "basis", _bounded_text(self.basis, field_name="basis", maximum=2_000))
        object.__setattr__(
            self,
            "expected_evidence",
            _bounded_text(self.expected_evidence, field_name="expected_evidence", maximum=2_000),
        )
        object.__setattr__(
            self,
            "verification_strategy",
            _bounded_text(self.verification_strategy, field_name="verification_strategy", maximum=2_000),
        )
        object.__setattr__(self, "state", ReasoningCycleState(self.state))
        object.__setattr__(self, "evidence_refs", tuple(dict.fromkeys(
            str(item).strip() for item in self.evidence_refs if str(item).strip()
        )))
        if self.execution_mode not in {"direct", "delegate", "review"}:
            raise ValueError("execution_mode must be direct, delegate, or review")
        if self.action_count < 0 or self.action_count > 3:
            raise ValueError("a logical reasoning cycle supports at most three actions")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "id": self.id,
            "session_id": self.session_id,
            "goal_id": self.goal_id,
            "plan_revision": self.plan_revision,
            "task_id": self.task_id,
            "parent_cycle_id": self.parent_cycle_id,
            "actor_kind": self.actor_kind,
            "actor_id": self.actor_id,
            "intent": self.intent,
            "basis": self.basis,
            "expected_evidence": self.expected_evidence,
            "verification_strategy": self.verification_strategy,
            "execution_mode": self.execution_mode,
            "target": self.target,
            "state": self.state.value,
            "action_count": self.action_count,
            "observed_result": self.observed_result,
            "evidence_refs": list(self.evidence_refs),
            "verdict": self.verdict,
            "next_decision": self.next_decision,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


class RecoveryAttemptOutcome(str, Enum):
    RUNNING = "running"
    RECOVERED = "recovered"
    FAILED = "failed"
    WAITING_FOR_CHANGE = "waiting_for_change"


@dataclass(frozen=True, slots=True)
class RecoveryAttemptV1:
    """A deduplicated recovery strategy bound to one durable checkpoint."""

    id: str
    session_id: str
    stage: str
    checkpoint_fingerprint: str
    input_fingerprint: str
    model_fingerprint: str
    strategy: str
    strategy_fingerprint: str
    goal_id: str | None = None
    source_run_id: str = ""
    output_fingerprint: str = ""
    mutation_sequence: int = 0
    outcome: RecoveryAttemptOutcome = RecoveryAttemptOutcome.RUNNING
    error: str = ""
    retry_not_before: float | None = None
    external_state_fingerprint: str = ""
    created_at: datetime = field(default_factory=_utc_now)
    completed_at: datetime | None = None
    version: int = 1

    def __post_init__(self) -> None:
        if not self.id or not self.session_id:
            raise ValueError("recovery attempt requires id and session id")
        object.__setattr__(self, "stage", _bounded_text(self.stage, field_name="stage", maximum=200))
        object.__setattr__(self, "strategy", _bounded_text(self.strategy, field_name="strategy", maximum=500))
        object.__setattr__(self, "outcome", RecoveryAttemptOutcome(self.outcome))
        if self.mutation_sequence < 0:
            raise ValueError("mutation_sequence must be non-negative")

    @staticmethod
    def fingerprint_for(
        *,
        checkpoint_fingerprint: str,
        input_fingerprint: str,
        model_fingerprint: str,
        strategy: str,
        external_state_fingerprint: str = "",
    ) -> str:
        payload = {
            "checkpoint": str(checkpoint_fingerprint),
            "input": str(input_fingerprint),
            "model": str(model_fingerprint),
            "strategy": str(strategy),
            "external_state": str(external_state_fingerprint),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "id": self.id,
            "session_id": self.session_id,
            "goal_id": self.goal_id,
            "stage": self.stage,
            "checkpoint_fingerprint": self.checkpoint_fingerprint,
            "input_fingerprint": self.input_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "model_fingerprint": self.model_fingerprint,
            "strategy": self.strategy,
            "strategy_fingerprint": self.strategy_fingerprint,
            "source_run_id": self.source_run_id,
            "mutation_sequence": self.mutation_sequence,
            "outcome": self.outcome.value,
            "error": self.error,
            "retry_not_before": self.retry_not_before,
            "external_state_fingerprint": self.external_state_fingerprint,
            "created_at": self.created_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


@dataclass(frozen=True, slots=True)
class HypothesisV1:
    claim: str
    evidence: tuple[str, ...]
    falsification_checks: tuple[str, ...]
    confidence: float = 0.5
    version: int = 1


@dataclass(frozen=True, slots=True)
class ArchitectureCandidateV1:
    index: int
    summary: str
    architecture: Mapping[str, Any]
    strengths: tuple[str, ...] = ()
    risks: tuple[str, ...] = ()
    version: int = 1


@dataclass(frozen=True, slots=True)
class DecisionRecordV1:
    decision: str
    selected_candidate: int
    evidence: tuple[str, ...]
    rejected_alternatives: tuple[str, ...]
    confidence: float
    version: int = 1


@dataclass(frozen=True, slots=True)
class CriticVerdictV1:
    candidate_index: int
    verdict: str
    issues: tuple[str, ...]
    evidence: tuple[str, ...]
    score: float
    version: int = 1


@dataclass(frozen=True, slots=True)
class ReasoningScaffoldV1:
    role: str
    phase: str
    mode: str
    required_summary_fields: tuple[str, ...]
    debate_prompts: tuple[str, ...]
    verification_bias: str
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "role": self.role,
            "phase": self.phase,
            "mode": self.mode,
            "required_summary_fields": list(self.required_summary_fields),
            "debate_prompts": list(self.debate_prompts),
            "verification_bias": self.verification_bias,
            "privacy_rule": "Do not reveal hidden chain-of-thought; return concise decisions and evidence only.",
        }


@dataclass(frozen=True, slots=True)
class ReasoningDebateProtocolV1:
    role: str
    phase: str
    required: bool
    required_fields: tuple[str, ...]
    critic_questions: tuple[str, ...]
    minimum_evidence_items: int = 1
    graph_required: bool = True
    minimum_reasoning_nodes: int = 2
    minimum_reasoning_edges: int = 1
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "role": self.role,
            "phase": self.phase,
            "required": self.required,
            "required_fields": list(self.required_fields),
            "critic_questions": list(self.critic_questions),
            "minimum_evidence_items": self.minimum_evidence_items,
            "external_reasoning_graph": {
                "required": self.graph_required,
                "output_key": "reasoning_graph",
                "minimum_nodes": self.minimum_reasoning_nodes,
                "minimum_edges": self.minimum_reasoning_edges,
                "node_contract": {
                    "id": "stable short id",
                    "type": "assumption|option|decision|risk|verification",
                    "summary": "short external conclusion, not hidden chain-of-thought",
                    "status": "chosen|rejected|open|verified",
                    "evidence_refs": ["tool/test/hash/browser evidence ids when available"],
                },
                "edge_contract": {
                    "from": "source node id",
                    "to": "target node id",
                    "relation": "supports|depends_on|contradicts|verifies|rejects",
                },
            },
            "output_key": "reasoning_artifact",
            "privacy_rule": (
                "Return short external conclusions only. Do not expose hidden chain-of-thought, "
                "private scratchpad, token-by-token reasoning, or internal deliberation."
            ),
        }


@dataclass(frozen=True, slots=True)
class ReasoningArtifactEvaluationV1:
    passed: bool
    score: float
    missing_fields: tuple[str, ...] = ()
    weak_fields: tuple[str, ...] = ()
    evidence_items: int = 0
    notes: tuple[str, ...] = field(default_factory=tuple)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "passed": self.passed,
            "score": self.score,
            "missing_fields": list(self.missing_fields),
            "weak_fields": list(self.weak_fields),
            "evidence_items": self.evidence_items,
            "notes": list(self.notes),
        }


def reasoning_scaffold_for(role: str, phase: str, task: Mapping[str, Any]) -> ReasoningScaffoldV1:
    contract = task.get("contract", {}) if isinstance(task, Mapping) else {}
    objective = str(contract.get("objective") or task.get("prompt") or "").strip()
    base_fields = (
        "assumptions_checked",
        "candidate_approaches_considered",
        "chosen_approach_and_reason",
        "verification_plan",
        "remaining_risks",
    )
    debate_prompts = (
        "What would make this output fail the explicit contract?",
        "What is the simplest alternative that satisfies the same contract?",
        "What evidence would disprove the current success claim?",
    )
    if role in {"tester", "reviewer", "goal_checker", "quality_triager"}:
        debate_prompts = (
            "What concrete evidence supports passing this gate?",
            "What failure would a weak model be likely to miss?",
            "Which claim is not executable, observable, or hash-bound yet?",
        )
    if role in {"coder", "integrator"}:
        debate_prompts = (
            "Which existing file or interface can be reused before inventing new structure?",
            "What minimal mutation proves progress without broad collateral change?",
            "What verification should run immediately after this mutation?",
        )
    return ReasoningScaffoldV1(
        role=role,
        phase=phase,
        mode="external_structured_summary",
        required_summary_fields=base_fields + (("objective",) if objective else ()),
        debate_prompts=debate_prompts,
        verification_bias="prefer executable/browser/static evidence over prose confidence",
    )


def reasoning_debate_protocol_for(role: str, phase: str, task: Mapping[str, Any]) -> ReasoningDebateProtocolV1:
    del task
    critical_roles = {
        "architect",
        "planner",
        "coder",
        "integrator",
        "reviewer",
        "tester",
        "goal_checker",
        "clean_code_reviewer",
        "security_reviewer",
        "test_quality_reviewer",
        "quality_triager",
    }
    critical_phases = {
        "architecture",
        "master_plan",
        "implement",
        "fix",
        "review",
        "test",
        "integrate",
        "global_integration",
        "global_review",
        "final_evidence",
    }
    required = role in critical_roles or phase in critical_phases
    critic_questions = (
        "Which success claim is weakest or least evidenced?",
        "What alternative approach was rejected and why?",
        "What concrete check could falsify the current answer?",
    )
    if role in {"tester", "reviewer", "goal_checker", "quality_triager", "clean_code_reviewer", "security_reviewer", "test_quality_reviewer"}:
        critic_questions = (
            "Which pass/fail claim is directly observable?",
            "Which issue would a small local model most likely overlook?",
            "What evidence would force a reject vote?",
        )
    if role in {"coder", "integrator"}:
        critic_questions = (
            "What existing contract/interface constrains this change?",
            "What simpler implementation path was rejected?",
            "What immediate verification proves the mutation worked?",
        )
    return ReasoningDebateProtocolV1(
        role=role,
        phase=phase,
        required=required,
        required_fields=(
            "claim",
            "supporting_evidence",
            "counterarguments",
            "rejected_alternatives",
            "verification_plan",
        ),
        critic_questions=critic_questions,
        minimum_evidence_items=1,
        graph_required=required,
        minimum_reasoning_nodes=2,
        minimum_reasoning_edges=1,
    )


def _items(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, Mapping):
        return (dict(value),)
    if isinstance(value, (str, bytes)):
        return (value,) if str(value).strip() else ()
    if isinstance(value, (list, tuple)):
        return tuple(item for item in value if str(item).strip())
    return (value,)


def _reasoning_graph_findings(
    artifact: Mapping[str, Any],
    protocol: ReasoningDebateProtocolV1,
) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
    if not protocol.graph_required:
        return True, (), ()
    graph = artifact.get("reasoning_graph")
    if not isinstance(graph, Mapping):
        return False, ("reasoning_graph",), ("reasoning_graph missing or non-object",)
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    node_items = tuple(item for item in _items(nodes) if isinstance(item, Mapping))
    edge_items = tuple(item for item in _items(edges) if isinstance(item, Mapping))
    weak: list[str] = []
    notes: list[str] = []
    if len(node_items) < protocol.minimum_reasoning_nodes:
        weak.append("reasoning_graph.nodes")
        notes.append("reasoning graph has too few external decision/alternative nodes")
    if len(edge_items) < protocol.minimum_reasoning_edges:
        weak.append("reasoning_graph.edges")
        notes.append("reasoning graph has too few support/contradiction/verification edges")
    statuses = {
        str(item.get("status") or "").casefold()
        for item in node_items
        if str(item.get("status") or "").strip()
    }
    if "chosen" not in statuses and "verified" not in statuses:
        weak.append("reasoning_graph.chosen_node")
        notes.append("reasoning graph lacks a chosen or verified node")
    if "rejected" not in statuses and len(node_items) >= 2:
        weak.append("reasoning_graph.rejected_alternative")
        notes.append("reasoning graph lacks a rejected alternative node")
    node_ids = {
        str(item.get("id") or "").strip()
        for item in node_items
        if str(item.get("id") or "").strip()
    }
    for edge in edge_items:
        source = str(edge.get("from") or "").strip()
        target = str(edge.get("to") or "").strip()
        relation = str(edge.get("relation") or "").strip().casefold()
        if source not in node_ids or target not in node_ids:
            weak.append("reasoning_graph.edge_refs")
            notes.append("reasoning graph edge references an unknown node")
            break
        if relation not in {"supports", "depends_on", "contradicts", "verifies", "rejects"}:
            weak.append("reasoning_graph.edge_relation")
            notes.append("reasoning graph edge uses an unsupported relation")
            break
    return not weak, tuple(dict.fromkeys(weak)), tuple(dict.fromkeys(notes))


def repair_reasoning_artifact_graph(artifact: Any) -> tuple[Any, tuple[str, ...]]:
    """Repair graph syntax from small models without fabricating evidence.

    Claims, evidence, objections, and alternatives remain model-authored. The
    harness only assigns stable node ids/statuses and replaces invalid edge
    references with one relationship derived from those existing statements.
    """

    if not isinstance(artifact, Mapping):
        return artifact, ()
    result = dict(artifact)
    graph = result.get("reasoning_graph")
    graph = dict(graph) if isinstance(graph, Mapping) else {}
    raw_nodes = tuple(item for item in _items(graph.get("nodes")) if isinstance(item, Mapping))
    actions: list[str] = []
    nodes: list[dict[str, Any]] = []
    for index, item in enumerate(raw_nodes, 1):
        node = dict(item)
        node["id"] = f"n{index}"
        node.setdefault("type", "decision" if index == 1 else "option")
        node.setdefault("summary", str(result.get("claim") or f"external option {index}"))
        node.setdefault("evidence_refs", [])
        nodes.append(node)
    if not nodes:
        nodes.append(
            {
                "id": "n1",
                "type": "decision",
                "summary": str(result.get("claim") or "external claim"),
                "status": "chosen",
                "evidence_refs": list(_items(result.get("supporting_evidence"))),
            }
        )
        actions.append("reasoning graph chosen node derived from existing claim")
    if len(nodes) == 1:
        alternatives = _items(result.get("rejected_alternatives")) or _items(
            result.get("counterarguments")
        )
        if alternatives:
            nodes.append(
                {
                    "id": "n2",
                    "type": "option",
                    "summary": str(alternatives[0]),
                    "status": "rejected",
                    "evidence_refs": [],
                }
            )
            actions.append("reasoning graph alternative node derived from existing alternative")
    statuses = {str(node.get("status") or "").casefold() for node in nodes}
    if "chosen" not in statuses and "verified" not in statuses:
        nodes[0]["status"] = "chosen"
        actions.append("reasoning graph primary node status normalized to chosen")
    if len(nodes) >= 2 and "rejected" not in statuses:
        nodes[1]["status"] = "rejected"
        actions.append("reasoning graph alternative node status normalized to rejected")
    valid_ids = {node["id"] for node in nodes}
    raw_edges = tuple(item for item in _items(graph.get("edges")) if isinstance(item, Mapping))
    edges = [
        dict(item)
        for item in raw_edges
        if str(item.get("from") or "") in valid_ids
        and str(item.get("to") or "") in valid_ids
        and str(item.get("relation") or "").casefold()
        in {"supports", "depends_on", "contradicts", "verifies", "rejects"}
    ]
    if len(nodes) >= 2 and not edges:
        chosen = next(
            (node for node in nodes if str(node.get("status") or "").casefold() in {"chosen", "verified"}),
            nodes[0],
        )
        rejected = next(
            (node for node in nodes if str(node.get("status") or "").casefold() == "rejected"),
            nodes[1],
        )
        edges = [{"from": chosen["id"], "to": rejected["id"], "relation": "rejects"}]
        actions.append("invalid reasoning graph edge references replaced with stable ids")
    graph["nodes"] = nodes
    graph["edges"] = edges
    result["reasoning_graph"] = graph
    return result, tuple(actions)


def evaluate_reasoning_artifact(
    artifact: Any,
    protocol: ReasoningDebateProtocolV1,
) -> ReasoningArtifactEvaluationV1:
    if not protocol.required:
        return ReasoningArtifactEvaluationV1(passed=True, score=1.0, notes=("not required",))
    if not isinstance(artifact, Mapping):
        return ReasoningArtifactEvaluationV1(
            passed=False,
            score=0.0,
            missing_fields=protocol.required_fields,
            notes=("reasoning_artifact missing or non-object",),
        )
    missing: list[str] = []
    weak: list[str] = []
    score = 0.0
    for field_name in protocol.required_fields:
        if field_name not in artifact:
            missing.append(field_name)
            continue
        values = _items(artifact.get(field_name))
        if not values:
            weak.append(field_name)
            continue
        score += 1.0 / len(protocol.required_fields)
    evidence_items = len(_items(artifact.get("supporting_evidence")))
    if evidence_items < protocol.minimum_evidence_items:
        weak.append("supporting_evidence")
    graph_passed, graph_weak, graph_notes = _reasoning_graph_findings(artifact, protocol)
    if not graph_passed:
        weak.extend(graph_weak)
    passed = not missing and not weak and score >= 0.8
    notes = graph_notes
    if passed:
        notes = ("external debate/graph artifact satisfied",)
    return ReasoningArtifactEvaluationV1(
        passed=passed,
        score=round(score, 4),
        missing_fields=tuple(missing),
        weak_fields=tuple(dict.fromkeys(weak)),
        evidence_items=evidence_items,
        notes=notes,
    )
