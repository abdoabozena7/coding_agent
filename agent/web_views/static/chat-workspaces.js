(() => {
  "use strict";

  const ui = {
    root: null,
    client: null,
    view: "",
    traceSection: "overview",
    traceQuery: "",
    traceCategory: "",
    traceOverview: null,
    tracePayload: null,
    history: null,
    diffSnapshot: null,
    diffDetail: null,
    diffFile: "",
    changeEvidence: null,
    records: new Map(),
    recordSequence: 0,
    inspector: null,
    requestSequence: 0,
    renderedHtml: "",
    drafts: new Map(),
    bound: false,
  };

  const escapeHtml = (value) => String(value ?? "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#039;");
  const compact = (value, limit = 260) => {
    const text = String(value ?? "").replace(/\s+/g, " ").trim();
    return text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
  };
  const list = (value) => Array.isArray(value) ? value : [];
  const object = (value) => value && typeof value === "object" && !Array.isArray(value) ? value : {};
  const icon = (name) => `<svg aria-hidden="true"><use href="#i-${name}"></use></svg>`;
  const time = (value) => {
    if (!value) return "";
    const parsed = new Date(value);
    return Number.isNaN(parsed.getTime()) ? "" : new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit", second: "2-digit" }).format(parsed);
  };
  const label = (value) => ui.client?.statusLabel(value) || String(value || "ready").replaceAll("_", " ");
  const tone = (value) => ui.client?.statusTone(value) || "pending";
  const pill = (value, extra = "") => value === null || value === undefined || value === "" ? "" : `<span class="native-pill ${escapeHtml(extra)}">${escapeHtml(label(value))}</span>`;
  const empty = (title, detail, glyph = "circle") => `<div class="native-empty"><span>${icon(glyph)}</span><h2>${escapeHtml(title)}</h2><p>${escapeHtml(detail)}</p></div>`;
  const metric = (value, name) => `<div class="native-metric"><strong>${escapeHtml(value ?? 0)}</strong><span>${escapeHtml(name)}</span></div>`;
  const primitiveRows = (payload) => Object.entries(object(payload))
    .filter(([key, value]) => !["diff", "payload", "context_package"].includes(key) && (value === null || ["string", "number", "boolean"].includes(typeof value)))
    .map(([key, value]) => `<div><dt>${escapeHtml(key.replaceAll("_", " "))}</dt><dd>${escapeHtml(value ?? "—")}</dd></div>`).join("");

  function header({ eyebrow, title, description, status = "", meta = "", actions = "" }) {
    return `<header class="native-head">
      <div class="native-head-copy"><span>${escapeHtml(eyebrow)}</span><h1>${escapeHtml(title)}</h1><p>${escapeHtml(description)}</p></div>
      <div class="native-head-side">${status ? pill(status, tone(status)) : ""}${meta ? `<small>${escapeHtml(meta)}</small>` : ""}${actions}</div>
    </header>`;
  }

  function setContent(html) {
    if (!ui.root) return;
    const loader = document.getElementById("workspaceSurfaceLoading");
    if (ui.renderedHtml === html) {
      if (loader) loader.hidden = true;
      return;
    }
    ui.root.querySelectorAll("[data-native-draft]").forEach((field) => {
      ui.drafts.set(field.dataset.nativeDraft, field.value);
    });
    const active = ui.root.contains(document.activeElement) ? document.activeElement : null;
    const activeDraft = active?.dataset?.nativeDraft || "";
    const selection = active && "selectionStart" in active
      ? [active.selectionStart, active.selectionEnd]
      : null;
    ui.root.innerHTML = html;
    ui.renderedHtml = html;
    ui.root.dataset.view = ui.view;
    ui.root.querySelectorAll("[data-native-draft]").forEach((field) => {
      const saved = ui.drafts.get(field.dataset.nativeDraft);
      if (saved !== undefined) field.value = saved;
    });
    if (activeDraft) {
      const replacement = [...ui.root.querySelectorAll("[data-native-draft]")]
        .find((field) => field.dataset.nativeDraft === activeDraft);
      if (replacement) {
        replacement.focus({ preventScroll: true });
        if (selection && "setSelectionRange" in replacement) {
          replacement.setSelectionRange(selection[0], selection[1]);
        }
      }
    } else if (document.activeElement === document.body) {
      ui.root.focus({ preventScroll: true });
    }
    if (loader) loader.hidden = true;
  }

  function loading(message = "Loading saved workflow data…") {
    const loader = document.getElementById("workspaceSurfaceLoading");
    if (loader) {
      loader.hidden = false;
      const copy = loader.querySelector("span:last-child");
      if (copy) copy.textContent = message;
    }
  }

  function problem(title, error, retryView = ui.view) {
    setContent(`<section class="native-page native-error-page">${header({ eyebrow: "SAVED WORKSPACE", title, description: "The current checkpoint is still saved. You can retry this view without restarting the task.", status: "blocked" })}<div class="native-error"><span>${icon("alert")}</span><div><strong>${escapeHtml(error?.message || error || "The view could not be loaded.")}</strong><p>No workflow action was replayed. Refresh the evidence or continue from the saved checkpoint.</p></div><button type="button" data-native-action="retry-view" data-view="${escapeHtml(retryView)}">Retry view</button></div></section>`);
  }

  function snapshot() {
    return ui.client?.snapshot?.() || {};
  }

  function requiredAction(context, ...kinds) {
    const action = object(context).required_action;
    if (!action || action.owner && action.owner !== "user") return null;
    return kinds.includes(String(action.kind || "")) ? action : null;
  }

  function matchingFingerprint(left, right) {
    const first = String(left || "");
    const second = String(right || "");
    return !first || !second || first === second;
  }

  function planAgentReason(plan, count) {
    const decision = object(plan.strategy_decision);
    const demand = object(plan.task_demand);
    return compact(decision.reason || decision.rationale || demand.reason || (count
      ? `${count} specialist${count === 1 ? " covers" : "s cover"} the independent task boundaries in this revision.`
      : "No worker is created until the plan contains an independent task boundary."), 360);
  }

  function planTask(task, index) {
    const checks = list(task.acceptance_criteria);
    const tests = list(task.tests);
    return `<article class="native-plan-task">
      <span>${String(index + 1).padStart(2, "0")}</span>
      <div><header><strong>${escapeHtml(task.title || `Step ${index + 1}`)}</strong>${pill(task.status || task.risk_level || "pending", tone(task.status))}</header>
      <p>${escapeHtml(task.description || "This step follows the saved execution contract.")}</p>
      <dl><div><dt>Agent</dt><dd>${escapeHtml(String(task.agent_role || "coordinator").replaceAll("_", " "))}</dd></div><div><dt>Depends on</dt><dd>${escapeHtml(list(task.dependencies).join(", ") || "Nothing")}</dd></div><div><dt>Expected files</dt><dd>${escapeHtml(list(task.expected_files).join(", ") || "Discovered during work")}</dd></div></dl>
      ${checks.length ? `<details><summary>${checks.length} acceptance checks</summary><ul>${checks.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul></details>` : ""}
      ${tests.length ? `<details><summary>${tests.length} verification commands</summary><ul>${tests.map((item) => `<li><code>${escapeHtml(item)}</code></li>`).join("")}</ul></details>` : ""}
      </div>
    </article>`;
  }

  function planTeam(plan) {
    const plannedAgents = list(plan.team_preview?.agents);
    const liveAgents = list(object(snapshot().agents).agents);
    const agents = plannedAgents.length ? plannedAgents : liveAgents.map((agent) => ({
      name: agent.display_name || agent.name || agent.role,
      role: agent.role,
      mission: agent.goal || agent.task || "Own the assigned execution boundary and return evidence.",
      depends_on: agent.parent_agent ? [agent.parent_agent] : [],
    }));
    const reason = planAgentReason(plan, agents.length);
    return `<section class="native-section native-team"><div class="native-section-title"><div><span>WHY THESE WORKERS</span><h2>${agents.length ? `${agents.length} first-layer agent${agents.length === 1 ? "" : "s"}` : "Workers are demand-driven"}</h2></div><p>${escapeHtml(reason)}</p></div>
      <div class="native-agent-lines">${agents.map((agent, index) => `<article><i>A${String(index + 1).padStart(2, "0")}</i><div><strong>${escapeHtml(agent.name || agent.role || `Agent ${index + 1}`)}</strong><p>${escapeHtml(agent.mission || "Own the assigned execution boundary and return evidence.")}</p><small>${escapeHtml(String(agent.role || "specialist").replaceAll("_", " "))}${list(agent.depends_on).length ? ` · after ${escapeHtml(list(agent.depends_on).join(", "))}` : " · ready first"}</small></div></article>`).join("") || `<p class="native-muted">The coordinator will stay single-agent unless separate ownership materially improves the result.</p>`}</div>
    </section>`;
  }

  function renderPlan() {
    const data = snapshot();
    const plan = object(data.plan);
    const context = object(data.context);
    const runtime = object(context.runtime);
    const questionAction = requiredAction(context, "answer");
    const pendingQuestion = context.pending_question || questionAction?.question;
    const question = pendingQuestion && questionAction
      && matchingFingerprint(questionAction.fingerprint, pendingQuestion.id)
      ? pendingQuestion
      : null;
    const status = plan.goal_status || runtime.phase || plan.status || "idle";
    const meta = plan.revision ? `Revision ${plan.revision} · ${plan.execution_strategy || "staged"}` : "No plan revision yet";
    if (question) {
      const options = list(question.options).map((option) => `<button type="button" class="native-choice" data-native-action="plan-answer" data-question="${escapeHtml(question.id || "question")}" data-value="${escapeHtml(option.value)}">${escapeHtml(option.label || option.value)}</button>`).join("");
      setContent(`<section class="native-page">${header({ eyebrow: "PLAN BOUNDARY", title: "One decision is needed", description: "Your answer is attached to the saved request; earlier requirements stay intact.", status, meta })}<div class="native-plan-question"><span>QUESTION</span><h2>${escapeHtml(question.question || "Clarify the next planning decision")}</h2>${options ? `<div class="native-choices">${options}</div>` : ""}<textarea id="nativePlanAnswer" data-native-draft="plan-answer:${escapeHtml(question.id || "question")}" rows="3" placeholder="Write a precise answer…"></textarea><button type="button" class="native-primary" data-native-action="plan-answer-free" data-question="${escapeHtml(question.id || "question")}">Continue plan</button></div></section>`);
      return;
    }
    if (plan.state === "new_request" || (!plan.goal_id && !plan.revision)) {
      setContent(`<section class="native-page">${header({ eyebrow: "ULTRA PLAN", title: "Plan before changing the project", description: "Describe the outcome once. The complete execution contract will stay in this same workspace.", status: "ready", meta: "No code runs before approval" })}<form class="native-plan-request" data-native-form="plan-request"><textarea id="nativePlanRequest" data-native-draft="plan-request" rows="6" placeholder="Describe what you want to build…"></textarea><footer><span>Request details remain attached to every revision.</span><button class="native-primary" type="submit">Create plan</button></footer></form></section>`);
      return;
    }
    if (!plan.revision) {
      const stopped = ["paused", "blocked", "cancelled", "failed"].includes(String(status));
      const recoveryAction = requiredAction(context, "retry", "switch_model");
      const stoppedAction = runtime.control?.can_resume
        ? '<button type="button" data-native-action="workflow" data-workflow-action="resume">Resume</button>'
        : recoveryAction?.kind === "retry"
          ? '<button type="button" data-native-action="workflow" data-workflow-action="retry">Retry saved stage</button>'
          : recoveryAction?.kind === "switch_model"
            ? '<button type="button" data-native-action="open-models">Change model and continue</button>'
            : "";
      setContent(`<section class="native-page">${header({ eyebrow: "PLAN IN PROGRESS", title: stopped ? "Planning stopped at a saved checkpoint" : "Building the execution contract", description: plan.summary || "Inspecting the project, preserving the request, and defining verifiable work.", status, meta })}<div class="native-operation ${stopped ? "blocked" : "working"}"><span>${stopped ? icon("alert") : '<i class="native-spinner"></i>'}</span><div><strong>${escapeHtml(runtime.active_operation || runtime.reason || (stopped ? "The saved plan needs attention." : "Preparing the first durable revision…"))}</strong><p>${stopped ? "Resume retries the saved planning stage; it does not start the request again." : "Operational decisions and evidence will appear in Chat and Advanced tracing as they are recorded."}</p></div>${stopped ? stoppedAction : ""}</div></section>`);
      return;
    }
    const tasks = list(plan.tasks);
    const constraints = list(plan.global_constraints);
    const protectedPaths = list(plan.protected_paths);
    const anchors = list(plan.semantic_goal?.requirement_anchors);
    const approvalAction = requiredAction(context, "approve_plan");
    const currentPlan = !context.goal?.id || !plan.goal_id || String(context.goal.id) === String(plan.goal_id);
    const canEdit = Boolean(plan.capabilities?.can_edit && currentPlan && approvalAction);
    const canApprove = Boolean(
      plan.capabilities?.can_approve
      && currentPlan
      && approvalAction
      && matchingFingerprint(approvalAction.fingerprint, plan.fingerprint)
    );
    const planDocument = plan.document || plan.summary || "";
    const approvalPending = ui.client.isPending?.("approve_plan");
    const actions = `${canEdit ? `<button type="button" class="native-secondary" data-native-action="plan-preview" ${approvalPending ? "disabled" : ""}>Update preview</button>` : ""}${canApprove ? `<button type="button" class="native-primary" data-native-action="plan-start" ${approvalPending ? "disabled" : ""}>${approvalPending ? "Starting…" : "Start execution"}</button>` : ""}`;
    setContent(`<section class="native-page native-plan-page">${header({ eyebrow: "EXECUTION CONTRACT", title: plan.summary || plan.objective || "Current plan", description: `${tasks.length} bounded step${tasks.length === 1 ? "" : "s"}; every step carries ownership and verification.`, status, meta, actions })}
      <div class="native-plan-layout"><div class="native-plan-main"><section class="native-section"><div class="native-section-title"><div><span>ORDERED WORK</span><h2>Plan steps</h2></div><p>Dependencies are explicit; completed work is not replayed after resume.</p></div><div class="native-plan-tasks">${tasks.map(planTask).join("") || empty("No steps yet", "The first plan revision is still being materialized.", "plan")}</div></section>
      ${canEdit ? `<section class="native-section"><div class="native-section-title"><div><span>EDITABLE REVISION</span><h2>Plan document</h2></div><p>Update the preview after editing.</p></div><textarea id="nativePlanDocument" class="native-plan-document" data-native-draft="plan-document:${escapeHtml(plan.revision)}" rows="18">${escapeHtml(planDocument)}</textarea></section>` : ""}${planTeam(plan)}</div>
      <aside class="native-plan-facts"><section><span>CONTRACT</span><dl><div><dt>Strategy</dt><dd>${escapeHtml(plan.execution_strategy || "staged")}</dd></div><div><dt>Model fit</dt><dd>${escapeHtml(plan.model_fit?.label || plan.model_fit?.status || "Recorded")}</dd></div><div><dt>Revision</dt><dd>${escapeHtml(plan.revision)}</dd></div><div><dt>Fingerprint</dt><dd><code>${escapeHtml(String(plan.fingerprint || "—").slice(0, 16))}</code></dd></div></dl></section>
      <section><span>REQUEST COVERAGE</span>${anchors.length ? `<ul>${anchors.map((item) => `<li><strong>${escapeHtml(item.verbatim_span || item.id || "Requirement")}</strong><small>${escapeHtml(item.interpreted_requirement || list(item.observable_implications).join(" · "))}</small></li>`).join("")}</ul>` : '<p class="native-muted">The original request is preserved by the saved goal contract.</p>'}</section>
      <section><span>CONSTRAINTS</span>${constraints.length ? `<ul>${constraints.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>` : '<p class="native-muted">No extra global constraints.</p>'}</section>
      <section><span>PROTECTED PATHS</span><p>${escapeHtml(protectedPaths.join(", ") || "No protected paths")}</p></section></aside></div></section>`);
  }

  function incidentMarkup(context) {
    const runtime = object(context.runtime);
    const control = object(runtime.control);
    const status = ui.client.currentPhase(context);
    if (!["paused", "blocked", "failed", "cancelled", "recovering", "retrying", "waiting_for_approval", "waiting_for_process"].includes(String(status))) return "";
    const resumable = Boolean(control.can_resume);
    const recoveryAction = requiredAction(context, "retry", "switch_model");
    const retry = recoveryAction?.kind === "retry";
    const switchModel = recoveryAction?.kind === "switch_model";
    return `<section class="native-incident ${tone(status)}"><span>${icon(status === "recovering" || status === "retrying" ? "working" : "alert")}</span><div><strong>${escapeHtml(label(status))}</strong><p>${escapeHtml(runtime.reason || context.waiting_on || "The workflow stopped at a durable boundary.")}</p><small>${resumable || retry ? "Continue uses the saved stage and completed evidence; it does not restart the project." : "The exact checkpoint and recorded evidence remain available for inspection."}</small></div><div>${resumable ? '<button type="button" data-native-action="workflow" data-workflow-action="resume">Resume saved work</button>' : ""}${retry ? '<button type="button" data-native-action="workflow" data-workflow-action="retry">Retry stage</button>' : ""}${switchModel ? '<button type="button" data-native-action="open-models">Change model and continue</button>' : ""}</div></section>`;
  }

  function liveControls(context) {
    const control = object(context.runtime?.control);
    if (control.can_resume) return '<button type="button" class="native-primary" data-native-action="workflow" data-workflow-action="resume">Resume</button>';
    if (control.can_pause) return '<button type="button" class="native-secondary" data-native-action="workflow" data-workflow-action="pause">Pause safely</button>';
    return "";
  }

  function liveOverview(data) {
    const { context, plan, agents } = data;
    const runtime = object(context.runtime);
    const todo = object(context.todo);
    const tasks = list(todo.items).length ? list(todo.items) : list(plan.tasks);
    const done = tasks.filter((item) => ["completed", "done", "verified"].includes(String(item.status))).length;
    const changes = list(agents.result?.changed_files);
    const terminal = ["completed", "cancelled"].includes(String(context.goal?.status || ""));
    const rawOperation = String(
      terminal
        ? context.attention?.title || (context.goal?.status === "completed" ? "The workflow has finished" : "The workflow stopped")
        : runtime.active_operation || runtime.reason || "Ready for the next request"
    );
    const operationParts = rawOperation.split("/").map((item) => item.trim());
    const operation = operationParts.length > 1 && /^(node|task|agent)[_-]/i.test(operationParts[0])
      ? operationParts.slice(1).join(" / ")
      : rawOperation;
    const waiting = String(context.waiting_on || "").trim();
    const operationDetail = terminal
      ? context.attention?.body || "Saved evidence remains available for inspection."
      : waiting && !["user", "recovery", "workflow"].includes(waiting.toLowerCase())
      ? waiting
      : (plan.summary || "The terminal runtime remains the source of truth.");
    return `${incidentMarkup(context)}<div class="native-live-grid"><div class="native-live-main">
      <section class="native-now"><span>NOW</span><h2>${escapeHtml(operation)}</h2><p>${escapeHtml(operationDetail)}</p>${runtime.control?.state === "waiting_for_command" ? `<small>Waiting for ${escapeHtml(String(runtime.control.blocking_operation || "the active process").replaceAll("_", " "))}; pause will complete at the next safe boundary.</small>` : ""}</section>
      <section class="native-section"><div class="native-section-title"><div><span>EXECUTION</span><h2>Current steps</h2></div><p>${done} of ${tasks.length} complete</p></div><ol class="native-live-tasks">${tasks.map((item, index) => `<li class="${tone(item.status)}"><i>${icon(tone(item.status) === "done" ? "check" : tone(item.status) === "running" ? "working" : tone(item.status) === "blocked" ? "alert" : "circle")}</i><div><strong>${escapeHtml(item.title || item.label || `Step ${index + 1}`)}</strong><span>${escapeHtml(item.description || item.detail || item.status || "Pending")}</span></div><small>${escapeHtml(label(item.status || "pending"))}</small></li>`).join("") || `<li class="pending"><i>${icon("circle")}</i><div><strong>No materialized plan</strong><span>Direct work will appear here when the first bounded step is saved.</span></div></li>`}</ol></section>
    </div><aside class="native-live-side"><div class="native-metrics">${metric(done, "complete")}${metric(Math.max(0, tasks.length - done), "remaining")}${metric(list(agents.agents).filter((item) => tone(item.status) === "running").length, "workers")}${metric(changes.length, "files")}</div><section><span>RECORDED CHANGES</span>${changes.length ? `<ul>${changes.map((path) => `<li><code>${escapeHtml(path)}</code></li>`).join("")}</ul>` : '<p class="native-muted">No file mutation recorded yet.</p>'}</section><section><span>RUNTIME IDENTITY</span><dl><div><dt>Stage</dt><dd>${escapeHtml(runtime.phase || "ready")}</dd></div><div><dt>Model</dt><dd>${escapeHtml(runtime.model || "—")}</dd></div><div><dt>Attempt</dt><dd>${escapeHtml(runtime.attempt_id || "—")}</dd></div><div><dt>Revision</dt><dd>${escapeHtml(runtime.content_revision ?? "—")}</dd></div></dl></section></aside></div>`;
  }

  function liveAgents(data) {
    const agents = list(data.agents.agents);
    const reason = planAgentReason(data.plan, agents.length);
    return `<section class="native-section native-workers"><div class="native-section-title"><div><span>ORCHESTRATION</span><h2>${agents.length ? `${agents.length} agent${agents.length === 1 ? "" : "s"} in this run` : "No delegated workers"}</h2></div><p>${escapeHtml(reason)}</p></div><div class="native-worker-list">${agents.map((agent, index) => `<article><span>${String(index + 1).padStart(2, "0")}</span><div><header><strong>${escapeHtml(agent.display_name || agent.name || agent.role || `Agent ${index + 1}`)}</strong>${pill(agent.status, tone(agent.status))}</header><p>${escapeHtml(agent.goal || agent.task || "Own the announced specialist boundary.")}</p><dl><div><dt>Why</dt><dd>${escapeHtml(agent.task || agent.phase || "Independent ownership improves verification.")}</dd></div><div><dt>Now</dt><dd>${escapeHtml(agent.last_action || "Waiting for a dependency or execution slot.")}</dd></div><div><dt>Model</dt><dd>${escapeHtml(agent.model || data.context.runtime?.model || "—")}</dd></div><div><dt>Retries</dt><dd>${escapeHtml(agent.retries ?? 0)}</dd></div></dl>${list(agent.files_inspected).length ? `<small>Inspected · ${escapeHtml(list(agent.files_inspected).join(", "))}</small>` : ""}${list(agent.files_modifying).length ? `<small>Writing · ${escapeHtml(list(agent.files_modifying).join(", "))}</small>` : ""}</div></article>`).join("") || empty("One coordinator is enough", "Workers are created only when the task has real parallel or specialist boundaries.", "users")}</div></section>`;
  }

  function agentEvidenceMarkup(payload) {
    const evidence = object(payload);
    const models = list(evidence.models);
    const scheduled = list(evidence.scheduled);
    const nodes = list(evidence.nodes);
    if (!models.length && !scheduled.length && !nodes.length) return "";
    const rows = [
      ...models.map((item) => ({
        kind: "MODEL",
        title: item.provider ? `${item.provider}/${item.model}` : item.model || "Model",
        detail: `${item.calls || 0} calls · ${item.attempts || 0} attempts · ${item.tokens || 0} tokens`,
        meta: `${item.completed || 0} completed · ${item.failed || 0} failed`,
        record: item,
      })),
      ...scheduled.map((item) => ({
        kind: "QUEUED",
        title: item.name || item.role || "Scheduled worker",
        detail: item.packet_preview || "Waiting for a durable execution turn.",
        meta: `${label(item.status || "queued")} · ${item.phase || "scheduled"}`,
        record: item,
      })),
      ...nodes.map((item) => ({
        kind: "NODE",
        title: item.title || item.assigned_role || "Work node",
        detail: item.objective || "No objective receipt was recorded.",
        meta: `${label(item.status || "pending")} · ${item.attempts || 0} attempts`,
        record: item,
      })),
    ];
    return `<section class="native-section"><div class="native-section-title"><div><span>MODEL & NODE EVIDENCE</span><h2>Calls, scheduled work, and recursive ownership</h2></div><p>The operational records from Advanced tracing are merged here.</p></div><div class="native-evidence-lines">${rows.map((item) => `<article><i>${escapeHtml(item.kind)}</i><div><strong>${escapeHtml(item.title)}</strong><p>${escapeHtml(item.detail)}</p><small>${escapeHtml(item.meta)}</small><details><summary>Exact record</summary><pre>${escapeHtml(JSON.stringify(item.record, null, 2))}</pre></details></div></article>`).join("")}</div></section>`;
  }

  function liveTimeline(data) {
    const items = list(data.history?.items);
    return `<section class="native-section"><div class="native-section-title"><div><span>DURABLE JOURNAL</span><h2>What happened and why</h2></div><p>Operational summaries only; hidden chain-of-thought is never exposed.</p></div><ol class="native-timeline">${items.map((item) => `<li><time>${escapeHtml(time(item.created_at || item.timestamp))}</time><i class="${tone(item.status || item.state)}"></i><div><strong>${escapeHtml(item.summary || item.title || item.kind || "Recorded workflow event")}</strong><p>${escapeHtml(item.why || item.reason || item.detail || "Saved as durable workflow evidence.")}</p>${list(item.evidence).length ? `<small>Evidence · ${escapeHtml(list(item.evidence).map((entry) => typeof entry === "string" ? entry : entry.id || entry.path || "record").join(", "))}</small>` : ""}</div></li>`).join("") || empty("No durable activity yet", "Steps will appear here as the workflow records them.", "working")}</ol></section>`;
  }

  async function renderLive(section = ui.view) {
    const current = ++ui.requestSequence;
    loading("Reading the live workflow…");
    try {
      const base = snapshot();
      const [history, agentEvidence] = await Promise.all([
        ui.client.api("/history?limit=240").catch(() => ({ items: [] })),
        section === "agents"
          ? ui.client.api("/advanced-tracing/sections/agents").catch(() => ({}))
          : Promise.resolve({}),
      ]);
      if (current !== ui.requestSequence || !["overview", "agents"].includes(ui.view)) return;
      const data = { context: object(base.context), plan: object(base.plan), agents: object(base.agents), history, agentEvidence };
      ui.history = history;
      const status = ui.client.currentPhase(data.context);
      const agentsView = section === "agents";
      const content = agentsView ? `${liveAgents(data)}${agentEvidenceMarkup(agentEvidence)}` : liveOverview(data);
      setContent(`<section class="native-page native-live-page">${header({ eyebrow: agentsView ? "AGENTS" : "PROJECT OVERVIEW", title: agentsView ? "Agents" : "Workflow overview", description: agentsView ? "Every worker, its purpose, current action, model, files, and retry state." : "Current operation, saved steps, recovery, files, and runtime identity in one full canvas.", status, meta: data.context.runtime?.model ? `${data.context.runtime.model} · ${data.context.runtime.execution_class || "runtime"}` : "Terminal-owned runtime", actions: liveControls(data.context) })}<div class="native-live-content">${content}</div></section>`);
    } catch (error) { problem(`${section === "agents" ? "Agents" : "Overview"} could not be loaded`, error, section); }
  }

  function diffForFile(diff, path) {
    const text = String(diff || "");
    if (!path || !text.includes("diff --git ")) return text;
    const marker = `diff --git a/${path} b/${path}`;
    const start = text.indexOf(marker);
    if (start < 0) return text;
    const end = text.indexOf("\ndiff --git ", start + marker.length);
    return text.slice(start, end < 0 ? text.length : end);
  }

  function diffMarkup(diff) {
    return `<pre class="native-diff">${String(diff || "").split("\n").map((line) => {
      const kind = line.startsWith("+++") || line.startsWith("---") ? "meta" : line.startsWith("+") ? "added" : line.startsWith("-") ? "deleted" : line.startsWith("@@") ? "hunk" : line.startsWith("diff --git") ? "file" : "";
      return `<span class="${kind}">${escapeHtml(line || " ")}</span>`;
    }).join("")}</pre>`;
  }

  function renderDiff() {
    const snapshot = object(ui.diffSnapshot);
    const detail = object(ui.diffDetail || snapshot.selected);
    const files = list(detail.files);
    if (!detail.has_diff && !snapshot.has_diff) {
      setContent(`<section class="native-page">${header({ eyebrow: "CHANGES", title: "Working tree", description: "Live and historical mutations will appear here without leaving the Codex workspace.", status: snapshot.state || "idle", meta: snapshot.goal_status || "No active goal", actions: '<button type="button" class="native-secondary" data-native-action="open-trace-changes">Open Advanced tracing</button>' })}${snapshot.working_error ? `<div class="native-error"><span>${icon("alert")}</span><div><strong>Working diff unavailable</strong><p>${escapeHtml(snapshot.working_error)}</p></div></div>` : empty("No diff yet", snapshot.message || "Changes appear as soon as the workflow writes a file.", "terminal")}${changeEvidenceMarkup()}</section>`);
      return;
    }
    if (!ui.diffFile || !files.some((file) => file.path === ui.diffFile)) ui.diffFile = files[0]?.path || "";
    const selectedDiff = diffForFile(detail.diff, ui.diffFile);
    const history = list(snapshot.changes);
    setContent(`<section class="native-page native-changes-page">${header({ eyebrow: "CHANGES", title: ui.diffFile || `${files.length} changed files`, description: "Exact diff, responsible checkpoint, and integration state in the same design system.", status: detail.status || snapshot.state, meta: `+${detail.additions || 0} −${detail.deletions || 0}`, actions: '<button type="button" class="native-secondary" data-native-action="open-trace-changes">Open Advanced tracing</button>' })}<div class="native-diff-layout"><aside><section><span>WORKFLOW POINT</span><select data-native-diff-change>${history.map((item) => `<option value="${escapeHtml(item.id)}" ${item.id === detail.id ? "selected" : ""}>${escapeHtml(item.label || item.summary || item.id)}</option>`).join("")}</select></section><section><span>FILES</span><nav>${files.map((file) => `<button type="button" data-native-diff-file="${escapeHtml(file.path)}" class="${file.path === ui.diffFile ? "selected" : ""}"><i>${escapeHtml(file.status?.slice(0, 1)?.toUpperCase() || "M")}</i><span>${escapeHtml(file.path)}</span><small>+${file.additions || 0} −${file.deletions || 0}</small></button>`).join("")}</nav></section><section><span>CHECKPOINT</span><dl><div><dt>Agent</dt><dd>${escapeHtml(detail.agent || detail.agent_id || detail.responsible_agent_id || "coordinator")}</dd></div><div><dt>Integration</dt><dd>${escapeHtml(detail.integration_status || "not integrated")}</dd></div><div><dt>Created</dt><dd>${escapeHtml(time(detail.created_at))}</dd></div></dl></section></aside><div class="native-diff-main">${selectedDiff ? diffMarkup(selectedDiff) : empty("No text diff", "This file is recorded without a textual patch.", "file")}</div></div>${changeEvidenceMarkup()}</section>`);
  }

  function changeEvidenceMarkup() {
    const items = list(object(ui.changeEvidence).items);
    if (!items.length) return "";
    return `<section class="native-section native-change-history"><div class="native-section-title"><div><span>MUTATION EVIDENCE</span><h2>Recorded change lineage</h2></div><p>Repairs stay separate and time ordered.</p></div><div class="native-evidence-lines">${items.map((item, index) => `<article><i>Δ${items.length - index}</i><div><strong>${escapeHtml(list(item.changed_files).join(", ") || "Recorded change")}</strong><p>${escapeHtml(`${item.agent_id || "coordinator"} · ${label(item.status || "recorded")} · ${item.integration_status || "not integrated"}`)}</p><small>${escapeHtml(`${list(item.verification_evidence_ids).length} verification records · ${time(item.created_at) || "time not recorded"}`)}</small><details><summary>Exact record</summary><pre>${escapeHtml(JSON.stringify(item, null, 2))}</pre></details></div></article>`).join("")}</div></section>`;
  }

  async function loadDiff(changeId = "") {
    const current = ++ui.requestSequence;
    loading("Reading recorded changes…");
    try {
      const [snapshot, changeEvidence] = await Promise.all([
        ui.client.api("/show-diff"),
        ui.client.api("/advanced-tracing/sections/changes").catch(() => ({ items: [] })),
      ]);
      const selected = changeId || snapshot.selected_id;
      const detail = selected ? await ui.client.api(`/show-diff/${encodeURIComponent(selected)}`).catch(() => snapshot.selected) : snapshot.selected;
      if (current !== ui.requestSequence || ui.view !== "changes") return;
      ui.diffSnapshot = snapshot;
      ui.diffDetail = detail;
      ui.changeEvidence = changeEvidence;
      renderDiff();
    } catch (error) { problem("Changes could not be loaded", error, "changes"); }
  }

  function registerRecord(type, payload, title) {
    const key = `record-${++ui.recordSequence}`;
    ui.records.set(key, { type, payload, title });
    return key;
  }

  function traceRow(type, payload, { title, detail = "", meta = "", chips = [] } = {}) {
    const key = registerRecord(type, payload, title);
    return `<button type="button" class="native-trace-row" data-native-record="${key}"><span class="native-trace-kind">${escapeHtml(String(type || "record").slice(0, 2).toUpperCase())}</span><div><strong>${escapeHtml(title || payload.path || payload.id || "Trace record")}</strong><p>${escapeHtml(detail)}</p><span>${list(chips).filter(Boolean).map((chip) => pill(chip, tone(chip))).join("")}</span></div><small>${escapeHtml(meta)}</small></button>`;
  }

  function publicEventSummary(item) {
    const raw = String(item?.summary || item?.kind || "Recorded event").trim();
    const readable = raw.replaceAll("_", " ").replaceAll(".", " · ").replace(/\s+/g, " ");
    return readable ? readable[0].toUpperCase() + readable.slice(1) : "Recorded event";
  }

  function timelineJournalMarkup(payload) {
    const items = matchingTraceRecords(object(payload).items);
    if (!items.length) return "";
    return `<section class="native-section native-decision-journal"><div class="native-section-title"><div><span>DECISION JOURNAL</span><h2>What happened and why</h2></div><p>Public operational reasons and attached evidence from the durable history.</p></div><ol class="native-timeline">${items.map((item) => `<li><time>${escapeHtml(time(item.created_at || item.timestamp))}</time><i class="${tone(item.status || item.next_state)}"></i><div><strong>${escapeHtml(item.summary || "Recorded workflow event")}</strong><p>${escapeHtml(item.why || "Saved as durable workflow evidence.")}</p>${list(item.evidence).length ? `<small>Evidence · ${escapeHtml(list(item.evidence).map((entry) => typeof entry === "string" ? entry : entry.id || entry.path || "record").join(", "))}</small>` : ""}</div></li>`).join("")}</ol></section>`;
  }

  function matchingTraceRecords(items) {
    const values = list(items);
    const query = String(ui.traceQuery || "").trim().toLocaleLowerCase();
    if (!query) return values;
    return values.filter((item) => {
      try { return JSON.stringify(item).toLocaleLowerCase().includes(query); }
      catch (_) { return String(item).toLocaleLowerCase().includes(query); }
    });
  }

  function traceSectionMarkup(section, data) {
    ui.records.clear();
    ui.recordSequence = 0;
    if (section === "overview") {
      const recent = matchingTraceRecords(data.recent?.items);
      const overview = object(ui.traceOverview);
      const counts = object(overview.counts);
      return `<div class="native-trace-overview"><div class="native-metrics">${metric(counts.events, "events")}${metric(counts.files, "files")}${metric(counts.problems, "problems")}${metric(counts.agents, "agents")}${metric(counts.scheduled, "scheduled")}</div><section class="native-section"><div class="native-section-title"><div><span>OBJECTIVE</span><h2>${escapeHtml(overview.objective || "No active objective")}</h2></div><p>${escapeHtml(overview.status || "recorded")}</p></div></section>${list(overview.inspect_next).length ? `<section class="native-section"><div class="native-section-title"><div><span>INSPECT NEXT</span><h2>Deterministic warnings</h2></div></div>${list(overview.inspect_next).map((item) => `<div class="native-attention"><code>${escapeHtml(item.path)}</code><span>${escapeHtml(item.reason)}</span></div>`).join("")}</section>` : ""}<section class="native-section"><div class="native-section-title"><div><span>RECENT EVIDENCE</span><h2>Latest operational steps</h2></div><p>Safe summaries, not hidden model reasoning.</p></div>${recent.map((item) => traceRow("event", item, { title: publicEventSummary(item), detail: `${item.actor || "workflow"}${item.stage ? ` · ${item.stage}` : ""}`, meta: `#${item.sequence || "—"} · ${time(item.timestamp)}`, chips: [item.category, item.status] })).join("") || empty("No evidence yet", "Recorded steps will appear here.", "trace")}</section></div>`;
    }
    if (section === "timeline") return `<div class="native-trace-list"><section class="native-section"><div class="native-section-title"><div><span>TRACE TIMELINE</span><h2>Exact recorded events</h2></div><p>Filterable by category and text.</p></div>${matchingTraceRecords(data.items).map((item) => traceRow("event", item, { title: publicEventSummary(item), detail: `${item.kind || "event"} · ${item.actor || "workflow"}${item.stage ? ` · ${item.stage}` : ""}`, meta: `#${item.sequence || "—"} · ${time(item.timestamp)}`, chips: [item.category, item.status] })).join("") || empty("No matching events", "Change the filter or wait for more durable activity.", "working")}</section>${timelineJournalMarkup(data.history)}</div>`;
    if (section === "files") {
      const files = matchingTraceRecords(data.items);
      return `<section class="native-section"><div class="native-section-title"><div><span>FILE LIFECYCLE</span><h2>Selected, read, changed, verified</h2></div><p>${files.length} files</p></div>${files.map((item) => traceRow("file", item, { title: item.path, detail: `${list(item.records).length} recorded decisions${item.diff ? " · diff available" : ""}`, chips: item.states })).join("") || empty("No matching file evidence", "Change the search or wait for a file decision.", "file")}</section>`;
    }
    if (section === "problems") return `<section class="native-section"><div class="native-section-title"><div><span>FAILURE LINEAGE</span><h2>Problems and recovery</h2></div><p>Every retry stays tied to its failed stage.</p></div>${matchingTraceRecords(data.items).map((item) => traceRow("problem", item, { title: item.problem || item.category || "Recorded problem", detail: `${item.path || item.category || "workflow"}${item.solution ? ` · ${item.solution}` : ""}`, meta: time(item.timestamp), chips: [item.severity, item.status] })).join("") || empty("No matching problems", "Change the search or wait for a recovery event.", "check")}</section>`;
    if (section === "agents") {
      const rows = [
        ...matchingTraceRecords(data.models).map((item) => traceRow("model", item, { title: item.provider ? `${item.provider}/${item.model}` : item.model, detail: `${item.completed || 0} completed · ${item.failed || 0} failed · ${item.tokens || 0} tokens`, chips: [`${item.calls || 0} calls`, `${item.attempts || 0} attempts`] })),
        ...matchingTraceRecords(data.agents).map((item) => traceRow("agent", item, { title: `${item.name || item.role || "agent"} · ${item.model || "model pending"}`, detail: `${item.role || item.phase || "specialist"} · ${item.phase || "scheduled"}`, meta: time(item.started_at || item.last_event_at), chips: [item.status, `attempt ${item.attempt || 0}`] })),
        ...matchingTraceRecords(data.scheduled).map((item) => traceRow("scheduled", item, { title: `${item.name || item.role || "agent"} · ${item.phase || "scheduled"}`, detail: item.packet_preview || "Waiting for a durable turn.", chips: [item.status] })),
        ...matchingTraceRecords(data.nodes).map((item) => traceRow("node", item, { title: item.title, detail: `${item.assigned_role || "worker"} · ${item.objective || "No objective receipt"}`, chips: [item.status, `${item.attempts || 0} attempts`] })),
      ];
      return `<section class="native-section"><div class="native-section-title"><div><span>ORCHESTRATION EVIDENCE</span><h2>Models, agents, and recursive nodes</h2></div><p>Why each worker exists is visible in its assignment.</p></div>${rows.join("") || empty("No agent calls", "The coordinator has not delegated this request.", "users")}</section>`;
    }
    if (section === "prompts") {
      const rows = [...matchingTraceRecords(data.plans).map((item) => traceRow("plan", item, { title: `Plan r${item.revision} · ${item.summary}`, detail: `${list(item.tasks).length} tasks · ${String(item.fingerprint || "").slice(0, 16)}`, meta: time(item.updated_at), chips: [item.status] })), ...matchingTraceRecords(data.traces).map((item) => traceRow("prompt", item, { title: `${item.role || "model"} prompt receipt`, detail: item.self_preview || item.system_preview || "Stored redacted prompt", meta: time(item.created_at), chips: [item.redacted ? "redacted" : "stored", item.truncated ? "truncated" : "complete"] }))];
      return `<section class="native-section"><div class="native-section-title"><div><span>SAVED INPUTS</span><h2>Plan revisions and prompt receipts</h2></div><p>Secrets and chain-of-thought are unavailable by design.</p></div>${rows.join("") || empty("No saved prompt receipts", "Prompt evidence will appear after a model call.", "plan")}</section>`;
    }
    if (section === "context") {
      const rows = [...matchingTraceRecords(data.retrievals).map((item) => traceRow("retrieval", item, { title: item.query || "Repository retrieval", detail: `${item.selected_count || 0} selected · ${item.excluded_count || 0} excluded`, meta: time(item.timestamp), chips: [item.stage || "retrieval"] })), ...matchingTraceRecords(data.rotations).map((item) => traceRow("rotation", item, { title: `${item.actor || "model"} context rotated`, detail: `${item.before_chars || 0} → ${item.after_chars || 0} chars`, meta: time(item.timestamp), chips: [item.model || "model", "compacted"] })), ...matchingTraceRecords(data.memory_access).map((item) => traceRow("memory", item, { title: `${item.direction || "memory"} · ${item.brain_entry_id || item.id || "entry"}`, detail: item.query || "Recorded memory access", meta: time(item.created_at), chips: [item.direction || "memory"] }))];
      return `<section class="native-section"><div class="native-section-title"><div><span>CONTEXT PROVENANCE</span><h2>Retrieval, memory, and rotation</h2></div><p>Selected and omitted project context remains inspectable.</p></div>${rows.join("") || empty("No context activity", "An empty project does not run a meaningless index warmup.", "search")}</section>`;
    }
    const changes = matchingTraceRecords(data.items);
    return `<section class="native-section"><div class="native-section-title"><div><span>MUTATION EVIDENCE</span><h2>Change history</h2></div><p>Later repairs remain separate and time ordered.</p></div>${changes.map((item, index) => traceRow("change", item, { title: `Change ${changes.length - index} · ${list(item.changed_files).length} files`, detail: `${item.agent_id || "coordinator"} · ${list(item.changed_files).join(", ")}`, meta: time(item.created_at), chips: [item.status, item.integration_status || "not integrated", `${list(item.verification_evidence_ids).length} proofs`] })).join("") || empty("No mutation evidence", "No recorded change set matches this run.", "terminal")}</section>`;
  }

  function traceInspector() {
    if (!ui.inspector) return `<aside class="native-inspector"><div class="native-inspector-empty"><span>${icon("trace")}</span><strong>Select a record</strong><p>Exact IDs, evidence, paths, or public workflow details will appear here.</p></div></aside>`;
    const { type, payload, title } = ui.inspector;
    const json = { ...object(payload) };
    delete json.diff;
    return `<aside class="native-inspector open"><header><span>${escapeHtml(String(type).toUpperCase())}</span><h2>${escapeHtml(title || payload.path || payload.id || "Trace record")}</h2><button type="button" data-native-action="close-inspector" aria-label="Close inspector">${icon("close")}</button></header><dl>${primitiveRows(payload)}</dl>${payload.diff ? diffMarkup(payload.diff) : ""}<pre>${escapeHtml(JSON.stringify(json, null, 2))}</pre>${type === "prompt" ? `<button type="button" class="native-secondary" data-native-action="reveal-prompt" data-trace-id="${escapeHtml(payload.id)}">Reveal stored redacted prompt</button>` : ""}</aside>`;
  }

  function renderTrace() {
    const overview = object(ui.traceOverview);
    const workflowStatus = object(object(snapshot().context).runtime).phase;
    const sectionTitles = { overview: "Advanced tracing", timeline: "Timeline", files: "Files", problems: "Problems", agents: "Agents & models", prompts: "Plans & prompts", context: "Context", changes: "Changes" };
    const content = traceSectionMarkup(ui.traceSection, object(ui.tracePayload));
    const category = ui.traceSection === "timeline" ? `<select data-native-trace-category aria-label="Timeline category"><option value="">All categories</option>${["workflow", "plans", "agents", "files", "problems", "context"].map((item) => `<option value="${item}" ${ui.traceCategory === item ? "selected" : ""}>${item[0].toUpperCase() + item.slice(1)}</option>`).join("")}</select>` : "";
    setContent(`<section class="native-page native-trace-page">${header({ eyebrow: ui.traceSection === "overview" ? "ADVANCED TRACING" : "PROJECT EVIDENCE", title: sectionTitles[ui.traceSection], description: "This project section owns the full canvas; exact durable records stay available in the inspector.", status: workflowStatus || overview.state || "empty", meta: overview.goal_id ? `${overview.provider || "provider"}/${overview.model || "model"} · ${String(overview.goal_id).slice(-8)}` : "No active run", actions: `<button type="button" class="native-secondary" data-native-action="export-trace">Export JSON</button>` })}<div class="native-trace-toolbar"><label>${icon("search")}<input type="search" value="${escapeHtml(ui.traceQuery)}" data-native-trace-search placeholder="Find file, agent, event…"></label>${category}</div><div class="native-trace-layout"><div class="native-trace-main">${content}</div>${traceInspector()}</div></section>`);
  }

  async function loadTrace(section = ui.traceSection) {
    ui.traceSection = section;
    ui.inspector = null;
    const current = ++ui.requestSequence;
    loading("Projecting durable trace evidence…");
    try {
      const overview = await ui.client.api("/advanced-tracing/overview");
      let payload;
      if (section === "overview") payload = { recent: await ui.client.api("/advanced-tracing/timeline?limit=14") };
      else if (section === "timeline") {
        const params = new URLSearchParams({ limit: "1000" });
        if (ui.traceCategory) params.set("category", ui.traceCategory);
        if (ui.traceQuery) params.set("query", ui.traceQuery);
        payload = await ui.client.api(`/advanced-tracing/timeline?${params}`);
        payload.history = await ui.client.api("/history?limit=240").catch(() => ({ items: [] }));
      } else payload = await ui.client.api(`/advanced-tracing/sections/${encodeURIComponent(section)}`);
      if (current !== ui.requestSequence || !["evidence", "timeline", "files", "problems", "prompts", "context"].includes(ui.view)) return;
      ui.traceOverview = overview;
      ui.tracePayload = payload;
      renderTrace();
    } catch (error) { problem(`${({ overview: "Advanced tracing", timeline: "Timeline", files: "Files", problems: "Problems", prompts: "Plans and prompts", context: "Context" })[section] || "Advanced tracing"} could not be loaded`, error, ui.view); }
  }

  async function handleAction(target) {
    const action = target.dataset.nativeAction;
    if (action === "retry-view") return open(target.dataset.view || ui.view, { force: true });
    if (action === "open-models") return ui.client.openModels();
    if (action === "workflow") {
      try { await ui.client.action(target.dataset.workflowAction); await open(ui.view, { force: true }); }
      catch (_) { /* The shared shell reports the exact failure. */ }
      return;
    }
    if (action === "plan-answer" || action === "plan-answer-free") {
      const value = action === "plan-answer" ? target.dataset.value : document.getElementById("nativePlanAnswer")?.value;
      if (!String(value || "").trim()) return ui.client.toast("Write an answer first.", true);
      await ui.client.api("/actions", { method: "POST", body: JSON.stringify({ action: "answer", target_id: target.dataset.question, action_fingerprint: target.dataset.question, value, source: "web" }) });
      ui.drafts.delete(`plan-answer:${target.dataset.question || "question"}`);
      await ui.client.refreshShell();
      return;
    }
    if (action === "plan-preview") {
      const plan = object(snapshot().plan);
      const documentValue = document.getElementById("nativePlanDocument")?.value.trim();
      if (!documentValue) return ui.client.toast("The plan document cannot be empty.", true);
      await ui.client.api("/plan/team-preview", { method: "POST", body: JSON.stringify({ base_revision: plan.revision, document: documentValue }) });
      ui.drafts.delete(`plan-document:${plan.revision}`);
      ui.client.toast("Execution preview updated.");
      await ui.client.refreshShell();
      return;
    }
    if (action === "plan-start") {
      const plan = object(snapshot().plan);
      const revision = plan.revision;
      const documentValue = document.getElementById("nativePlanDocument")?.value.trim();
      const savedDocument = String(plan.document || plan.summary || "").trim();
      if (documentValue && documentValue !== savedDocument) {
        ui.client.toast("Update the execution preview before starting this edited plan.", true);
        return;
      }
      ui.drafts.delete(`plan-document:${revision}`);
      return ui.client.approvePlan();
    }
    if (action === "open-trace-changes") return ui.client.navigate("evidence");
    if (action === "close-inspector") { ui.inspector = null; return renderTrace(); }
    if (action === "export-trace") {
      const payload = await ui.client.api("/advanced-tracing/export");
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob); link.download = `ga3bad-trace-${String(payload.session_id || "session").slice(0, 8)}.json`; link.click(); URL.revokeObjectURL(link.href);
      ui.client.toast("Trace export prepared.");
      return;
    }
    if (action === "reveal-prompt") {
      if (!window.confirm("Reveal the complete locally stored redacted prompt? Secrets and chain-of-thought remain unavailable.")) return;
      const overview = object(ui.traceOverview);
      const payload = await ui.client.api("/advanced-tracing/reveal", { method: "POST", body: JSON.stringify({ trace_id: target.dataset.traceId, goal_id: overview.goal_id || null, run_id: overview.run_id || null }) });
      ui.inspector = { type: "revealed prompt", payload, title: `${payload.id || "Prompt"} · stored redacted text` };
      renderTrace();
    }
  }

  async function handleClick(event) {
    const action = event.target.closest("[data-native-action]");
    if (action) {
      event.preventDefault();
      try { await handleAction(action); } catch (error) { ui.client.toast(error.message || "The action could not be completed.", true); }
      return;
    }
    const record = event.target.closest("[data-native-record]");
    if (record) { ui.inspector = ui.records.get(record.dataset.nativeRecord) || null; renderTrace(); return; }
    const file = event.target.closest("[data-native-diff-file]");
    if (file) { ui.diffFile = file.dataset.nativeDiffFile; renderDiff(); }
  }

  async function handleSubmit(event) {
    const form = event.target.closest("[data-native-form=plan-request]");
    if (!form) return;
    event.preventDefault();
    const request = document.getElementById("nativePlanRequest")?.value.trim();
    if (!request) return ui.client.toast("Describe the outcome first.", true);
    try {
      await ui.client.api("/plan/request", { method: "POST", body: JSON.stringify({ request }) });
      ui.drafts.delete("plan-request");
      ui.client.toast("Request saved. The plan is being written.");
      await ui.client.refreshShell();
    } catch (error) { ui.client.toast(error.message || "The plan request could not be sent.", true); }
  }

  async function handleChange(event) {
    if (event.target.matches("[data-native-diff-change]")) return loadDiff(event.target.value);
    if (event.target.matches("[data-native-trace-category]")) { ui.traceCategory = event.target.value; return loadTrace("timeline"); }
  }

  function handleInput(event) {
    if (event.target.matches("[data-native-draft]")) {
      ui.drafts.set(event.target.dataset.nativeDraft, event.target.value);
    }
    if (!event.target.matches("[data-native-trace-search]")) return;
    ui.traceQuery = event.target.value;
    clearTimeout(ui.searchTimer);
    ui.searchTimer = setTimeout(() => {
      if (ui.traceSection === "timeline") loadTrace("timeline");
      else renderTrace();
    }, 220);
  }

  function configure(client) {
    ui.client = client;
    ui.root = document.getElementById("nativeWorkspace");
    if (!ui.root || ui.bound) return;
    ui.bound = true;
    ui.root.addEventListener("click", handleClick);
    ui.root.addEventListener("submit", handleSubmit);
    ui.root.addEventListener("change", handleChange);
    ui.root.addEventListener("input", handleInput);
  }

  async function open(view, options = {}) {
    if (!ui.client || !ui.root) return;
    ui.view = view;
    const traceSections = { evidence: "overview", timeline: "timeline", files: "files", problems: "problems", prompts: "prompts", context: "context" };
    if (view === "plan") renderPlan();
    else if (["overview", "agents"].includes(view)) await renderLive(view);
    else if (view === "changes") await loadDiff();
    else if (traceSections[view]) await loadTrace(traceSections[view]);
  }

  window.GA3BADWorkspaces = { configure, open, renderPlan, renderLive, loadDiff, loadTrace };
})();
