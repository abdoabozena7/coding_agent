"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const pathParts = location.pathname.split("/").filter(Boolean);
const sessionId = pathParts[1] || "";
const csrf = decodeURIComponent((document.cookie.match(/(?:^|; )ga3bad_csrf=([^;]*)/) || [])[1] || "");
const workspaceViews = new Set(["chat", "plan", "overview", "agents", "timeline", "changes", "evidence", "files", "problems", "prompts", "context"]);
const workspaceAliases = { live: "overview", "show-diff": "changes", "advanced-tracing": "evidence" };
const normalizeWorkspaceView = (view) => {
  const normalized = workspaceAliases[String(view || "")] || String(view || "chat");
  return workspaceViews.has(normalized) ? normalized : "chat";
};
const requestedWorkspaceView = normalizeWorkspaceView(new URLSearchParams(location.search).get("view") || "chat");

const state = {
  context: null,
  thread: null,
  plan: null,
  agents: null,
  output: null,
  sessions: null,
  settings: null,
  sending: false,
  controlPending: false,
  boundaryPending: "",
  optimisticText: "",
  optimisticAttachments: [],
  attachments: [],
  visionCapability: null,
  visionProbe: null,
  refreshing: false,
  refreshQueued: false,
  eventSource: null,
  pollTimer: null,
  sseTimer: null,
  toastTimer: null,
  shouldFollow: true,
  todoOpen: false,
  architectureOpen: false,
  architectureStageId: null,
  architectureItemId: null,
  projectGate: new URLSearchParams(location.search).get("fresh") === "1",
  setup: {
    step: 0,
    projectId: "",
    projectPath: "",
    projectName: "",
    projectOptions: null,
    projectView: "sources",
    loadingProjects: false,
    projectLaunchId: "",
    protection: "",
    modelId: "",
    access: "",
    mode: "",
    catalog: null,
    loadingModels: false,
    applying: false,
    error: "",
  },
  newTask: new URLSearchParams(location.search).get("new") === "1",
  preWork: false,
  environmentAvailable: false,
  environmentPreference: null,
  rtl: false,
  theme: "dark",
  workspaceView: workspaceViews.has(requestedWorkspaceView) ? requestedWorkspaceView : "chat",
  workspaceSection: "",
  expandedProjects: new Set(),
  expandedChatLists: new Set(),
  switchingProject: "",
  newChatMenuOpen: false,
  openingProjectFolder: false,
};
const htmlCache = new WeakMap();

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#039;");
}

function icon(name, className = "") {
  return `<svg${className ? ` class="${className}"` : ""} aria-hidden="true"><use href="#i-${name}"></use></svg>`;
}

function compact(value, limit = 240) {
  const text = String(value ?? "").replace(/\s+/g, " ").trim();
  return text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
}

function replaceHtml(node, html) {
  if (!node || htmlCache.get(node) === html) return false;
  htmlCache.set(node, html);
  node.innerHTML = html;
  return true;
}

function replaceText(node, value) {
  const text = String(value ?? "");
  if (node && node.textContent !== text) node.textContent = text;
}

function activeContext() {
  return state.newTask ? {} : (state.context || {});
}

function currentRequiredAction(...kinds) {
  const action = activeContext().required_action;
  if (!action || action.owner && action.owner !== "user") return null;
  return kinds.includes(String(action.kind || "")) ? action : null;
}

function fingerprintsMatch(left, right) {
  const first = String(left || "");
  const second = String(right || "");
  return !first || !second || first === second;
}

function planApprovalAvailable(plan = {}) {
  const required = currentRequiredAction("approve_plan");
  if (!required) return false;
  const contextGoal = String(activeContext().goal?.id || "");
  const planGoal = String(plan.goal_id || "");
  if (contextGoal && planGoal && contextGoal !== planGoal) return false;
  if (plan.actionable === false) return false;
  if (plan.capabilities && !plan.capabilities.can_approve) return false;
  return fingerprintsMatch(required.fingerprint, plan.fingerprint);
}

function currentToolApproval(payload = {}) {
  const required = currentRequiredAction("allow_tool");
  const approval = activeContext().tool_approval;
  if (!required || !approval) return null;
  if (!fingerprintsMatch(required.fingerprint, approval.action_fingerprint)) return null;
  if (!fingerprintsMatch(approval.action_fingerprint, payload.action_fingerprint)) return null;
  return approval;
}

function currentRecoveryAction() {
  const required = currentRequiredAction("retry", "switch_model");
  const recovery = activeContext().provider_recovery;
  if (!required || recovery?.auto_resumable) return null;
  return required;
}

function currentPhase(context = activeContext()) {
  const goalStatus = String(context.goal?.status || "").toLowerCase();
  if (["completed", "cancelled"].includes(goalStatus)) {
    const terminalAt = Date.parse(context.goal?.updated_at || "");
    const laterConversation = Number.isFinite(terminalAt) && (state.thread?.items || []).some((item) => (
      ["user_message", "assistant_message"].includes(item.type)
      && Number.isFinite(Date.parse(item.created_at || ""))
      && Date.parse(item.created_at) > terminalAt
    ));
    return laterConversation ? "chat" : goalStatus;
  }
  const runtimePhase = String(context.runtime?.phase || context.phase || "").toLowerCase();
  if (context.goal?.provisional && ["", "ready", "idle"].includes(runtimePhase)) return goalStatus || "discovering";
  return runtimePhase || goalStatus || "ready";
}

function workerGuidanceAvailable() {
  const context = activeContext();
  const goalStatus = String(context.goal?.status || "").toLowerCase();
  return Boolean(context.goal && !["completed", "cancelled"].includes(goalStatus));
}

function statusLabel(value) {
  const key = String(value || "").toLowerCase();
  return ({
    awaiting_plan_approval: "Plan ready", awaiting_approval: "Plan ready",
    discovering: "Understanding", routing: "Understanding", planning: "Planning", preparing: "Preparing",
    running: "Working", working: "Working", active: "Working", executing: "Working",
    streaming: "Working", processing: "Working", starting: "Starting", in_progress: "Working",
    verifying: "Verifying", reviewing: "Reviewing", testing: "Testing", fixing: "Fixing",
    paused: "Paused", waiting: "Waiting", waiting_for_approval: "Approval needed",
    blocked: "Needs attention", failed: "Failed", recovering: "Recovering", retrying: "Retrying",
    completed: "Complete", done: "Complete", cancelled: "Stopped", pending: "Pending",
    ready: "Ready", queued: "Queued", idle: "Ready", chat: "Answered",
  })[key] || (key ? key.replaceAll("_", " ") : "Ready");
}

function statusTone(value) {
  const key = String(value || "").toLowerCase();
  if (["completed", "done", "verified", "integrated"].includes(key)) return "done";
  if (["blocked", "failed", "cancelled", "uncertain", "paused", "waiting_for_approval"].includes(key)) return "blocked";
  if (["running", "working", "active", "executing", "streaming", "processing", "started", "starting", "in_progress", "verifying", "reviewing", "testing", "fixing", "recovering", "retrying", "discovering", "routing", "planning"].includes(key)) return "running";
  return "pending";
}

function taskIcon(status) {
  const tone = statusTone(status);
  const name = tone === "done" ? "check" : tone === "running" ? "working" : tone === "blocked" ? "alert" : "circle";
  return `<span class="task-status-icon ${tone}">${icon(name)}</span>`;
}

function formatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(date);
}

function markdownInline(value) {
  return escapeHtml(value)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noreferrer">$1</a>');
}

function renderMarkdown(value) {
  const text = String(value || "").trim();
  if (!text) return "";
  const result = [];
  let cursor = 0;
  const codePattern = /```([\w.+-]*)\s*\n?([\s\S]*?)```/g;
  let match;
  const renderPlain = (plain) => {
    const blocks = plain.trim().split(/\n{2,}/).filter(Boolean);
    return blocks.map((block) => {
      const lines = block.split("\n");
      if (lines.every((line) => /^\s*[-*]\s+/.test(line))) {
        return `<ul>${lines.map((line) => `<li>${markdownInline(line.replace(/^\s*[-*]\s+/, ""))}</li>`).join("")}</ul>`;
      }
      if (lines.every((line) => /^\s*\d+[.)]\s+/.test(line))) {
        return `<ol>${lines.map((line) => `<li>${markdownInline(line.replace(/^\s*\d+[.)]\s+/, ""))}</li>`).join("")}</ol>`;
      }
      return `<p>${markdownInline(block).replaceAll("\n", "<br>")}</p>`;
    }).join("");
  };
  while ((match = codePattern.exec(text)) !== null) {
    if (match.index > cursor) result.push(renderPlain(text.slice(cursor, match.index)));
    result.push(`<pre><code>${escapeHtml(match[2])}</code></pre>`);
    cursor = match.index + match[0].length;
  }
  if (cursor < text.length) result.push(renderPlain(text.slice(cursor)));
  return result.join("");
}

async function api(path, options = {}) {
  const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}${path}`, {
    cache: "no-store",
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.method && options.method !== "GET" ? { "X-GA3BAD-CSRF": csrf } : {}),
      ...(options.headers || {}),
    },
  });
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("json") ? await response.json() : { error: await response.text() };
  if (!response.ok) {
    const error = new Error(payload.error || payload.detail || `Request failed (${response.status})`);
    error.status = response.status;
    error.code = payload.code || "request_failed";
    error.payload = payload;
    throw error;
  }
  return payload;
}

async function sessionsApi() {
  const response = await fetch("/api/sessions", { cache: "no-store" });
  if (!response.ok) throw new Error("Could not load project sessions.");
  return response.json();
}

function toast(message, error = false) {
  const node = $("#toast");
  node.textContent = message;
  node.classList.toggle("error", error);
  node.hidden = false;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => { node.hidden = true; }, 3600);
  $("#announce").textContent = message;
}

function dismissToast() {
  const node = $("#toast");
  clearTimeout(state.toastTimer);
  state.toastTimer = null;
  node.hidden = true;
  node.classList.remove("error");
  node.textContent = "";
}

function sessionUrl(view) {
  const normalized = normalizeWorkspaceView(view);
  const base = `/sessions/${encodeURIComponent(sessionId)}/chat`;
  return normalized === "chat" ? base : `${base}?view=${encodeURIComponent(normalized)}`;
}

function updateLinks() {
  const links = {
    menuPlan: "plan", menuTrace: "evidence",
  };
  Object.entries(links).forEach(([id, view]) => {
    const node = $(`#${id}`);
    if (node) node.href = sessionUrl(view);
  });
}

const workspaceCopy = {
  chat: { label: "", title: "Chat" },
  plan: { label: "Plan", title: "Plan" },
  overview: { label: "Overview", title: "Workflow overview" },
  agents: { label: "Agents", title: "Agents" },
  timeline: { label: "Timeline", title: "Timeline" },
  changes: { label: "Changes", title: "Changes" },
  evidence: { label: "Advanced tracing", title: "Advanced tracing" },
  files: { label: "Files", title: "File evidence" },
  problems: { label: "Problems", title: "Problems and recovery" },
  prompts: { label: "Plans & prompts", title: "Plans and prompts" },
  context: { label: "Context", title: "Context provenance" },
};

function applyTheme(theme, { persist = true } = {}) {
  state.theme = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = state.theme;
  document.documentElement.style.colorScheme = state.theme;
  const button = $("#themeButton");
  if (button) {
    const next = state.theme === "dark" ? "light" : "dark";
    button.setAttribute("aria-label", `Use ${next} theme`);
    button.title = `Use ${next} theme`;
    replaceHtml(button, icon(state.theme === "dark" ? "sun" : "moon"));
  }
  if (persist) {
    try { localStorage.setItem("ga3bad-theme", state.theme); }
    catch (_) { /* The active page still owns the chosen theme. */ }
  }
}

function renderWorkspaceChrome() {
  const view = state.workspaceView;
  const inChat = view === "chat";
  $("#app").classList.toggle("workspace-mode", !inChat);
  $("#conversationScroll").hidden = !inChat;
  $(".composer-zone").hidden = !inChat;
  $("#workspaceSurface").hidden = inChat;
  $("#viewLabel").hidden = inChat;
  replaceText($("#viewLabel"), workspaceCopy[view]?.label || "");
  $$('[data-workspace-view]').forEach((link) => {
    const selected = link.dataset.workspaceView === view;
    link.classList.toggle("selected", selected);
    link.setAttribute("aria-current", selected ? "page" : "false");
  });
  if (!inChat) {
    state.todoOpen = false;
    closeArchitecture();
    state.environmentPreference = "closed";
    $("#focusOutput").hidden = true;
    window.GA3BADWorkspaces?.open(view, { section: state.workspaceSection });
  }
  syncEnvironmentVisibility();
}

function navigateWorkspace(view, { replace = false, section = "", hash = "" } = {}) {
  const normalized = normalizeWorkspaceView(view);
  const requestedSection = section || hash || "";
  if (normalized === state.workspaceView) {
    if (normalized === "chat") $("#conversationScroll").scrollTo({ top: 0, behavior: "smooth" });
    else if (requestedSection) {
      state.workspaceSection = requestedSection;
      window.GA3BADWorkspaces?.open(normalized, { section: requestedSection, force: true });
    }
    toggleSidebar(false);
    return;
  }
  state.workspaceView = normalized;
  state.workspaceSection = requestedSection;
  const url = sessionUrl(normalized);
  history[replace ? "replaceState" : "pushState"]({ workspaceView: normalized }, "", url);
  renderWorkspaceChrome();
  renderThread();
  renderOutput();
  toggleSidebar(false);
  if (normalized === "chat") requestAnimationFrame(() => $("#composerInput").focus());
}

const projectSections = [
  ["chat", "Chat", "spark"],
  ["plan", "Plan", "plan"],
  ["overview", "Overview", "working"],
  ["agents", "Agents", "users"],
  ["timeline", "Timeline", "trace"],
  ["changes", "Changes", "terminal"],
  ["evidence", "Advanced tracing", "trace"],
  ["files", "Files", "file"],
  ["problems", "Problems", "alert"],
  ["prompts", "Plans & prompts", "book"],
  ["context", "Context", "search"],
];

function setNewChatMenu(open, { focus = false } = {}) {
  const next = Boolean(open);
  state.newChatMenuOpen = next;
  const menu = $("#newChatMenu");
  menu.hidden = !next;
  $("#newTask").setAttribute("aria-expanded", String(next));
  if (next && $("#app").classList.contains("rail-collapsed")) {
    $("#app").classList.remove("rail-collapsed");
  }
  if (next && focus) requestAnimationFrame(() => $("#newChatCurrent").focus());
}

function renderProjects() {
  const sessions = state.sessions || state.context?.project_sessions || {};
  const projects = Array.isArray(sessions.projects) ? sessions.projects : [];
  const project = projects.find((item) => item.active) || projects[0] || {};
  if (project.path && !state.expandedProjects.size) state.expandedProjects.add(project.path);
  replaceText($("#projectCount"), projects.length);
  const html = projects.map((item) => {
    const key = String(item.path || item.id || item.name || "project");
    const expanded = state.expandedProjects.has(key) || Boolean(item.active);
    const switching = state.switchingProject === key;
    // Keep the rail cheap even when the durable project registry is large.
    // A project's direct destinations are materialized when that project is
    // expanded; this still exposes every section without building thousands
    // of hidden links on first paint.
    const sections = expanded ? projectSections.map(([view, title, iconName]) => {
      const selected = Boolean(item.active && state.workspaceView === view);
      const attributes = item.active
        ? `href="${sessionUrl(view)}" data-workspace-view="${view}"`
        : `href="#" data-project-path="${escapeHtml(key)}" data-project-view="${view}"`;
      return `<a class="project-section ${selected ? "selected" : ""}" ${attributes} aria-current="${selected ? "page" : "false"}">${icon(iconName)}<span>${escapeHtml(title)}</span></a>`;
    }).join("") : "";
    const savedChats = Array.isArray(item.chats) ? item.chats.map((chat) => ({ ...chat })) : [];
    if (item.active && state.newTask) {
      savedChats.forEach((chat) => { chat.active = false; });
      savedChats.unshift({ id: "new", title: "New chat", status: "idle", active: true });
    }
    const chatLimit = state.expandedChatLists.has(key) ? 20 : 5;
    const visibleChats = savedChats.slice(0, chatLimit);
    const chats = expanded
      ? `<div class="project-chat-list"><span>CHATS</span>${visibleChats.map((chat) => `<div class="project-chat ${chat.active ? "active" : ""}" title="${escapeHtml(chat.title)}"><i class="${statusTone(chat.status)}"></i><span>${escapeHtml(chat.title)}</span></div>`).join("") || '<div class="project-chat-empty">No chats</div>'}${savedChats.length > chatLimit ? `<button type="button" class="project-chat-more" data-project-more-chats="${escapeHtml(key)}">Show more</button>` : ""}</div>`
      : "";
    const projectName = item.name || "Project";
    return `<section class="project-node ${item.active ? "active" : ""} ${expanded ? "expanded" : ""}"><button type="button" class="project-toggle" data-project-toggle="${escapeHtml(key)}" aria-expanded="${expanded}" title="${escapeHtml(item.path || projectName)}" aria-label="${escapeHtml(projectName)} project folder"><span>${icon("folder")}</span><strong>${escapeHtml(projectName)}</strong><small>${switching ? "Opening…" : item.active ? "Current folder" : item.running ? "Ready" : "Saved"}</small>${icon("chevron")}</button><div class="project-branches" ${expanded ? "" : "hidden"}><button type="button" class="project-new-chat" data-project-new-chat="${escapeHtml(key)}">${icon("compose")}<span>New chat in this project</span></button>${chats}<nav aria-label="${escapeHtml(projectName)} sections">${sections}</nav></div></section>`;
  }).join("");
  replaceHtml($("#projectTree"), html || `<div class="project-tree-empty">No saved projects yet</div>`);
  replaceText($("#projectName"), project.name || "Current project");
  replaceText($("#newChatCurrentName"), `In ${project.name || "the current project"}`);
  replaceText($("#newChatCurrentPath"), project.path || "Current folder");
  document.title = `${project.name || "GA3BAD"} · Chat`;
}

const setupSteps = [
  { eyebrow: "PROJECT", title: "Choose the project.", description: "Nothing can run until the workspace is explicit." },
  { eyebrow: "PROTECTION", title: "Choose project protection.", description: "Select how checkpoints can be recovered before any task starts." },
  { eyebrow: "MODEL", title: "Choose the model.", description: "The selected provider and model will own the next task." },
  { eyebrow: "ACCESS", title: "Choose the access level.", description: "This controls whether risky computer actions pause for approval." },
  { eyebrow: "WORKFLOW", title: "Choose the workflow.", description: "Execution starts directly; Ultra Plan keeps the explicit plan boundary." },
  { eyebrow: "REVIEW", title: "Review before starting.", description: "These deterministic settings will be applied before the prompt becomes available." },
];

function setupOption({ group, value, icon: iconName, title, detail, meta = "" }) {
  const selected = String(state.setup[group] || "") === String(value);
  return `<button class="setup-option ${selected ? "selected" : ""}" type="button" data-setup-group="${escapeHtml(group)}" data-setup-value="${escapeHtml(value)}" aria-pressed="${selected}"><span class="setup-option-icon">${icon(iconName)}</span><span class="setup-option-copy"><strong>${escapeHtml(title)}</strong><small>${escapeHtml(detail)}</small></span>${meta ? `<span class="setup-option-meta">${escapeHtml(meta)}</span>` : ""}<span class="setup-option-check">${selected ? icon("check") : ""}</span></button>`;
}

function selectedSetupModel() {
  return (state.setup.catalog?.models || []).find((model) => model.id === state.setup.modelId) || null;
}

function setupStepComplete() {
  return [
    Boolean(state.setup.projectId),
    Boolean(state.setup.protection),
    Boolean(state.setup.modelId),
    Boolean(state.setup.access),
    Boolean(state.setup.mode),
    Boolean(state.setup.projectId && state.setup.protection && state.setup.modelId && state.setup.access && state.setup.mode),
  ][state.setup.step];
}

async function loadSetupModels() {
  if (state.setup.catalog || state.setup.loadingModels) return;
  state.setup.loadingModels = true;
  renderProjectGate();
  try {
    state.setup.catalog = await api("/models");
  } catch (error) {
    state.setup.error = error.message || "Models could not be discovered.";
  } finally {
    state.setup.loadingModels = false;
    renderProjectGate();
  }
}

async function loadProjectOptions() {
  if (state.setup.projectOptions || state.setup.loadingProjects) return;
  state.setup.loadingProjects = true;
  renderProjectGate();
  try {
    state.setup.projectOptions = await api("/project-options");
  } catch (error) {
    state.setup.error = error.message || "Projects could not be loaded.";
  } finally {
    state.setup.loadingProjects = false;
    renderProjectGate();
  }
}

function projectDestination(baseUrl, view = "chat", newChat = false) {
  const target = new URL(baseUrl, location.href);
  const normalized = normalizeWorkspaceView(view);
  // The sidebar selection is already an explicit project choice.  `fresh=1`
  // belongs to terminal-launched entry URLs and would incorrectly reopen the
  // five-step project gate after an in-app project switch.
  target.searchParams.delete("fresh");
  if (normalized === "chat") target.searchParams.delete("view");
  else target.searchParams.set("view", normalized);
  if (newChat) target.searchParams.set("new", "1");
  else target.searchParams.delete("new");
  return target.href;
}

async function waitForProjectLaunch(launchId, view = "chat", newChat = false) {
  for (let attempt = 0; attempt < 180; attempt += 1) {
    const launch = await api(`/project-launch/${encodeURIComponent(launchId)}`);
    if (launch.status === "ready" && launch.url) {
      location.assign(projectDestination(launch.url, view, newChat));
      return true;
    }
    if (launch.status === "error") throw new Error(launch.error || "The project could not be opened.");
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  throw new Error("The selected project is taking too long to open. Try again.");
}

function beginNewChat() {
  setNewChatMenu(false);
  const status = String(state.context?.goal?.status || "").toLowerCase();
  if (state.context?.goal && !["completed", "cancelled"].includes(status)) {
    toast("Finish or stop the current chat before starting another one in this project.", true);
    navigateWorkspace("chat");
    return false;
  }
  navigateWorkspace("chat");
  state.newTask = true;
  const newUrl = new URL(sessionUrl("chat"), location.href);
  newUrl.searchParams.set("new", "1");
  history.replaceState({ workspaceView: "chat", newTask: true }, "", newUrl);
  state.todoOpen = false;
  state.environmentPreference = null;
  closeArchitecture();
  renderChrome();
  renderThread();
  renderOutput();
  $("#composerInput").value = "";
  state.attachments = [];
  renderAttachments();
  $("#composerInput").focus();
  toggleSidebar(false);
  return true;
}

async function openProjectFolder() {
  if (state.openingProjectFolder) return;
  setNewChatMenu(false);
  state.openingProjectFolder = true;
  toast("Choose a project folder. Nothing opens until you select one.");
  try {
    const result = await api("/project-select", {
      method: "POST",
      body: JSON.stringify({ source: "picker", path: null }),
    });
    if (result.status === "cancelled") {
      toast("No project folder selected.");
      return;
    }
    if (result.status === "ready" && result.url) {
      location.assign(projectDestination(result.url, "chat", true));
      return;
    }
    if (result.status === "opening" && result.launch_id) {
      await waitForProjectLaunch(result.launch_id, "chat", true);
      return;
    }
    if (result.current) {
      beginNewChat();
      return;
    }
    throw new Error("The selected folder did not return a usable project workspace.");
  } catch (error) {
    toast(error.message || "The project folder could not be opened.", true);
  } finally {
    state.openingProjectFolder = false;
  }
}

async function switchProject(path, view = "chat", { newChat = false } = {}) {
  const projects = (state.sessions?.projects || []);
  const current = projects.find((item) => item.active);
  if (String(current?.path || current?.id || "") === String(path)) {
    if (newChat) beginNewChat();
    else navigateWorkspace(view);
    return;
  }
  state.switchingProject = String(path);
  renderProjects();
  try {
    const result = await api("/project-select", {
      method: "POST",
      body: JSON.stringify({ source: "recent", path }),
    });
    if (result.status === "ready" && result.url) {
      location.assign(projectDestination(result.url, view, newChat));
      return;
    }
    if (result.status === "opening" && result.launch_id) {
      await waitForProjectLaunch(result.launch_id, view, newChat);
      return;
    }
    if (result.current) {
      if (newChat) beginNewChat();
      else navigateWorkspace(view);
      return;
    }
    throw new Error("The selected project did not return a usable workspace.");
  } catch (error) {
    state.switchingProject = "";
    renderProjects();
    toast(error.message || "The project could not be opened.", true);
  }
}

async function chooseProject(source, path = "") {
  if (state.setup.applying) return;
  state.setup.applying = true;
  state.setup.error = "";
  renderProjectGate();
  try {
    const result = await api("/project-select", {
      method: "POST",
      body: JSON.stringify({ source, path: path || null }),
    });
    if (result.status === "cancelled") {
      state.setup.applying = false;
      renderProjectGate();
      return;
    }
    if (result.status === "ready" && result.url) {
      location.assign(projectDestination(result.url));
      return;
    }
    if (result.status === "opening" && result.launch_id) {
      state.setup.projectLaunchId = result.launch_id;
      renderProjectGate();
      await waitForProjectLaunch(result.launch_id);
      return;
    }
    const project = result.project || {};
    state.setup.projectId = String(project.id || "");
    state.setup.projectPath = String(project.path || "");
    state.setup.projectName = String(project.name || "");
    state.setup.applying = false;
    renderProjectGate();
    focusSetupChoice();
  } catch (error) {
    state.setup.applying = false;
    state.setup.error = error.message || "The project could not be selected.";
    renderProjectGate();
    focusSetupChoice();
  }
}

function renderSetupChoices(project) {
  const step = state.setup.step;
  if (step === 0) {
    if (state.setup.projectLaunchId) return '<div class="setup-loading"><span class="send-loader"></span><strong>Opening the selected project…</strong><small>This window will move to the new workspace when it is ready.</small></div>';
    if (!state.setup.projectOptions && !state.setup.loadingProjects) setTimeout(loadProjectOptions, 0);
    if (state.setup.loadingProjects) return '<div class="setup-loading"><span class="send-loader"></span><strong>Loading your projects…</strong></div>';
    if (!state.setup.projectOptions) return `<div class="setup-error"><strong>Projects are unavailable.</strong><span>${escapeHtml(state.setup.error)}</span><button type="button" data-project-retry>Retry</button></div>`;
    const recent = state.setup.projectOptions.recent || [];
    if (state.setup.projectView === "recent") {
      const rows = recent.map((item) => setupOption({
        group: "projectId", value: item.id, icon: "folder", title: item.name || "Recent project",
        detail: item.path || "Saved project", meta: item.current ? "Current" : "Recent",
      })).join("");
      return `<button class="setup-option setup-option-back" type="button" data-project-source="sources"><span class="setup-option-icon">${icon("chevron")}</span><span class="setup-option-copy"><strong>Back to project sources</strong><small>Choose Recent, New Project, or the folder picker.</small></span><span class="setup-option-check"></span></button><div class="setup-choice-group"><span class="setup-choice-label">RECENT PROJECTS</span>${rows || `<p class="setup-empty">No recent projects yet.</p>`}</div>`;
    }
    const actions = [
      `<button class="setup-option setup-option-action" type="button" data-project-source="recent"><span class="setup-option-icon">${icon("working")}</span><span class="setup-option-copy"><strong>Recent projects</strong><small>${recent.length ? `${recent.length} saved project${recent.length === 1 ? "" : "s"} ready to open.` : "No saved projects yet."}</small></span><span class="setup-option-meta">${recent.length ? "Open" : "Empty"}</span><span class="setup-option-check">${icon("chevron")}</span></button>`,
      `<button class="setup-option setup-option-action" type="button" data-project-source="new"><span class="setup-option-icon">${icon("compose")}</span><span class="setup-option-copy"><strong>New project</strong><small>Create a clean folder inside ${escapeHtml(state.setup.projectOptions.projects_root || "the workspace")}</small></span><span class="setup-option-meta">New</span><span class="setup-option-check">${icon("chevron")}</span></button>`,
      `<button class="setup-option setup-option-action" type="button" data-project-source="picker"><span class="setup-option-icon">${icon("search")}</span><span class="setup-option-copy"><strong>Choose project</strong><small>Open the system folder picker and select any existing project.</small></span><span class="setup-option-meta">Picker</span><span class="setup-option-check">${icon("chevron")}</span></button>`,
    ].join("");
    return `<div class="setup-choice-group"><span class="setup-choice-label">PROJECT SOURCE</span>${actions}</div>`;
  }
  if (step === 1) {
    const current = String(state.settings?.protection?.configured_provider || "snapshot");
    return [
      setupOption({ group: "protection", value: "snapshot", icon: "shield", title: "Snapshot only", detail: "Keep recoverable runtime snapshots without Git setup.", meta: current === "snapshot" ? "Current" : "" }),
      setupOption({ group: "protection", value: "local_git", icon: "terminal", title: "Local Git", detail: "Create local checkpoints without pushing to a remote.", meta: current === "local_git" ? "Current" : "" }),
      setupOption({ group: "protection", value: "github", icon: "globe", title: "Private GitHub", detail: "Use local checkpoints and the authenticated private remote.", meta: current === "github" ? "Current" : "" }),
    ].join("");
  }
  if (step === 2) {
    if (!state.setup.catalog && !state.setup.loadingModels) setTimeout(loadSetupModels, 0);
    if (state.setup.loadingModels) return '<div class="setup-loading"><span class="send-loader"></span><strong>Checking available models…</strong></div>';
    if (!state.setup.catalog) return `<div class="setup-error"><strong>Models are unavailable.</strong><span>${escapeHtml(state.setup.error)}</span><button type="button" data-setup-retry>Retry</button></div>`;
    return (state.setup.catalog.models || []).map((model) => setupOption({
      group: "modelId", value: model.id, icon: model.execution_class === "local" ? "terminal" : "globe",
      title: model.display_name || model.model || model.id,
      detail: `${model.provider || "provider"} · ${String(model.execution_class || "runtime").replaceAll("_", " ")}`,
      meta: model.selected ? "Current" : "",
    })).join("") || '<div class="setup-error"><strong>No model was discovered.</strong><span>Check the configured provider, then retry.</span></div>';
  }
  if (step === 3) {
    const current = String(state.settings?.access_level || "normal");
    return [
      setupOption({ group: "access", value: "normal", icon: "shield", title: "Normal access", detail: "Ask before risky actions on this computer.", meta: current === "normal" ? "Current" : "" }),
      setupOption({ group: "access", value: "full", icon: "working", title: "Full access", detail: "Continue inside this project without repeated tool approvals.", meta: current === "full" ? "Current" : "" }),
    ].join("");
  }
  if (step === 4) {
    const current = String(state.settings?.mode || "execution");
    return [
      setupOption({ group: "mode", value: "execution", icon: "working", title: "Execution", detail: "Route the request and begin work after deterministic intake.", meta: current === "execution" ? "Current" : "" }),
      setupOption({ group: "mode", value: "ultra-plan", icon: "plan", title: "Ultra Plan", detail: "Review and approve the large plan before any workspace mutation.", meta: current === "ultra-plan" ? "Current" : "" }),
    ].join("");
  }
  const model = selectedSetupModel();
  const projectName = state.setup.projectName || project.name || "Selected project";
  const protectionLabels = { snapshot: "Snapshot only", local_git: "Local Git", github: "Private GitHub" };
  const summary = [
    ["Project", projectName],
    ["Protection", protectionLabels[state.setup.protection] || state.setup.protection],
    ["Model", model?.display_name || model?.model || state.setup.modelId],
    ["Access", state.setup.access === "full" ? "Full access" : "Normal access"],
    ["Workflow", state.setup.mode === "ultra-plan" ? "Ultra Plan" : "Execution"],
  ];
  return `<dl class="setup-review">${summary.map(([label, value]) => `<div><dt>${escapeHtml(label)}</dt><dd>${escapeHtml(value)}</dd></div>`).join("")}</dl>${state.setup.error ? `<div class="setup-error"><strong>Setup was not applied.</strong><span>${escapeHtml(state.setup.error)}</span></div>` : ""}`;
}

function renderProjectGate() {
  const gate = $("#projectGate");
  const project = ((state.sessions || state.context?.project_sessions || {}).projects || [])[0] || {};
  const visible = Boolean(state.projectGate);
  gate.hidden = !visible;
  $("#app").classList.toggle("project-gate-open", visible);
  if (!visible) return;
  const step = setupSteps[state.setup.step];
  replaceText($("#projectGateEyebrow"), step.eyebrow);
  replaceText($("#projectGateTitle"), step.title);
  replaceText($("#projectGateDescription"), step.description);
  replaceText($("#setupStepLabel"), state.setup.step < 5 ? `${state.setup.step + 1} / 5` : "Review");
  replaceHtml($("#setupProgressDots"), Array.from({ length: 5 }, (_, index) => `<i class="${index < state.setup.step ? "done" : index === state.setup.step ? "active" : ""}"></i>`).join(""));
  replaceHtml($("#setupChoices"), renderSetupChoices(project));
  const back = $("#setupBack");
  const next = $("#setupNext");
  back.hidden = state.setup.step === 0;
  back.disabled = state.setup.applying;
  next.disabled = !setupStepComplete() || state.setup.applying || state.setup.loadingModels;
  replaceText(next, state.setup.applying ? "Applying setup…" : state.setup.step === 5 ? "Start workspace" : "Continue");
  replaceText($("#projectGateNote"), state.setup.step === 5
    ? "The prompt stays locked until every selected setting is applied."
    : "Choose explicitly to continue. Nothing is inferred from an old task.");
}

function renderAgents() {
  const agents = state.newTask ? [] : (state.agents?.agents || []);
  const active = agents.filter((agent) => statusTone(agent.status) === "running");
  const dock = $("#agentDock");
  dock.hidden = !agents.length;
  replaceHtml($("#agentStack"), agents.slice(0, 3).map((agent) => {
    const label = String(agent.display_name || agent.name || "A").trim();
    const initials = label.split(/\s+/).slice(0, 2).map((part) => part[0]).join("").toUpperCase();
    return `<i class="agent-avatar ${statusTone(agent.status)}">${escapeHtml(initials || "A")}</i>`;
  }).join(""));
  replaceText($("#agentDockStatus"), active.length ? `${active.length} working` : `${agents.length} created`);
}

function architectureItem({ id, title, role, action, status = "ready", icon: iconName = "circle", interactive = true }) {
  return {
    id: String(id || title || "worker-item"),
    title: String(title || "Worker"),
    role: String(role || "Worker detail"),
    action: compact(action || "No activity has been recorded yet.", 220),
    status: String(status || "ready"),
    icon: iconName,
    interactive,
  };
}

function architectureStages() {
  const agents = state.newTask || !Array.isArray(state.agents?.agents)
    ? []
    : state.agents.agents;
  const tones = ["core", "plan", "work", "verify", "changes", "delivery"];
  const roleIcon = (agent) => {
    const role = `${agent.role || ""} ${agent.phase || ""}`.toLowerCase();
    if (/plan|architect/.test(role)) return "book";
    if (/test|verify|review|quality/.test(role)) return "check";
    if (/browser|front|ui|web/.test(role)) return "globe";
    if (/write|implement|edit|file/.test(role)) return "file";
    return "terminal";
  };
  return agents.map((agent, index) => {
    const name = agent.display_name || agent.name || agent.role || `Worker ${index + 1}`;
    const workerIcon = roleIcon(agent);
    const items = [];
    if (agent.task || agent.goal) items.push(architectureItem({
      id: `${agent.id}:task`, title: agent.task || "Assigned task",
      role: String(agent.role || agent.phase || "Worker").replaceAll("_", " "),
      action: agent.goal || agent.last_action || "Task accepted.", status: agent.status, icon: workerIcon,
    }));
    if (agent.last_action) items.push(architectureItem({
      id: `${agent.id}:activity`, title: "Latest activity", role: String(agent.phase || "Activity").replaceAll("_", " "),
      action: agent.last_action, status: agent.status, icon: "working",
    }));
    (agent.files_inspected || []).forEach((path, itemIndex) => items.push(architectureItem({
      id: `${agent.id}:read:${itemIndex}`, title: path, role: "Inspected source",
      action: "Read by this worker during the active task.", status: "completed", icon: "book",
    })));
    (agent.files_modifying || []).forEach((path, itemIndex) => items.push(architectureItem({
      id: `${agent.id}:write:${itemIndex}`, title: path, role: "Assigned write path",
      action: "Bound to this worker by the active task contract.", status: agent.status, icon: "file",
    })));
    (agent.logs || []).slice(-4).forEach((entry, itemIndex) => items.push(architectureItem({
      id: `${agent.id}:log:${itemIndex}`, title: entry.summary || entry.type || "Recorded activity",
      role: String(entry.type || "Worker log").replaceAll("_", " "),
      action: entry.timestamp || "Recorded in this task.", status: "completed", icon: "terminal",
    })));
    if (!items.length) items.push(architectureItem({
      id: `${agent.id}:status`, title: statusLabel(agent.status),
      role: String(agent.role || "Worker").replaceAll("_", " "),
      action: "This worker has been created; no activity has been recorded yet.",
      status: agent.status, icon: workerIcon, interactive: false,
    }));
    return {
      id: String(agent.id), name, icon: workerIcon, tone: tones[index % tones.length],
      view: "agents", summary: compact(agent.goal || agent.task || agent.last_action || "Worker created for this task.", 180),
      count: items.length, items, running: statusTone(agent.status) === "running",
    };
  });
}

function selectedArchitectureStage() {
  return architectureStages().find((stage) => stage.id === state.architectureStageId) || null;
}

function renderArchitecture() {
  const stages = architectureStages();
  const visibleStages = stages.slice(0, 6);
  const wrap = $("#architectureWrap");
  const dock = $("#architectureDock");
  const app = $("#app");
  wrap.hidden = !stages.length;
  if (!stages.length) {
    state.architectureOpen = false;
    state.architectureStageId = null;
    state.architectureItemId = null;
    app.classList.remove("orchestration-open");
    replaceHtml($("#architectureStages"), "");
    return;
  }
  const selected = visibleStages.find((stage) => stage.id === state.architectureStageId) || null;
  const selectedItem = selected?.items.find((item) => item.id === state.architectureItemId) || null;
  const canGuide = workerGuidanceAvailable();
  if (!selected) {
    state.architectureStageId = null;
    state.architectureItemId = null;
  } else if (!selectedItem) state.architectureItemId = null;
  dock.classList.toggle("expanded", state.architectureOpen);
  dock.setAttribute("aria-expanded", String(state.architectureOpen));
  dock.dataset.workerCount = String(Math.min(4, visibleStages.length));
  app.classList.toggle("orchestration-open", state.architectureOpen);
  const hiddenCount = Math.max(0, stages.length - 4);
  const hidden = $("#architectureHiddenCount");
  replaceText(hidden, hiddenCount ? `+${hiddenCount}` : "");
  hidden.hidden = !hiddenCount;
  replaceHtml($("#architectureStages"), visibleStages.map((stage, index) => {
    const activity = stage.running ? "LIVE" : stage.count;
    return `<button class="architecture-stage worker-${index + 1} ${stage.running ? "running" : ""} ${selected?.id === stage.id ? "selected" : ""}" type="button" data-architecture-stage="${escapeHtml(stage.id)}" aria-label="Open ${escapeHtml(stage.name)}"><span class="architecture-avatar">${icon(stage.icon)}<i class="architecture-activity">${escapeHtml(activity)}</i></span><span class="architecture-stage-name">${escapeHtml(stage.name)}</span><span class="architecture-stage-count">${stage.count} ${stage.count === 1 ? "item" : "items"}</span></button>`;
  }).join(""));

  const popupOpen = state.architectureOpen && Boolean(selected);
  $("#architecturePopupBackdrop").classList.toggle("open", popupOpen);
  $("#architecturePopup").classList.toggle("open", popupOpen);
  if (selected) {
    $("#architecturePopupIcon").className = `architecture-popup-icon tone-${selected.tone}`;
    replaceHtml($("#architecturePopupIcon"), icon(selected.icon));
    replaceText($("#architecturePopupTitle"), selected.name);
    replaceText($("#architecturePopupSummary"), selected.summary);
    replaceHtml($("#architectureItems"), selected.items.map((item) => {
      const interactive = item.interactive && canGuide;
      return `<button class="architecture-item ${state.architectureItemId === item.id ? "selected" : ""}" type="button" data-architecture-item="${escapeHtml(item.id)}" ${interactive ? "" : "disabled"}><span class="architecture-item-icon tone-${selected.tone}">${icon(item.icon)}</span><span class="architecture-item-copy"><div><strong>${escapeHtml(item.title)}</strong><span class="architecture-status">${escapeHtml(statusLabel(item.status))}</span></div><p>${escapeHtml(item.role)}</p><p>${escapeHtml(item.action)}</p></span>${interactive ? icon("chevron") : ""}</button>`;
    }).join(""));
  } else {
    replaceHtml($("#architectureItems"), "");
  }

  const footer = $("#architectureFooter");
  footer.disabled = !selected;
  replaceText(footer, selected ? (canGuide ? "Open live work" : "Open worker history") : "Select a worker");
  replaceText($("#architectureSubtitle"), canGuide ? "Active task roles and services" : "Saved roles and evidence from this task");
  replaceText($(".architecture-helper"), canGuide ? "Guidance stays inside the active task." : "Worker history is read only for this finished task.");
  const command = $("#architectureCommand");
  command.hidden = !selectedItem || !canGuide;
  command.className = `architecture-command${selectedItem && canGuide ? ` open tone-${selected.tone}` : ""}`;
  $("#architectureCommandIcon").className = `architecture-command-icon${selected ? ` tone-${selected.tone}` : ""}`;
  replaceHtml($("#architectureCommandIcon"), selectedItem ? icon(selectedItem.icon) : "");
  $("#architectureCommandInput").placeholder = selectedItem && canGuide ? `Add guidance for ${selectedItem.title}…` : "Add guidance…";
  $("#architectureCommandInput").disabled = !canGuide;
  $("#architectureCommandSend").disabled = !selectedItem || !canGuide || !$("#architectureCommandInput").value.trim();
}

function openArchitecture() {
  if (!architectureStages().length) return;
  state.todoOpen = false;
  state.architectureOpen = true;
  state.architectureStageId = null;
  state.architectureItemId = null;
  renderTodo();
  renderArchitecture();
}

function closeArchitecture() {
  state.architectureOpen = false;
  state.architectureStageId = null;
  state.architectureItemId = null;
  $("#architectureCommandInput").value = "";
  renderArchitecture();
}

function closeArchitecturePopup() {
  state.architectureStageId = null;
  state.architectureItemId = null;
  $("#architectureCommandInput").value = "";
  renderArchitecture();
}

function renderChrome() {
  const context = activeContext();
  const runtime = context.runtime || {};
  const phase = currentPhase(context);
  const header = $("#headerStatus");
  header.classList.toggle("offline", state.thread?.connection !== "connected");
  replaceHtml(header, `<i></i>${escapeHtml(statusLabel(phase))}`);
  replaceText($("#modelName"), runtime.model || state.settings?.model?.model || "Model");
  replaceText($("#accessLabel"), `${String(state.settings?.access_level || "normal").replaceAll("_", " ")} access`);
  const badge = Number(context.navigation?.plan?.badge || 0);
  const planBadge = $("#planBadge");
  if (planBadge) {
    planBadge.hidden = !badge;
    planBadge.textContent = String(badge || "");
  }
  renderProjectGate();
  renderProjects();
  renderAgents();
  renderQuestionPrompt();
  renderTodo();
  renderArchitecture();
  renderWorkspaceChrome();
}

function isInternalMessage(item) {
  const content = String(item.payload?.content || "").trim();
  return /^(HARNESS NO-PROGRESS GATE|FINAL HANDOFF REQUIRED|SYSTEM CORRECTION|CURRENT ACTION WORKFLOW)/.test(content);
}

function renderUser(item) {
  const attachments = Array.isArray(item.payload?.attachments) ? item.payload.attachments : [];
  const files = attachments.map((attachment) => `<span class="message-attachment">${icon("image")}<span>${escapeHtml(attachment.filename || "Image")}</span></span>`).join("");
  return `<article class="thread-group user-turn" data-item-id="${escapeHtml(item.item_id)}"><div class="user-bubble">${files ? `<div class="message-attachments">${files}</div>` : ""}${escapeHtml(item.payload?.content || "")}</div></article>`;
}

function renderAssistant(item) {
  const content = String(item.payload?.content || "");
  if (!content.trim()) return "";
  return `<article class="thread-group assistant-turn" data-item-id="${escapeHtml(item.item_id)}"><div class="assistant-mark">${icon("spark")}</div><div class="message-content">${renderMarkdown(content)}</div></article>`;
}

function toolInfo(item) {
  const payload = item.payload || {};
  const name = String(payload.name || payload.tool || payload.event_type || "tool").toLowerCase();
  const haystack = `${name} ${payload.phase || ""} ${payload.summary || ""}`.toLowerCase();
  // Prefer the canonical tool identity. A read_file call made during an
  // inspection phase is still a file read, and a run_command that launches a
  // browser check is still the executor. Summary text is only the fallback.
  if (/write|edit|patch|apply|create|save|diff|modify/.test(name)) return { icon: "edit", tone: "write", category: "Workspace change", loader: "bar" };
  if (/read|open_file/.test(name)) return { icon: "book", tone: "read", category: "Project files", loader: "bar" };
  if (/browser|preview|url|web|screenshot|navigate/.test(name)) return { icon: "globe", tone: "web", category: "Browser", loader: "dots" };
  if (/grep|search|inspect|scan|find|list/.test(name)) return { icon: "search", tone: "search", category: "Search", loader: "bar" };
  if (/test|verify|check|review|lint|quality/.test(name)) return { icon: "check", tone: "verify", category: "Verification", loader: "grid" };
  if (/delegate|handoff|subagent|worker|agent/.test(name)) return { icon: "handoff", tone: "delegate", category: "Coordination", loader: "dots" };
  if (/plan|architect|reason|semantic|intake/.test(name)) return { icon: "plan", tone: "plan", category: "Planning", loader: "dots" };
  if (/code|exec|command|shell|terminal|process|run/.test(name)) return { icon: "code", tone: "command", category: "Executor", loader: "grid" };
  if (/delegate|handoff|subagent|worker|agent/.test(haystack)) return { icon: "handoff", tone: "delegate", category: "Coordination", loader: "dots" };
  if (/plan|architect|reason|semantic|intake/.test(haystack)) return { icon: "plan", tone: "plan", category: "Planning", loader: "dots" };
  if (/write|edit|patch|apply|create|save|diff|modify/.test(haystack)) return { icon: "edit", tone: "write", category: "Workspace change", loader: "bar" };
  if (/test|verify|check|review|lint|quality/.test(haystack)) return { icon: "check", tone: "verify", category: "Verification", loader: "grid" };
  if (/browser|preview|url|web|screenshot|navigate/.test(haystack)) return { icon: "globe", tone: "web", category: "Browser", loader: "dots" };
  if (/grep|search|inspect|scan|find|list/.test(haystack)) return { icon: "search", tone: "search", category: "Search", loader: "bar" };
  if (/read|open_file|source/.test(haystack)) return { icon: "book", tone: "read", category: "Project files", loader: "bar" };
  if (/code|exec|command|shell|terminal|process|run/.test(haystack)) return { icon: "code", tone: "command", category: "Executor", loader: "grid" };
  return { icon: "terminal", tone: "command", category: "Tool", loader: "dots" };
}

function toolTitle(item) {
  const payload = item.payload || {};
  const summary = compact(payload.summary || "", 170);
  if (summary && !/^tool[_ .-]?result$/i.test(summary)) return summary;
  const name = String(payload.name || payload.tool || payload.event_type || "Tool step").replaceAll("_", " ").replaceAll(".", " ");
  return name.replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function aiLoader(variant = "dots", label = "Working") {
  const kind = ["dots", "bar", "grid"].includes(variant) ? variant : "dots";
  const cells = kind === "grid" ? "<i></i>".repeat(9) : kind === "dots" ? "<i></i>".repeat(3) : "<i></i>";
  return `<span class="ai-loader ai-loader-${kind}" role="status" aria-label="${escapeHtml(label)}">${cells}<span class="sr-only">${escapeHtml(label)}</span></span>`;
}

function renderActivity(items) {
  const unique = [];
  const seen = new Map();
  items.forEach((item) => {
    const key = `${toolTitle(item)}:${toolInfo(item).category}`;
    if (seen.has(key)) unique[seen.get(key)] = item;
    else { seen.set(key, unique.length); unique.push(item); }
  });
  const working = unique.some((item) => statusTone(item.payload?.status) === "running");
  const stack = unique.slice(0, 4).map((item) => {
    const info = toolInfo(item);
    const active = statusTone(item.payload?.status) === "running";
    return `<i class="stacked-tool ${info.tone} ${active ? "running" : ""}">${icon(info.icon)}</i>`;
  }).join("");
  const rows = unique.map((item, index) => {
    const info = toolInfo(item);
    const tone = statusTone(item.payload?.status);
    const active = tone === "running";
    const title = toolTitle(item);
    return `<div class="activity-item ${tone}"><div class="activity-icon-col"><span class="activity-icon ${info.tone}">${icon(info.icon)}</span>${index < unique.length - 1 ? '<i class="activity-line"></i>' : ""}</div><div class="activity-copy"><div class="activity-title"><strong>${escapeHtml(title)}</strong>${active ? aiLoader(info.loader, `${title} is working`) : ""}</div><small>${escapeHtml(info.category)} · ${escapeHtml(statusLabel(item.payload?.status || "recorded"))}</small></div></div>`;
  }).join("");
  const verb = working ? "Using" : "Used";
  return `<details class="thread-group activity-group ${working ? "working" : ""}"${working ? " open" : ""}><summary><span class="tool-stack">${stack}</span><span>${verb} ${unique.length} tool${unique.length === 1 ? "" : "s"}</span>${working ? aiLoader("dots", "Tools are working") : ""}${icon("chevron", "activity-chevron")}</summary><div class="activity-list">${rows}</div></details>`;
}

function reasoningVisual(payload) {
  const text = `${payload.actor_kind || ""} ${payload.execution_mode || ""} ${payload.target || ""} ${payload.decision || ""}`.toLowerCase();
  if (/delegate|worker|agent|handoff/.test(text)) return { icon: "handoff", tone: "delegate", label: "Worker" };
  if (/review|verify|test|check|evidence/.test(text)) return { icon: "check", tone: "verify", label: "Verify" };
  if (/browser|image|screenshot|visual/.test(text)) return { icon: "globe", tone: "web", label: "Inspect" };
  if (/file|read|search|inspect/.test(text)) return { icon: "search", tone: "search", label: "Inspect" };
  if (/plan|architect|semantic/.test(text)) return { icon: "plan", tone: "plan", label: "Plan" };
  return { icon: "code", tone: "command", label: "Execute" };
}

function renderReasoningCycle(item) {
  const payload = item.payload || {};
  const visual = reasoningVisual(payload);
  const active = Boolean(payload.active);
  const actions = Array.isArray(payload.actions) ? payload.actions : [];
  const actionRows = actions.map((action) => {
    const kind = String(action.entity_kind || "action").replaceAll("_", " ");
    const actionVisual = reasoningVisual({ ...payload, target: `${kind} ${action.relation || ""}` });
    return `<li><span class="reasoning-action-icon ${actionVisual.tone}">${icon(actionVisual.icon)}</span><div><strong>${escapeHtml(kind.replace(/\b\w/g, (letter) => letter.toUpperCase()))}</strong><small>${escapeHtml(String(action.relation || "executed").replaceAll("_", " "))}</small></div></li>`;
  }).join("");
  const result = String(payload.observed_result || "").trim();
  const verification = String(payload.verification || "").trim();
  const stateLabel = active ? "Working" : statusLabel(payload.verdict || payload.state || "recorded");
  return `<details class="thread-group reasoning-cycle ${active ? "working" : "complete"}" data-item-id="${escapeHtml(item.item_id)}"${active ? " open" : ""}><summary><span class="reasoning-main-icon ${visual.tone}">${icon(visual.icon)}</span><span class="reasoning-summary"><strong>${escapeHtml(payload.decision || "Operational step")}</strong><small>${escapeHtml(visual.label)} · ${escapeHtml(stateLabel)}</small></span>${active ? aiLoader("dots", "Reasoning step is working") : icon("chevron", "reasoning-chevron")}</summary><div class="reasoning-body"><p class="reasoning-basis">${escapeHtml(payload.basis || "The active checkpoint requires this step.")}</p>${actionRows ? `<ol>${actionRows}</ol>` : ""}${verification ? `<div class="reasoning-verification"><span>${icon("check")}</span><div><strong>Verification</strong><p>${escapeHtml(verification)}</p></div></div>` : ""}${result ? `<div class="reasoning-result ${escapeHtml(String(payload.verdict || payload.state || ""))}"><span>${icon(payload.verdict === "failed" ? "terminal" : "check")}</span><div><strong>${escapeHtml(statusLabel(payload.verdict || payload.state || "Result"))}</strong><p>${escapeHtml(result)}</p></div></div>` : ""}</div></details>`;
}

function renderTodo() {
  const context = activeContext();
  const todo = context.todo || {};
  const currentPlan = context.current_plan || {};
  const hasApprovedPlan = Boolean(currentPlan.approved_revision || todo.approved_plan_revision);
  const items = hasApprovedPlan && Array.isArray(todo.items) ? todo.items.slice(0, 12) : [];
  const dock = $("#todoDock");
  if (!items.length) {
    dock.hidden = true;
    $("#app").classList.remove("todo-open");
    return;
  }
  dock.hidden = false;
  const currentIndex = items.findIndex((item) => statusTone(item.status) !== "done");
  const step = currentIndex < 0 ? items.length : currentIndex + 1;
  const done = items.filter((item) => statusTone(item.status) === "done").length;
  replaceText($("#todoLabel"), `Step ${step} / ${items.length}`);
  replaceHtml($("#todoItems"), items.map((item, index) => {
    const status = item.status || "pending";
    const tone = statusTone(status);
    const title = item.title || item.name || `Step ${index + 1}`;
    return `<li class="todo-item ${tone}">${taskIcon(status)}<span>${escapeHtml(title)}</span></li>`;
  }).join(""));
  const trigger = $("#todoTrigger");
  trigger.classList.toggle("done", done === items.length);
  trigger.classList.toggle("working", currentIndex >= 0 && statusTone(items[currentIndex]?.status) === "running");
  trigger.setAttribute("aria-expanded", String(state.todoOpen));
  $("#todoPopover").hidden = !state.todoOpen;
  $("#app").classList.toggle("todo-open", state.todoOpen);
}

function renderStatus(item) {
  const payload = item.payload || {};
  const phase = payload.phase || payload.status || "ready";
  const required = currentRecoveryAction();
  // A durable user-owned recovery boundary is authoritative over a stale
  // historical "retrying" event. Otherwise the status looks active and hides
  // the very controls required to continue the saved stage.
  const tone = required ? "blocked" : statusTone(phase);
  const active = tone === "running";
  // A provider recovery object can describe either an automatic retry or a
  // saved user boundary. Only the automatic case suppresses controls.
  const retryPending = state.boundaryPending === "retry";
  const replanPending = state.boundaryPending === "replan";
  const canReplan = (required?.alternatives || []).some((item) => item.kind === "replan");
  const controls = tone === "blocked" && required
    ? required.kind === "switch_model"
      ? '<button class="primary-action" type="button" data-action="models">Change model and continue</button>'
      : `<button class="primary-action" type="button" data-action="retry" ${retryPending || replanPending ? "disabled" : ""}>${retryPending ? "Retrying…" : "Retry saved stage"}</button>${canReplan ? `<button class="secondary-action" type="button" data-action="replan" ${retryPending || replanPending ? "disabled" : ""}>${replanPending ? "Replanning…" : "Replan with guidance"}</button>` : ""}${(required.alternatives || []).some((item) => item.kind === "switch_model") ? '<button class="secondary-action" type="button" data-action="models">Change model</button>' : ""}`
    : "";
  const retryAt = payload.retry_not_before ? formatTime(Number(payload.retry_not_before) * 1000) : "";
  const retryDetail = String(phase).toLowerCase() === "recovering" && retryAt ? ` Next attempt: ${retryAt}.` : "";
  const recoveryMeta = String(phase).toLowerCase() === "recovering"
    ? [payload.stage && `Stage ${String(payload.stage).replaceAll("_", " ")}`, payload.strategy && `Strategy ${String(payload.strategy).replaceAll("_", " ")}`, payload.next_model && `Next cloud ${payload.next_model}`].filter(Boolean).join(" · ")
    : "";
  const indicator = active ? aiLoader("dots", `${statusLabel(phase)} in progress`) : '<i class="live-dot"></i>';
  return `<section class="thread-group work-status ${tone}"><header><strong>${indicator}${escapeHtml(statusLabel(phase))}${payload.model ? ` · ${escapeHtml(payload.model)}` : ""}</strong><small>${escapeHtml(formatTime(item.created_at))}</small></header><p>${escapeHtml((payload.reason || "The workspace is ready.") + retryDetail)}</p>${recoveryMeta ? `<small class="recovery-meta">${escapeHtml(recoveryMeta)}</small>` : ""}${active ? aiLoader(/verif|test|review/.test(String(phase).toLowerCase()) ? "grid" : "bar", `${statusLabel(phase)} activity`) : ""}${controls ? `<div class="status-actions">${controls}</div>` : ""}</section>`;
}

function renderApproval(item) {
  const payload = item.payload || {};
  const approval = payload.pending ? currentToolApproval(payload) : null;
  if (!approval) return "";
  const pending = state.boundaryPending.startsWith("tool:");
  const fingerprint = approval.action_fingerprint || payload.action_fingerprint || "";
  return `<section class="thread-group boundary-card"><h3>${icon("shield")} Allow ${escapeHtml(String(approval.tool || payload.tool || "this action").replaceAll("_", " "))}?</h3><p>The workflow is paused before this computer action. The exact approval remains bound to this request.</p><div class="boundary-actions"><button class="primary-action" type="button" data-action="allow-tool" data-fingerprint="${escapeHtml(fingerprint)}" ${pending ? "disabled" : ""}>${pending ? "Applying…" : "Allow once"}</button><button class="secondary-action" type="button" data-action="allow-session" data-fingerprint="${escapeHtml(fingerprint)}" ${pending ? "disabled" : ""}>Allow this session</button><button class="danger-action" type="button" data-action="deny-tool" data-fingerprint="${escapeHtml(fingerprint)}" ${pending ? "disabled" : ""}>Deny</button></div></section>`;
}

function renderPlanReview(item) {
  const payload = item.payload || {};
  const plan = state.plan?.goal_id === payload.goal_id ? state.plan : payload;
  if (!planApprovalAvailable(plan)) return "";
  const required = currentRequiredAction("approve_plan");
  const canReplan = (required?.alternatives || []).some((entry) => entry.kind === "replan");
  const tasks = (plan.tasks || payload.tasks || []).slice(0, 12);
  const rows = tasks.map((task, index) => `<li><span>${index + 1}</span><div><strong>${escapeHtml(task.title || task.name || `Step ${index + 1}`)}</strong>${task.description ? `<small>${escapeHtml(compact(task.description, 240))}</small>` : ""}</div></li>`).join("");
  const pending = state.boundaryPending === "approve_plan";
  const replanning = state.boundaryPending === "replan";
  return `<section class="thread-group plan-review"><header><span>${icon("book")}</span><div><small>PLAN READY</small><h3>${escapeHtml(plan.summary || payload.summary || "Review the execution plan")}</h3></div></header>${rows ? `<ol>${rows}</ol>` : ""}<div class="boundary-actions"><a class="secondary-action" href="${sessionUrl("plan")}" data-workspace-view="plan">Review &amp; edit</a>${canReplan ? `<button class="secondary-action" type="button" data-action="replan" ${pending || replanning ? "disabled" : ""}>${replanning ? "Replanning…" : "Replan with guidance"}</button>` : ""}<button class="primary-action" type="button" data-action="approve-plan" ${pending || replanning ? "disabled" : ""}>${pending ? "Starting…" : "Approve &amp; work"}</button></div></section>`;
}

function renderRecovery(item) {
  const payload = item.payload || {};
  const recoveryState = String(payload.state || "").toLowerCase();
  const required = currentRecoveryAction();
  if (!required || payload.auto_resumable || ["recovering", "retrying", "waiting"].includes(recoveryState)) return "";
  const retryPending = state.boundaryPending === "retry";
  const replanPending = state.boundaryPending === "replan";
  const canReplan = (required?.alternatives || []).some((item) => item.kind === "replan");
  const actions = required.kind === "switch_model"
    ? '<button class="primary-action" type="button" data-action="models">Change model and continue</button>'
    : `<button class="primary-action" type="button" data-action="retry" ${retryPending || replanPending ? "disabled" : ""}>${retryPending ? "Retrying…" : "Retry"}</button>${canReplan ? `<button class="secondary-action" type="button" data-action="replan" ${retryPending || replanPending ? "disabled" : ""}>${replanPending ? "Replanning…" : "Replan with guidance"}</button>` : ""}${(required.alternatives || []).some((item) => item.kind === "switch_model") ? '<button class="secondary-action" type="button" data-action="models">Change model</button>' : ""}`;
  const statusOwnsAction = (state.thread?.items || []).some((entry) => entry.type === "workflow_status");
  return `<section class="thread-group boundary-card"><h3>${icon("wifi")} ${escapeHtml(payload.title || "Saved recovery checkpoint")}</h3><p>${escapeHtml(payload.message || payload.error || payload.summary || "The exact request is preserved and can continue from this stage.")}</p>${statusOwnsAction ? "" : `<div class="boundary-actions">${actions}</div>`}</section>`;
}

function renderCompletion(item) {
  const payload = item.payload || {};
  return `<section class="thread-group boundary-card completion-note"><h3>${icon("check")} ${escapeHtml(statusLabel(payload.status || "completed"))}</h3><p>${escapeHtml(payload.summary || "Workflow finished.")}</p><div class="boundary-actions"><a class="secondary-action" href="${sessionUrl("changes")}" data-workspace-view="changes">View changes</a></div></section>`;
}

function renderChangeSet(item) {
  const payload = item.payload || {};
  const files = Array.isArray(payload.files) ? payload.files : [];
  return `<section class="thread-group boundary-card"><h3>${icon("file")} ${files.length} changed file${files.length === 1 ? "" : "s"} recorded</h3><p>Checkpoint ${escapeHtml(String(payload.checkpoint_id || "").slice(-8))} is ready to inspect.</p><div class="boundary-actions"><a class="secondary-action" href="${sessionUrl("changes")}" data-workspace-view="changes">Review changes</a></div></section>`;
}

function renderThread() {
  const scroll = $("#conversationScroll");
  const nearBottom = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 150;
  const openDetails = new Set($$("details[open]", $("#thread")).map((node) => node.dataset.itemId || node.querySelector("summary")?.textContent));
  const projectedItems = (state.newTask ? [] : (state.thread?.items || [])).filter((item) => !isInternalMessage(item));
  const completions = projectedItems.filter((item) => item.type === "completion");
  const items = projectedItems.filter((item) => item.type !== "completion");
  completions.forEach((completion) => {
    const completedAt = Date.parse(completion.created_at || "");
    const hasLaterTurn = Number.isFinite(completedAt) && items.some((item) => (
      ["user_message", "assistant_message"].includes(item.type)
      && Number.isFinite(Date.parse(item.created_at || ""))
      && Date.parse(item.created_at) > completedAt
    ));
    if (!hasLaterTurn) items.push(completion);
  });
  const visibleMessages = items.filter((item) => ["user_message", "assistant_message"].includes(item.type) && String(item.payload?.content || "").trim());
  const preWork = state.workspaceView === "chat" && !state.sending && !state.optimisticText && (
    state.newTask || (!activeContext().goal && visibleMessages.length === 0)
  );
  state.preWork = preWork;
  $("#app").classList.toggle("pre-work", preWork);
  $("#composerInput").placeholder = preWork ? "Ask anything..." : "Do anything";
  updateSendButton();
  $("#emptyState").hidden = preWork || visibleMessages.length > 0 || Boolean(state.optimisticText) || Boolean(activeContext().goal);
  $("#thread").hidden = !$("#emptyState").hidden;
  let html = "";
  let index = 0;
  let latestStatus = null;
  let hasCompletion = false;
  while (index < items.length) {
    const item = items[index];
    if (item.type === "workflow_status") { latestStatus = item; index += 1; continue; }
    if (item.type === "tool_run") {
      const group = [];
      while (index < items.length) {
        const candidate = items[index];
        if (candidate.type === "tool_run") { group.push(candidate); index += 1; continue; }
        if (candidate.type === "review" || (candidate.type === "approval" && !candidate.payload?.pending)) { index += 1; continue; }
        break;
      }
      html += renderActivity(group);
      continue;
    }
    if (item.type === "user_message") html += renderUser(item);
    else if (item.type === "assistant_message") html += renderAssistant(item);
    else if (item.type === "plan") html += renderPlanReview(item);
    else if (item.type === "approval") html += renderApproval(item);
    else if (item.type === "recovery") html += renderRecovery(item);
    else if (item.type === "reasoning_cycle") html += renderReasoningCycle(item);
    else if (item.type === "completion") { html += renderCompletion(item); hasCompletion = true; }
    else if (item.type === "change_set") html += renderChangeSet(item);
    index += 1;
  }
  if (state.optimisticText || state.optimisticAttachments.length) {
    const pendingFiles = state.optimisticAttachments.map((attachment) => `<span class="message-attachment">${icon("image")}<span>${escapeHtml(attachment.filename)}</span></span>`).join("");
    html += `<article class="thread-group user-turn optimistic"><div class="user-bubble">${pendingFiles ? `<div class="message-attachments">${pendingFiles}</div>` : ""}${escapeHtml(state.optimisticText)}</div></article>`;
  }
  if (latestStatus && !hasCompletion && (activeContext().goal || state.optimisticText)) html += renderStatus(latestStatus);
  const changed = replaceHtml($("#thread"), html);
  if (changed) {
    $$("details", $("#thread")).forEach((node) => {
      const key = node.dataset.itemId || node.querySelector("summary")?.textContent;
      if (openDetails.has(key)) node.open = true;
    });
  }
  if (nearBottom || state.shouldFollow || state.optimisticText) {
    // Polling can restart a smooth scroll before it reaches the end, leaving
    // the latest status underneath the fixed task/composer docks. Following
    // the live tail is state synchronization, so make that movement atomic.
    requestAnimationFrame(() => { scroll.scrollTop = scroll.scrollHeight; });
    state.shouldFollow = false;
  }
}

function renderQuestionPrompt() {
  const context = activeContext();
  const question = context.pending_question || context.required_action?.question;
  const node = $("#questionPrompt");
  const required = currentRequiredAction("answer");
  if (!question?.question || !required || !fingerprintsMatch(required.fingerprint, question.id)) { node.hidden = true; replaceHtml(node, ""); return; }
  const pending = state.sending;
  const options = (question.options || []).map((option) => {
    const label = option.label || option.value;
    const value = option.value || option.label;
    return `<button type="button" data-question-answer="${escapeHtml(value)}" ${pending ? "disabled" : ""}>${escapeHtml(label)}</button>`;
  }).join("");
  replaceHtml(node, `<strong>${pending ? "Recording your answer…" : "Your answer is needed"}</strong>${escapeHtml(question.question)}${options ? `<div class="question-options">${options}</div>` : ""}`);
  node.hidden = false;
}

function environmentFiles() {
  if (state.newTask) return { sources: [], changes: [] };
  const todo = state.context?.todo?.items || [];
  const agents = state.agents?.agents || [];
  const sources = [];
  const changes = [];
  const add = (target, value) => {
    const normalized = String(value || "").trim();
    if (normalized && ![".", "./", ".\\"].includes(normalized) && !target.includes(normalized)) target.push(normalized);
  };
  todo.forEach((item) => {
    (item.read_paths || []).forEach((path) => add(sources, path));
    (item.changed_files || []).forEach((path) => add(changes, path));
  });
  agents.forEach((agent) => (agent.files_inspected || []).forEach((path) => add(sources, path)));
  (state.agents?.result?.changed_files || []).forEach((path) => add(changes, path));
  return { sources, changes };
}

function compactEnvironment() {
  return window.matchMedia("(max-width: 1180px)").matches;
}

function syncEnvironmentVisibility() {
  const app = $("#app");
  const panel = $("#outputsPanel");
  const trigger = $("#focusOutput");
  const available = state.workspaceView === "chat" && state.environmentAvailable && !state.preWork;
  const open = available && (
    state.environmentPreference === "open"
    || (state.environmentPreference === null && !compactEnvironment())
  );
  panel.hidden = !available;
  trigger.hidden = !available;
  app.classList.toggle("outputs-collapsed", !open);
  app.classList.toggle("environment-open", open);
  trigger.setAttribute("aria-expanded", String(open));
  $("#environmentBackdrop").setAttribute("aria-hidden", String(!open));
}

function setEnvironmentOpen(open) {
  state.environmentPreference = open ? "open" : "closed";
  syncEnvironmentVisibility();
}

function renderOutput() {
  const output = state.output || {};
  const body = $("#outputsBody");
  const { sources, changes } = environmentFiles();
  const hasOutput = !state.newTask && Boolean(output.output_id || (output.copy_sections || []).length || (output.assets || []).length);
  const changeRow = changes.length ? `<button class="environment-row" type="button" data-environment-action="changes">${icon("file")}<span><strong>Changes</strong><small>${changes.length} file${changes.length === 1 ? "" : "s"}</small></span><b class="change-add">+${changes.length}</b>${icon("chevron")}</button>` : "";
  const sourceRows = sources.slice(0, 3).map((path) => `<div class="source-row">${icon("terminal")}<span>${escapeHtml(path)}</span></div>`).join("");
  const sourceSection = sources.length ? `<section class="environment-section"><header><span>Sources</span></header>${sourceRows}${sources.length > 3 ? `<button class="view-all" type="button" data-environment-action="sources">${icon("external")} View all ${sources.length}</button>` : ""}</section>` : "";
  const sections = (output.copy_sections || []).map((section) => `<section class="output-section"><header><h4>${escapeHtml(section.label || "Copy ready")}</h4><button class="copy-button" type="button" data-copy="${escapeHtml(section.id || "")}" aria-label="Copy section">${icon("copy")}</button></header><pre class="output-copy" data-copy-text="${escapeHtml(section.id || "")}">${escapeHtml(section.text || "")}</pre></section>`).join("");
  const assets = (output.assets || []).map((asset) => {
    const image = String(asset.kind || "").toLowerCase() === "image" || /\.(png|jpe?g|webp|gif)$/i.test(asset.path || "");
    return `<article class="asset">${image ? `<img src="${escapeHtml(asset.url)}" alt="${escapeHtml(asset.label || asset.path || "Generated image")}">` : ""}<a href="${escapeHtml(asset.download_url || asset.url || "#")}"><span>${escapeHtml(asset.label || asset.path || "Artifact")}</span>${icon("external")}</a></article>`;
  }).join("");
  const outputSection = hasOutput ? `<section class="environment-section output-environment"><header><span>Latest output</span></header><section class="output-summary"><span class="output-tone">${icon("check")} ${escapeHtml(statusLabel(output.status))}</span><h3>${escapeHtml(output.title || "Latest output")}</h3><p>${escapeHtml(compact(output.message || "The latest handoff is available.", 500))}</p></section>${sections}${assets ? `<section class="output-section"><header><h4>Artifacts</h4></header><div class="asset-list">${assets}</div></section>` : ""}</section>` : "";
  state.environmentAvailable = Boolean(changeRow || sourceSection || outputSection);
  replaceHtml(body, changeRow || sourceSection || outputSection
    ? `${changeRow}${sourceSection}${outputSection}`
    : '<p class="output-empty">No task context yet</p>');
  syncEnvironmentVisibility();
}

function resizeComposer() {
  updateSendButton();
}

function applyTextDirection(enabled) {
  state.rtl = Boolean(enabled);
  $("#app").classList.toggle("text-rtl", state.rtl);
  const button = $("#rtlButton");
  button.classList.toggle("active", state.rtl);
  button.setAttribute("aria-pressed", String(state.rtl));
  button.title = state.rtl ? "Use left-to-right text" : "Use right-to-left text";
  try { localStorage.setItem(`ga3bad-rtl:${sessionId}`, state.rtl ? "1" : "0"); }
  catch (_) { /* Local preference storage is optional. */ }
}

function updateSendButton() {
  const button = $("#sendButton");
  const hasText = Boolean($("#composerInput").value.trim()) || state.attachments.length > 0;
  const control = activeContext().runtime?.control || {};
  const controlState = String(control.state || "idle");
  const voiceMode = state.preWork && !state.sending && !hasText;
  let mode = "send";
  let action = "";
  let label = "Send message";
  let contents = icon("send");
  let disabled = !hasText;

  if (state.controlPending || controlState === "pause_pending") {
    mode = "waiting";
    label = controlState === "pause_pending" ? "Saving pause checkpoint" : "Applying workflow control";
    contents = '<span class="send-loader" aria-hidden="true"></span>';
    disabled = true;
  } else if (controlState === "waiting_for_command") {
    mode = "waiting";
    label = `Waiting for ${String(control.blocking_operation || "the current command").replaceAll("_", " ")} to finish`;
    contents = '<span class="send-loader" aria-hidden="true"></span>';
    disabled = true;
  } else if (control.can_resume && !hasText) {
    mode = "resume";
    action = "resume";
    label = "Resume saved work";
    contents = icon("play");
    disabled = false;
  } else if (control.can_pause && !hasText) {
    mode = "pause";
    action = "pause";
    label = "Pause and save current work";
    contents = icon("stop");
    disabled = false;
  } else if (state.sending) {
    mode = "pause";
    action = "stop";
    label = "Pause and save current work";
    contents = icon("stop");
    disabled = false;
  } else if (voiceMode) {
    mode = "voice";
    label = "Use voice input";
    contents = icon("mic");
    disabled = false;
  }

  button.disabled = disabled;
  button.classList.toggle("stopping", mode === "pause");
  button.classList.toggle("waiting", mode === "waiting");
  button.classList.toggle("resuming", mode === "resume");
  button.dataset.mode = mode;
  button.dataset.action = action;
  button.setAttribute("aria-label", label);
  button.title = label;
  button.innerHTML = contents;
}

function renderAttachments() {
  const tray = $("#attachmentTray");
  const html = state.attachments.map((attachment, index) => `
    <figure class="attachment-chip">
      <img src="${attachment.preview}" alt="">
      <figcaption>${escapeHtml(attachment.filename)}</figcaption>
      <button type="button" data-remove-attachment="${index}" aria-label="Remove ${escapeHtml(attachment.filename)}">${icon("close")}</button>
    </figure>`).join("");
  replaceHtml(tray, html);
  tray.hidden = !state.attachments.length;
  updateSendButton();
}

async function probeVision() {
  if (state.visionCapability) return state.visionCapability;
  if (!state.visionProbe) {
    state.visionProbe = api("/vision-capability")
      .then((value) => { state.visionCapability = value; return value; })
      .finally(() => { state.visionProbe = null; });
  }
  return state.visionProbe;
}

function readImage(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const value = String(reader.result || "");
      const marker = ";base64,";
      const offset = value.indexOf(marker);
      if (offset < 0) reject(new Error(`Could not read ${file.name}.`));
      else resolve({ filename: file.name, mime_type: file.type, data_base64: value.slice(offset + marker.length), preview: value });
    };
    reader.onerror = () => reject(new Error(`Could not read ${file.name}.`));
    reader.readAsDataURL(file);
  });
}

async function addImages(files) {
  const submitted = [...files].filter((file) => file.type.startsWith("image/"));
  if (!submitted.length) return;
  const capability = await probeVision();
  if (!capability.supported) {
    toast(`Images are unavailable for ${capability.model || "the selected model"}: ${capability.reason || "vision probe failed"}`, true);
    return;
  }
  const accepted = submitted.slice(0, Math.max(0, 8 - state.attachments.length));
  try {
    const decoded = await Promise.all(accepted.map(readImage));
    state.attachments.push(...decoded);
    renderAttachments();
  } catch (error) {
    toast(error.message || "An image could not be attached.", true);
  }
  if (accepted.length < submitted.length) toast("Up to 8 images can be attached to one message.", true);
}

async function refresh({ force = false } = {}) {
  if (state.refreshing) { state.refreshQueued = true; return; }
  state.refreshing = true;
  try {
    const requests = [
      api("/workspace"), api("/thread?after_sequence=0&limit=500"), api("/output"),
      sessionsApi(), api("/project-settings"), api("/plan"), api("/agents"),
    ];
    const [context, thread, output, sessions, settings, plan, agents] = await Promise.allSettled(requests);
    if (context.status === "fulfilled") state.context = context.value; else if (force) throw context.reason;
    if (thread.status === "fulfilled") state.thread = thread.value; else if (force) throw thread.reason;
    if (output.status === "fulfilled") state.output = output.value;
    if (sessions.status === "fulfilled") state.sessions = sessions.value;
    if (settings.status === "fulfilled") state.settings = settings.value;
    state.plan = plan.status === "fulfilled" ? plan.value : null;
    state.agents = agents.status === "fulfilled" ? agents.value : null;
    renderChrome();
    renderThread();
    renderOutput();
    $("#app").setAttribute("aria-busy", "false");
  } catch (error) {
    toast(error.message || "Chat could not reconnect.", true);
    $("#headerStatus").classList.add("offline");
    replaceHtml($("#headerStatus"), "<i></i>Reconnecting");
  } finally {
    state.refreshing = false;
    if (state.refreshQueued) { state.refreshQueued = false; setTimeout(() => refresh(), 0); }
  }
}

async function submitText(raw) {
  if (state.projectGate) return;
  const text = String(raw || "").trim();
  if ((!text && !state.attachments.length) || state.sending) return;
  const attachments = state.attachments.map(({ filename, mime_type, data_base64 }) => ({ filename, mime_type, data_base64 }));
  state.sending = true;
  state.optimisticText = text;
  state.optimisticAttachments = attachments;
  state.shouldFollow = true;
  $("#composerInput").value = "";
  state.attachments = [];
  renderAttachments();
  resizeComposer();
  updateSendButton();
  renderThread();
  let accepted = false;
  try {
    const result = await api("/chat", { method: "POST", body: JSON.stringify({ text, attachments }) });
    accepted = true;
    dismissToast();
    if (result.kind === "guidance" || result.kind === "answer" || result.kind === "approve_plan") toast(result.message || "Message handled.");
  } catch (error) {
    $("#composerInput").value = text;
    state.attachments = state.optimisticAttachments.map((attachment) => ({ ...attachment, preview: `data:${attachment.mime_type};base64,${attachment.data_base64}` }));
    renderAttachments();
    resizeComposer();
    toast(error.message, true);
  } finally {
    state.sending = false;
    state.optimisticText = "";
    state.optimisticAttachments = [];
    if (accepted) {
      state.newTask = false;
      history.replaceState({ workspaceView: state.workspaceView, newTask: false }, "", sessionUrl(state.workspaceView));
    }
    updateSendButton();
    await refresh();
    $("#composerInput").focus();
  }
}

async function workspaceAction(action, extra = {}) {
  const payload = { action, source: "web", ...extra };
  const controlsExecution = ["pause", "stop", "resume"].includes(action);
  const controlsBoundary = ["allow_tool", "allow_tool_session", "deny_tool", "retry", "replan"].includes(action);
  if (controlsExecution) {
    state.controlPending = true;
    updateSendButton();
  }
  if (controlsBoundary) {
    state.boundaryPending = ["retry", "replan"].includes(action) ? action : `tool:${action}`;
    renderThread();
  }
  try {
    const result = await api("/actions", { method: "POST", body: JSON.stringify(payload) });
    toast(result.message || "Action accepted.");
    state.shouldFollow = true;
    await refresh();
    return result;
  } catch (error) {
    toast(error.message, true);
    throw error;
  } finally {
    if (controlsExecution) {
      state.controlPending = false;
      updateSendButton();
    }
    if (controlsBoundary) {
      state.boundaryPending = "";
      renderThread();
    }
  }
}

async function applyDeterministicSetup() {
  if (state.setup.applying || !setupStepComplete()) return;
  state.setup.applying = true;
  state.setup.error = "";
  renderProjectGate();
  const settings = state.settings || {};
  const currentProtection = String(settings.protection?.configured_provider || "snapshot");
  const currentModel = String(state.setup.catalog?.current_id || "");
  const currentAccess = String(settings.access_level || "normal");
  const currentMode = String(settings.mode || "execution");
  const actions = [];
  if (state.setup.protection !== currentProtection) actions.push(["reconfigure_protection", state.setup.protection]);
  if (state.setup.modelId !== currentModel) actions.push(["switch_model", state.setup.modelId]);
  if (state.setup.access !== currentAccess) actions.push(["reconfigure_access", state.setup.access]);
  if (state.setup.mode !== currentMode) actions.push(["reconfigure_mode", state.setup.mode]);
  try {
    for (const [action, value] of actions) {
      await api("/actions", {
        method: "POST",
        body: JSON.stringify({ action, value, target_id: value, source: "web" }),
      });
    }
    await refresh();
    state.projectGate = false;
    state.newTask = true;
    state.workspaceView = "chat";
    state.todoOpen = false;
    state.environmentPreference = null;
    closeArchitecture();
    history.replaceState({ workspaceView: "chat" }, "", sessionUrl("chat"));
    renderChrome();
    renderThread();
    renderOutput();
    $("#composerInput").value = "";
    state.attachments = [];
    renderAttachments();
    toast("Workspace setup applied. Start a new task when ready.");
    requestAnimationFrame(() => $("#composerInput").focus());
  } catch (error) {
    state.setup.error = error.message || "Workspace setup could not be applied.";
    toast(state.setup.error, true);
  } finally {
    state.setup.applying = false;
    renderProjectGate();
  }
}

function focusSetupChoice() {
  requestAnimationFrame(() => {
    const gate = $("#projectGate");
    const target = $(".setup-option.selected", gate)
      || $(".setup-option", gate)
      || $("#setupNext");
    target?.focus();
  });
}

async function approvePlan() {
  if (!state.plan?.revision) { navigateWorkspace("plan"); return; }
  if (!planApprovalAvailable(state.plan)) {
    await refresh();
    toast("This plan has already been resolved. The current workflow state is shown now.");
    return;
  }
  state.boundaryPending = "approve_plan";
  renderThread();
  if (state.workspaceView === "plan") window.GA3BADWorkspaces?.renderPlan();
  try {
    let preview = state.plan.team_preview;
    if (!preview) {
      preview = await api("/plan/team-preview", {
        method: "POST",
        body: JSON.stringify({ base_revision: state.plan.revision, document: state.plan.document }),
      });
      state.plan = await api("/plan");
    }
    const plan = state.plan;
    await api("/plan/approve", {
      method: "POST",
      body: JSON.stringify({
        revision: plan.revision,
        plan_fingerprint: plan.fingerprint || preview?.plan_fingerprint || "",
        team_fingerprint: preview?.team_fingerprint || plan.team_preview?.team_fingerprint || "",
      }),
    });
    toast(`Plan r${plan.revision} approved. Work is starting.`);
    state.shouldFollow = true;
    await refresh();
  } catch (error) {
    await refresh();
    toast(error.message, true);
  } finally {
    state.boundaryPending = "";
    renderThread();
    if (state.workspaceView === "plan") window.GA3BADWorkspaces?.renderPlan();
  }
}

function openModal(eyebrow, title, html) {
  $("#modalEyebrow").textContent = eyebrow;
  $("#modalTitle").textContent = title;
  $("#modalBody").innerHTML = html;
  $("#modalBackdrop").hidden = false;
  $("#modal").hidden = false;
  $("#modalClose").focus();
}

function closeModal() {
  $("#modalBackdrop").hidden = true;
  $("#modal").hidden = true;
}

function openAgents() {
  const agents = state.agents?.agents || [];
  const rows = agents.map((agent) => {
    const name = agent.display_name || agent.name || agent.role || "Agent";
    const initials = name.split(/\s+/).slice(0, 2).map((part) => part[0]).join("").toUpperCase();
    return `<article class="agent-row"><i class="agent-avatar ${statusTone(agent.status)}">${escapeHtml(initials)}</i><div><strong>${escapeHtml(name)}</strong><small>${escapeHtml(compact(agent.last_action || agent.task || agent.phase || "Waiting", 180))}</small></div><span class="agent-status">${escapeHtml(statusLabel(agent.status))}</span></article>`;
  }).join("");
  const core = state.agents?.core || { name: "GA3BAD Core", status: state.context?.phase || "ready" };
  openModal("ORCHESTRATION", "Agents", `<section class="modal-section"><article class="agent-row"><i class="agent-avatar ${statusTone(core.status)}">G3</i><div><strong>${escapeHtml(core.name || "GA3BAD Core")}</strong><small>${escapeHtml(state.context?.runtime?.active_operation || "Coordinates the saved workflow and its evidence gates.")}</small></div><span class="agent-status">${escapeHtml(statusLabel(core.status))}</span></article></section><section class="modal-section"><h3>Specialists</h3>${rows || '<div class="fact-row"><span>Status</span><strong>No delegated agents yet</strong></div>'}</section>`);
}

function openSettings() {
  const settings = state.settings || {};
  const protection = settings.protection || {};
  openModal("PROJECT", "Project settings", `<section class="modal-section"><h3>Current configuration</h3><div class="fact-row"><span>Model</span><strong>${escapeHtml(settings.model?.display_name || settings.model?.model || state.context?.runtime?.model || "Not selected")}</strong></div><div class="fact-row"><span>Access</span><strong>${escapeHtml(String(settings.access_level || "normal").replaceAll("_", " "))}</strong></div><div class="fact-row"><span>Workflow</span><strong>${escapeHtml(String(settings.mode || "execution").replaceAll("-", " "))}</strong></div><div class="fact-row"><span>Agents</span><strong>${escapeHtml(settings.concurrency || 1)}</strong></div><div class="fact-row"><span>Protection</span><strong>${escapeHtml(protection.tier || protection.configured_provider || "snapshot")}</strong></div></section><section class="modal-section"><h3>Actions</h3><button class="model-row" type="button" data-modal-action="models"><span><strong>Change model</strong><small>Available at a safe checkpoint</small></span>${icon("chevron")}</button><button class="model-row" type="button" data-modal-action="execution-mode"><span><strong>Use Execution</strong><small>Route requests directly through the adaptive workflow</small></span>${icon("chevron")}</button><button class="model-row" type="button" data-modal-action="plan-mode"><span><strong>Use Ultra Plan</strong><small>Keep an explicit plan review boundary</small></span>${icon("chevron")}</button></section>`);
}

async function openModels() {
  openModal("RUNTIME", "Choose a model", '<section class="modal-section"><div class="fact-row"><span>Status</span><strong>Checking available models…</strong></div></section>');
  try {
    const catalog = await api("/models");
    const rows = (catalog.models || []).map((model) => `<button class="model-row ${model.selected ? "selected" : ""}" type="button" data-model-id="${escapeHtml(model.id)}" ${model.selected ? 'disabled aria-disabled="true"' : ""}><span><strong>${escapeHtml(model.display_name || model.model || model.id)}</strong><small>${escapeHtml(model.provider || "provider")} · ${escapeHtml(String(model.execution_class || "").replaceAll("_", " "))}</small></span>${model.selected ? "<b>Current</b>" : icon("chevron")}</button>`).join("");
    $("#modalBody").innerHTML = `<section class="modal-section"><h3>${catalog.safe_checkpoint ? "Available now" : "Available at the next safe checkpoint"}</h3>${rows || '<div class="fact-row"><span>Status</span><strong>No models discovered</strong></div>'}</section>`;
  } catch (error) {
    $("#modalBody").innerHTML = `<section class="modal-section"><div class="fact-row"><span>Problem</span><strong>${escapeHtml(error.message)}</strong></div></section>`;
  }
}

function toggleSidebar(open) {
  $("#app").classList.toggle("sidebar-open", open);
  $("#sidebarBackdrop").hidden = !open;
}

function startEvents() {
  state.eventSource?.close();
  const source = new EventSource(`/api/sessions/${encodeURIComponent(sessionId)}/events`);
  state.eventSource = source;
  const schedule = () => {
    clearTimeout(state.sseTimer);
    state.sseTimer = setTimeout(() => refresh(), 100);
  };
  source.addEventListener("open", () => {
    $("#headerStatus").classList.remove("offline");
  });
  source.addEventListener("snapshot", schedule);
  source.addEventListener("activity", schedule);
  source.onerror = () => {
    $("#headerStatus").classList.add("offline");
    replaceHtml($("#headerStatus"), "<i></i>Reconnecting");
  };
  clearInterval(state.pollTimer);
  state.pollTimer = setInterval(() => refresh(), 5000);
}

function bind() {
  window.GA3BADWorkspaces?.configure({
    api,
    toast,
    statusLabel,
    statusTone,
    currentPhase,
    action: workspaceAction,
    approvePlan,
    isPending: (action) => state.boundaryPending === action,
    openModels,
    navigate: navigateWorkspace,
    refreshShell: refresh,
    snapshot: () => ({ context: state.context, plan: state.plan, agents: state.agents }),
  });
  updateLinks();
  document.addEventListener("click", (event) => {
    const projectToggle = event.target.closest("[data-project-toggle]");
    if (projectToggle) {
      const key = projectToggle.dataset.projectToggle;
      if (state.expandedProjects.has(key)) state.expandedProjects.delete(key);
      else state.expandedProjects.add(key);
      renderProjects();
      return;
    }
    const projectNewChat = event.target.closest("[data-project-new-chat]");
    if (projectNewChat) {
      switchProject(projectNewChat.dataset.projectNewChat, "chat", { newChat: true });
      return;
    }
    const projectMoreChats = event.target.closest("[data-project-more-chats]");
    if (projectMoreChats) {
      state.expandedChatLists.add(projectMoreChats.dataset.projectMoreChats);
      renderProjects();
      return;
    }
    const projectSection = event.target.closest("[data-project-path][data-project-view]");
    if (projectSection) {
      event.preventDefault();
      switchProject(projectSection.dataset.projectPath, projectSection.dataset.projectView);
      return;
    }
    const link = event.target.closest("[data-workspace-view]");
    if (!link) return;
    event.preventDefault();
    navigateWorkspace(link.dataset.workspaceView);
    $("#composerMenu").hidden = true;
    $("#composerPlus").setAttribute("aria-expanded", "false");
  });
  $("#composerInput").addEventListener("input", resizeComposer);
  $("#composerInput").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      $("#composer").requestSubmit();
    }
  });
  $("#composer").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (state.projectGate) return;
    const controlAction = $("#sendButton").dataset.action;
    if (controlAction) {
      try { await workspaceAction(controlAction); } catch (_) { /* toast already shown */ }
      return;
    }
    if (state.preWork && !$("#composerInput").value.trim() && !state.attachments.length) {
      if ($("#micButton").hidden) toast("Voice input is unavailable in this browser.", true);
      else $("#micButton").click();
      return;
    }
    submitText($("#composerInput").value);
  });
  $("#composerPlus").addEventListener("click", () => {
    const menu = $("#composerMenu");
    menu.hidden = !menu.hidden;
    $("#composerPlus").setAttribute("aria-expanded", String(!menu.hidden));
  });
  $("#attachButton").addEventListener("click", async () => {
    try {
      const capability = await probeVision();
      if (!capability.supported) {
        toast(`Images are unavailable for ${capability.model || "the selected model"}: ${capability.reason || "vision probe failed"}`, true);
        return;
      }
      $("#imageInput").click();
    } catch (error) { toast(error.message || "Vision capability could not be checked.", true); }
  });
  $("#imageInput").addEventListener("change", async (event) => {
    await addImages(event.target.files || []);
    event.target.value = "";
  });
  $("#attachmentTray").addEventListener("click", (event) => {
    const button = event.target.closest("[data-remove-attachment]");
    if (!button) return;
    state.attachments.splice(Number(button.dataset.removeAttachment), 1);
    renderAttachments();
  });
  $("#composer").addEventListener("paste", async (event) => {
    const files = [...(event.clipboardData?.items || [])].filter((item) => item.kind === "file").map((item) => item.getAsFile()).filter(Boolean);
    if (!files.length) return;
    event.preventDefault();
    await addImages(files);
  });
  for (const eventName of ["dragenter", "dragover"]) {
    $("#composer").addEventListener(eventName, (event) => { event.preventDefault(); $("#composer").classList.add("dragging-images"); });
  }
  for (const eventName of ["dragleave", "drop"]) {
    $("#composer").addEventListener(eventName, (event) => { event.preventDefault(); $("#composer").classList.remove("dragging-images"); });
  }
  $("#composer").addEventListener("drop", async (event) => { await addImages(event.dataTransfer?.files || []); });
  $("#newTask").addEventListener("click", () => {
    setNewChatMenu(!state.newChatMenuOpen, { focus: !state.newChatMenuOpen });
  });
  $("#newChatCurrent").addEventListener("click", beginNewChat);
  $("#openProjectFolder").addEventListener("click", openProjectFolder);
  $("#setupChoices").addEventListener("click", (event) => {
    const projectRetry = event.target.closest("[data-project-retry]");
    if (projectRetry) {
      state.setup.projectOptions = null;
      state.setup.error = "";
      loadProjectOptions();
      return;
    }
    const projectSource = event.target.closest("[data-project-source]");
    if (projectSource) {
      const source = projectSource.dataset.projectSource;
      if (source === "recent") {
        state.setup.projectView = "recent";
        state.setup.error = "";
        renderProjectGate();
        focusSetupChoice();
      } else if (source === "sources") {
        state.setup.projectView = "sources";
        renderProjectGate();
        focusSetupChoice();
      } else {
        chooseProject(source);
      }
      return;
    }
    const retry = event.target.closest("[data-setup-retry]");
    if (retry) {
      state.setup.catalog = null;
      state.setup.error = "";
      loadSetupModels();
      return;
    }
    const option = event.target.closest("[data-setup-group][data-setup-value]");
    if (!option || state.setup.applying) return;
    const group = option.dataset.setupGroup;
    if (!["projectId", "protection", "modelId", "access", "mode"].includes(group)) return;
    if (group === "projectId") {
      chooseProject("recent", option.dataset.setupValue);
      return;
    }
    state.setup[group] = option.dataset.setupValue;
    state.setup.error = "";
    renderProjectGate();
    $("#setupNext").focus();
  });
  $("#setupBack").addEventListener("click", () => {
    if (state.setup.applying || state.setup.step === 0) return;
    state.setup.step -= 1;
    state.setup.error = "";
    renderProjectGate();
    focusSetupChoice();
  });
  $("#setupNext").addEventListener("click", async () => {
    if (!setupStepComplete() || state.setup.applying) return;
    if (state.setup.step < 5) {
      state.setup.step += 1;
      state.setup.error = "";
      renderProjectGate();
      focusSetupChoice();
      return;
    }
    await applyDeterministicSetup();
  });
  $("#brandButton").addEventListener("click", () => navigateWorkspace("chat"));
  $("#collapseSidebar").addEventListener("click", () => {
    setNewChatMenu(false);
    $("#app").classList.toggle("rail-collapsed");
  });
  $("#mobileMenu").addEventListener("click", () => toggleSidebar(true));
  $("#sidebarBackdrop").addEventListener("click", () => toggleSidebar(false));
  $("#focusOutput").addEventListener("click", () => {
    setEnvironmentOpen(!$("#app").classList.contains("environment-open"));
  });
  $("#themeButton").addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));
  $("#environmentBackdrop").addEventListener("click", () => setEnvironmentOpen(false));
  window.matchMedia("(max-width: 1180px)").addEventListener("change", syncEnvironmentVisibility);
  const beginOutput = () => {
    setEnvironmentOpen(true);
    $("#composerInput").placeholder = "Describe the file or site to create";
    $("#composerInput").focus();
  };
  $("#outputCreate").addEventListener("click", beginOutput);
  $("#todoTrigger").addEventListener("click", () => {
    state.todoOpen = !state.todoOpen;
    if (state.todoOpen) closeArchitecture();
    renderTodo();
  });
  $("#agentDock").addEventListener("click", openArchitecture);
  $("#architectureDock").addEventListener("click", () => {
    if (!state.architectureOpen) openArchitecture();
  });
  $("#architectureDock").addEventListener("keydown", (event) => {
    if (!state.architectureOpen && ["Enter", " "].includes(event.key)) {
      event.preventDefault();
      openArchitecture();
    }
  });
  $("#closeArchitecture").addEventListener("click", (event) => { event.stopPropagation(); closeArchitecture(); });
  $("#orchestrationBackdrop").addEventListener("click", closeArchitecture);
  $("#architecturePopupBackdrop").addEventListener("click", (event) => { event.stopPropagation(); closeArchitecturePopup(); });
  $("#closeArchitecturePopup").addEventListener("click", (event) => { event.stopPropagation(); closeArchitecturePopup(); });
  $("#architectureStages").addEventListener("click", (event) => {
    event.stopPropagation();
    const button = event.target.closest("[data-architecture-stage]");
    if (!button) return;
    if (!state.architectureOpen) { openArchitecture(); return; }
    state.architectureStageId = button.dataset.architectureStage;
    state.architectureItemId = null;
    renderArchitecture();
  });
  $("#architectureItems").addEventListener("click", (event) => {
    event.stopPropagation();
    const button = event.target.closest("[data-architecture-item]");
    if (!button || button.disabled) return;
    state.architectureItemId = button.dataset.architectureItem;
    $("#architectureCommandInput").value = "";
    renderArchitecture();
    requestAnimationFrame(() => $("#architectureCommandInput").focus());
  });
  $("#architectureCommandInput").addEventListener("input", () => {
    $("#architectureCommandSend").disabled = !$("#architectureCommandInput").value.trim();
  });
  $("#architectureCommand").addEventListener("submit", (event) => {
    event.preventDefault();
    event.stopPropagation();
    const stage = selectedArchitectureStage();
    const item = stage?.items.find((candidate) => candidate.id === state.architectureItemId);
    const guidance = $("#architectureCommandInput").value.trim();
    if (!stage || !item || !guidance || !workerGuidanceAvailable()) return;
    closeArchitecture();
    submitText(`Guidance for ${stage.name} / ${item.title}: ${guidance}`);
  });
  $("#architectureFooter").addEventListener("click", (event) => {
    event.stopPropagation();
    const stage = selectedArchitectureStage();
    if (!stage) return;
    if (stage.view === "output") {
      setEnvironmentOpen(true);
      closeArchitecture();
      return;
    }
    navigateWorkspace(workspaceViews.has(stage.view) ? stage.view : "overview");
  });
  $("#settingsButton").addEventListener("click", openSettings);
  $("#accessButton").addEventListener("click", () => {
    const pending = state.context?.tool_approval;
    if (pending?.action_fingerprint) {
      openModal("APPROVAL", "Computer access", `<section class="modal-section"><div class="fact-row"><span>Action</span><strong>${escapeHtml(String(pending.tool || "tool").replaceAll("_", " "))}</strong></div><div class="boundary-actions"><button class="primary-action" type="button" data-approval="allow_tool" data-fingerprint="${escapeHtml(pending.action_fingerprint)}">Allow once</button><button class="secondary-action" type="button" data-approval="allow_tool_session" data-fingerprint="${escapeHtml(pending.action_fingerprint)}">Allow this session</button><button class="danger-action" type="button" data-approval="deny_tool" data-fingerprint="${escapeHtml(pending.action_fingerprint)}">Deny</button></div></section>`);
    } else openSettings();
  });
  $("#modelButton").addEventListener("click", openModels);
  $("#rtlButton").addEventListener("click", () => applyTextDirection(!state.rtl));
  $("#modalClose").addEventListener("click", closeModal);
  $("#modalBackdrop").addEventListener("click", closeModal);
  $("#conversationScroll").addEventListener("scroll", () => {
    const node = $("#conversationScroll");
    state.shouldFollow = node.scrollHeight - node.scrollTop - node.clientHeight < 120;
  });
  $("#thread").addEventListener("click", async (event) => {
    const target = event.target.closest("[data-action]");
    if (!target) return;
    const action = target.dataset.action;
    if (action === "approve-plan") await approvePlan();
    else if (action === "models") await openModels();
    else if (action === "allow-tool") await workspaceAction("allow_tool", { action_fingerprint: target.dataset.fingerprint });
    else if (action === "allow-session") await workspaceAction("allow_tool_session", { action_fingerprint: target.dataset.fingerprint });
    else if (action === "deny-tool") await workspaceAction("deny_tool", { action_fingerprint: target.dataset.fingerprint });
    else if (["pause", "stop", "retry", "replan", "resume"].includes(action)) await workspaceAction(action);
  });
  $("#questionPrompt").addEventListener("click", (event) => {
    const option = event.target.closest("[data-question-answer]");
    if (option) submitText(option.dataset.questionAnswer);
  });
  $("#outputsBody").addEventListener("click", async (event) => {
    const environmentAction = event.target.closest("[data-environment-action]")?.dataset.environmentAction;
    if (environmentAction) {
      const files = environmentFiles();
      const values = environmentAction === "changes" ? files.changes : files.sources;
      const rows = values.map((path) => `<div class="file-detail-row">${icon(environmentAction === "changes" ? "file" : "terminal")}<span>${escapeHtml(path)}</span></div>`).join("");
      const action = environmentAction === "changes" ? `<div class="boundary-actions"><a class="primary-action" href="${sessionUrl("changes")}" data-workspace-view="changes">Open changes</a></div>` : "";
      openModal(environmentAction === "changes" ? "WORKSPACE" : "CONTEXT", environmentAction === "changes" ? "Changes" : "Inspected sources", `<section class="modal-section file-detail-list">${rows || '<div class="fact-row"><span>Status</span><strong>Nothing recorded</strong></div>'}${action}</section>`);
      return;
    }
    const button = event.target.closest("[data-copy]");
    if (!button) return;
    const node = $(`[data-copy-text="${CSS.escape(button.dataset.copy)}"]`, $("#outputsBody"));
    try { await navigator.clipboard.writeText(node?.textContent || ""); toast("Copied to clipboard."); }
    catch (_) { toast("Clipboard access is unavailable.", true); }
  });
  $("#modalBody").addEventListener("click", async (event) => {
    const model = event.target.closest("[data-model-id]");
    if (model) {
      try { await workspaceAction("switch_model", { target_id: model.dataset.modelId, action_fingerprint: `model:${model.dataset.modelId}` }); closeModal(); }
      catch (_) { /* toast already shown */ }
      return;
    }
    const action = event.target.closest("[data-modal-action]")?.dataset.modalAction;
    if (action === "models") openModels();
    else if (action === "execution-mode") { await workspaceAction("reconfigure_mode", { value: "execution" }); closeModal(); }
    else if (action === "plan-mode") { await workspaceAction("reconfigure_mode", { value: "ultra-plan" }); closeModal(); }
    const approval = event.target.closest("[data-approval]");
    if (approval) {
      await workspaceAction(approval.dataset.approval, { action_fingerprint: approval.dataset.fingerprint });
      closeModal();
    }
  });
  $$("[data-prompt]").forEach((button) => button.addEventListener("click", () => {
    $("#composerInput").value = button.dataset.prompt;
    resizeComposer();
    $("#composerInput").focus();
  }));
  document.addEventListener("click", (event) => {
    if (!event.target.closest("#newTask, #newChatMenu")) setNewChatMenu(false);
    if (!event.target.closest("#composerPlus, #composerMenu")) {
      $("#composerMenu").hidden = true;
      $("#composerPlus").setAttribute("aria-expanded", "false");
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      if (state.newChatMenuOpen) setNewChatMenu(false);
      else if (state.architectureItemId) {
        state.architectureItemId = null;
        $("#architectureCommandInput").value = "";
        renderArchitecture();
      } else if (state.architectureStageId) closeArchitecturePopup();
      else if (state.architectureOpen) closeArchitecture();
      else { closeModal(); toggleSidebar(false); setEnvironmentOpen(false); }
    }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "n") {
      event.preventDefault();
      if (state.projectGate) focusSetupChoice();
      else setNewChatMenu(true, { focus: true });
    }
  });
  window.addEventListener("popstate", (event) => {
    const queryView = new URLSearchParams(location.search).get("view") || "chat";
    state.newTask = Boolean(event.state?.newTask || new URLSearchParams(location.search).get("new") === "1");
    state.workspaceView = normalizeWorkspaceView(event.state?.workspaceView || queryView || "chat");
    state.workspaceSection = "";
    renderWorkspaceChrome();
    renderThread();
    renderOutput();
  });
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) $("#micButton").hidden = true;
  else $("#micButton").addEventListener("click", () => {
    const recognition = new SpeechRecognition();
    recognition.interimResults = false;
    recognition.onresult = (event) => { $("#composerInput").value = event.results[0][0].transcript; resizeComposer(); };
    recognition.onerror = () => toast("Dictation could not start.", true);
    recognition.start();
  });
}

async function init() {
  try {
    const savedTheme = localStorage.getItem("ga3bad-theme");
    state.theme = savedTheme === "light" || savedTheme === "dark"
      ? savedTheme
      : "dark";
  } catch (_) { state.theme = "dark"; }
  applyTheme(state.theme, { persist: false });
  bind();
  try { state.rtl = localStorage.getItem(`ga3bad-rtl:${sessionId}`) === "1"; }
  catch (_) { state.rtl = false; }
  applyTextDirection(state.rtl);
  resizeComposer();
  await refresh({ force: true });
  const initialUrl = new URL(sessionUrl(state.workspaceView), location.href);
  if (state.newTask) initialUrl.searchParams.set("new", "1");
  history.replaceState(
    { workspaceView: state.workspaceView, newTask: state.newTask },
    "",
    initialUrl,
  );
  if (state.projectGate) focusSetupChoice();
  startEvents();
}

init();
