from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import base64
import re
import tempfile
import unittest
from unittest import mock

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from agent.config import RuntimeConfig
from agent.models import GoalStatus
from agent.quality import ChangeSetStatus, ChangeSetV1
from agent.runtime import AgentRuntime
from agent.store import StateStore
from agent.testing import ScriptedProvider, semantic_turn
from agent.ultra_models import (
    AgentRun,
    AgentRunStatus,
    ResultPackageV1,
    TaskContractV1,
    UltraRun,
    UltraRunStatus,
    WorkNode,
    WorkNodeStatus,
)
from agent.web_views.server import LocalWebServer
from tests.test_local_web_views import basis, task_value


class LocalWebViewsBrowserTests(unittest.TestCase):
    """Verify the simple Plan/Live workspace and standalone developer trace."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.playwright = sync_playwright().start()
        try:
            cls.browser = cls.playwright.chromium.launch(headless=True)
        except PlaywrightError as exc:
            cls.playwright.stop()
            raise unittest.SkipTest(f"Playwright Chromium is unavailable: {exc}") from exc

    @classmethod
    def tearDownClass(cls) -> None:
        cls.browser.close()
        cls.playwright.stop()

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temporary.name)
        self.store = StateStore(self.workspace)
        self.runtime = AgentRuntime(
            ScriptedProvider([]),
            self.store,
            self.workspace,
            config=replace(RuntimeConfig(), repository_index_warmup_files=0),
            session_id="browser-session",
        )
        self.goal = self.store.create_goal(
            "Exercise the Ultra workspace",
            session_id=self.runtime.session_id,
        )
        self.plan = self.store.create_plan(
            self.goal.id,
            "Implement the first browser slice.",
            [task_value()],
            **basis(),
        )
        self.store.transition_goal(
            self.goal.id,
            GoalStatus.AWAITING_PLAN_APPROVAL,
            reason="browser plan ready",
        )
        self.server = LocalWebServer(self.runtime).start()
        self.runtime.local_web_server = self.server
        self.context = self.browser.new_context(viewport={"width": 1440, "height": 1000})
        self.context.add_init_script("window.close = () => { window.__closeRequested = true; };")
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.artifacts = Path("output/playwright")
        self.artifacts.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.context.close()
        self.runtime.close()
        self.store.close()
        self.temporary.cleanup()

    def page(self):
        page = self.context.new_page()
        page.on(
            "console",
            lambda message: self.console_errors.append(message.text)
            if message.type == "error" else None,
        )
        page.on("pageerror", lambda error: self.page_errors.append(str(error)))
        return page

    def assert_browser_clean(self) -> None:
        self.assertEqual(self.console_errors, [])
        self.assertEqual(self.page_errors, [])

    def test_fresh_chat_launch_requires_project_before_showing_a_blank_task(self):
        page = self.page()
        page.goto(f'{self.server.url_for("chat")}&fresh=1')
        gate = page.locator("#projectGate")
        gate.get_by_role("heading", name="Choose the project.").wait_for()
        page.locator("#app[aria-busy='false']").wait_for()

        self.assertTrue(gate.is_visible())
        self.assertEqual(
            page.locator("#conversationScroll").evaluate(
                "node => getComputedStyle(node).pointerEvents"
            ),
            "none",
        )
        self.assertEqual(
            page.locator("#composerInput").evaluate(
                "node => getComputedStyle(node.closest('.composer-zone')).pointerEvents"
            ),
            "none",
        )
        page.wait_for_timeout(750)
        page.screenshot(
            path=self.artifacts / "chat-project-gate.png",
            full_page=True,
        )

        gate.locator('[data-project-source="recent"]').click()
        self.assertIn(self.workspace.name, gate.inner_text())
        self.assertIn(str(self.workspace), gate.inner_text())
        gate.locator('[data-setup-group="projectId"]').first.click()
        gate.locator("#setupNext").click()
        gate.get_by_role("heading", name="Choose project protection.").wait_for()
        gate.locator('[data-setup-value="snapshot"]').click()
        gate.locator("#setupNext").click()
        gate.get_by_role("heading", name="Choose the model.").wait_for()
        gate.locator('[data-setup-group="modelId"]').first.wait_for()
        gate.locator('[data-setup-group="modelId"]').first.click()
        gate.locator("#setupNext").click()
        gate.get_by_role("heading", name="Choose the access level.").wait_for()
        gate.locator('[data-setup-value="normal"]').click()
        gate.locator("#setupNext").click()
        gate.get_by_role("heading", name="Choose the workflow.").wait_for()
        gate.locator('[data-setup-value="execution"]').click()
        gate.locator("#setupNext").click()
        gate.get_by_role("heading", name="Review before starting.").wait_for()
        self.assertEqual(gate.locator(".setup-review > div").count(), 5)
        page.wait_for_timeout(250)
        page.screenshot(
            path=self.artifacts / "chat-setup-review.png",
            full_page=True,
        )
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(220)
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
        page.screenshot(
            path=self.artifacts / "chat-setup-review-mobile.png",
            full_page=True,
        )
        page.set_viewport_size({"width": 1440, "height": 1000})
        gate.get_by_role("button", name="Start workspace").click()
        page.locator("#app.pre-work:not(.project-gate-open)").wait_for()
        self.assertTrue(page.url.endswith(f"/sessions/{self.runtime.session_id}/chat"))
        self.assertEqual(page.locator("#thread").inner_html(), "")
        self.assertGreaterEqual(int(page.locator("#projectCount").inner_text()), 1)
        self.assertIn("New chat", page.locator("#projectTree").inner_text())
        # A new chat clears the conversation canvas, not the project's saved
        # history. Previous chats remain grouped under this exact folder.
        current_project = page.locator(".project-node.active")
        self.assertEqual(
            current_project.locator(".project-chat").all_text_contents(),
            ["New chat", self.goal.objective],
        )
        self.assertEqual(current_project.locator(".project-chat.active").inner_text(), "New chat")
        self.assertTrue(
            page.locator("#composerInput").evaluate(
                "node => node === document.activeElement"
            )
        )
        self.assert_browser_clean()

    def test_terminal_chat_launch_attaches_to_the_active_workspace(self):
        page = self.page()
        with mock.patch("agent.web_views.server.webbrowser.open", return_value=False):
            launch = self.server.open_view("chat")

        self.assertFalse(launch["browser_opened"])
        self.assertNotIn("fresh=1", launch["manual_url"])
        page.goto(launch["manual_url"])
        page.locator("#app[aria-busy='false']").wait_for()

        self.assertTrue(page.locator("#projectGate").is_hidden())
        self.assertTrue(page.locator("#conversationScroll").is_visible())
        self.assertIn(self.workspace.name, page.title())
        self.assert_browser_clean()

    def test_chat_outputs_popup_renders_copy_ready_text_and_images(self):
        image = self.workspace / "output" / "browser" / "screen.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        ))
        self.runtime._publish_output_tool({
            "title": "Browser task complete",
            "message": "The browser opened and the requested screenshot was captured.",
            "copy_sections": [{"id": "copy-1", "label": "Copy ready", "text": "Reusable final text"}],
            "assets": [{
                "id": "image-1", "path": "output/browser/screen.png",
                "label": "Captured page", "kind": "image", "sha256": "a" * 64,
                "byte_size": image.stat().st_size,
            }],
        })
        page = self.page()
        page.goto(self.server.url_for("chat"))
        page.get_by_role("textbox", name="Message GA3BAD").wait_for()
        page.locator("#app[aria-busy='false']").wait_for()
        page.get_by_text("Browser task complete", exact=True).wait_for()

        self.assertEqual(page.get_by_role("heading", name="Result", exact=True).count(), 0)
        self.assertEqual(page.get_by_text("Browser task complete", exact=True).count(), 1)
        self.assertEqual(page.get_by_text("Reusable final text", exact=True).count(), 1)
        self.assertEqual(page.get_by_role("button", name="Copy section").count(), 1)
        image_locator = page.locator(".asset img")
        image_locator.scroll_into_view_if_needed()
        page.wait_for_function(
            "image => image.complete && image.naturalWidth > 0",
            arg=image_locator.element_handle(),
        )
        self.assertGreater(image_locator.evaluate("image => image.naturalWidth"), 0)
        page.get_by_role("button", name="Copy section").click()
        toast = page.locator("#toast")
        toast.wait_for(timeout=2_000)
        self.assertIn(
            toast.inner_text(),
            {"Copied to clipboard.", "Clipboard access is unavailable."},
        )
        panel = page.locator(".outputs-panel")
        self.assertEqual(panel.evaluate("node => getComputedStyle(node).position"), "fixed")
        page.screenshot(path=self.artifacts / "chat-output-popup.png", full_page=True)
        self.assert_browser_clean()

    def test_first_new_chat_turn_clears_a_stale_error_after_success(self):
        prompt = "hello from the unified workspace"
        self.store.transition_goal(
            self.goal.id,
            GoalStatus.CANCELLED,
            reason="replace the fixture task with a fresh chat",
        )
        self.runtime.provider._turns.append(
            semantic_turn(
                "chat",
                original=prompt,
                response="The unified workspace is ready.",
            )
        )
        page = self.page()
        page.goto(f'{self.server.url_for("chat")}&new=1')
        composer = page.get_by_role("textbox", name="Message GA3BAD")
        composer.wait_for()
        page.locator("#app[aria-busy='false']").wait_for()
        page.locator("#toast").evaluate(
            """node => {
              node.hidden = false;
              node.classList.add('error');
              node.textContent = 'stale failure';
            }"""
        )
        composer.fill(prompt)
        with page.expect_response(
            lambda response: response.request.method == "POST"
            and response.url.endswith(f"/api/sessions/{self.runtime.session_id}/chat")
        ) as response_info:
            composer.press("Enter")
        response = response_info.value
        self.assertEqual(response.status, 200, response.text())
        page.get_by_text("The unified workspace is ready.", exact=True).wait_for()

        self.assertNotIn("new=1", page.url)
        self.assertTrue(page.locator("#toast").is_hidden())
        self.assertEqual(page.locator("#toast").inner_text(), "")
        self.assertEqual(
            page.locator("#thread article").all_text_contents(),
            [prompt, "The unified workspace is ready."],
        )
        self.assert_browser_clean()

    def test_top_new_chat_menu_scopes_work_to_a_project_folder(self):
        self.store.transition_goal(
            self.goal.id,
            GoalStatus.CANCELLED,
            reason="make a new project-scoped chat available",
        )
        page = self.page()
        page.route(
            "**/project-select",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body='{"status":"cancelled"}',
            ),
        )
        page.goto(self.server.url_for("chat"))
        page.locator("#app[aria-busy='false']").wait_for()

        page.locator("#newTask").click()
        menu = page.get_by_role("menu", name="Start work")
        menu.wait_for()
        self.assertEqual(menu.get_by_role("menuitem").count(), 2)
        self.assertIn(self.workspace.name, menu.locator("#newChatCurrent").inner_text())
        self.assertEqual(menu.locator("#newChatCurrentPath").inner_text(), str(self.workspace.resolve()))
        self.assertIn("Open project folder", menu.inner_text())

        menu.locator("#openProjectFolder").click()
        page.locator("#toast").get_by_text("No project folder selected.", exact=True).wait_for()
        self.assertTrue(menu.is_hidden())

        page.locator("#newTask").click()
        menu.locator("#newChatCurrent").click()
        page.wait_for_url(re.compile(r"/chat\?new=1$"))
        current_project = page.locator(".project-node.active")
        self.assertIn(self.workspace.name, current_project.locator(".project-toggle").inner_text())
        self.assertEqual(current_project.locator(".project-chat.active").inner_text(), "New chat")
        self.assertEqual(
            current_project.locator(".project-chat").filter(has_text=self.workspace.name).count(),
            0,
        )

        page.keyboard.press("Control+n")
        self.assertTrue(menu.is_visible())
        self.assertTrue(menu.locator("#newChatCurrent").evaluate("node => node === document.activeElement"))
        self.assert_browser_clean()

    def test_project_sections_are_direct_full_canvas_views_without_nested_tabs(self):
        page = self.page()
        page.goto(self.server.url_for("chat"))
        page.locator("#app[aria-busy='false']").wait_for()
        current_sections = page.locator("#projectTree nav a")
        self.assertEqual(current_sections.count(), 11)
        self.assertEqual(
            current_sections.all_text_contents(),
            [
                "Chat", "Plan", "Overview", "Agents", "Timeline", "Changes",
                "Advanced tracing", "Files", "Problems", "Plans & prompts", "Context",
            ],
        )

        base = self.server.url_for("chat", include_token=False)
        for view in (
            "plan", "overview", "agents", "timeline", "changes", "evidence",
            "files", "problems", "prompts", "context",
        ):
            page.goto(f"{base}?view={view}")
            page.locator(f'#nativeWorkspace[data-view="{view}"]').wait_for()
            page.locator("#nativeWorkspace .native-head h1").wait_for()
            self.assertTrue(page.locator("#nativeWorkspace").is_visible(), view)
            self.assertEqual(page.locator("main").count(), 1, view)
            self.assertEqual(page.locator("iframe").count(), 0, view)
            self.assertEqual(
                page.locator("#nativeWorkspace .native-tabs, #nativeWorkspace .native-trace-tabs").count(),
                0,
                view,
            )
        self.assert_browser_clean()

    def test_sidebar_switches_projects_sections_and_new_chat_without_leaving_the_shell(self):
        other_temporary = tempfile.TemporaryDirectory()
        other_workspace = Path(other_temporary.name)
        other_store = StateStore(other_workspace)
        other_runtime = AgentRuntime(
            ScriptedProvider([]),
            other_store,
            other_workspace,
            config=replace(RuntimeConfig(), repository_index_warmup_files=0),
            session_id="other-browser-session",
        )
        other_goal = other_store.create_goal(
            "Saved chat in the other project",
            session_id=other_runtime.session_id,
        )
        other_store.transition_goal(
            other_goal.id,
            GoalStatus.CANCELLED,
            reason="saved project-history fixture",
        )
        other_server = LocalWebServer(other_runtime).start()
        other_runtime.local_web_server = other_server

        def recent_projects(*, limit=None):
            del limit
            return (
                {
                    "path": str(self.workspace), "name": self.workspace.name,
                    "available": True, "last_opened": 2.0,
                },
                {
                    "path": str(other_workspace), "name": other_workspace.name,
                    "available": True, "last_opened": 1.0,
                },
            )

        def owner_url(path):
            selected = Path(path).resolve()
            if selected == other_workspace.resolve():
                return other_server.url_for("chat")
            if selected == self.workspace.resolve():
                return self.server.url_for("chat")
            return None

        try:
            with (
                mock.patch(
                    "agent.web_views.service.list_recent_workspaces",
                    side_effect=recent_projects,
                ),
                mock.patch(
                    "agent.web_views.service._owner_url",
                    side_effect=owner_url,
                ),
            ):
                page = self.page()
                page.goto(self.server.url_for("chat"))
                page.locator("#app[aria-busy='false']").wait_for()
                self.assertEqual(int(page.locator("#projectCount").inner_text()), 2)

                other_node = page.locator(".project-node").filter(
                    has_text=other_workspace.name
                )
                other_node.locator(".project-toggle").click()
                self.assertEqual(
                    other_node.locator(".project-chat").all_text_contents(),
                    ["Saved chat in the other project"],
                )
                other_node.get_by_role("link", name="Plan", exact=True).click()
                page.wait_for_url(
                    re.compile(
                        rf"127\.0\.0\.1:{other_server.port}/sessions/other-browser-session/chat\?view=plan"
                    )
                )
                page.locator('#nativeWorkspace[data-view="plan"]').wait_for()

                other_node = page.locator(".project-node.active")
                other_node.get_by_role("button", name="New chat in this project", exact=True).click()
                page.wait_for_url(
                    re.compile(
                        rf"127\.0\.0\.1:{other_server.port}/sessions/other-browser-session/chat\?new=1"
                    )
                )
                self.assertEqual(page.locator("#thread").inner_html(), "")
                self.assertTrue(page.locator("#app").evaluate("node => node.classList.contains('pre-work')"))

                first_node = page.locator(".project-node").filter(
                    has_text=self.workspace.name
                )
                first_node.locator(".project-toggle").click()
                first_node.get_by_role("link", name="Context", exact=True).click()
                page.wait_for_url(
                    re.compile(
                        rf"127\.0\.0\.1:{self.server.port}/sessions/{self.runtime.session_id}/chat\?view=context"
                    )
                )
                page.locator('#nativeWorkspace[data-view="context"]').wait_for()
                self.assert_browser_clean()
        finally:
            other_runtime.close()
            other_store.close()
            other_temporary.cleanup()

    def start_running_fixture(self) -> tuple[WorkNode, AgentRun]:
        self.runtime.approve_plan(1)
        run = self.store.create_ultra_run(
            UltraRun(
                goal_id=self.goal.id,
                provider="test",
                model="offline",
                status=UltraRunStatus.RUNNING,
                plan_revision=1,
                master_plan_fingerprint=self.plan.fingerprint,
                master_approved=True,
                config={"max_depth": 5, "max_nodes": 50},
            )
        )
        node = self.store.create_work_node(
            WorkNode(
                ultra_run_id=run.id,
                title="Implement browser flow",
                objective="Implement and verify the browser flow.",
                contract=TaskContractV1(
                    objective="Implement and verify the browser flow.",
                    success_criteria=("The browser flow works.",),
                    write_paths=("agent/example.py",),
                ),
                status=WorkNodeStatus.IN_PROGRESS,
                assigned_role="frontend",
            )
        )
        agent = self.store.create_agent_run(
            AgentRun(
                ultra_run_id=run.id,
                work_node_id=node.id,
                role="frontend",
                provider="test",
                model="offline",
                phase="implementation",
                status=AgentRunStatus.RUNNING,
                usage={"progress": 62},
            )
        )
        self.store.save_change_set(
            ChangeSetV1(
                ultra_run_id=run.id,
                responsible_agent_id=agent.id,
                parent_id=node.id,
                status=ChangeSetStatus.REVIEWING,
                changed_files=("agent/example.py",),
                diff=(
                    "diff --git a/agent/example.py b/agent/example.py\n"
                    "--- a/agent/example.py\n+++ b/agent/example.py\n"
                    "@@ -1 +1 @@\n-return 1\n+return 2\n"
                ),
                metadata={"reason": "Implement the approved browser flow."},
            )
        )
        return node, agent

    def test_compact_environment_stays_out_of_the_conversation_until_opened(self):
        self.start_running_fixture()
        page = self.page()
        page.set_viewport_size({"width": 870, "height": 486})
        page.goto(self.server.url_for("chat"))
        page.locator("#app[aria-busy='false']").wait_for()

        trigger = page.get_by_role("button", name="Toggle environment")
        trigger.wait_for()
        panel = page.locator("#outputsPanel")
        self.assertFalse(panel.evaluate("node => node.hidden"))
        self.assertTrue(page.locator("#app").evaluate("node => node.classList.contains('outputs-collapsed')"))
        self.assertEqual(trigger.get_attribute("aria-expanded"), "false")
        self.assertEqual(panel.evaluate("node => getComputedStyle(node).opacity"), "0")
        self.assertGreaterEqual(panel.bounding_box()["x"], 870)
        page.wait_for_timeout(420)
        page.screenshot(path=self.artifacts / "chat-environment-compact-closed.png", full_page=True)

        trigger.click()
        page.locator("#app.environment-open").wait_for()
        page.wait_for_timeout(280)
        self.assertEqual(trigger.get_attribute("aria-expanded"), "true")
        self.assertEqual(panel.evaluate("node => getComputedStyle(node).opacity"), "1")
        self.assertEqual(
            page.locator("#environmentBackdrop").evaluate("node => getComputedStyle(node).pointerEvents"),
            "auto",
        )
        page.screenshot(path=self.artifacts / "chat-environment-compact.png", full_page=True)

        page.locator("#environmentBackdrop").click(position={"x": 400, "y": 240})
        page.locator("#app:not(.environment-open)").wait_for()
        self.assertEqual(trigger.get_attribute("aria-expanded"), "false")
        self.assert_browser_clean()

    def test_empty_chat_has_no_stale_steps_plan_or_default_workers(self):
        self.store.append_event(
            "tool.executed",
            goal_id=self.goal.id,
            entity_type="tool",
            entity_id="old-tool",
            payload={"tool": "read_file", "summary": "Old task should stay isolated"},
        )
        empty_runtime = AgentRuntime(
            ScriptedProvider([]),
            self.store,
            self.workspace,
            config=replace(RuntimeConfig(), repository_index_warmup_files=0),
            session_id="browser-empty-session",
        )
        empty_server = LocalWebServer(empty_runtime).start()
        empty_runtime.local_web_server = empty_server
        try:
            page = self.page()
            page.goto(empty_server.url_for("chat"))
            composer = page.get_by_role("textbox", name="Message GA3BAD")
            composer.wait_for()
            page.locator("#app.pre-work").wait_for()
            page.wait_for_function(
                "() => parseFloat(getComputedStyle(document.querySelector('#app'), '::before').opacity) > .99"
            )

            self.assertEqual(page.locator(".activity-group").count(), 0)
            self.assertEqual(page.locator(".plan-review").count(), 0)
            self.assertTrue(page.locator("#todoDock").is_hidden())
            self.assertTrue(page.locator("#agentDock").is_hidden())
            self.assertTrue(page.locator("#architectureWrap").is_hidden())
            self.assertTrue(page.locator("#outputsPanel").is_hidden())
            self.assertTrue(page.get_by_role("button", name="Toggle environment").is_hidden())
            self.assertEqual(page.locator(".architecture-stage").count(), 0)
            self.assertTrue(page.get_by_role("heading", name="What should we work on?").is_hidden())
            self.assertEqual(page.get_by_text("No task context yet", exact=True).count(), 1)
            self.assertEqual(page.get_by_text("Old task should stay isolated", exact=True).count(), 0)
            self.assertEqual(composer.get_attribute("placeholder"), "Ask anything...")
            self.assertGreater(
                float(page.locator("#app").evaluate(
                    "node => getComputedStyle(node, '::before').opacity"
                )),
                .99,
            )
            self.assertIn(
                "radial-gradient",
                page.locator("#app").evaluate(
                    "node => getComputedStyle(node, '::before').backgroundImage"
                ),
            )
            self.assertEqual(
                page.locator("#sidebar").evaluate("node => getComputedStyle(node).opacity"),
                "1",
            )
            self.assertEqual(
                page.locator("#sidebar").evaluate("node => getComputedStyle(node).pointerEvents"),
                "auto",
            )
            self.assertGreaterEqual(page.locator(".project-toggle").count(), 1)
            self.assertEqual(page.locator(".project-section").count(), 11)
            self.assertEqual(
                page.locator("#outputsPanel").evaluate("node => getComputedStyle(node).opacity"),
                "0",
            )
            box = page.locator("#composer").bounding_box()
            self.assertAlmostEqual(box["x"] + box["width"] / 2, 720, delta=2)
            self.assertAlmostEqual(box["y"] + box["height"] / 2, 500, delta=2)
            self.assertEqual(
                page.locator("#sendButton use").get_attribute("href"),
                "#i-mic",
            )
            page.wait_for_timeout(400)
            page.screenshot(path=self.artifacts / "chat-pre-work.png", full_page=True)

            page.evaluate(
                """() => {
                  const originalFetch = window.fetch.bind(window);
                  window.fetch = (url, options = {}) => {
                    if (options.method === 'POST' && String(url).endsWith('/chat')) {
                      return new Promise(() => {});
                    }
                    return originalFetch(url, options);
                  };
                }"""
            )
            composer.fill("Inspect this project and prepare the first working plan")
            self.assertEqual(
                page.locator("#sendButton use").get_attribute("href"),
                "#i-send",
            )
            composer.press("Enter")
            page.locator("#app:not(.pre-work)").wait_for()
            page.wait_for_timeout(850)
            self.assertEqual(
                page.locator("#app").evaluate(
                    "node => getComputedStyle(node, '::before').opacity"
                ),
                "0",
            )
            working_box = page.locator("#composer").bounding_box()
            self.assertGreater(working_box["y"], 800)
            self.assertTrue(page.locator("#accessButton").is_visible())
            self.assertEqual(page.get_by_text("Old task should stay isolated", exact=True).count(), 0)
            page.screenshot(path=self.artifacts / "chat-after-first-send.png", full_page=True)
            self.assert_browser_clean()
        finally:
            empty_runtime.close()

    def test_chat_plan_card_can_be_approved_without_the_terminal(self):
        page = self.page()
        page.goto(self.server.url_for("chat"))
        card = page.locator(".plan-review")
        card.wait_for()
        card.get_by_role("button", name="Approve & work").click()
        page.locator("#toast").get_by_text(
            "Plan r1 approved. Work is starting.", exact=True
        ).wait_for()
        page.locator(".plan-review").wait_for(state="detached")

        self.assertEqual(self.store.get_latest_plan(self.goal.id).status.value, "accepted")
        self.assertEqual(self.store.get_goal(self.goal.id).status, GoalStatus.RUNNING)
        self.assert_browser_clean()

    def test_terminal_chat_hides_stale_plan_and_boundary_controls_in_both_themes(self):
        self.start_running_fixture()
        self.store.transition_goal(self.goal.id, GoalStatus.REVISING)
        repair = self.store.create_plan(
            self.goal.id,
            "A stale repair proposal must remain read only.",
            [task_value("R001", "Inspect stale visibility")],
            **basis("R001"),
        )
        self.store.transition_goal(self.goal.id, GoalStatus.AWAITING_PLAN_APPROVAL)
        self.store.transition_goal(self.goal.id, GoalStatus.RUNNING)
        self.store.update_goal_metadata(
            self.goal.id,
            pending_tool_approval={
                "tool": "run_command",
                "arguments": {"command": "python -m pytest"},
                "risk": "high",
                "action_fingerprint": "stale-browser-approval",
            },
            provider_recovery={
                "state": "paused",
                "stage": "verification",
                "last_error": "stale browser recovery",
            },
        )
        self.store.transition_goal(self.goal.id, GoalStatus.VERIFYING)
        self.store.transition_goal(self.goal.id, GoalStatus.REVIEWING)
        self.store.transition_goal(self.goal.id, GoalStatus.COMPLETED)

        page = self.page()
        page.goto(self.server.url_for("chat"))
        page.locator("#app[aria-busy='false']").wait_for()

        self.assertEqual(page.locator(".plan-review").count(), 0)
        self.assertEqual(page.get_by_role("button", name="Approve & work").count(), 0)
        self.assertEqual(page.get_by_role("button", name="Allow once").count(), 0)
        self.assertEqual(page.get_by_role("button", name=re.compile("Retry")).count(), 0)
        self.assertTrue(page.locator("#questionPrompt").is_hidden())
        page.locator(".completion-note").wait_for()
        self.assertTrue(page.get_by_text("Complete", exact=False).first.is_visible())
        page.locator("#agentDock").click()
        page.locator(".architecture-dock.expanded").wait_for()
        self.assertEqual(
            page.locator(".architecture-helper").inner_text(),
            "Worker history is read only for this finished task.",
        )
        self.assertEqual(
            page.locator("#architectureSubtitle").inner_text(),
            "Saved roles and evidence from this task",
        )
        page.locator(".architecture-stage").first.click()
        self.assertTrue(page.locator("#architectureCommand").is_hidden())
        self.assertEqual(page.locator(".architecture-item:not(:disabled)").count(), 0)
        self.assertEqual(page.locator("#architectureFooter").inner_text(), "Open worker history")
        page.keyboard.press("Escape")
        page.keyboard.press("Escape")
        page.wait_for_timeout(320)
        page.screenshot(path=self.artifacts / "chat-terminal-boundaries-dark.png", full_page=True)

        page.get_by_role("button", name="Use light theme").click()
        self.assertEqual(
            page.locator("html").get_attribute("data-theme"),
            "light",
        )
        page.wait_for_timeout(180)
        page.screenshot(path=self.artifacts / "chat-terminal-boundaries-light.png", full_page=True)

        page.locator('[data-workspace-view="plan"]').first.click()
        page.get_by_role("heading", name="A stale repair proposal must remain read only.").wait_for()
        self.assertEqual(page.get_by_role("button", name="Start execution").count(), 0)
        self.assertEqual(page.get_by_role("button", name="Update preview").count(), 0)
        self.assertEqual(page.locator("#nativePlanDocument").count(), 0)
        self.assertEqual(repair.status.value, "pending_approval")
        self.assert_browser_clean()

    def test_resolved_tool_approval_disappears_from_chat_immediately(self):
        self.runtime.approve_plan(self.plan.revision)
        fingerprint = "chat-tool-approval-" + ("a" * 48)
        self.store.update_goal_metadata(
            self.goal.id,
            pending_tool_approval={
                "tool": "run_command",
                "arguments": {"command": "npm test"},
                "risk": "high",
                "action_fingerprint": fingerprint,
            },
        )
        page = self.page()
        page.goto(self.server.url_for("chat"))
        approval = page.get_by_role("button", name="Allow once")
        approval.wait_for()

        with mock.patch.object(self.runtime, "resolve_tool_approval", return_value=True):
            approval.click()
            page.locator(".boundary-card").filter(has_text="Allow run command?").wait_for(
                state="detached"
            )

        self.assertEqual(page.get_by_role("button", name="Allow once").count(), 0)
        self.assertEqual(page.get_by_role("button", name="Allow this session").count(), 0)
        self.assertEqual(page.get_by_role("button", name="Deny").count(), 0)
        workspace = page.evaluate(
            """async () => (await fetch(`/api/sessions/${location.pathname.split('/')[2]}/workspace`)).json()"""
        )
        self.assertIsNone(workspace["tool_approval"])
        self.assertNotEqual((workspace["required_action"] or {}).get("kind"), "allow_tool")
        self.assert_browser_clean()

    def test_new_request_never_inherits_terminal_plan_workers_or_status(self):
        self.start_running_fixture()
        self.store.transition_goal(
            self.goal.id,
            GoalStatus.CANCELLED,
            reason="the previous browser task ended",
        )
        session = self.store.get_workflow_session(self.runtime.session_id)
        state = dict(session["state"])
        state["pending_semantic_turn"] = {
            "turn_id": "browser-new-request",
            "original_input": "Reply with exactly UI_FLOW_OK",
            "request_fingerprint": "browser-new-request-fingerprint",
            "status": "routing",
            "stage": "goal_intake",
            "interaction_mode": "normal",
            "model_capability_envelope": self.runtime.model_capability_envelope().to_dict(),
        }
        self.store.save_workflow_session(
            self.runtime.session_id,
            goal_id=None,
            session_mode=str(session["session_mode"]),
            plan_state=str(session["plan_state"]),
            run_state="executing",
            ultra_profile=str(session["ultra_profile"]),
            sleep_state=str(session["sleep_state"]),
            state=state,
        )

        page = self.page()
        page.goto(self.server.url_for("chat"))
        page.locator("#app[aria-busy='false']").wait_for()

        self.assertEqual(page.locator("#headerStatus").inner_text(), "Understanding")
        self.assertEqual(page.locator(".completion-note").count(), 0)
        self.assertEqual(page.locator(".plan-review").count(), 0)
        self.assertTrue(page.locator("#agentDock").is_hidden())
        self.assertTrue(page.locator("#architectureWrap").is_hidden())
        self.assertEqual(page.get_by_role("button", name="Approve & work").count(), 0)
        self.assert_browser_clean()

    def test_composer_control_waits_for_commands_then_pauses_and_resumes(self):
        self.start_running_fixture()
        action_id = self.store.begin_action(
            self.goal.id,
            "run_command",
            {"command": "python -m pytest tests/test_local_web_views_browser.py"},
            task_id=self.plan.tasks[0].id,
        )
        page = self.page()
        page.goto(self.server.url_for("chat"))
        control = page.locator("#sendButton")
        page.locator("#app[aria-busy='false']").wait_for()

        self.assertEqual(control.get_attribute("data-mode"), "waiting")
        self.assertEqual(control.get_attribute("disabled"), "")
        self.assertIn("run command", control.get_attribute("aria-label"))
        self.assertEqual(control.locator(".send-loader").count(), 1)

        self.store.complete_action(action_id, "command completed")
        page.reload()
        page.locator("#app[aria-busy='false']").wait_for()
        self.assertEqual(control.get_attribute("data-mode"), "pause")
        self.assertEqual(control.locator("use").get_attribute("href"), "#i-stop")
        self.assertEqual(control.get_attribute("aria-label"), "Pause and save current work")

        control.click()
        page.locator("#toast").get_by_text(
            "Pause requested. Work will stop at the next saved checkpoint.",
            exact=True,
        ).wait_for()
        self.assertTrue(self.store.get_goal(self.goal.id).metadata["pause_requested"])

        self.runtime.complete_requested_pause()
        page.reload()
        page.locator("#app[aria-busy='false']").wait_for()
        self.assertEqual(control.get_attribute("data-mode"), "resume")
        self.assertEqual(control.locator("use").get_attribute("href"), "#i-play")
        self.assertEqual(control.get_attribute("aria-label"), "Resume saved work")
        self.assert_browser_clean()

    def test_shell_has_exactly_plan_and_live_with_reference_theme(self):
        page = self.page()
        page.goto(self.server.url_for("plan"))
        page.get_by_role("heading", name="Here is the complete plan.").wait_for()

        self.assertEqual(
            [value.strip() for value in page.locator(".primary-nav button").all_text_contents()],
            ["Plan", "Live"],
        )
        self.assertEqual(page.locator("select").count(), 0)
        self.assertEqual(page.get_by_text("Full Auto", exact=False).count(), 0)
        self.assertEqual(
            page.locator("body").evaluate("node => getComputedStyle(node).backgroundColor"),
            "rgb(22, 23, 23)",
        )
        self.assertEqual(
            page.locator(".plan-document").evaluate(
                "node => getComputedStyle(node).backgroundColor"
            ),
            "rgb(31, 32, 32)",
        )
        self.assertEqual(
            page.get_by_role("button", name="Preview Execution").evaluate(
                "node => getComputedStyle(node).backgroundColor"
            ),
            "rgb(255, 106, 26)",
        )
        page.wait_for_timeout(300)
        page.screenshot(path=self.artifacts / "ultra-plan-desktop.png", full_page=True)

        page.get_by_role("button", name="Live", exact=True).click()
        page.get_by_role("heading", name="Live work", exact=True).wait_for()
        self.assertTrue(page.url.endswith("/live"))
        self.assertEqual(
            [value.strip() for value in page.locator(".live-tabs button").all_text_contents()],
            ["Overview", "Agents", "Timeline"],
        )
        page.wait_for_timeout(450)
        page.screenshot(path=self.artifacts / "ultra-live-desktop.png", full_page=True)
        self.assert_browser_clean()

    def test_chat_uses_charcoal_workspace_theme_and_meaningful_activity_icons(self):
        self.store.append_event(
            "tool.executed",
            goal_id=self.goal.id,
            entity_type="tool",
            entity_id="read-file",
            payload={
                "summary": "Read the workspace configuration",
                "tool": "read_file",
                "phase": "inspection",
                "status": "completed",
            },
        )
        page = self.page()
        page.goto(self.server.url_for("chat"))
        page.get_by_role("textbox", name="Message GA3BAD").wait_for()
        page.locator("#app[aria-busy='false']").wait_for()

        self.assertEqual(
            page.locator("body").evaluate("node => getComputedStyle(node).backgroundColor"),
            "rgb(22, 23, 23)",
        )
        self.assertEqual(page.locator(".plan-card").count(), 0)
        self.assertEqual(page.locator(".plan-review").count(), 1)
        self.assertEqual(page.get_by_role("button", name="Approve & work").count(), 1)
        self.assertTrue(page.locator("#todoDock").is_hidden())
        self.assertTrue(page.locator(".outputs-panel").is_hidden())
        self.assertTrue(page.get_by_role("button", name="Toggle environment").is_hidden())
        self.assertTrue(page.locator("#agentDock").is_hidden())
        self.assertTrue(page.locator("#architectureWrap").is_hidden())
        self.assertEqual(page.locator(".architecture-stage").count(), 0)

        _frontend_node, frontend_agent = self.start_running_fixture()
        for role in ("planner", "tester", "reviewer"):
            node = self.store.create_work_node(
                WorkNode(
                    ultra_run_id=frontend_agent.ultra_run_id,
                    title=f"{role.title()} browser work",
                    objective=f"Complete the {role} browser work.",
                    contract=TaskContractV1(
                        objective=f"Complete the {role} browser work.",
                        success_criteria=("The browser work is complete.",),
                    ),
                    status=WorkNodeStatus.PENDING,
                    assigned_role=role,
                )
            )
            self.store.create_agent_run(
                AgentRun(
                    ultra_run_id=frontend_agent.ultra_run_id,
                    work_node_id=node.id,
                    role=role,
                    provider="test",
                    model="offline",
                    phase=role,
                    status=AgentRunStatus.QUEUED,
                )
            )
        page.reload()
        page.get_by_role("textbox", name="Message GA3BAD").wait_for()
        page.locator("#app[aria-busy='false']").wait_for()
        page.locator(".todo-trigger").wait_for()
        self.assertTrue(page.locator(".todo-popover").is_hidden())
        page.locator(".work-status").last.wait_for()
        page.wait_for_timeout(250)
        status_box = page.locator(".work-status").last.bounding_box()
        todo_box = page.locator("#todoTrigger").bounding_box()
        self.assertIsNotNone(status_box)
        self.assertIsNotNone(todo_box)
        self.assertLessEqual(
            status_box["y"] + status_box["height"],
            todo_box["y"],
        )
        composer = page.locator("#composer")
        self.assertEqual(
            composer.evaluate("node => getComputedStyle(node).backgroundColor"),
            "rgb(51, 47, 48)",
        )
        self.assertEqual(
            composer.evaluate("node => getComputedStyle(node).borderColor"),
            "rgb(72, 68, 69)",
        )
        page.locator("#composerInput").click()
        page.wait_for_timeout(220)
        self.assertEqual(
            composer.evaluate("node => getComputedStyle(node).borderColor"),
            "rgba(0, 0, 0, 0)",
        )
        self.assertEqual(
            composer.evaluate("node => getComputedStyle(node, '::before').opacity"),
            "1",
        )
        self.assertIn(
            "rgba(21, 156, 255, 0.24)",
            composer.evaluate("node => getComputedStyle(node).boxShadow"),
        )
        self.assertIn(
            "linear-gradient",
            composer.evaluate("node => getComputedStyle(node, '::before').backgroundImage"),
        )
        page.locator("#composerInput").evaluate("node => node.blur()")
        self.assertEqual(page.locator(".outputs-panel").evaluate("node => getComputedStyle(node).position"), "fixed")
        self.assertLess(page.locator(".outputs-panel").bounding_box()["y"], 90)
        page.locator(".environment-row[data-environment-action='changes']").click()
        page.locator("#modal").get_by_role("heading", name="Changes", exact=True).wait_for()
        self.assertEqual(page.locator("#modal").get_by_text("agent/example.py", exact=True).count(), 1)
        self.assertEqual(page.locator("#modal").get_by_role("link", name="Open changes").count(), 1)
        page.locator("#modalClose").click()
        dock = page.locator(".architecture-dock")
        dock.wait_for()
        self.assertEqual(dock.evaluate("node => getComputedStyle(node).width"), "124px")
        self.assertEqual(dock.evaluate("node => getComputedStyle(node).height"), "38px")
        self.assertEqual(
            dock.evaluate("node => getComputedStyle(node).backgroundColor"),
            "rgb(29, 30, 30)",
        )
        self.assertEqual(page.locator(".architecture-stage").count(), 4)
        self.assertGreaterEqual(page.locator(".architecture-stage svg").count(), 1)
        self.assertEqual(page.locator(".architecture-dock img").count(), 0)
        self.assertEqual(page.locator("#architectureFooter").evaluate("node => getComputedStyle(node).opacity"), "0")

        dock.click()
        page.locator(".architecture-dock.expanded").wait_for()
        page.wait_for_timeout(700)
        self.assertEqual(dock.evaluate("node => getComputedStyle(node).width"), "440px")
        dock_box = dock.bounding_box()
        composer_box = composer.bounding_box()
        self.assertGreaterEqual(composer_box["y"] - (dock_box["y"] + dock_box["height"]), 0)
        self.assertLessEqual(composer_box["y"] - (dock_box["y"] + dock_box["height"]), 2)
        self.assertEqual(page.locator(".architecture-stage").count(), 4)
        self.assertEqual(page.locator(".architecture-stage").first.evaluate("node => getComputedStyle(node).backgroundColor"), "rgba(0, 0, 0, 0)")
        self.assertEqual(dock.get_by_text("Workers", exact=True).count(), 1)
        self.assertEqual(page.locator("#architectureFooter").inner_text(), "Select a worker")
        self.assertEqual(
            page.locator(".architecture-stage").first.locator(".architecture-avatar").evaluate("node => getComputedStyle(node).backgroundColor"),
            "rgb(53, 42, 34)",
        )
        worker = page.locator(".architecture-stage").first
        self.assertGreaterEqual(
            worker.locator(".architecture-stage-name").bounding_box()["y"],
            worker.locator(".architecture-avatar").bounding_box()["y"]
            + worker.locator(".architecture-avatar").bounding_box()["height"]
            + 10,
        )
        self.assertEqual(page.locator("#orchestrationBackdrop").evaluate("node => getComputedStyle(node).opacity"), "1")
        self.assertIn("blur", page.locator("#orchestrationBackdrop").evaluate("node => getComputedStyle(node).backdropFilter"))

        page.locator("#closeArchitecture").click()
        page.locator(".architecture-dock:not(.expanded)").wait_for()
        page.locator("#todoTrigger").click()
        page.locator(".todo-popover").wait_for()
        page.wait_for_timeout(550)
        self.assertNotIn("expanded", dock.get_attribute("class"))
        self.assertEqual(
            page.locator("#architectureWrap").evaluate(
                "node => getComputedStyle(node).opacity"
            ),
            "0",
        )
        page.locator("#agentDock").click()
        page.locator(".architecture-dock.expanded").wait_for()
        page.wait_for_timeout(550)
        self.assertTrue(page.locator(".todo-popover").is_hidden())
        self.assertEqual(
            page.locator("#todoDock").evaluate(
                "node => getComputedStyle(node).opacity"
            ),
            "0",
        )

        page.get_by_role("button", name="Open Frontend #1", exact=True).click()
        page.locator(".architecture-popup.open").wait_for()
        self.assertEqual(page.locator(".architecture-items").evaluate("node => getComputedStyle(node).scrollbarWidth"), "none")
        page.locator(".architecture-popup").get_by_text("Implement browser flow", exact=True).wait_for()
        page.locator(".architecture-item").first.click()
        page.locator(".architecture-command.open").wait_for()
        self.assertIn("guidance", page.locator("#architectureCommandInput").get_attribute("placeholder"))
        page.keyboard.press("Escape")
        page.keyboard.press("Escape")
        page.keyboard.press("Escape")
        page.locator(".architecture-dock:not(.expanded)").wait_for()
        activity = page.locator(".activity-group").first
        self.assertEqual(activity.count(), 1)
        activity.locator("summary").click()
        self.assertEqual(activity.locator(".activity-icon svg").count(), 1)
        self.assertEqual(activity.locator(".activity-icon.read").count(), 1)
        self.assertEqual(
            activity.locator(".activity-icon.read").evaluate(
                "node => getComputedStyle(node).backgroundColor"
            ),
            "rgb(52, 104, 212)",
        )
        self.assertEqual(page.get_by_text("Read the workspace configuration", exact=True).count(), 1)
        activity_handle = activity.element_handle()
        page.wait_for_timeout(5_200)
        self.assertTrue(activity.evaluate("(node, before) => node === before", activity_handle))

        composer_before = page.locator("#composer").bounding_box()
        sidebar_before = page.locator("#sidebar").bounding_box()
        page.get_by_role("button", name="RTL").click()
        self.assertEqual(
            page.locator("#composerInput").evaluate("node => getComputedStyle(node).direction"),
            "rtl",
        )
        self.assertEqual(page.locator("#composer").bounding_box(), composer_before)
        self.assertEqual(page.locator("#sidebar").bounding_box(), sidebar_before)
        page.screenshot(path=self.artifacts / "chat-desktop.png", full_page=True)

        page.set_viewport_size({"width": 390, "height": 844})
        dock.click()
        page.locator(".architecture-dock.expanded").wait_for()
        page.wait_for_timeout(550)
        self.assertEqual(dock.evaluate("node => getComputedStyle(node).width"), "370px")
        dock_box = dock.bounding_box()
        for worker_stage in page.locator(".architecture-stage").all():
            worker_box = worker_stage.bounding_box()
            self.assertGreaterEqual(worker_box["x"], dock_box["x"])
            self.assertLessEqual(
                worker_box["x"] + worker_box["width"],
                dock_box["x"] + dock_box["width"],
            )
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
        page.screenshot(path=self.artifacts / "chat-runtime-dock-mobile.png", full_page=True)
        self.assert_browser_clean()

    def test_running_tools_use_color_coded_icons_and_synchronized_loaders(self):
        for event_type, entity_id, payload in (
            (
                "tool.executed",
                "read-file",
                {
                    "summary": "Read project configuration",
                    "tool": "read_file",
                    "phase": "inspection",
                    "status": "completed",
                },
            ),
            (
                "tool.started",
                "run-command",
                {
                    "summary": "Run focused browser checks",
                    "tool": "run_command",
                    "phase": "execution",
                    "status": "active",
                },
            ),
        ):
            self.store.append_event(
                event_type,
                goal_id=self.goal.id,
                entity_type="tool",
                entity_id=entity_id,
                payload=payload,
            )

        page = self.page()
        page.goto(self.server.url_for("chat"))
        activity = page.locator(".activity-group.working")
        activity.wait_for()

        self.assertEqual(activity.get_attribute("open"), "")
        self.assertIn("Using 1 tool", activity.locator("summary").inner_text())
        self.assertEqual(activity.locator(".stacked-tool.command").count(), 1)
        self.assertEqual(activity.locator(".activity-item.running").count(), 1)
        self.assertEqual(
            activity.locator(".activity-item.running .activity-icon use").get_attribute("href"),
            "#i-code",
        )
        self.assertEqual(
            activity.locator(".activity-icon.command").evaluate(
                "node => getComputedStyle(node).backgroundColor"
            ),
            "rgb(8, 122, 112)",
        )
        loader_cell = activity.locator(".activity-item.running .ai-loader-grid > i").first
        self.assertEqual(
            loader_cell.evaluate("node => getComputedStyle(node).animationName"),
            "ai-loader-grid",
        )
        self.assertEqual(
            loader_cell.evaluate("node => getComputedStyle(node).animationDuration"),
            "1.2s",
        )
        activity.scroll_into_view_if_needed()
        activity.screenshot(path=self.artifacts / "chat-working-tools.png")
        self.assert_browser_clean()

    def test_advanced_tracing_is_standalone_keyboard_navigable_and_clean(self):
        _node, agent = self.start_running_fixture()
        page = self.page()
        page.goto(self.server.url_for("advanced-tracing"))
        page.get_by_role("heading", name="Overview", exact=True).wait_for()

        self.assertTrue(page.url.endswith("/advanced-tracing"))
        self.assertEqual(page.locator(".primary-nav, .live-tabs").count(), 0)
        self.assertEqual(
            page.locator("body").evaluate("node => getComputedStyle(node).backgroundColor"),
            "rgb(22, 23, 23)",
        )

        page.get_by_role("button", name="Files", exact=False).click()
        page.get_by_role("heading", name="Files", exact=True).wait_for()
        self.assertNotIn("null", page.locator("main").inner_text().split())

        page.get_by_role("button", name="Agents & models", exact=False).click()
        page.get_by_role("heading", name="Agents & models", exact=True).wait_for()
        page.get_by_text(agent.role, exact=False).first.wait_for()
        page.keyboard.press("/")
        search = page.get_by_role("searchbox", name="Find in trace")
        self.assertTrue(search.evaluate("node => node === document.activeElement"))
        search.fill(agent.role)
        self.assertGreaterEqual(page.locator(".trace-row").count(), 1)
        page.screenshot(
            path=self.artifacts / "advanced-tracing-desktop.png",
            full_page=True,
        )
        self.assert_browser_clean()

    def test_show_diff_is_standalone_exact_and_keyboard_navigable(self):
        self.start_running_fixture()
        page = self.page()
        page.goto(self.server.url_for("show-diff"))
        page.get_by_role("heading", name="agent/example.py", exact=True).wait_for()

        self.assertTrue(page.url.endswith("/show-diff"))
        self.assertEqual(page.locator(".primary-nav, .live-tabs").count(), 0)
        self.assertEqual(page.locator(".file-row").count(), 1)
        self.assertGreater(page.locator(".diff-line.added").count(), 0)
        self.assertGreater(page.locator(".diff-line.deleted").count(), 0)
        self.assertTrue(page.get_by_role("button", name="Copy full diff").is_enabled())

        page.keyboard.press("/")
        search = page.get_by_role("searchbox", name="Find a file")
        self.assertTrue(search.evaluate("node => node === document.activeElement"))
        search.fill("example.py")
        self.assertEqual(page.locator(".file-row").count(), 1)
        page.screenshot(path=self.artifacts / "workflow-diff-desktop.png", full_page=True)
        self.assert_browser_clean()

    def test_advanced_changes_offer_copyable_history_and_exact_diff(self):
        self.start_running_fixture()
        page = self.page()
        page.goto(self.server.url_for("advanced-tracing"))
        page.get_by_role("button", name="Changes", exact=False).click()
        page.get_by_role("heading", name="Changes", exact=True).wait_for()
        self.assertTrue(page.get_by_role("button", name="Copy section").is_visible())
        page.locator(".trace-row").first.click()
        self.assertTrue(page.get_by_role("button", name="Copy record").is_visible())
        self.assertTrue(page.get_by_role("button", name="Copy diff").is_visible())
        self.assertIn("+return 2", page.locator(".diff-view").inner_text())
        self.assert_browser_clean()

    def test_plan_document_requires_team_preview_then_second_approval(self):
        page = self.page()
        page.goto(self.server.url_for("plan"))
        editor = page.get_by_label("Editable plan document")
        editor.wait_for()
        editor.fill(editor.input_value() + "\n\n2. Verify the result\nRun the focused browser checks.")

        self.assertEqual(page.get_by_role("button", name="Start Execution").count(), 0)
        page.get_by_role("button", name="Update Execution preview").click()
        page.get_by_role("heading", name="Execution preview").wait_for()
        self.assertEqual(page.locator(".team-member").count(), 2)
        self.assertEqual(self.store.get_latest_plan(self.goal.id).revision, 2)
        self.assertIsNone(self.store.get_goal(self.goal.id).active_plan_revision)
        page.wait_for_timeout(3800)
        page.screenshot(path=self.artifacts / "ultra-plan-team-preview.png", full_page=True)

        page.get_by_role("button", name="Start Execution").click()
        page.get_by_role("heading", name="Execution is running.").wait_for()
        self.assertEqual(self.store.get_goal(self.goal.id).active_plan_revision, 2)
        page.wait_for_timeout(200)
        self.assertTrue(page.evaluate("window.__closeRequested"))
        self.assert_browser_clean()

    def test_plan_prompt_survives_live_refresh_and_reload(self):
        self.store.transition_goal(
            self.goal.id,
            GoalStatus.CANCELLED,
            reason="show the empty Ultra Plan composer",
        )
        self.runtime.transition_mode("plan")
        page = self.page()
        page.goto(self.server.url_for("plan"))
        editor = page.get_by_label("What should Ultra Plan prepare?")
        editor.wait_for()
        draft = "Keep this detailed prompt while live events refresh the page."
        editor.fill(draft)

        page.evaluate("refresh({force: true})")
        page.wait_for_timeout(500)
        self.assertEqual(editor.input_value(), draft)
        self.assertTrue(editor.evaluate("node => document.activeElement === node"))

        page.reload()
        restored = page.get_by_label("What should Ultra Plan prepare?")
        restored.wait_for()
        self.assertEqual(restored.input_value(), draft)
        self.assertLess(restored.bounding_box()["height"], 180)
        page.wait_for_timeout(400)
        self.assertEqual(
            page.locator("#planPage").evaluate("node => getComputedStyle(node).opacity"),
            "1",
        )
        page.screenshot(path=self.artifacts / "ultra-plan-composer.png", full_page=True)
        self.assert_browser_clean()

    def test_live_tree_timeline_and_diff_are_read_only(self):
        node, _agent = self.start_running_fixture()
        page = self.page()
        page.goto(self.server.url_for("live"))
        page.get_by_role("heading", name="Live work", exact=True).wait_for()

        page.get_by_role("tab", name="Agents", exact=True).click()
        page.get_by_role("heading", name="GA3BAD Core", exact=True).wait_for()
        page.locator(f"[data-node='{node.id}']").click()
        self.assertTrue(
            page.locator(".agent-inspector").get_by_text(
                "Implement and verify the browser flow.", exact=True
            ).is_visible()
        )
        self.assertTrue(page.get_by_text("Files changing", exact=True).is_visible())

        page.get_by_role("tab", name="Timeline", exact=True).click()
        page.locator(".timeline-toolbar").wait_for()
        page.get_by_role("button", name="Problems", exact=True).click()
        self.assertEqual(page.locator("textarea").count(), 0)

        page.get_by_role("tab", name="Overview", exact=True).click()
        page.get_by_role("button", name="agent/example.py", exact=True).click()
        page.get_by_role("heading", name="agent/example.py", exact=True).wait_for()
        self.assertTrue(page.get_by_text("This is an audit view.", exact=False).is_visible())
        self.assertEqual(page.locator("#drawerBody button").count(), 0)
        page.screenshot(path=self.artifacts / "ultra-live-diff.png", full_page=True)
        self.assert_browser_clean()

    def test_live_agents_renders_every_run_with_waiting_state_and_result(self):
        node, _running = self.start_running_fixture()
        run = self.store.get_active_ultra_run(self.goal.id)
        queued = self.store.create_agent_run(
            AgentRun(
                ultra_run_id=run.id,
                work_node_id=node.id,
                role="tester",
                provider="test",
                model="offline",
                phase="testing",
                status=AgentRunStatus.QUEUED,
            )
        )
        completed = self.store.create_agent_run(
            AgentRun(
                ultra_run_id=run.id,
                work_node_id=node.id,
                role="reviewer",
                provider="test",
                model="offline",
                phase="reviewing",
                status=AgentRunStatus.COMPLETED,
                result=ResultPackageV1(
                    summary="The implementation passed independent review.",
                    changed_files=("agent/example.py",),
                ),
            )
        )
        page = self.page()
        page.goto(self.server.url_for("live"))
        page.get_by_role("tab", name="Agents", exact=True).click()

        page.locator(".agent-node.agent-run").nth(2).wait_for()
        self.assertEqual(page.locator(".agent-node.agent-run").count(), 3)
        self.assertTrue(page.get_by_text("Waiting", exact=True).is_visible())

        page.locator(f"[data-node='agent:{queued.id}']").click()
        self.assertTrue(page.get_by_text("Waiting for its dependency", exact=False).is_visible())
        page.locator(f"[data-node='agent:{completed.id}']").click()
        self.assertTrue(
            page.locator(".agent-result p").get_by_text(
                "The implementation passed independent review.", exact=True
            ).is_visible()
        )
        self.assertTrue(page.get_by_text("Latest result", exact=True).is_visible())
        page.screenshot(path=self.artifacts / "ultra-live-all-agents.png", full_page=True)
        self.assert_browser_clean()

    def test_blocker_exposes_only_small_recovery_controls(self):
        self.runtime.approve_plan(1)
        fingerprint = "browser-approval-" + ("c" * 64)
        self.store.update_goal_metadata(
            self.goal.id,
            pending_tool_approval={
                "tool": "run_command",
                "arguments": {"command": "npm install three"},
                "risk": "critical",
                "action_fingerprint": fingerprint,
                "policy_group": "dangerous_command",
            },
        )
        page = self.page()
        page.goto(self.server.url_for("live"))
        blocker = page.locator("#blocker:not(.hidden)")
        blocker.wait_for()
        self.assertEqual(
            [value.strip() for value in blocker.locator("button").all_text_contents()],
            ["Allow once", "Deny", "Stop safely"],
        )
        self.assertEqual(page.get_by_text("Always allow", exact=False).count(), 0)
        page.set_viewport_size({"width": 390, "height": 844})
        self.assertTrue(page.get_by_role("button", name="Stop safely", exact=True).is_visible())
        page.wait_for_timeout(450)
        page.screenshot(path=self.artifacts / "ultra-live-blocker-mobile.png", full_page=True)
        self.assert_browser_clean()

    def test_exhausted_quality_recovery_keeps_its_model_action_in_chat(self):
        self.runtime.approve_plan(1)
        self.store.update_goal_metadata(
            self.goal.id,
            auto_retryable=False,
            waiting_on="recovery",
            retry_reason="The bounded quality strategy remained below target.",
            recovery_kind="quality",
            recovery_strategy="await_cloud_or_harness_state_change",
            in_scope_quality_revision_attempts=2,
            provider_recovery={
                "state": "retrying",
                "auto_resumable": False,
                "cloud_pool_exhausted": True,
            },
            workflow_stage_checkpoint={
                "auto_resumable": False,
                "recovery_disposition": "await_cloud_or_harness_state_change",
            },
        )
        self.store.transition_goal(
            self.goal.id,
            GoalStatus.RECOVERING,
            reason="bounded quality recovery exhausted",
        )
        self.runtime._update_execution_lease(
            stage="ultra-boundary",
            state="boundary",
        )

        page = self.page()
        page.goto(self.server.url_for("chat"))
        page.locator("#app[aria-busy='false']").wait_for()

        action = page.get_by_role("button", name="Change model and continue")
        action.wait_for()
        self.assertTrue(action.is_visible())
        self.assertEqual(action.count(), 1)
        self.assertEqual(page.get_by_role("button", name="Retry saved stage").count(), 0)
        self.assertEqual(page.get_by_text("Retrying…", exact=True).count(), 0)
        page.wait_for_timeout(350)
        page.screenshot(
            path=self.artifacts / "project-145-recovery-fixed-dark.png",
            full_page=True,
        )
        action.click()
        page.locator("#modal").get_by_role(
            "heading", name="Choose a model", exact=True
        ).wait_for()
        current_model = page.locator("#modal .model-row.selected")
        current_model.wait_for()
        self.assertEqual(current_model.get_attribute("disabled"), "")
        self.assertEqual(current_model.get_attribute("aria-disabled"), "true")
        self.assertEqual(current_model.get_by_text("Current", exact=True).count(), 1)
        page.screenshot(
            path=self.artifacts / "project-145-recovery-model-choice-dark.png",
            full_page=True,
        )
        page.locator("#modalClose").click()
        page.get_by_role("button", name="Use light theme").click()
        page.wait_for_timeout(250)
        page.screenshot(
            path=self.artifacts / "project-145-recovery-fixed-light.png",
            full_page=True,
        )
        self.assert_browser_clean()


if __name__ == "__main__":
    unittest.main()
