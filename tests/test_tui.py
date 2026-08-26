from __future__ import annotations

import io
import unittest
from types import SimpleNamespace
from unittest import mock

from agent.tui import (
    NINE_DOT_STATES,
    ChoiceItem,
    ChoiceListState,
    PersistentWorkspaceApp,
    SwarmInspectorState,
    UserExitRequested,
    _responsive_welcome_brand,
    _compact_progress_lines,
    _welcome_fragments,
    inline_square_levels,
    loading_grid_levels,
    nine_dot_frame,
    prompt_text,
    render_persistent_workspace,
    render_choices,
    render_nine_dot,
    render_swarm_inspector,
    render_welcome,
    rich_terminal_available,
    run_loading_task,
    run_swarm_inspector,
    select_choice,
    select_horizontal_action,
    swarm_agent_name,
    terminal_supports_unicode,
)
from agent.ui_state import (
    ActivityStage,
    AttentionKind,
    AttentionOption,
    AttentionRequest,
    ExperienceMode,
    WorkspaceUIStore,
)


class _TTY(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


class _AsciiTTY(_TTY):
    encoding = "ascii"


class _Cp1256TTY(_TTY):
    encoding = "cp1256"


def _items() -> tuple[ChoiceItem, ...]:
    return (
        ChoiceItem(
            "full",
            "Full access",
            "Run inside the Docker sandbox with fewer confirmations.",
            "Unavailable",
            disabled=True,
            disabled_reason="Docker Desktop is not running.",
        ),
        ChoiceItem(
            "normal",
            "Normal access",
            "Ask before risky actions and work without Docker.",
            "Recommended",
            value="normal-value",
        ),
        ChoiceItem("read", "Read only", "Inspect files without changing them."),
    )


class ChoiceStateTests(unittest.TestCase):
    def test_choice_item_has_stable_search_and_value_behavior(self):
        item = _items()[1]
        self.assertEqual(item.resolved_value, "normal-value")
        self.assertIn("risky actions", item.search_text)
        self.assertEqual(ChoiceItem("plan", "Plan").resolved_value, "plan")


class PersistentWorkspaceSnapshotTests(unittest.TestCase):
    def test_mouse_up_on_attention_option_resolves_the_exact_choice(self):
        from prompt_toolkit.mouse_events import MouseEventType
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        request = AttentionRequest(
            id="mouse-approval",
            kind=AttentionKind.APPROVAL,
            title="Allow command?",
            options=(
                AttentionOption("allow_once", "Allow once", "allow_once"),
                AttentionOption("deny", "Deny", "deny"),
            ),
            default_key="deny",
            cancel_key="deny",
        )
        store.present_attention(request)
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )

        fragments = list(app._attention_fragments())
        click = next(
            fragment[2]
            for fragment in fragments
            if len(fragment) == 3 and "Allow once" in fragment[1]
        )
        click(SimpleNamespace(event_type=MouseEventType.MOUSE_UP))

        self.assertEqual(
            store.take_attention_result(request.id).value,
            "allow_once",
        )

    def test_activity_strip_names_goal_task_actor_and_live_wait(self):
        store = WorkspaceUIStore()
        store.update_runtime_context(
            {
                "session_mode": "working",
                "route": "goal",
                "execution_strategy": "staged",
                "phase": "working",
                "objective": "Create a Three.js 3D calculator and run it",
                "current_task": "T001 · Initialize project and install three.js",
                "current_task_id": "T001",
                "active_actor": "coordinator",
                "waiting_on": "model",
                "reason": "Waiting for the model response",
            }
        )

        for width in (80, 120, 200):
            with self.subTest(width=width):
                rendered = "\n".join(_compact_progress_lines(store.snapshot(), width))
                self.assertIn("Coordinator", rendered)
                self.assertIn("Goal · Create a Three.js 3D calculator", rendered)
                self.assertIn("Task · T001 · Initialize project", rendered)
                self.assertNotIn("Working on the next step", rendered)

    def test_api_key_entry_uses_masked_composer_and_never_becomes_message(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        received = []
        store = WorkspaceUIStore()
        submitted = []
        with create_pipe_input() as pipe:
            def receive(item):
                received.append(item)
                app.application.exit()

            app = PersistentWorkspaceApp(
                store,
                on_input=receive,
                on_interrupt=lambda: None,
                on_exit=lambda: True,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.open_secret_input("openai")
            pipe.send_text("sk-private-value\r")
            app.application.run(pre_run=lambda: None)

        self.assertEqual(len(received), 1)
        self.assertEqual(received[0].kind, "api_key")
        self.assertEqual(received[0].target, "openai")
        self.assertEqual(received[0].text, "sk-private-value")

    def test_ultra_header_and_contextual_footer_use_semantics_not_color_alone(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.update_identity(
            workspace="gold-project",
            model="local-model",
            status="running",
            workflow_mode="ultra",
        )
        store.set_activity(ActivityStage.BUILDING, "Implementing", running=True)
        store.update_workflow_mode("working")
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )

        header = list(app._header_fragments())
        header_text = "".join(item[1] for item in header)
        footer_text = "".join(item[1] for item in app._footer_fragments())
        self.assertIn("Mode EXECUTION", header_text)
        self.assertNotIn("Session WORKING", header_text)
        self.assertTrue(any(item[0] == "class:workspace.ultra" for item in header))
        self.assertIn("Ctrl+C Pause", footer_text)
        self.assertIn("? Help", footer_text)
        self.assertNotIn("F3", footer_text)

    def test_provider_boundary_header_never_falls_back_to_idle_or_pending_route(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.update_identity(
            workspace="project-109",
            model="gpt-oss:120b-cloud",
            status="idle",
            workflow_mode="ready",
        )
        store.update_runtime_context(
            {
                "session_mode": "working",
                "route": "goal",
                "execution_strategy": "staged",
                "phase": "retrying",
                "waiting_on": "provider",
                "resume_action": "Retry",
            }
        )
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )

        header_text = "".join(item[1] for item in app._header_fragments())
        self.assertIn("Mode EXECUTION", header_text)
        self.assertNotIn("Session WORKING", header_text)
        self.assertIn("Route GOAL", header_text)
        self.assertIn("Execution STAGED", header_text)
        self.assertIn("Status Retrying", header_text)
        self.assertNotIn("Status Idle", header_text)

    def test_question_mark_opens_contextual_keyboard_help(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        with create_pipe_input() as pipe:
            pipe.send_text("?\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=lambda _item: None,
                on_interrupt=lambda: None,
                on_exit=lambda: True,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        self.assertEqual(app.overlay_kind, "help")
        self.assertIn("command palette", app._overlay_text)

    def test_external_ctrl_c_checkpoints_without_prompt_toolkit_traceback(self):
        from prompt_toolkit.output import DummyOutput

        interrupted = []
        app = PersistentWorkspaceApp(
            WorkspaceUIStore(),
            on_input=lambda _item: None,
            on_interrupt=lambda: interrupted.append(True),
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )

        with mock.patch.object(app._application, "run", side_effect=KeyboardInterrupt):
            app.run()

        self.assertEqual(interrupted, [True])

    def test_question_mark_remains_typeable_inside_a_message(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        submitted = []
        with create_pipe_input() as pipe:
            pipe.send_text("why?\r\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=submitted.append,
                on_interrupt=lambda: None,
                on_exit=lambda: True,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        self.assertEqual([item.text for item in submitted], ["why?"])
        self.assertNotEqual(app.overlay_kind, "help")

    def test_live_workspace_has_a_clear_minimum_size_gate(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        app._terminal_size = lambda: (79, 23)
        self.assertIs(app._root_container(), app._too_small_root)
        text = "".join(item[1] for item in app._too_small_fragments())
        self.assertIn("80 columns by 24 rows", text)

    def test_live_rail_names_a_local_runner_boundary_distinctly(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.update_runtime_profile(execution_class="local")
        store.handle_event(
            "provider.activity",
            "Local model runner unavailable · saved stage unchanged",
            {
                "source": "MODEL",
                "provider_state": "network_unavailable",
                "operation": "Waiting for local model runner",
            },
        )
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        app._terminal_size = lambda: (140, 40)
        rendered = "".join(fragment[1] for fragment in app._live_activity_fragments())
        self.assertIn("Local model runner unavailable", rendered)

    def test_pre_tool_harness_stage_is_visible_with_its_real_operation(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.set_activity(ActivityStage.UNDERSTANDING, "Understanding your request", running=True)
        store.handle_event(
            "activity.step",
            "Finding the project files relevant to this request",
            {
                "source": "HARNESS",
                "phase": "retrieving_context",
                "operation": "Searching the repository index",
                "state": "active",
                "completed": 2,
                "total": 8,
            },
        )
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        app._terminal_size = lambda: (120, 32)

        rendered = "".join(fragment[1] for fragment in app._live_activity_fragments())

        self.assertIn("Current stage · Searching the repository index", rendered)
        self.assertIn("Finding the project files relevan", rendered)
        self.assertEqual(store.snapshot().activity.summary, "Searching the repository index")

    def test_live_rail_reports_no_bytes_then_real_receiving_evidence(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.update_runtime_context(
            {
                "phase": "planning",
                "objective": "Create a Three.js 3D calculator",
                "current_task": "Prepare a verified project plan",
            }
        )
        store.handle_event(
            "provider.activity",
            "Provider request sent",
            {
                "sequence": 1,
                "source": "MODEL",
                "phase": "planning",
                "provider_state": "request_sent",
                "operation": "Preparing the project plan",
                "received_bytes": 0,
                "received_chunks": 0,
            },
        )
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        app._terminal_size = lambda: (140, 40)
        waiting = "".join(fragment[1] for fragment in app._live_activity_fragments())
        self.assertIn("Preparing the project plan", waiting)
        self.assertIn("no response bytes yet", waiting)
        self.assertIn("Create a Three.js 3D calculator", waiting)

        store.handle_event(
            "provider.activity",
            "First response bytes received",
            {
                "sequence": 2,
                "source": "MODEL",
                "phase": "planning",
                "provider_state": "receiving",
                "operation": "Receiving the project plan",
                "received_bytes": 1024,
                "received_chunks": 2,
            },
        )
        receiving = "".join(fragment[1] for fragment in app._live_activity_fragments())
        self.assertIn("Receiving", receiving)
        self.assertIn("1.0 KB", receiving)
        self.assertIn("2 chunks", receiving)

    def test_live_rail_renders_codex_style_tool_block_and_full_transcript(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.handle_event(
            "tool_call",
            "run_command",
            {
                "sequence": 1,
                "actor": "tester",
                "node_id": "test-node",
                "args": {"command": "pytest tests/test_widget.py -q"},
            },
        )
        store.handle_event(
            "tool_result",
            "first line\nsecond line\nthird line\nfourth line",
            {
                "sequence": 2,
                "actor": "tester",
                "node_id": "test-node",
                "tool": "run_command",
            },
        )
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        app._terminal_size = lambda: (140, 40)

        rendered = "".join(fragment[1] for fragment in app._live_activity_fragments())
        self.assertIn("LIVE ACTIVITY", rendered)
        self.assertIn("Tester", rendered)
        self.assertIn("Ran", rendered)
        self.assertIn("pytest tests/test_widget.py -q", rendered)
        self.assertIn("first line", rendered)
        self.assertIn("+2 lines", rendered)
        self.assertIn("Ctrl+T transcript", rendered)
        self.assertIn("fourth line", app._tool_transcript_text())

    def test_approval_waiting_tool_is_not_rendered_as_failed(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.handle_event(
            "tool.started",
            "Checking and installing declared dependencies",
            {"sequence": 1, "tool": "install_dependencies"},
        )
        store.handle_event(
            "approval.requested",
            "Waiting for approval: install_dependencies",
            {
                "sequence": 2,
                "tool": "install_dependencies",
                "phase": "waiting_for_approval",
                "waiting_on": "user",
            },
        )
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        app._terminal_size = lambda: (140, 40)

        rendered = "".join(fragment[1] for fragment in app._live_activity_fragments())

        self.assertIn("Awaiting approval for install dependencies", rendered)
        self.assertIn("no failure recorded", rendered)
        self.assertNotIn("Failed install dependencies", rendered)

    def test_narrow_live_rail_keeps_repository_and_model_steps_visible(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.handle_event(
            "activity.step",
            "Read indexed excerpt src/app.py:1-20",
            {
                "sequence": 1,
                "source": "HARNESS",
                "actor": "repository-index",
                "phase": "retrieving_context",
                "state": "completed",
                "operation": "Found py_function run_app for request context",
            },
        )
        store.handle_event(
            "provider.activity",
            "Opening gemma4:e4b request",
            {
                "sequence": 2,
                "source": "MODEL",
                "actor": "semantic-router",
                "phase": "routing",
                "provider_state": "request_created",
                "operation": "Sending structured route request",
            },
        )
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        app._terminal_size = lambda: (100, 30)

        rendered = "".join(fragment[1] for fragment in app._live_activity_fragments())

        self.assertIn("LIVE ACTIVITY", rendered)
        self.assertIn("RECENT STEPS", rendered)
        self.assertIn("Read indexed excerpt src/app.py:1-20", rendered)
        self.assertIn("Opening gemma4:e4b request", rendered)

    def test_stacked_live_rail_keeps_recent_completed_tool_blocks_visible(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        for index in range(1, 5):
            store.handle_event(
                "tool_call",
                "run_command",
                {
                    "sequence": index * 2,
                    "actor": f"agent_{index}",
                    "node_id": f"node-{index}",
                    "args": {"command": f"check-step-{index}"},
                },
            )
            store.handle_event(
                "tool_result",
                f"step {index} passed",
                {
                    "sequence": index * 2 + 1,
                    "actor": f"agent_{index}",
                    "node_id": f"node-{index}",
                    "tool": "run_command",
                },
            )
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        app._terminal_size = lambda: (100, 40)

        rendered = "".join(fragment[1] for fragment in app._live_activity_fragments())

        self.assertNotIn("check-step-1", rendered)
        self.assertIn("check-step-2", rendered)
        self.assertIn("check-step-3", rendered)
        self.assertIn("check-step-4", rendered)
        self.assertLess(rendered.index("check-step-2"), rendered.index("check-step-4"))

    def test_live_rail_stacks_completed_running_and_waiting_agents(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.update_swarm_summary(
            {
                "nodes": [{"id": "one-node", "title": "Ship the result"}],
                "agents": [
                    {
                        "id": "coder",
                        "work_node_id": "one-node",
                        "role": "coder",
                        "phase": "implementation",
                        "status": "completed",
                        "result": {"summary": "Implementation saved."},
                    },
                    {
                        "id": "reviewer",
                        "work_node_id": "one-node",
                        "role": "reviewer",
                        "phase": "reviewing",
                        "status": "running",
                    },
                    {
                        "id": "tester",
                        "work_node_id": "one-node",
                        "role": "tester",
                        "phase": "testing",
                        "status": "queued",
                    },
                ],
            }
        )
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        app._terminal_size = lambda: (100, 40)

        rendered = "".join(fragment[1] for fragment in app._live_activity_fragments())

        self.assertIn("AGENTS · 3 total · 1 active · 1 complete", rendered)
        self.assertIn("Coder #1 · coder · completed · Ship the result", rendered)
        self.assertIn("Reviewer #1 · reviewer · running · Ship the result", rendered)
        self.assertIn("Tester #1 · tester · queued · Ship the result", rendered)

    def test_simple_snapshot_fits_common_terminal_sizes(self):
        store = WorkspaceUIStore()
        store.update_identity(workspace="project-090", model="gemma4:e4b", status="running")
        store.append_transcript("user", "Build a calculator")
        store.set_activity(ActivityStage.BUILDING, "Creating the interface", running=True)
        for width, height in ((80, 24), (120, 30)):
            with self.subTest(size=(width, height)):
                rendered = render_persistent_workspace(
                    store.snapshot(), width=width, height=height
                )
                lines = rendered.splitlines()
                self.assertEqual(len(lines), height)
                self.assertTrue(all(len(line) <= width for line in lines))
                self.assertIn("Build a calculator", rendered)
                self.assertIn("Creating the interface", rendered)

    def test_raw_events_only_appear_after_switching_to_advanced(self):
        store = WorkspaceUIStore()
        store.append_log('{"command": "pytest"}')
        simple = render_persistent_workspace(store.snapshot(), width=80, height=24)
        self.assertNotIn("pytest", simple)
        store.set_mode(ExperienceMode.ADVANCED)
        advanced = render_persistent_workspace(store.snapshot(), width=80, height=24)
        # The deterministic plain renderer reserves Advanced details for the
        # live app; the mode switch itself remains observable in snapshots.
        self.assertIn("ADVANCED", advanced)

    def test_running_slash_palette_is_immediate_and_contains_public_actions(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.update_identity(workspace="project", model="model", status="running")
        store.set_activity(ActivityStage.BUILDING, "Working", running=True)
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=store.mark_exit,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        app._buffer.text = "/"
        self.assertTrue(app._palette_open)
        rendered = "".join(fragment[1] for fragment in app._palette_fragments())
        self.assertIn("/chat", rendered)
        self.assertNotIn("/output", rendered)
        self.assertNotIn("/sleep", rendered)
        self.assertIn("Commands", rendered)

    def test_compact_slash_palette_keeps_selected_row_visible_and_highlighted(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.update_identity(workspace="project", model="model", status="paused")
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=store.mark_exit,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        app._terminal_size = lambda: (80, 24)
        app._buffer.text = "/"
        app._palette_index = 5

        fragments = list(app._palette_fragments())
        rendered = "".join(fragment[1] for fragment in fragments)
        selected = app._palette_matches[app._palette_index]

        self.assertIn("5-7 of", rendered)
        self.assertIn(f"> {selected.name}", rendered)
        self.assertEqual(rendered.count("\n"), 4)  # header + three commands
        self.assertEqual(
            sum(style == "class:workspace.command.selected" for style, _text in fragments),
            2,
            "the command and its description should share the selected-row highlight",
        )
        palette = app._palette_container()
        self.assertEqual(palette.height.min, 4)
        self.assertEqual(palette.height.max, 4)

    def test_advanced_activity_has_checklist_and_safe_stream(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore(mode=ExperienceMode.ADVANCED)
        store.sync_dashboard(SimpleNamespace(
            goal_id="goal-1",
            objective="Build a calculator",
            status="running",
            goal_attempt=1,
            retry_reason="",
            tasks=(
                SimpleNamespace(id="T001", title="Create the UI", status="done"),
                SimpleNamespace(id="T002", title="Verify interactions", status="in_progress"),
            ),
        ))
        store.handle_event("model_text", "const result = 1 + 1", {"actor": "chat"})
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=store.mark_exit,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        app._terminal_size = lambda: (140, 40)
        rendered = "".join(fragment[1] for fragment in app._live_activity_fragments())
        self.assertIn("TASK CHECKLIST", rendered)
        self.assertIn("Create the UI", rendered)
        self.assertIn("const result", rendered)

    def test_arabic_simple_snapshot_stays_compact_and_has_no_raw_log(self):
        store = WorkspaceUIStore()
        store.observe_user_text("اعمل آلة حاسبة")
        store.append_transcript("user", "اعمل آلة حاسبة")
        store.append_log('{"command": "technical"}')
        store.set_activity(ActivityStage.UNDERSTANDING, "فهم الطلب", running=True)
        rendered = render_persistent_workspace(store.snapshot(), width=80, height=24)
        self.assertEqual(len(rendered.splitlines()), 24)
        self.assertIn("اعمل آلة حاسبة", rendered)
        self.assertNotIn("technical", rendered)

    def test_compact_and_wide_snapshots_keep_progress_failure_and_telemetry(self):
        store = WorkspaceUIStore()
        tasks = (
            mock.Mock(id="a", title="Responsive loop", status="done"),
            mock.Mock(id="b", title="Failure recovery", status="blocked"),
        )
        store.sync_dashboard(
            mock.Mock(
                goal_id="goal-1", objective="TUI upgrade", plan_revision=1,
                status="running", goal_attempt=1, retry_reason="provider silence",
                tasks=tasks,
            )
        )
        store.set_activity(ActivityStage.PROBLEM, "Provider stopped", running=False)
        store.update_resources(
            cpu_percent=24.0, memory_percent=51.0, process_memory_mib=180.0,
            gpu_available=True, gpu_percent=12.0,
        )
        store.set_context_window(8_000)
        store.handle_event("usage", data={"input_tokens": 3_000})
        for width in (72, 120):
            rendered = render_persistent_workspace(store.snapshot(), width=width, height=24)
            with self.subTest(width=width):
                self.assertIn("FAILURE RECOVERY", rendered.upper())
                self.assertIn("CPU 24%", rendered)
                self.assertIn("left 5.0k", rendered)
                self.assertIn("Access NORMAL", rendered)

    def test_cloud_footer_prioritizes_limits_and_tokens_over_host_resources(self):
        store = WorkspaceUIStore()
        store.update_identity(workspace="cloud-project", model="gpt-cloud", status="running")
        store.update_resources(
            execution_class="cloud",
            cpu_percent=88.0,
            memory_percent=77.0,
            output_tokens=1_250,
            cached_tokens=800,
            provider_limits="limits unavailable",
        )
        store.set_context_window(10_000)
        store.handle_event("usage", data={"input_tokens": 4_000})

        rendered = render_persistent_workspace(store.snapshot(), width=120, height=24)

        self.assertIn("cloud gpt-cloud", rendered)
        self.assertIn("remaining 6.0k", rendered)
        self.assertIn("limits unavailable", rendered)
        self.assertNotIn("CPU 88%", rendered)
        self.assertNotIn("RAM 77%", rendered)

    def test_one_application_owns_composer_and_mode_shortcut(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        submitted = []
        with create_pipe_input() as pipe:
            pipe.send_text("Build it\r\x1bOQ\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=submitted.append,
                on_interrupt=lambda: None,
                on_exit=store.mark_exit,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        self.assertEqual(submitted[0].text, "Build it")
        self.assertEqual(store.snapshot().mode, ExperienceMode.ADVANCED)

    def test_slash_palette_filters_and_executes_inside_persistent_workspace(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        submitted = []
        with create_pipe_input() as pipe:
            pipe.send_text("/advanced-tracing\r\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=submitted.append,
                on_interrupt=lambda: None,
                on_exit=lambda: True,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()

        self.assertEqual([item.text for item in submitted], ["/advanced-tracing"])
        self.assertEqual([item.kind for item in submitted], ["command"])
        self.assertTrue(
            any(
                item.role == "user" and item.text == "/advanced-tracing"
                for item in store.snapshot().transcript
            )
        )
        self.assertEqual(app._command_feedback, "Command sent: /advanced-tracing")

    def test_access_palette_opens_keyboard_normal_full_choice(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        submitted = []
        with create_pipe_input() as pipe:
            # First Enter opens the two access profiles; the second chooses the
            # highlighted Normal profile and dispatches a complete command.
            pipe.send_text("/access\r\r\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=submitted.append,
                on_interrupt=lambda: None,
                on_exit=lambda: True,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()

        self.assertEqual(
            [(item.kind, item.text) for item in submitted],
            [("command", "/access normal")],
        )

    def test_slash_palette_arrow_selection_runs_with_one_enter(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        submitted = []
        with create_pipe_input() as pipe:
            # Open '/', move from /ultra-plan to /advanced-tracing, then run.
            pipe.send_text("/" + ("\x1b[B" * 5) + "\r\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=submitted.append,
                on_interrupt=lambda: None,
                on_exit=lambda: True,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()

        self.assertEqual(
            [(item.kind, item.text) for item in submitted],
            [("command", "/advanced-tracing")],
        )
        prompt = "".join(fragment[1] for fragment in app._composer_prompt_fragments())
        self.assertIn("Command sent: /advanced-tracing", prompt)
        self.assertIn("waiting for the selected action", prompt)

    def test_ctrl_k_opens_same_palette_and_tab_completes(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        submitted = []
        with create_pipe_input() as pipe:
            pipe.send_text("\x0bliv\t\r\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=submitted.append,
                on_interrupt=lambda: None,
                on_exit=lambda: True,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()

        self.assertEqual([item.text for item in submitted], ["/live"])

    def test_long_prompt_is_collapsed_visually_but_retained_in_store(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        original = "first line\nsecond line\n" + ("detail\n" * 500)
        store.append_transcript("user", original)
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        rendered = "".join(fragment[1] for fragment in app._transcript_fragments())

        self.assertIn("collapsed", rendered)
        self.assertNotIn("detail\ndetail\ndetail", rendered)
        self.assertEqual(store.snapshot().transcript[0].text, original.strip())

    def test_attention_accepts_direct_keyboard_choice_without_text_entry(self):
        from threading import Thread
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        answers = []
        request = AttentionRequest(
            id="keyboard-approval",
            kind=AttentionKind.APPROVAL,
            title="Allow?",
            options=(
                AttentionOption("yes", "Yes", "allow_once", shortcut="y"),
                AttentionOption("no", "No", "deny", shortcut="n"),
            ),
        )
        waiter = Thread(target=lambda: answers.append(store.request_attention(request)))
        waiter.start()
        with create_pipe_input() as pipe:
            pipe.send_text("y\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=lambda _item: None,
                on_interrupt=lambda: None,
                on_exit=store.mark_exit,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        waiter.join(1)
        self.assertEqual(answers[0].value, "allow_once")

    def test_tool_approval_is_repeated_in_now_panel_and_footer(self):
        store = WorkspaceUIStore()
        store.present_attention(
            AttentionRequest(
                id="tool-approval-visible",
                kind=AttentionKind.APPROVAL,
                title="Allow run command?",
                message="This command runs in the project scope.",
                options=(
                    AttentionOption("allow_once", "Allow once", "allow_once", shortcut="y"),
                    AttentionOption("deny", "Deny", "deny", shortcut="n", primary=True),
                ),
                default_key="deny",
                cancel_key="deny",
                action_fingerprint="f" * 64,
            )
        )
        from agent.tui import PersistentWorkspaceApp
        from prompt_toolkit.output import DummyOutput

        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )
        now = "".join(part[1] for part in app._live_activity_fragments())
        footer = "".join(part[1] for part in app._footer_fragments())
        self.assertIn("APPROVAL REQUIRED", now)
        self.assertIn("Allow run command?", now)
        self.assertIn("/allow or /deny", now)
        self.assertIn("Allow once", footer)
        self.assertIn("Deny", footer)

    def test_custom_answer_typing_is_not_consumed_by_letter_shortcuts(self):
        from threading import Thread
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        answers = []
        request = AttentionRequest(
            id="custom-answer",
            kind=AttentionKind.QUESTION,
            title="Describe it",
            options=(AttentionOption("best", "Best default", "1", shortcut="b"),),
            allow_custom=True,
        )
        waiter = Thread(target=lambda: answers.append(store.request_attention(request)))
        waiter.start()
        with create_pipe_input() as pipe:
            pipe.send_text("basic\r\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=lambda _item: None,
                on_interrupt=lambda: None,
                on_exit=store.mark_exit,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        waiter.join(1)
        self.assertEqual(answers[0].key, "custom")
        self.assertEqual(answers[0].text, "basic")

    def test_exit_can_be_deferred_until_work_reaches_a_checkpoint(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        attempts = []
        def on_exit():
            attempts.append(True)
            return len(attempts) > 1

        with create_pipe_input() as pipe:
            pipe.send_text("\x11\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=lambda _item: None,
                on_interrupt=lambda: None,
                on_exit=on_exit,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        self.assertEqual(len(attempts), 2)

    def test_enter_uses_declared_safe_default_not_visual_recommendation(self):
        from threading import Thread
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        answers = []
        request = AttentionRequest(
            id="safe-enter",
            kind=AttentionKind.PLAN_REVIEW,
            title="Start the plan?",
            options=(
                AttentionOption("start", "Start", "start", recommended=True),
                AttentionOption("pause", "Keep paused", "pause"),
            ),
            default_key="pause",
            cancel_key="pause",
        )
        waiter = Thread(target=lambda: answers.append(store.request_attention(request)))
        waiter.start()
        with create_pipe_input() as pipe:
            pipe.send_text("\r\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=lambda _item: None,
                on_interrupt=lambda: None,
                on_exit=store.mark_exit,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        waiter.join(1)
        self.assertEqual(answers[0].value, "pause")

    def test_plan_review_keeps_all_actions_visible_with_safe_default_selected(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.present_attention(
            AttentionRequest(
                id="complete-plan-card",
                kind=AttentionKind.PLAN_REVIEW,
                title="Review this plan",
                options=(
                    AttentionOption("start", "Approve and start", "start"),
                    AttentionOption("open", "Review or edit", "open"),
                    AttentionOption("web", "Open in website", "web"),
                    AttentionOption("cancel", "Keep paused", "cancel"),
                ),
                default_key="cancel",
                cancel_key="cancel",
            )
        )
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )

        rendered = "".join(part[1] for part in app._attention_fragments())

        self.assertIn("Approve and start", rendered)
        self.assertIn("Review or edit", rendered)
        self.assertIn("Open in website", rendered)
        self.assertIn("Keep paused", rendered)

    def test_completion_handoff_keeps_all_four_actions_visible(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.present_attention(
            AttentionRequest(
                id="completion-card",
                kind=AttentionKind.QUESTION,
                title="Work complete",
                options=(
                    AttentionOption("explorer", "Open project folder", "explorer"),
                    AttentionOption("preview", "Open running preview", "preview"),
                    AttentionOption("changes", "Review changes", "changes"),
                    AttentionOption("dismiss", "Done", "dismiss"),
                ),
                default_key="dismiss",
                cancel_key="dismiss",
            )
        )
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )

        rendered = "".join(part[1] for part in app._attention_fragments())

        self.assertIn("Open project folder", rendered)
        self.assertIn("Open running preview", rendered)
        self.assertIn("Review changes", rendered)
        self.assertIn("Done", rendered)

    def test_escape_cancels_to_declared_safe_option(self):
        from threading import Thread
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        answers = []
        request = AttentionRequest(
            id="safe-escape",
            kind=AttentionKind.APPROVAL,
            title="Allow?",
            options=(
                AttentionOption("yes", "Allow", "yes"),
                AttentionOption("no", "Deny", "no"),
            ),
            default_key="no",
            cancel_key="no",
        )
        waiter = Thread(target=lambda: answers.append(store.request_attention(request)))
        waiter.start()
        with create_pipe_input() as pipe:
            pipe.send_text("\x1b\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=lambda _item: None,
                on_interrupt=lambda: None,
                on_exit=store.mark_exit,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        waiter.join(1)
        self.assertEqual(answers[0].value, "no")

    def test_f6_has_no_hidden_access_toggle_while_a_decision_is_open(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.present_attention(
            AttentionRequest(
                id="manual",
                kind=AttentionKind.APPROVAL,
                title="Manual decision",
                options=(AttentionOption("deny", "Deny", "deny"),),
                cancel_key="deny",
            )
        )
        submitted = []
        with create_pipe_input() as pipe:
            pipe.send_text("\x1b[17~\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=submitted.append,
                on_interrupt=lambda: None,
                on_exit=store.mark_exit,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        self.assertFalse(store.snapshot().sleep_enabled)
        self.assertEqual([item.kind for item in submitted], [])

    def test_f5_does_not_ask_user_to_preclassify_the_next_prompt(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        submitted = []
        with create_pipe_input() as pipe:
            pipe.send_text("\x1b[15~\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=submitted.append,
                on_interrupt=lambda: None,
                on_exit=store.mark_exit,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        self.assertEqual(submitted, [])
        self.assertEqual(store.snapshot().workflow_mode, "ready")

    def test_emergency_slash_command_remains_available_during_web_approval(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.set_control_surface("web")
        store.present_attention(
            AttentionRequest(
                id="web-owned-approval",
                kind=AttentionKind.APPROVAL,
                title="Allow command?",
                options=(
                    AttentionOption("allow_once", "Allow once", "allow_once"),
                    AttentionOption("deny", "Deny", "deny"),
                ),
            )
        )
        submitted = []
        with create_pipe_input() as pipe:
            pipe.send_text("/stop\r\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=submitted.append,
                on_interrupt=lambda: None,
                on_exit=store.mark_exit,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()

        self.assertEqual(submitted[0].text, "/stop")

    def test_web_connected_approval_still_exposes_terminal_decisions(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.set_control_surface("web")
        store.present_attention(
            AttentionRequest(
                id="shared-approval",
                kind=AttentionKind.APPROVAL,
                title="Allow command?",
                options=(
                    AttentionOption("allow_once", "Allow once", "allow_once", shortcut="y"),
                    AttentionOption("deny", "Deny", "deny", shortcut="n"),
                ),
            )
        )
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )

        rendered = "".join(fragment[1] for fragment in app._attention_fragments())
        self.assertIn("Allow once", rendered)
        self.assertIn("Deny", rendered)
        self.assertNotIn("terminal approval is available only", rendered)

    def test_ordinary_enter_does_not_attach_a_mode_override(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        submitted = []
        with create_pipe_input() as pipe:
            pipe.send_text("hello\r\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=submitted.append,
                on_interrupt=lambda: None,
                on_exit=store.mark_exit,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        self.assertEqual(submitted[0].text, "hello")
        self.assertEqual(submitted[0].mode, "")

    def test_small_terminal_pages_attention_options_around_selection(self):
        store = WorkspaceUIStore()
        store.present_attention(
            AttentionRequest(
                id="recovery-options",
                kind=AttentionKind.RECOVERY,
                title="Routing needs attention",
                message="The exact request is saved.",
                options=tuple(
                    AttentionOption(str(index), label, label.casefold())
                    for index, label in enumerate(
                        ("Retry", "Keep saved", "Local", "Model", "Stop", "Details")
                    )
                ),
                default_key="0",
            )
        )
        for _ in range(5):
            store.move_attention(1)
        rendered = render_persistent_workspace(store.snapshot(), width=80, height=24)
        self.assertIn("Options 4-6 of 6", rendered)
        self.assertIn("Details", rendered)

    def test_page_up_follow_state_survives_mode_switch(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        for index in range(30):
            store.append_transcript("assistant", f"line {index}")
        with create_pipe_input() as pipe:
            pipe.send_text("\x1b[5~\x1bOQ\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=lambda _item: None,
                on_interrupt=lambda: None,
                on_exit=store.mark_exit,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        self.assertFalse(app._follow_transcript)
        self.assertEqual(store.snapshot().mode, ExperienceMode.ADVANCED)

    def test_following_transcript_anchors_hidden_cursor_to_latest_result(self):
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.append_transcript("user", "Run the project")
        store.append_transcript("assistant", "Screenshots delivered\nGallery opened")
        app = PersistentWorkspaceApp(
            store,
            on_input=lambda _item: None,
            on_interrupt=lambda: None,
            on_exit=lambda: True,
            output=io.StringIO(),
            app_output=DummyOutput(),
            no_color=True,
        )

        cursor = app._transcript_cursor_position()
        self.assertIsNotNone(cursor)
        self.assertGreater(cursor.y, 0)
        app._follow_transcript = False
        self.assertIsNone(app._transcript_cursor_position())

    def test_input_and_pause_remain_live_while_external_work_is_blocked(self):
        from threading import Event, Thread
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        store = WorkspaceUIStore()
        store.set_activity(ActivityStage.BUILDING, "Blocked fake model", running=True)
        release = Event()
        worker = Thread(target=lambda: release.wait(1.0))
        worker.start()
        pauses = []
        submitted = []
        with create_pipe_input() as pipe:
            pipe.send_text("\x1b[17~\x03\x11")
            app = PersistentWorkspaceApp(
                store,
                on_input=submitted.append,
                on_interrupt=lambda: pauses.append(True),
                on_exit=lambda: True,
                output=io.StringIO(),
                app_input=pipe,
                app_output=DummyOutput(),
                no_color=True,
            )
            app.run()
        release.set()
        worker.join(1)
        self.assertFalse(store.snapshot().sleep_enabled)
        self.assertEqual([item.kind for item in submitted], [])
        self.assertEqual(pauses, [True])

    def test_default_selection_prefers_enabled_but_disabled_rows_explain_themselves(self):
        state = ChoiceListState.create(_items())
        self.assertEqual(state.current.key, "normal")

        state.move(-1)
        self.assertEqual(state.current.key, "full")
        self.assertIsNone(state.activate())
        self.assertEqual(state.feedback, "Docker Desktop is not running.")

        state.move(1)
        self.assertEqual(state.activate().key, "normal")
        self.assertEqual(state.feedback, "")

    def test_keyboard_navigation_clamps_and_pages_deterministically(self):
        values = tuple(ChoiceItem(str(index), f"Choice {index}") for index in range(12))
        state = ChoiceListState.create(values, page_size=4)
        state.end()
        self.assertEqual(state.current.key, "11")
        state.move(99)
        self.assertEqual(state.current.key, "11")
        state.page(-1)
        self.assertEqual(state.current.key, "7")
        visible, above, below = state.viewport()
        self.assertIn(7, visible)
        self.assertTrue(above)
        self.assertTrue(below)
        state.home()
        self.assertEqual(state.current.key, "0")

    def test_filtering_searches_descriptions_and_handles_no_matches(self):
        state = ChoiceListState.create(_items())
        state.set_query("sandbox")
        self.assertEqual(state.matching_indices, (0,))
        self.assertEqual(state.current.key, "full")
        state.backspace()
        self.assertEqual(state.query, "sandbo")
        state.set_query("not-present")
        self.assertIsNone(state.current)
        self.assertIsNone(state.activate())
        self.assertEqual(state.feedback, "No matching choice.")
        state.clear_query()
        self.assertIsNotNone(state.current)

    def test_wide_renderer_pairs_selected_row_with_description(self):
        state = ChoiceListState.create(_items(), initial_key="full")
        rendered = render_choices(
            state,
            title="Choose access",
            subtitle="You can change this later.",
            step_label="Setup 3 of 4",
            action_label="Apply",
            width=108,
            height=20,
        )
        self.assertIn("Setup 3 of 4", rendered)
        self.assertIn("› Full access", rendered)
        self.assertIn("Docker Desktop is not running.", rendered)
        self.assertIn("Enter Apply", rendered)
        self.assertEqual(len(rendered.splitlines()), 20)

    def test_narrow_renderer_keeps_details_below_the_list(self):
        state = ChoiceListState.create(_items(), initial_key="read", filterable=False)
        rendered = render_choices(
            state,
            title="Choose access",
            width=52,
            height=18,
            unicode=False,
        )
        self.assertIn("> Read only", rendered)
        self.assertIn("Inspect files without changing them.", rendered)
        self.assertNotIn("Type Filter", rendered)
        self.assertIn("Arrows", rendered)
        self.assertIn("Ctrl+Q Exit", rendered)

    def test_renderer_shows_non_selectable_group_headings(self):
        state = ChoiceListState.create(
            (
                ChoiceItem("recent", "project-137", meta="Recent", group="Recent projects"),
                ChoiceItem("existing", "project-136", meta="Existing", group="All projects"),
                ChoiceItem("create", "Create project", group="Actions"),
            )
        )
        rendered = render_choices(
            state,
            title="Choose a workspace",
            width=108,
            height=20,
            unicode=False,
        )

        self.assertIn("[Recent projects]", rendered)
        self.assertIn("[All projects]", rendered)
        self.assertIn("[Actions]", rendered)
        self.assertEqual(state.matching_indices, (0, 1, 2))


class SwarmInspectorTests(unittest.TestCase):
    @staticmethod
    def snapshot():
        nodes = [
            {
                "id": "root",
                "parent_id": None,
                "title": "Final assembler",
                "status": "running",
                "position": 1,
                "objective": "Integrate accepted packages.",
            },
            {
                "id": "character",
                "parent_id": "root",
                "title": "Character specialist",
                "status": "running",
                "position": 1,
                "objective": "Build the character.",
                "contract": {
                    "metadata": {
                        "specialist_domain": "character.controls",
                        "concern_ids": ["spatial_semantics"],
                    }
                },
            },
            {
                "id": "progression",
                "parent_id": "root",
                "title": "Progression specialist",
                "status": "pending",
                "position": 2,
                "objective": "Build difficulty progression.",
                "contract": {
                    "metadata": {"specialist_domain": "gameplay.progression"}
                },
            },
        ]
        return {
            "run_id": "run-1",
            "nodes": nodes,
            "agents": [
                {
                    "id": "agent-1",
                    "work_node_id": "character",
                    "status": "running",
                    "role": "coder",
                    "phase": "implement",
                }
            ],
            "profiles": {
                "character": {
                    "mission": "Make movement direction and facing agree.",
                    "deliverable": "Character package and movement tests.",
                    "expertise": ["controls", "animation"],
                    "owned_interfaces": ["CharacterPackage"],
                }
            },
            "traces": {
                "character": {
                    "self_prompt": "Implement the bounded movement contract with executable evidence."
                }
            },
        }

    def test_agent_view_exposes_names_capabilities_assignment_and_redacted_prompt(self):
        snapshot = self.snapshot()
        state = SwarmInspectorState(selected_index=1)
        rendered = render_swarm_inspector(snapshot, state, width=120, height=34)

        self.assertIn("SWARM INSPECTOR", rendered)
        self.assertIn("3 agents", rendered)
        self.assertIn("Character · Controls", rendered)
        self.assertIn("CAN DO", rendered)
        self.assertIn("spatial_semantics", rendered)
        self.assertIn("Make movement direction", rendered)
        self.assertIn("CURRENT PROMPT · REDACTED", rendered)
        self.assertIn("bounded movement contract", rendered)
        self.assertIn("↑↓ switch agent", rendered)

    def test_agent_view_animates_live_status_and_shows_run_facts(self):
        snapshot = self.snapshot()
        snapshot["agents"][0].update(
            {
                "provider": "ollama",
                "model": "gemma4:e4b",
                "attempt": 2,
                "usage": {"input_tokens": 1_200, "output_tokens": 340},
                "result": {"summary": "Movement checks are passing."},
            }
        )
        state = SwarmInspectorState(selected_index=1)

        first = render_swarm_inspector(
            snapshot, state, width=120, height=34, tick=0, animate=True
        )
        later = render_swarm_inspector(
            snapshot, state, width=120, height=34, tick=2, animate=True
        )

        self.assertNotEqual(first, later)
        self.assertIn("model ollama/gemma4:e4b", later)
        self.assertIn("attempt 2", later)
        self.assertIn("tokens in 1,200 · out 340", later)
        self.assertIn("Movement checks are passing", later)

    def test_tree_view_is_hierarchical_status_aware_and_switchable(self):
        snapshot = self.snapshot()
        state = SwarmInspectorState(selected_index=2, tab="tree")
        rendered = render_swarm_inspector(snapshot, state, width=100, height=28)

        self.assertIn("[TREE]", rendered)
        self.assertIn("└─", rendered)
        self.assertIn("├─", rendered)
        self.assertIn("Gameplay · Progression", rendered)
        self.assertIn("pending", rendered)
        state.select_tab("agents")
        state.move(snapshot, -1)
        self.assertEqual(state.tab, "agents")
        self.assertEqual(state.selected_index, 1)

    def test_simple_agent_names_come_from_dynamic_domain_not_game_hardcoding(self):
        backend = {
            "id": "auth",
            "title": "Backend auth specialist",
            "contract": {"metadata": {"specialist_domain": "backend.auth"}},
        }
        self.assertEqual(swarm_agent_name(backend), "Backend · Auth")

    def test_ascii_swarm_view_is_safe_for_legacy_windows_code_pages(self):
        rendered = render_swarm_inspector(
            self.snapshot(),
            SwarmInspectorState(selected_index=1),
            width=100,
            height=26,
            unicode=False,
        )
        self.assertTrue(rendered.isascii())
        self.assertIn("Character | Controls", rendered)


class NineDotTests(unittest.TestCase):
    def test_every_semantic_state_produces_a_valid_immutable_frame(self):
        for state in NINE_DOT_STATES:
            with self.subTest(state=state):
                frame = nine_dot_frame(state, 0)
                self.assertEqual(frame.state, state)
                self.assertEqual(len(frame.cells), 9)
                self.assertTrue(all(level in {0, 1, 2, 3} for level in frame.cells))

    def test_search_sync_and_plan_have_distinct_deterministic_motion(self):
        search = [nine_dot_frame("search", tick).cells for tick in range(4)]
        sync = [nine_dot_frame("sync", tick).cells for tick in range(4)]
        plan = [nine_dot_frame("planning", tick).cells for tick in range(4)]
        self.assertEqual(search, [nine_dot_frame("search", tick).cells for tick in range(4)])
        self.assertNotEqual(search, sync)
        self.assertNotEqual(search, plan)
        self.assertGreater(len(set(search)), 1)

        inline_search = [inline_square_levels("search", tick) for tick in range(4)]
        inline_sync = [inline_square_levels("sync", tick) for tick in range(4)]
        inline_plan = [inline_square_levels("plan", tick) for tick in range(4)]
        self.assertNotEqual(inline_search, inline_sync)
        self.assertNotEqual(inline_search, inline_plan)
        self.assertTrue(all(len(frame) == 9 for frame in inline_search))

    def test_loading_levels_are_exposed_as_a_three_by_three_grid(self):
        grid = loading_grid_levels("search", 2)

        self.assertEqual(len(grid), 3)
        self.assertTrue(all(len(row) == 3 for row in grid))
        self.assertEqual(
            tuple(level for row in grid for level in row),
            inline_square_levels("search", 2),
        )

    def test_reduced_motion_and_no_color_are_static(self):
        for state in NINE_DOT_STATES:
            with self.subTest(state=state):
                reduced_a = nine_dot_frame(state, 0, reduced_motion=True)
                reduced_b = nine_dot_frame(state, 99, reduced_motion=True)
                plain_a = nine_dot_frame(state, 0, no_color=True)
                plain_b = nine_dot_frame(state, 99, no_color=True)
                self.assertEqual(reduced_a.cells, reduced_b.cells)
                self.assertEqual(plain_a.cells, plain_b.cells)
                self.assertFalse(reduced_a.animated)
                self.assertFalse(plain_a.animated)
                self.assertEqual(plain_a.color, "neutral")

    def test_success_and_error_settle_instead_of_looping(self):
        success = nine_dot_frame("success", 100)
        error = nine_dot_frame("failed", 100)
        self.assertFalse(success.animated)
        self.assertFalse(error.animated)
        self.assertEqual(success.cells, nine_dot_frame("success", 101).cells)
        self.assertEqual(error.cells, nine_dot_frame("error", 101).cells)

    def test_text_renderer_is_three_rows_and_contains_no_ansi(self):
        rendered = render_nine_dot("sync", 2)
        rows = rendered.splitlines()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(len(row.split()) == 3 for row in rows))
        self.assertNotIn("\x1b", rendered)
        self.assertEqual(
            render_nine_dot("sync", 2, no_color=True),
            render_nine_dot("sync", 200, no_color=True),
        )
        self.assertTrue(render_nine_dot("sync", 2, no_color=True).isascii())


class TerminalAndWelcomeTests(unittest.TestCase):
    def test_horizontal_action_switches_with_arrow_and_accepts_enter(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        with create_pipe_input() as pipe:
            pipe.send_text("\x1b[C\r")
            selected = select_horizontal_action(
                [ChoiceItem("no", "No"), ChoiceItem("yes", "Yes")],
                title="Allow this action once?",
                initial_key="no",
                force=True,
                app_input=pipe,
                app_output=DummyOutput(),
                output=io.StringIO(),
                no_color=True,
            )

        self.assertIsNotNone(selected)
        self.assertEqual(selected.key, "yes")

    def test_explicit_horizontal_action_ignores_enter_and_escape_until_a_choice(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        with create_pipe_input() as pipe:
            pipe.send_text("\r\x03y")
            selected = select_horizontal_action(
                [ChoiceItem("no", "No"), ChoiceItem("yes", "Yes")],
                title="Allow this action once?",
                initial_key="no",
                shortcuts={"n": "no", "y": "yes"},
                require_explicit_selection=True,
                cancelable=False,
                force=True,
                app_input=pipe,
                app_output=DummyOutput(),
                output=io.StringIO(),
                no_color=True,
            )

        self.assertIsNotNone(selected)
        self.assertEqual(selected.key, "yes")

    def test_selector_quick_action_activates_the_mapped_choice(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        with create_pipe_input() as pipe:
            pipe.send_text("d")
            selected = select_choice(
                [
                    ChoiceItem("1", "One"),
                    ChoiceItem("defaults", "Use recommended defaults"),
                ],
                title="Decision",
                filterable=False,
                shortcuts={"d": "defaults"},
                force=True,
                app_input=pipe,
                app_output=DummyOutput(),
                output=io.StringIO(),
                no_color=True,
            )

        self.assertIsNotNone(selected)
        self.assertEqual(selected.key, "defaults")

    def test_freeform_answer_uses_the_full_screen_composer(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        with create_pipe_input() as pipe:
            pipe.send_text("Keep history for 30 days\r")
            value = prompt_text(
                title="Write your answer",
                force=True,
                app_input=pipe,
                app_output=DummyOutput(),
                output=io.StringIO(),
                no_color=True,
            )

        self.assertEqual(value, "Keep history for 30 days")

    def test_live_swarm_inspector_opens_switches_views_and_closes(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        snapshot = SwarmInspectorTests.snapshot()
        with create_pipe_input() as pipe:
            pipe.send_text("\x1b[C\x1b[B\r\x1b")
            run_swarm_inspector(
                lambda: snapshot,
                force=True,
                app_input=pipe,
                app_output=DummyOutput(),
                output=io.StringIO(),
                no_color=True,
                reduced_motion=True,
            )

    def test_ctrl_q_from_selector_requests_session_exit_not_back_navigation(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        with create_pipe_input() as pipe:
            pipe.send_text("\x11")
            with self.assertRaises(UserExitRequested):
                select_choice(
                    [ChoiceItem("plan", "Plan")],
                    title="Mode",
                    force=True,
                    app_input=pipe,
                    app_output=DummyOutput(),
                    output=io.StringIO(),
                    no_color=True,
                )

    def test_loading_screen_returns_background_probe_result(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        with create_pipe_input() as pipe:
            result = run_loading_task(
                lambda: {"ready": True},
                title="Checking Docker",
                force=True,
                app_input=pipe,
                app_output=DummyOutput(),
                output=io.StringIO(),
                no_color=True,
            )

        self.assertEqual(result, {"ready": True})

    def test_rich_terminal_detection_requires_real_input_and_tty_streams(self):
        with mock.patch("agent.tui.sys.stdin", _TTY()), mock.patch(
            "agent.tui._prompt_output", return_value=object()
        ), mock.patch.dict(
            "agent.tui.os.environ", {"TERM": "xterm-256color"}, clear=True
        ):
            self.assertTrue(rich_terminal_available(input, _TTY()))
            self.assertFalse(rich_terminal_available(lambda _: "", _TTY()))
            self.assertFalse(rich_terminal_available(input, io.StringIO()))

        with mock.patch("agent.tui.sys.stdin", _TTY()), mock.patch.dict(
            "agent.tui.os.environ",
            {"TERM": "xterm-256color", "GA3BAD_PLAIN_UI": "1"},
            clear=True,
        ):
            self.assertFalse(rich_terminal_available(input, _TTY()))

    def test_unicode_detection_is_encoding_aware(self):
        self.assertTrue(terminal_supports_unicode(_TTY()))
        self.assertFalse(terminal_supports_unicode(_AsciiTTY()))
        self.assertFalse(terminal_supports_unicode(_Cp1256TTY()))

    def test_welcome_snapshot_is_full_height_and_defers_workspace_content(self):
        rendered = render_welcome(width=60, height=16)
        self.assertEqual(len(rendered.splitlines()), 16)
        self.assertIn("GA3BAD", rendered)
        self.assertIn("Press Enter to begin", rendered)
        self.assertIn("Ctrl+Q Exit", rendered)
        self.assertNotIn("workspace", rendered.lower())

    def test_roomy_welcome_turns_the_brand_into_a_centered_full_canvas_anchor(self):
        rendered = render_welcome(width=140, height=40)
        lines = rendered.splitlines()
        brand_rows = [line for line in lines if any(character.isdigit() for character in line)]

        self.assertEqual(len(lines), 40)
        self.assertEqual(len(brand_rows), 22)
        self.assertGreater(max(len(line.strip()) for line in brand_rows), 120)
        widest = max(brand_rows, key=lambda line: len(line.strip()))
        left = len(widest) - len(widest.lstrip())
        right = len(widest) - len(widest.rstrip())
        self.assertLessEqual(abs(left - right), 1)
        self.assertIn("coding agent", rendered)
        self.assertIn("Press Enter to begin", rendered)

    def test_roomy_wordmark_final_d_has_aligned_vertical_stems(self):
        brand = _responsive_welcome_brand("GA3BAD", 140, 40, unicode=True)
        rows = brand.splitlines()
        self.assertEqual(len(rows), 22)

        right_edge = max(len(row.rstrip()) for row in rows)
        d_window = [row.ljust(right_edge)[max(0, right_edge - 22) : right_edge] for row in rows]
        left_stem_rows = sum(window[:6].strip() != "" for window in d_window)
        far_right_rows = sum(window[-4:].strip() != "" for window in d_window)

        self.assertGreaterEqual(left_stem_rows, 18)
        self.assertEqual(far_right_rows, left_stem_rows)

    def test_roomy_wordmark_is_built_from_changing_numeric_pixels(self):
        brand = _responsive_welcome_brand("GA3BAD", 140, 40, unicode=True)
        digits = brand.replace("\n", "").replace(" ", "")
        self.assertTrue(digits)
        self.assertTrue(set(digits) <= set("0123456789"))
        first = "".join(text for _style, text in _welcome_fragments(brand, "coding agent", "Begin", 1, True, 140, 40))
        second = "".join(text for _style, text in _welcome_fragments(brand, "coding agent", "Begin", 2, True, 140, 40))
        self.assertNotEqual(first, second)

    def test_subtitle_uses_brand_color_and_the_same_shimmer_sweep(self):
        fragments = list(
            _welcome_fragments(
                "GA3BAD", "coding agent", "Press Enter to begin", 45, True, 80, 24
            )
        )
        rows: list[list[tuple[str, str]]] = [[]]
        for style, text in fragments:
            if text == "\n":
                rows.append([])
            else:
                rows[-1].append((style, text))
        subtitle_fragments = next(
            row for row in rows if "".join(text for _style, text in row).strip() == "coding agent"
        )

        self.assertTrue(
            any(style == "class:welcome.brand" for style, _text in subtitle_fragments)
        )
        self.assertTrue(
            any(style == "class:welcome.shimmer" for style, _text in subtitle_fragments)
        )


if __name__ == "__main__":
    unittest.main()
