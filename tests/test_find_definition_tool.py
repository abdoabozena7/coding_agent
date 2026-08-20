"""Tests for bounded find_definition tool."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from agent import tools
from agent.action_workflow import ActionExecutionCoordinatorV1, ActionWorkflowPhase
from agent.repository_index import RepositoryIndex
from agent.tools import find_definition


class TestFindDefinitionTool(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self._temp_dir.name).resolve()
        self.context = tools.configure_workspace(self.workspace)
        self.index = RepositoryIndex(self.workspace)
        tools.register_repository_index(self.workspace, self.index)

    def tearDown(self) -> None:
        tools.shutdown_workspace_resources(self.workspace)
        self._temp_dir.cleanup()

    def _write_file(self, rel_path: str, content: str) -> None:
        path = self.workspace / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        self.index.update(rel_path)

    # 1. Top-level function
    def test_top_level_function(self) -> None:
        self._write_file(
            "module_a.py",
            '''def calculate_total(items: list[int]) -> int:
    """Calculate the sum of all item values."""
    return sum(items)
''',
        )
        res_str = tools.run_tool("find_definition", {"symbol": "calculate_total"})
        data = json.loads(res_str)
        self.assertEqual(data["query"], "calculate_total")
        self.assertFalse(data["ambiguous"])
        self.assertFalse(data["truncated"])
        self.assertEqual(len(data["matches"]), 1)
        match = data["matches"][0]
        self.assertEqual(match["qualified_name"], "calculate_total")
        self.assertEqual(match["kind"], "py_function")
        self.assertEqual(match["path"], "module_a.py")
        self.assertEqual(match["start_line"], 1)
        self.assertEqual(match["end_line"], 3)
        self.assertEqual(match["signature"], "def calculate_total(items: list[int]) -> int:")
        self.assertEqual(match["docstring"], "Calculate the sum of all item values.")

    # 2. Class
    def test_class_definition(self) -> None:
        self._write_file(
            "service.py",
            '''class OrderService:
    """Handles order processing."""
    pass
''',
        )
        res_str = tools.run_tool("find_definition", {"symbol": "OrderService"})
        data = json.loads(res_str)
        self.assertEqual(len(data["matches"]), 1)
        match = data["matches"][0]
        self.assertEqual(match["qualified_name"], "OrderService")
        self.assertEqual(match["kind"], "py_class")
        self.assertEqual(match["path"], "service.py")
        self.assertEqual(match["signature"], "class OrderService:")
        self.assertEqual(match["docstring"], "Handles order processing.")

    # 3. Nested class method
    def test_nested_class_method(self) -> None:
        self._write_file(
            "service.py",
            '''class OrderService:
    def process_order(self, order_id: str) -> bool:
        """Process a single order."""
        return True
''',
        )
        res_str = tools.run_tool("find_definition", {"symbol": "OrderService.process_order"})
        data = json.loads(res_str)
        self.assertEqual(len(data["matches"]), 1)
        match = data["matches"][0]
        self.assertEqual(match["qualified_name"], "OrderService.process_order")
        self.assertEqual(match["kind"], "py_method")
        self.assertEqual(match["path"], "service.py")
        self.assertEqual(match["signature"], "def process_order(self, order_id: str) -> bool:")
        self.assertEqual(match["docstring"], "Process a single order.")

    # 4. Async function
    def test_async_function(self) -> None:
        self._write_file(
            "async_worker.py",
            '''async def fetch_remote(url: str, timeout: float = 5.0) -> bytes:
    """Fetch bytes asynchronously."""
    return b""
''',
        )
        res_str = tools.run_tool("find_definition", {"symbol": "fetch_remote"})
        data = json.loads(res_str)
        self.assertEqual(len(data["matches"]), 1)
        match = data["matches"][0]
        self.assertEqual(match["qualified_name"], "fetch_remote")
        self.assertEqual(match["kind"], "py_function")
        self.assertTrue(match["signature"].startswith("async def fetch_remote"))
        self.assertEqual(match["docstring"], "Fetch bytes asynchronously.")

    # 5. Duplicate names in separate files
    def test_duplicate_names_separate_files(self) -> None:
        self._write_file(
            "pkg_a/handler.py",
            '''def handle():
    """Handler A."""
    pass
''',
        )
        self._write_file(
            "pkg_b/handler.py",
            '''def handle():
    """Handler B."""
    pass
''',
        )
        res_str = tools.run_tool("find_definition", {"symbol": "handle"})
        data = json.loads(res_str)
        self.assertEqual(len(data["matches"]), 2)
        self.assertTrue(data["ambiguous"])
        paths = {m["path"] for m in data["matches"]}
        self.assertEqual(paths, {"pkg_a/handler.py", "pkg_b/handler.py"})

    # 6. Qualified-name lookup
    def test_qualified_name_lookup(self) -> None:
        self._write_file(
            "pkg/nested.py",
            '''class Container:
    def execute(self):
        """Execute container."""
        pass
''',
        )
        res_str = tools.run_tool("find_definition", {"symbol": "pkg.nested.Container.execute"})
        data = json.loads(res_str)
        self.assertEqual(len(data["matches"]), 1)
        self.assertEqual(data["matches"][0]["qualified_name"], "Container.execute")
        self.assertEqual(data["matches"][0]["path"], "pkg/nested.py")

    # 7. Lookup with path context
    def test_lookup_with_path_context(self) -> None:
        self._write_file(
            "pkg/mod1.py",
            '''def compute():
    """Compute mod1."""
    pass
''',
        )
        self._write_file(
            "pkg/mod2.py",
            '''def compute():
    """Compute mod2."""
    pass
''',
        )
        res_str = tools.run_tool("find_definition", {"symbol": "compute", "path": "pkg/mod1.py"})
        data = json.loads(res_str)
        self.assertEqual(len(data["matches"]), 2)
        self.assertEqual(data["matches"][0]["path"], "pkg/mod1.py")
        self.assertEqual(data["matches"][0]["docstring"], "Compute mod1.")

    # 8. Existing import-alias resolution
    def test_import_alias_resolution(self) -> None:
        self._write_file(
            "core/database.py",
            '''class DBConnection:
    """Database connection class."""
    pass
''',
        )
        self._write_file(
            "api/views.py",
            '''from core.database import DBConnection as DBConn

def get_db():
    pass
''',
        )
        res_str = tools.run_tool("find_definition", {"symbol": "DBConn", "path": "api/views.py"})
        data = json.loads(res_str)
        self.assertTrue(len(data["matches"]) >= 1)
        self.assertEqual(data["matches"][0]["path"], "core/database.py")
        self.assertEqual(data["matches"][0]["qualified_name"], "DBConnection")

    # 9. Missing symbol returns an empty successful result
    def test_missing_symbol(self) -> None:
        self._write_file("app.py", "def known(): pass\n")
        res_str = tools.run_tool("find_definition", {"symbol": "non_existent_symbol"})
        data = json.loads(res_str)
        self.assertEqual(data["query"], "non_existent_symbol")
        self.assertEqual(data["matches"], [])
        self.assertFalse(data["ambiguous"])
        self.assertFalse(data["truncated"])

    # 10. Syntax-invalid indexed file does not crash
    def test_syntax_invalid_file_no_crash(self) -> None:
        self._write_file("broken.py", "def broken_syntax(:\n")
        self._write_file("valid.py", "def valid_func():\n    pass\n")
        res_str = tools.run_tool("find_definition", {"symbol": "valid_func"})
        data = json.loads(res_str)
        self.assertEqual(len(data["matches"]), 1)
        self.assertEqual(data["matches"][0]["qualified_name"], "valid_func")

    # 11. Eight-result limit & 12. Truncated when matches omitted
    def test_eight_result_limit_and_truncated(self) -> None:
        for i in range(12):
            self._write_file(f"file_{i:02d}.py", f"def duplicate_symbol():\n    '''Doc {i}'''\n    pass\n")
        res_str = tools.run_tool("find_definition", {"symbol": "duplicate_symbol"})
        data = json.loads(res_str)
        self.assertEqual(len(data["matches"]), 8)
        self.assertTrue(data["ambiguous"])
        self.assertTrue(data["truncated"])

    # 13. Deterministic ordering
    def test_deterministic_ordering(self) -> None:
        self._write_file("z_file.py", "def alpha(): pass\n")
        self._write_file("a_file.py", "def alpha(): pass\n")
        res_str_1 = tools.run_tool("find_definition", {"symbol": "alpha"})
        res_str_2 = tools.run_tool("find_definition", {"symbol": "alpha"})
        self.assertEqual(res_str_1, res_str_2)
        data = json.loads(res_str_1)
        self.assertEqual(data["matches"][0]["path"], "a_file.py")
        self.assertEqual(data["matches"][1]["path"], "z_file.py")

    # 14. Bounded signature
    def test_bounded_signature(self) -> None:
        long_params = ", ".join(f"param_{i}: int = {i}" for i in range(200))
        self._write_file("long_sig.py", f"def long_function({long_params}) -> None:\n    pass\n")
        res_str = tools.run_tool("find_definition", {"symbol": "long_function"})
        data = json.loads(res_str)
        self.assertEqual(len(data["matches"]), 1)
        self.assertLessEqual(len(data["matches"][0]["signature"]), find_definition.MAX_SIGNATURE_CHARS)

    # 15. Bounded docstring
    def test_bounded_docstring(self) -> None:
        long_doc = "A" * 5000
        self._write_file("long_doc.py", f'def documented():\n    """{long_doc}"""\n    pass\n')
        res_str = tools.run_tool("find_definition", {"symbol": "documented"})
        data = json.loads(res_str)
        self.assertEqual(len(data["matches"]), 1)
        self.assertLessEqual(len(data["matches"][0]["docstring"]), find_definition.MAX_DOCSTRING_CHARS)
        self.assertTrue(data["truncated"])

    # 16. Workspace-boundary rejection
    def test_workspace_boundary_rejection(self) -> None:
        res_str = tools.run_tool("find_definition", {"symbol": "foo", "path": "../outside.py"})
        self.assertTrue("Error:" in res_str or "escapes" in res_str)

    # 17. Sensitive-path protection
    def test_sensitive_path_protection(self) -> None:
        res_str = tools.run_tool("find_definition", {"symbol": "foo", "path": ".env"})
        self.assertTrue("Error:" in res_str or "sensitive" in res_str.lower())

    # 18. Isolation between two workspaces
    def test_workspace_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as other_dir:
            other_ws = Path(other_dir).resolve()
            other_index = RepositoryIndex(other_ws)
            tools.register_repository_index(other_ws, other_index)
            (other_ws / "other_file.py").write_text("def secret_in_other(): pass\n", encoding="utf-8")
            other_index.update("other_file.py")

            # Active workspace does not have secret_in_other
            res_str = tools.run_tool("find_definition", {"symbol": "secret_in_other"})
            data = json.loads(res_str)
            self.assertEqual(data["matches"], [])

            # Switch context to other workspace
            with tools.workspace_context(other_ws):
                res_other = tools.run_tool("find_definition", {"symbol": "secret_in_other"})
                data_other = json.loads(res_other)
                self.assertEqual(len(data_other["matches"]), 1)

            tools.shutdown_workspace_resources(other_ws)

    # 19. Updated result after an edit/index refresh
    def test_updated_result_after_refresh(self) -> None:
        self._write_file("service.py", "def perform(x: int) -> int:\n    '''V1'''\n    return x\n")
        res_1 = json.loads(tools.run_tool("find_definition", {"symbol": "perform"}))
        self.assertEqual(res_1["matches"][0]["docstring"], "V1")

        # Edit and refresh
        self._write_file("service.py", "def perform(x: int, y: int) -> int:\n    '''V2'''\n    return x + y\n")
        res_2 = json.loads(tools.run_tool("find_definition", {"symbol": "perform"}))
        self.assertEqual(res_2["matches"][0]["docstring"], "V2")
        self.assertIn("y: int", res_2["matches"][0]["signature"])

    # 20. Deleted or renamed definition does not remain stale
    def test_deleted_definition_not_stale(self) -> None:
        self._write_file("old.py", "def old_name(): pass\n")
        res_1 = json.loads(tools.run_tool("find_definition", {"symbol": "old_name"}))
        self.assertEqual(len(res_1["matches"]), 1)

        # Delete file and update index
        (self.workspace / "old.py").unlink()
        self.index.update("old.py")

        res_2 = json.loads(tools.run_tool("find_definition", {"symbol": "old_name"}))
        self.assertEqual(res_2["matches"], [])

    # 21. Registration cleanup
    def test_registration_cleanup(self) -> None:
        self._write_file("cleanup_test.py", "def func(): pass\n")
        find_definition.unregister_index(self.workspace)
        res = tools.run_tool("find_definition", {"symbol": "func"})
        self.assertTrue(res.startswith("Error:"))

    # 22. Schema rejection
    def test_schema_rejection(self) -> None:
        res1 = tools.run_tool_detailed("find_definition", {})
        self.assertFalse(res1.ok)
        self.assertIn("symbol", res1.output)

        res2 = tools.run_tool("find_definition", {"symbol": "   "})
        self.assertTrue(res2.startswith("Error:"))

        res3 = tools.run_tool_detailed("find_definition", {"symbol": "test", "extra": 123})
        self.assertFalse(res3.ok)
        self.assertIn("extra", res3.output)

        res4 = tools.run_tool_detailed("find_definition", {"symbol": "test", "path": 12345})
        self.assertFalse(res4.ok)

    # 23. Low-risk, read-only, approval-free metadata
    def test_tool_metadata(self) -> None:
        spec = tools.get_spec("find_definition")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.risk, "low")
        self.assertEqual(spec.category, "read")
        self.assertFalse(spec.mutates_workspace)
        self.assertFalse(spec.approval_required({}))
        self.assertEqual(spec.lifecycle, "one_shot")

    # 24. Correct phase filtering
    def test_phase_filtering(self) -> None:
        coordinator = ActionExecutionCoordinatorV1.build(["run", "preview"], require_browser=True, screenshot_count=1)
        base_names = tools.names()
        self.assertIn("find_definition", base_names)

        self.assertEqual(coordinator.phase, ActionWorkflowPhase.DISCOVER)
        permitted = coordinator.permitted_tools(base_names)
        self.assertIn("find_definition", permitted)

        coordinator.listed_files = ("package.json", "index.html")
        coordinator.read_files = {"package.json"}
        coordinator.runtime_ready = True
        self.assertEqual(coordinator.phase, ActionWorkflowPhase.OPEN_BROWSER)
        permitted_browser = coordinator.permitted_tools(base_names)
        self.assertNotIn("find_definition", permitted_browser)
        self.assertNotIn("grep", permitted_browser)

    # 25. Existing grep remains registered
    def test_grep_remains_registered(self) -> None:
        grep_spec = tools.get_spec("grep")
        self.assertIsNotNone(grep_spec)
        self.assertIn(tools.grep, tools.TOOLS)
        self._write_file("search_me.py", "# target_search_token\n")
        res = tools.run_tool("grep", {"pattern": "target_search_token"})
        self.assertIn("search_me.py", res)

    # Gap 1: Sensitive-result filtering
    def test_sensitive_result_filtering(self) -> None:
        # Create a valid Python file with definition in a sensitive-named path
        self._write_file(
            "credentials/auth_helper.py",
            '''def secret_token_generator():
    """Generates secret tokens for internal use."""
    return "secret123"
''',
        )
        self._write_file(
            ".secrets/crypto.py",
            '''def sign_payload():
    """Sign payload with secret key."""
    pass
''',
        )
        res_str = tools.run_tool("find_definition", {"symbol": "secret_token_generator"})
        data = json.loads(res_str)
        self.assertEqual(data["matches"], [])
        self.assertNotIn("secret tokens", res_str)

        res_str2 = tools.run_tool("find_definition", {"symbol": "sign_payload"})
        data2 = json.loads(res_str2)
        self.assertEqual(data2["matches"], [])
        self.assertNotIn("secret key", res_str2)

    # Gap 2: Enforce total result bound
    def test_enforce_total_result_bound(self) -> None:
        # Create 8 matches each with large signature and docstring exceeding field bounds
        for i in range(8):
            params = ", ".join(f"arg_{k}: str = 'val_{k}'" for k in range(80))
            doc = "D" * 3000
            self._write_file(
                f"pkg_{i:02d}.py",
                f'def heavy_func({params}) -> str:\n    """{doc}"""\n    return "x"\n',
            )
        res_str = tools.run_tool("find_definition", {"symbol": "heavy_func"})
        self.assertLessEqual(len(res_str), find_definition.MAX_RESULT_CHARS)
        data = json.loads(res_str)
        self.assertTrue(data["truncated"])
        self.assertTrue(isinstance(data["matches"], list))
        self.assertEqual(len(data["matches"]), 8)

    # Gap 3: Invalidate incompatible RepositoryIndex caches
    def test_incompatible_cache_version_rejected_and_reindexed(self) -> None:
        cache_file = self.workspace / ".coding-agent" / "repository-index-test.json"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        # Write an outdated cache (version 3)
        old_cache = {
            "version": 3,
            "workspace": str(self.workspace),
            "embedding_provider": "",
            "snapshots": {},
            "entries": {
                "app.py": [
                    {
                        "path": "app.py",
                        "kind": "py_function",
                        "name": "from_cache",
                        "start": 1,
                        "end": 2,
                        "file_hash": "abc",
                        "text": "def from_cache(): pass",
                    }
                ]
            },
            "relations": {},
            "vectors": [],
            "embeddings": [],
        }
        cache_file.write_text(json.dumps(old_cache), encoding="utf-8")

        idx = RepositoryIndex(self.workspace, cache_path=cache_file, autoload_cache=False)
        loaded = idx.load_cache()
        # Older cache version 3 is rejected
        self.assertFalse(loaded)
        self.assertEqual(len(idx.entries), 0)

        # Indexing freshly populates version 4 cache and extracts signatures
        self._write_file("app.py", "def from_cache() -> int:\n    '''Doc'''\n    return 1\n")
        idx.cache_path = cache_file
        idx.update_all()
        self.assertTrue(cache_file.is_file())

        # Fresh instance loads the current version 4 cache successfully
        idx2 = RepositoryIndex(self.workspace, cache_path=cache_file, autoload_cache=False)
        self.assertTrue(idx2.load_cache())
        self.assertEqual(len(idx2.entries["app.py"]), 2)
        func_entry = [e for e in idx2.entries["app.py"] if e.kind == "py_function"][0]
        self.assertEqual(func_entry.signature, "def from_cache() -> int:")
        self.assertEqual(func_entry.docstring, "Doc")

    # Gap 4: Real mutation freshness through workspace mutation workflow
    def test_real_mutation_freshness_through_workflow_and_tools(self) -> None:
        # a. Create initial definition via write_file tool
        res_write = tools.run_tool(
            "write_file",
            {
                "path": "calculator.py",
                "content": 'def multiply(a: int, b: int) -> int:\n    """Multiply two integers."""\n    return a * b\n',
            },
        )
        self.assertNotIn("Error:", res_write)

        # b. Find initial definition
        res1 = json.loads(tools.run_tool("find_definition", {"symbol": "multiply"}))
        self.assertEqual(len(res1["matches"]), 1)
        self.assertEqual(res1["matches"][0]["signature"], "def multiply(a: int, b: int) -> int:")
        self.assertEqual(res1["matches"][0]["docstring"], "Multiply two integers.")

        # c. Mutate definition through edit_file tool
        res_edit = tools.run_tool(
            "edit_file",
            {
                "path": "calculator.py",
                "old_str": "def multiply(a: int, b: int) -> int:\n    \"\"\"Multiply two integers.\"\"\"",
                "new_str": "def multiply(a: int, b: int, c: int = 1) -> int:\n    \"\"\"Multiply three integers.\"\"\"",
            },
        )
        self.assertNotIn("Error:", res_edit)

        # d. Find updated definition
        res2 = json.loads(tools.run_tool("find_definition", {"symbol": "multiply"}))
        self.assertEqual(len(res2["matches"]), 1)
        self.assertIn("c: int = 1", res2["matches"][0]["signature"])
        self.assertEqual(res2["matches"][0]["docstring"], "Multiply three integers.")

        # e. Apply patch to delete calculator.py and add new math_ops.py
        patch_text = """*** Begin Patch
*** Delete File: calculator.py
*** Add File: math_ops.py
+def multiply_all(*nums: int) -> int:
+    \"\"\"Multiply all numbers.\"\"\"
+    return 1
*** End Patch"""
        res_patch = tools.run_tool("apply_patch", {"patch": patch_text})
        self.assertNotIn("Error:", res_patch)

        # f. Prove stale definition disappears and new definition appears
        res_old = json.loads(tools.run_tool("find_definition", {"symbol": "multiply"}))
        self.assertEqual(res_old["matches"], [])

        res_new = json.loads(tools.run_tool("find_definition", {"symbol": "multiply_all"}))
        self.assertEqual(len(res_new["matches"]), 1)
        self.assertEqual(res_new["matches"][0]["path"], "math_ops.py")
        self.assertEqual(res_new["matches"][0]["signature"], "def multiply_all(*nums: int) -> int:")

    # Gap 5: Python-only contract excludes JS, CSS, and DOM matches
    def test_python_only_contract_excludes_js_css_dom(self) -> None:
        # Create identical symbol name in JS, CSS, and HTML/DOM
        self._write_file(
            "frontend/component.js",
            '''function renderWidget(props) {
    return props.title;
}
''',
        )
        self._write_file(
            "styles/theme.css",
            '''.renderWidget {
    color: red;
}
''',
        )
        self._write_file(
            "templates/index.html",
            '''<div id="renderWidget" class="renderWidget">Widget</div>
''',
        )
        res_str = tools.run_tool("find_definition", {"symbol": "renderWidget"})
        data = json.loads(res_str)
        self.assertEqual(data["matches"], [])

        # Now add a real Python definition with the same name
        self._write_file(
            "backend/widget.py",
            '''def renderWidget(context: dict) -> str:
    """Render python widget."""
    return "<div></div>"
''',
        )
        res_py = json.loads(tools.run_tool("find_definition", {"symbol": "renderWidget"}))
        self.assertEqual(len(res_py["matches"]), 1)
        self.assertEqual(res_py["matches"][0]["kind"], "py_function")
        self.assertEqual(res_py["matches"][0]["path"], "backend/widget.py")


if __name__ == "__main__":
    unittest.main()
