from __future__ import annotations

import json
from pathlib import Path
import pytest

from agent.project_profile import (
    ProjectEvidenceV1,
    ProjectInspector,
    ProjectProfileV1,
    WORKSPACE_SKIP_DIRS,
    _safe_read_text,
    _PROFILE_SCHEMA_VERSION,
)
from agent.repository_index import RepositoryIndex
from agent.runtime import AgentRuntime, RuntimeConfig
from agent.store import StateStore
from agent.testing import ScriptedProvider


def test_empty_workspace(tmp_path: Path) -> None:
    inspector = ProjectInspector(tmp_path)
    profile = inspector.inspect()

    assert profile.languages == ()
    assert profile.manifests == ()
    assert profile.lockfiles == ()
    assert profile.package_managers == ()
    assert profile.test_frameworks == ()
    assert profile.likely_entrypoints == ()
    assert profile.verification_commands == ()
    assert profile.evidence == ()
    assert profile.compact_summary() == ()
    assert profile.is_truncated is False
    assert profile.truncation_reasons == ()
    assert profile.schema_version == _PROFILE_SCHEMA_VERSION


def test_python_project_using_pyproject_toml_with_pytest(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[build-system]
requires = ["poetry-core>=1.0.0"]
build-backend = "poetry.core.masonry.api"

[tool.poetry]
name = "demo-app"
version = "0.1.0"

[tool.poetry.dependencies]
python = "^3.11"
pytest = "^8.0.0"

[tool.pytest.ini_options]
testpaths = ["tests"]
""",
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("print('running')\n", encoding="utf-8")

    inspector = ProjectInspector(tmp_path)
    profile = inspector.inspect()

    assert "python" in profile.languages
    assert "pyproject.toml" in profile.manifests
    assert "poetry" in profile.package_managers
    assert "pytest" in profile.test_frameworks
    assert "app.py" in profile.likely_entrypoints
    assert "pytest" in profile.verification_commands

    # Verify evidence attached to every conclusion
    for lang in profile.languages:
        assert any(e.category == "language" and e.value == lang for e in profile.evidence)
    for man in profile.manifests:
        assert any(e.category == "manifest" and e.value == man for e in profile.evidence)
    for pm in profile.package_managers:
        assert any(e.category == "package_manager" and e.value == pm for e in profile.evidence)
    for tf in profile.test_frameworks:
        assert any(e.category == "test_framework" and e.value == tf for e in profile.evidence)
    for ep in profile.likely_entrypoints:
        assert any(e.category == "entrypoint" and e.value == ep for e in profile.evidence)
    for vc in profile.verification_commands:
        assert any(e.category == "verification_command" and e.value == vc for e in profile.evidence)


def test_python_project_using_pyproject_toml_without_tests_no_invented_command(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[project]
name = "simple-lib"
version = "0.1.0"
dependencies = ["requests>=2.31.0"]
""",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text("import requests\n", encoding="utf-8")

    inspector = ProjectInspector(tmp_path)
    profile = inspector.inspect()

    assert profile.languages == ("python",)
    assert profile.manifests == ("pyproject.toml",)
    assert profile.package_managers == ("pip",)
    assert profile.test_frameworks == ()
    assert profile.verification_commands == ()  # No invented verification command
    assert profile.likely_entrypoints == ("main.py",)


def test_python_project_using_requirements_txt(tmp_path: Path) -> None:
    reqs = tmp_path / "requirements.txt"
    reqs.write_text(
        "flask>=3.0.0\npytest>=8.0.0; extra == 'test'\ngunicorn\n",
        encoding="utf-8",
    )
    (tmp_path / "server.py").write_text("import flask\n", encoding="utf-8")
    (tmp_path / "test_server.py").write_text("def test_server(): pass\n", encoding="utf-8")

    inspector = ProjectInspector(tmp_path)
    profile = inspector.inspect()

    assert "python" in profile.languages
    assert "requirements.txt" in profile.manifests
    assert "pip" in profile.package_managers
    assert "pytest" in profile.test_frameworks
    assert "server.py" in profile.likely_entrypoints
    assert "pytest" in profile.verification_commands


def test_node_project_with_package_json_and_real_test_script(tmp_path: Path) -> None:
    pkg = tmp_path / "package.json"
    pkg.write_text(
        json.dumps({
            "name": "web-client",
            "version": "1.0.0",
            "main": "dist/index.js",
            "scripts": {
                "dev": "vite",
                "test": "vitest run",
            },
            "devDependencies": {
                "vitest": "^1.2.0",
                "typescript": "^5.3.0",
            },
        }),
        encoding="utf-8",
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "index.ts").write_text("export const answer = 42;\n", encoding="utf-8")

    inspector = ProjectInspector(tmp_path)
    profile = inspector.inspect()

    assert "javascript" in profile.languages or "typescript" in profile.languages
    assert "package.json" in profile.manifests
    assert "npm" in profile.package_managers
    assert "vitest" in profile.test_frameworks
    assert "npm test" in profile.verification_commands
    assert "dist/index.js" in profile.likely_entrypoints or "src/index.ts" in profile.likely_entrypoints


def test_node_project_with_dummy_placeholder_script_no_invented_command(tmp_path: Path) -> None:
    pkg = tmp_path / "package.json"
    pkg.write_text(
        json.dumps({
            "name": "placeholder-pkg",
            "version": "0.1.0",
            "scripts": {
                "test": 'echo "Error: no test specified" && exit 1',
            },
        }),
        encoding="utf-8",
    )
    (tmp_path / "index.js").write_text("console.log('hello');\n", encoding="utf-8")

    inspector = ProjectInspector(tmp_path)
    profile = inspector.inspect()

    assert profile.languages == ("javascript",)
    assert profile.manifests == ("package.json",)
    assert profile.package_managers == ("npm",)
    assert profile.test_frameworks == ()
    assert profile.verification_commands == ()  # Placeholder test script must NOT be emitted as verification command


def test_mixed_language_project(tmp_path: Path) -> None:
    # Backend in Python
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "requirements.txt").write_text("fastapi\nuvicorn\npytest\n", encoding="utf-8")
    (tmp_path / "backend" / "main.py").write_text("app = None\n", encoding="utf-8")

    # Frontend in TypeScript
    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend" / "package.json").write_text(
        json.dumps({"name": "fe", "scripts": {"test": "jest"}}),
        encoding="utf-8",
    )
    (tmp_path / "frontend" / "yarn.lock").write_text("# yarn lockfile v1\n", encoding="utf-8")
    (tmp_path / "frontend" / "App.tsx").write_text("export default function App() {}\n", encoding="utf-8")

    inspector = ProjectInspector(tmp_path)
    profile = inspector.inspect()

    assert "python" in profile.languages
    assert "javascript" in profile.languages or "typescript" in profile.languages
    assert "backend/requirements.txt" in profile.manifests
    assert "frontend/package.json" in profile.manifests
    assert "frontend/yarn.lock" in profile.lockfiles
    assert "pip" in profile.package_managers
    assert "yarn" in profile.package_managers
    assert "pytest" in profile.test_frameworks
    assert "jest" in profile.test_frameworks
    assert any("cd frontend && yarn test" in c for c in profile.verification_commands)


def test_monorepo_with_nested_manifests(tmp_path: Path) -> None:
    (tmp_path / "packages").mkdir()
    (tmp_path / "packages" / "pkg-a").mkdir()
    (tmp_path / "packages" / "pkg-a" / "package.json").write_text(
        json.dumps({"name": "pkg-a", "scripts": {"test": "mocha"}}),
        encoding="utf-8",
    )
    (tmp_path / "packages" / "pkg-b").mkdir()
    (tmp_path / "packages" / "pkg-b" / "pyproject.toml").write_text(
        "[project]\nname='pkg-b'\n[tool.pytest.ini_options]\n",
        encoding="utf-8",
    )
    (tmp_path / "pnpm-lock.yaml").write_text("lockfileVersion: '6.0'\n", encoding="utf-8")

    inspector = ProjectInspector(tmp_path)
    profile = inspector.inspect()

    assert "packages/pkg-a/package.json" in profile.manifests
    assert "packages/pkg-b/pyproject.toml" in profile.manifests
    assert "pnpm-lock.yaml" in profile.lockfiles
    assert "pnpm" in profile.package_managers
    assert "pip" in profile.package_managers
    assert "mocha" in profile.test_frameworks
    assert "pytest" in profile.test_frameworks


def test_ignored_directories_are_strictly_skipped(tmp_path: Path) -> None:
    # Manifest in node_modules must be ignored
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "some-lib").mkdir()
    (tmp_path / "node_modules" / "some-lib" / "package.json").write_text(
        json.dumps({"name": "ignored"}),
        encoding="utf-8",
    )

    # Manifest in .venv must be ignored
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "pyproject.toml").write_text("[project]\nname='ignored'\n", encoding="utf-8")

    # Real workspace file
    (tmp_path / "app.py").write_text("print('hello')\n", encoding="utf-8")

    inspector = ProjectInspector(tmp_path)
    profile = inspector.inspect()

    assert profile.manifests == ()
    assert profile.lockfiles == ()
    assert profile.languages == ("python",)
    assert profile.likely_entrypoints == ("app.py",)


def test_cache_invalidation_on_source_creation_deletion_rename(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('initial')\n", encoding="utf-8")

    inspector = ProjectInspector(tmp_path)
    profile1 = inspector.inspect()
    assert profile1.languages == ("python",)
    assert profile1.likely_entrypoints == ("main.py",)
    assert inspector.is_stale(profile1) is False

    # 1. Rename main.py -> main.ts (changes language and entrypoint)
    (tmp_path / "main.py").unlink()
    (tmp_path / "main.ts").write_text("console.log('ts');\n", encoding="utf-8")
    assert inspector.is_stale(profile1) is True

    profile2 = inspector.inspect()
    assert "typescript" in profile2.languages
    assert "python" not in profile2.languages
    assert "main.ts" in profile2.likely_entrypoints

    # 2. Add new source file test_server.py
    (tmp_path / "test_server.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    assert inspector.is_stale(profile2) is True

    profile3 = inspector.inspect()
    assert "python" in profile3.languages
    assert "typescript" in profile3.languages

    # 3. Delete test_server.py
    (tmp_path / "test_server.py").unlink()
    assert inspector.is_stale(profile3) is True

    profile4 = inspector.inspect()
    assert "python" not in profile4.languages

    # 4. Modifying internal content of main.ts without changing filename or manifest is stable (fast cache hit)
    (tmp_path / "main.ts").write_text("console.log('updated content');\n", encoding="utf-8")
    assert inspector.is_stale(profile4) is False


def test_bounded_file_read_never_loads_entire_large_file(tmp_path: Path) -> None:
    large_file = tmp_path / "big_manifest.txt"
    # Write a 200 KB file
    chunk = b"A" * 1024
    with large_file.open("wb") as f:
        for _ in range(200):
            f.write(chunk)

    text, was_truncated = _safe_read_text(large_file, max_bytes=100)
    assert len(text) == 100
    assert was_truncated is True
    assert text == "A" * 100


def test_explicit_truncated_profile_state(tmp_path: Path) -> None:
    # Test max_depth truncation
    deep_dir = tmp_path / "a" / "b" / "c" / "d" / "e"
    deep_dir.mkdir(parents=True)
    (deep_dir / "deep.py").write_text("x = 1\n", encoding="utf-8")

    inspector = ProjectInspector(tmp_path, max_depth=3)
    profile = inspector.inspect()
    assert profile.is_truncated is True
    assert "max_depth_exceeded" in profile.truncation_reasons
    assert any("profile was truncated" in fact for fact in profile.compact_summary())


def test_malformed_and_oversized_manifests(tmp_path: Path) -> None:
    # Malformed package.json
    (tmp_path / "package.json").write_text("{ unquoted_key: invalid json syntax }", encoding="utf-8")
    # Oversized pyproject.toml
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'big'\n" + ("# filler\n" * 10_000), encoding="utf-8")

    inspector = ProjectInspector(tmp_path)
    profile = inspector.inspect()

    # Should safely parse without uncaught exception
    assert "package.json" in profile.manifests
    assert "pyproject.toml" in profile.manifests
    assert "python" in profile.languages
    assert "javascript" in profile.languages


def test_symlink_escape_is_ignored_safely(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside_dir"
    outside.mkdir(parents=True, exist_ok=True)
    (outside / "pyproject.toml").write_text("[project]\nname = 'escaped'\n", encoding="utf-8")

    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "package.json").write_text(json.dumps({"name": "inside"}), encoding="utf-8")

    try:
        (workspace / "link_to_outside").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError, PermissionError) as exc:
        pytest.skip(f"Symlink creation not supported in this environment: {exc}")

    inspector = ProjectInspector(workspace)
    profile = inspector.inspect()

    assert "package.json" in profile.manifests
    # The escaped pyproject.toml must NOT be recognized as workspace manifest
    assert not any("escaped" in m for m in profile.manifests)


def test_deterministic_ordering_and_serialization(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    (tmp_path / "package.json").write_text(json.dumps({"name": "app", "scripts": {"test": "jest"}}), encoding="utf-8")
    (tmp_path / "app.py").write_text("print('app')\n", encoding="utf-8")
    (tmp_path / "index.js").write_text("console.log('app')\n", encoding="utf-8")

    inspector = ProjectInspector(tmp_path)
    profile1 = inspector.inspect()
    profile2 = inspector.inspect(force=True)

    assert profile1 == profile2
    assert profile1.languages == tuple(sorted(profile1.languages))
    assert profile1.package_managers == tuple(sorted(profile1.package_managers))

    # Serialization round-trip
    serialized = profile1.to_dict()
    roundtrip = ProjectProfileV1.from_dict(serialized)
    assert roundtrip == profile1
    assert roundtrip.compact_summary() == profile1.compact_summary()
    assert roundtrip.schema_version == _PROFILE_SCHEMA_VERSION


def test_real_agent_runtime_intake_facts_single_injection(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(
        json.dumps({
            "name": "my-tool",
            "scripts": {"test": "jest"},
            "dependencies": {"react": "^18.0.0"},
        }),
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("# My Awesome Tool\nDocumentation here.\n", encoding="utf-8")

    store = StateStore(tmp_path)
    provider = ScriptedProvider([])
    agent = AgentRuntime(provider, store, tmp_path, config=RuntimeConfig(max_provider_retries=0))
    try:
        facts = agent._intake_project_manifest_facts()

        assert any("Detected project languages: javascript" in f for f in facts)
        assert any("Declared manifests: package.json" in f for f in facts)
        assert any("Declared verification commands: npm test" in f for f in facts)
        assert any("Project README: title=My Awesome Tool" in f for f in facts)

        # Verify no duplicate facts in intake
        assert len(facts) == len(set(facts))
    finally:
        agent.close()
        store.close()


def test_repository_index_file_discovery_matches_workspace_skip_dirs(tmp_path: Path) -> None:
    assert RepositoryIndex._SKIP_DIRS is WORKSPACE_SKIP_DIRS

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def hello(): pass\n", encoding="utf-8")

    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "lib.py").write_text("def hidden(): pass\n", encoding="utf-8")

    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "mod.js").write_text("function hidden() {}\n", encoding="utf-8")

    index = RepositoryIndex(tmp_path, autoload_cache=False)
    index.update_all()

    indexed_paths = set(index.entries.keys())
    assert "src/app.py" in indexed_paths
    assert not any(p.startswith(".venv") for p in indexed_paths)
    assert not any(p.startswith("node_modules") for p in indexed_paths)
