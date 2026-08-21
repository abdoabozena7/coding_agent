from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest

from agent import tools
from agent.action_policy import ApprovalRequirement, classify_action
from agent.action_workflow import ActionExecutionCoordinatorV1
from agent.package_inspection import PackageInspectionService
from agent.python_environment import PythonEnvironmentV1, select_project_python_environment
from agent.tools import inspect_package


def _environment(workspace: Path, fingerprint: str = "env-1") -> PythonEnvironmentV1:
    root = workspace / ".venv"
    site = root / "Lib" / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    return PythonEnvironmentV1(
        workspace=workspace.resolve(),
        root=root.resolve(),
        interpreter=Path(sys.executable).resolve(),
        kind="project-venv",
        fingerprint=fingerprint,
        site_packages=(site.resolve(),),
    )


def _distribution(
    environment: PythonEnvironmentV1,
    distribution: str,
    version: str,
    *imports: str,
) -> None:
    site = environment.site_packages[0]
    info = site / f"{distribution.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {distribution}\nVersion: {version}\n",
        encoding="utf-8",
    )
    (info / "top_level.txt").write_text("\n".join(imports) + "\n", encoding="utf-8")


def _inspect(service: PackageInspectionService, environment: PythonEnvironmentV1, package: str, symbol: str = "") -> dict:
    with mock.patch(
        "agent.package_inspection.select_project_python_environment",
        return_value=environment,
    ):
        return service.inspect(package, symbol)


def test_installed_distribution_metadata_and_exact_version(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    _distribution(environment, "Demo-Package", "1.2.3", "demo_pkg")
    result = _inspect(PackageInspectionService(tmp_path), environment, "Demo-Package")
    assert result["installed"] is True
    assert result["resolved_distribution"] == "Demo-Package"
    assert result["resolved_import_name"] == "demo_pkg"
    assert result["installed_version"] == "1.2.3"
    assert result["selected_environment"] == ".venv"
    assert result["selected_interpreter"] == "project-venv"
    assert result["inspection_method"] == "distribution-metadata"


def test_static_function_signature_annotations_and_docstring(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    _distribution(environment, "demo", "2.0", "demo")
    package = environment.site_packages[0] / "demo"
    package.mkdir()
    (package / "__init__.py").write_text(
        'def parse(value: int, label: str = "x") -> bool:\n'
        '    """Parse one value deterministically."""\n'
        "    return bool(value)\n",
        encoding="utf-8",
    )
    result = _inspect(PackageInspectionService(tmp_path), environment, "demo", "parse")
    assert result["symbol_found"] is True
    assert result["symbol_kind"] == "function"
    assert "value: int" in result["signature"]
    assert result["annotations"] == {"value": "int", "label": "str", "return": "bool"}
    assert result["docstring"] == "Parse one value deterministically."
    assert result["inspection_method"] == "source"
    assert result["location"] == "Lib/site-packages/demo/__init__.py"


def test_class_and_method_lookup(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    _distribution(environment, "client-lib", "4.1", "client_lib")
    package = environment.site_packages[0] / "client_lib"
    package.mkdir()
    (package / "__init__.py").write_text(
        "class Client:\n"
        "    def create(self, name: str) -> int:\n"
        "        return 1\n",
        encoding="utf-8",
    )
    service = PackageInspectionService(tmp_path)
    cls = _inspect(service, environment, "client-lib", "Client")
    method = _inspect(service, environment, "client-lib", "Client.create")
    assert cls["symbol_kind"] == "class"
    assert method["symbol_kind"] == "method"
    assert "name: str" in method["signature"]


def test_stub_is_inspected_before_runtime_source(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    _distribution(environment, "typed-demo", "1.0", "typed_demo")
    package = environment.site_packages[0] / "typed_demo"
    package.mkdir()
    (package / "__init__.pyi").write_text(
        'def convert(value: str) -> bytes: ...\n', encoding="utf-8"
    )
    (package / "__init__.py").write_text(
        "def convert(value):\n    return value.encode()\n", encoding="utf-8"
    )
    result = _inspect(PackageInspectionService(tmp_path), environment, "typed-demo", "convert")
    assert result["inspection_method"] == "stub"
    assert result["annotations"] == {"value": "str", "return": "bytes"}


def test_missing_package_and_symbol_are_structured(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    service = PackageInspectionService(tmp_path)
    missing_package = _inspect(service, environment, "not-installed")
    assert missing_package["installed"] is False
    assert "not installed" in missing_package["reason"]
    _distribution(environment, "demo", "1", "demo")
    package = environment.site_packages[0] / "demo"
    package.mkdir()
    (package / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    with mock.patch.object(service, "_runtime_inspect", return_value=({}, "symbol was not found")):
        missing_symbol = _inspect(service, environment, "demo", "unknown")
    assert missing_symbol["installed"] is True
    assert missing_symbol["symbol_found"] is False
    assert missing_symbol["reason"] == "symbol was not found"


def test_ambiguous_distribution_import_mapping_is_never_silently_chosen(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    _distribution(environment, "first-dist", "1", "shared")
    _distribution(environment, "second-dist", "2", "shared")
    result = _inspect(PackageInspectionService(tmp_path), environment, "shared")
    assert result["installed"] is True
    assert result["ambiguous"] is True


def test_c_extension_signature_unavailable_is_structured(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    _distribution(environment, "native-demo", "3", "native_demo")
    service = PackageInspectionService(tmp_path)
    runtime = {
        "kind": "builtin", "signature": None, "annotations": {},
        "docstring": "Native callable.",
    }
    with mock.patch.object(service, "_runtime_inspect", return_value=(runtime, "")):
        result = _inspect(service, environment, "native-demo", "native_call")
    assert result["symbol_found"] is True
    assert result["signature"] is None
    assert result["inspection_method"] == "runtime-subprocess"


def test_static_inspection_does_not_import_side_effect_package_in_main_process(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    _distribution(environment, "side-effect-demo", "1", "side_effect_demo")
    marker = tmp_path / "imported.txt"
    package = environment.site_packages[0] / "side_effect_demo"
    package.mkdir()
    (package / "__init__.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('imported')\n"
        "def safe_api(value: int) -> int:\n    return value\n",
        encoding="utf-8",
    )
    sys.modules.pop("side_effect_demo", None)
    result = _inspect(PackageInspectionService(tmp_path), environment, "side-effect-demo", "safe_api")
    assert result["inspection_method"] == "source"
    assert "side_effect_demo" not in sys.modules
    assert not marker.exists()


def test_symlinked_module_outside_selected_environment_is_not_read(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    _distribution(environment, "escape-demo", "1", "escape_demo")
    outside = tmp_path / "outside-package"
    outside.mkdir()
    (outside / "__init__.py").write_text("def leaked(): return 'secret'\n", encoding="utf-8")
    link = environment.site_packages[0] / "escape_demo"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")
    service = PackageInspectionService(tmp_path)
    with mock.patch.object(service, "_runtime_inspect", return_value=({}, "target rejected")):
        result = _inspect(service, environment, "escape-demo", "leaked")
    assert result["symbol_found"] is False
    assert result["inspection_method"] == "runtime-subprocess"


def test_runtime_timeout_is_bounded(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    with mock.patch(
        "agent.package_inspection.subprocess.run",
        side_effect=subprocess.TimeoutExpired(["python"], 4),
    ):
        payload, error = PackageInspectionService._runtime_inspect(environment, "native", "call")
    assert payload == {}
    assert error == "runtime inspection timed out"


def test_runtime_inspection_runs_only_in_selected_environment_child_process() -> None:
    environment = select_project_python_environment(Path.cwd())
    payload, error = PackageInspectionService._runtime_inspect(environment, "pytest", "fixture")
    assert error == ""
    assert payload["kind"] == "function"
    assert payload["signature"] is not None


def test_runtime_subprocess_receives_scrubbed_environment(tmp_path: Path, monkeypatch) -> None:
    environment = _environment(tmp_path)
    monkeypatch.setenv("GA3BAD_INSPECT_SECRET", "must-not-leak")
    observed: dict = {}

    def fake_run(*args, **kwargs):
        observed.update(kwargs)
        return subprocess.CompletedProcess(args[0], 0, stdout=b'{"kind":"builtin","signature":null,"annotations":{},"docstring":""}\n', stderr=b"")

    with mock.patch("agent.package_inspection.subprocess.run", side_effect=fake_run):
        payload, error = PackageInspectionService._runtime_inspect(environment, "native", "call")
    assert error == ""
    assert payload["kind"] == "builtin"
    assert "GA3BAD_INSPECT_SECRET" not in observed["env"]
    assert observed["timeout"] == 4
    assert observed["cwd"] != str(tmp_path)


def test_output_and_docstring_are_bounded(tmp_path: Path) -> None:
    environment = _environment(tmp_path)
    _distribution(environment, "large-doc", "1", "large_doc")
    package = environment.site_packages[0] / "large_doc"
    package.mkdir()
    (package / "__init__.py").write_text(
        'def api():\n    """' + ("x" * 20_000) + '"""\n    return None\n',
        encoding="utf-8",
    )
    result = _inspect(PackageInspectionService(tmp_path), environment, "large-doc", "api")
    assert result["truncated"] is True
    assert len(result["docstring"]) == 1_500


def test_cache_hit_and_environment_fingerprint_invalidation(tmp_path: Path) -> None:
    first = _environment(tmp_path, "env-1")
    _distribution(first, "cache-demo", "1", "cache_demo")
    package = first.site_packages[0] / "cache_demo"
    package.mkdir()
    (package / "__init__.py").write_text("def api(): pass\n", encoding="utf-8")
    service = PackageInspectionService(tmp_path)
    one = _inspect(service, first, "cache-demo", "api")
    two = _inspect(service, first, "cache-demo", "api")
    changed = replace(first, fingerprint="env-2")
    three = _inspect(service, changed, "cache-demo", "api")
    assert one["cache_hit"] is False
    assert two["cache_hit"] is True
    assert three["cache_hit"] is False
    service.invalidate()
    assert _inspect(service, changed, "cache-demo", "api")["cache_hit"] is False


def test_dependency_install_success_explicitly_invalidates_package_cache(tmp_path: Path) -> None:
    tools.configure_workspace(tmp_path)
    original = tools._BY_NAME["install_dependencies"]
    tools._BY_NAME["install_dependencies"] = replace(
        original,
        runner=lambda **_kwargs: '{"status":"installed","exit_code":0}',
    )
    try:
        with mock.patch.object(inspect_package, "invalidate_cache") as invalidate:
            result = tools.run_tool_detailed("install_dependencies", {})
        assert result.ok
        invalidate.assert_called_once_with(tmp_path.resolve())
    finally:
        tools._BY_NAME["install_dependencies"] = original


def test_project_environment_selected_instead_of_host_environment(tmp_path: Path) -> None:
    root = tmp_path / ".venv"
    interpreter = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    interpreter.parent.mkdir(parents=True)
    interpreter.write_bytes(b"placeholder")
    (root / "pyvenv.cfg").write_text("home = project\n", encoding="utf-8")
    environment = select_project_python_environment(tmp_path)
    assert environment.available
    assert environment.interpreter == interpreter.resolve()
    assert environment.display_name == ".venv"


def test_multiple_component_environments_fail_ambiguous(tmp_path: Path) -> None:
    for component in ("one", "two"):
        interpreter = tmp_path / component / ".venv" / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        )
        interpreter.parent.mkdir(parents=True)
        interpreter.write_bytes(b"placeholder")
    environment = select_project_python_environment(tmp_path)
    assert environment.available is False
    assert environment.ambiguous is True


def test_declared_project_without_local_interpreter_never_falls_back_to_host(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("demo==1\n", encoding="utf-8")
    environment = select_project_python_environment(tmp_path)
    assert environment.available is False
    assert environment.interpreter is None
    assert "no project-local" in environment.reason


def test_tool_schema_security_approval_and_conditional_visibility(tmp_path: Path) -> None:
    spec = tools.get_spec("inspect_package")
    assert spec is not None
    assert spec.category == "read"
    assert spec.risk == "high"
    assert spec.mutates_workspace is False
    assert tools.requires_approval("inspect_package", {"package": "demo"}) is True
    assert "package" in spec.schema["function"]["parameters"]["required"]
    policy = classify_action("inspect_package", {"package": "demo"}, workspace=tmp_path, sandboxed=False)
    assert policy.requirement is ApprovalRequirement.SESSION
    tools.configure_workspace(tmp_path)
    denied = tools.run_tool_detailed("inspect_package", {"package": "../secret"})
    assert not denied.ok
    assert "filesystem path" in denied.output
    base = set(tools.names())
    hidden = ActionExecutionCoordinatorV1.build({"run"})
    visible = ActionExecutionCoordinatorV1.build({"run"}, python_dependencies_detected=True)
    assert "inspect_package" not in hidden.permitted_tools(base)
    assert "inspect_package" in visible.permitted_tools(base)
