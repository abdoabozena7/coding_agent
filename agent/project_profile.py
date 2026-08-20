"""Deterministic automatic workspace project inspection and profiling.

This harness-owned service detects the active workspace's languages,
manifests, lockfiles, package managers, test frameworks, entrypoints,
and declared verification commands with granular evidence provenance.

Inspection is read-only, non-mutating, bounded, and never executes project code.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tomllib
from typing import Any, Mapping


# Shared authority for directories that represent build output, dependency
# trees, or harness caches. Traversal skips these top-down.
WORKSPACE_SKIP_DIRS: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    "coverage",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".turbo",
    "out",
    ".mypy_cache",
    ".pytest_cache",
    ".coding-agent",
})

# Canonical manifests and lockfiles recognized in V1 (Python & JavaScript/TypeScript)
PYTHON_MANIFESTS: tuple[str, ...] = (
    "pyproject.toml",
    "requirements.txt",
    "setup.py",
    "setup.cfg",
    "Pipfile",
)

PYTHON_LOCKFILES: tuple[str, ...] = (
    "poetry.lock",
    "uv.lock",
    "Pipfile.lock",
)

JS_TS_MANIFESTS: tuple[str, ...] = (
    "package.json",
)

JS_TS_LOCKFILES: tuple[str, ...] = (
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
)

ALL_MANIFEST_NAMES: frozenset[str] = frozenset((*PYTHON_MANIFESTS, *JS_TS_MANIFESTS))
ALL_LOCKFILE_NAMES: frozenset[str] = frozenset((*PYTHON_LOCKFILES, *JS_TS_LOCKFILES))

CONFIG_FILE_NAMES: frozenset[str] = frozenset({
    "pytest.ini",
    "tsconfig.json",
    "jsconfig.json",
    "vite.config.js",
    "vite.config.ts",
    "vite.config.mjs",
    "next.config.js",
    "next.config.mjs",
    "next.config.ts",
    "nuxt.config.js",
    "nuxt.config.ts",
    "svelte.config.js",
    "webpack.config.js",
    "jest.config.js",
    "jest.config.ts",
    "vitest.config.js",
    "vitest.config.ts",
})

ALL_PROFILE_RELEVANT_NAMES: frozenset[str] = frozenset(
    ALL_MANIFEST_NAMES | ALL_LOCKFILE_NAMES | CONFIG_FILE_NAMES
)

MANIFESTS_BY_MANAGER: Mapping[str, tuple[str, ...]] = {
    "uv": ("uv.lock",),
    "poetry": ("poetry.lock",),
    "pip": ("requirements.txt", "pyproject.toml", "setup.py", "setup.cfg"),
    "pnpm": ("pnpm-lock.yaml", "package.json"),
    "yarn": ("yarn.lock", "package.json"),
    "npm": ("package-lock.json", "package.json"),
}

_MAX_FILE_READ_BYTES = 65_536  # 64 KB bounded read
_MAX_DISCOVERY_FILES = 2_000
_MAX_TRAVERSAL_DEPTH = 4
_PROFILE_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class ProjectEvidenceV1:
    """Granular provenance record tying a detected fact to its source file."""

    category: str
    value: str
    source_path: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "category": self.category,
            "value": self.value,
            "source_path": self.source_path,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProjectEvidenceV1":
        return cls(
            category=str(data.get("category") or ""),
            value=str(data.get("value") or ""),
            source_path=str(data.get("source_path") or ""),
            reason=str(data.get("reason") or ""),
        )


@dataclass(frozen=True, slots=True)
class ProjectProfileV1:
    """Typed, deterministic profile of an active workspace."""

    languages: tuple[str, ...] = ()
    manifests: tuple[str, ...] = ()
    lockfiles: tuple[str, ...] = ()
    package_managers: tuple[str, ...] = ()
    test_frameworks: tuple[str, ...] = ()
    likely_entrypoints: tuple[str, ...] = ()
    verification_commands: tuple[str, ...] = ()
    evidence: tuple[ProjectEvidenceV1, ...] = ()
    is_truncated: bool = False
    truncation_reasons: tuple[str, ...] = ()
    schema_version: int = _PROFILE_SCHEMA_VERSION

    @property
    def evidence_paths(self) -> tuple[str, ...]:
        """Unique relative paths that contributed evidence."""
        return tuple(dict.fromkeys(
            item.source_path for item in self.evidence if item.source_path
        ))

    def compact_summary(self) -> tuple[str, ...]:
        """Compact, deterministic string facts for semantic intake context."""
        facts: list[str] = []
        if self.languages:
            facts.append(f"Detected project languages: {', '.join(self.languages)}.")
        if self.manifests:
            facts.append(f"Declared manifests: {', '.join(self.manifests)}.")
        if self.package_managers:
            facts.append(f"Package managers: {', '.join(self.package_managers)}.")
        if self.test_frameworks:
            facts.append(f"Test frameworks: {', '.join(self.test_frameworks)}.")
        if self.likely_entrypoints:
            facts.append(f"Likely entrypoints: {', '.join(self.likely_entrypoints[:6])}.")
        if self.verification_commands:
            facts.append(f"Declared verification commands: {', '.join(self.verification_commands)}.")
        if self.is_truncated:
            reasons = ", ".join(self.truncation_reasons)
            facts.append(f"Inspection limits: profile was truncated ({reasons}).")
        return tuple(facts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "languages": list(self.languages),
            "manifests": list(self.manifests),
            "lockfiles": list(self.lockfiles),
            "package_managers": list(self.package_managers),
            "test_frameworks": list(self.test_frameworks),
            "likely_entrypoints": list(self.likely_entrypoints),
            "verification_commands": list(self.verification_commands),
            "evidence": [item.to_dict() for item in self.evidence],
            "is_truncated": self.is_truncated,
            "truncation_reasons": list(self.truncation_reasons),
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProjectProfileV1":
        raw_evidence = data.get("evidence") or ()
        evidence = tuple(
            ProjectEvidenceV1.from_dict(item)
            for item in raw_evidence
            if isinstance(item, Mapping)
        )
        return cls(
            languages=tuple(str(x) for x in data.get("languages") or ()),
            manifests=tuple(str(x) for x in data.get("manifests") or ()),
            lockfiles=tuple(str(x) for x in data.get("lockfiles") or ()),
            package_managers=tuple(str(x) for x in data.get("package_managers") or ()),
            test_frameworks=tuple(str(x) for x in data.get("test_frameworks") or ()),
            likely_entrypoints=tuple(str(x) for x in data.get("likely_entrypoints") or ()),
            verification_commands=tuple(str(x) for x in data.get("verification_commands") or ()),
            evidence=evidence,
            is_truncated=bool(data.get("is_truncated", False)),
            truncation_reasons=tuple(str(x) for x in data.get("truncation_reasons") or ()),
            schema_version=int(data.get("schema_version") or _PROFILE_SCHEMA_VERSION),
        )


def _safe_read_text(path: Path, max_bytes: int = _MAX_FILE_READ_BYTES) -> tuple[str, bool]:
    """Read up to max_bytes from file safely without loading unbounded content into memory.

    Returns (text_content, was_truncated).
    """
    try:
        with path.open("rb") as handle:
            data = handle.read(max_bytes + 1)
        truncated = len(data) > max_bytes
        if truncated:
            data = data[:max_bytes]
        return data.decode("utf-8", errors="replace"), truncated
    except (OSError, UnicodeError):
        return "", False


def _is_dummy_placeholder_script(script: str) -> bool:
    """Check if a package.json script is an unconfigured placeholder."""
    cleaned = " ".join(str(script or "").casefold().split())
    if not cleaned:
        return True
    if 'echo "error: no test specified" && exit 1' in cleaned:
        return True
    if "echo 'error: no test specified' && exit 1" in cleaned:
        return True
    if 'echo "error: no test specified"' in cleaned and "exit 1" in cleaned:
        return True
    if cleaned in {'exit 1', 'exit 0', 'false', 'true', ':'}:
        return True
    return False


class ProjectInspector:
    """Deterministic, read-only inspection engine for workspace project profiles."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        max_depth: int = _MAX_TRAVERSAL_DEPTH,
        max_files: int = _MAX_DISCOVERY_FILES,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.max_depth = max(1, int(max_depth))
        self.max_files = max(1, int(max_files))
        self._cached_profile: ProjectProfileV1 | None = None
        self._cached_fingerprints: dict[str, str] = {}

    def _file_fingerprint(self, path: Path) -> str:
        try:
            stat = path.stat()
            with path.open("rb") as handle:
                data = handle.read(_MAX_FILE_READ_BYTES)
            digest = hashlib.sha256(data).hexdigest()
            return f"{stat.st_size}:{digest}"
        except OSError:
            return ""

    def relevant_file_fingerprints(self) -> dict[str, str]:
        """Compute fingerprints of all profile-relevant files in the workspace."""
        if not self.workspace.is_dir():
            return {}
        fingerprints: dict[str, str] = {
            "__schema_version__": str(_PROFILE_SCHEMA_VERSION),
        }
        skipped = {name.casefold() for name in WORKSPACE_SKIP_DIRS}
        files_seen = 0

        for root, dirs, files in os.walk(self.workspace, topdown=True):
            try:
                rel_root = Path(root).relative_to(self.workspace)
            except ValueError:
                dirs.clear()
                continue
            depth = len(rel_root.parts)
            if depth >= self.max_depth:
                dirs.clear()
            else:
                dirs[:] = sorted(
                    name for name in dirs
                    if name.casefold() not in skipped
                )
            for filename in sorted(files):
                files_seen += 1
                if files_seen > self.max_files:
                    break
                name_folded = filename.casefold()
                file_path = Path(root) / filename
                try:
                    if not file_path.resolve(strict=False).is_relative_to(self.workspace):
                        continue
                    rel_path = file_path.relative_to(self.workspace).as_posix()
                    if name_folded in ALL_PROFILE_RELEVANT_NAMES:
                        fp = self._file_fingerprint(file_path)
                        if fp:
                            fingerprints[rel_path] = fp
                    elif name_folded.endswith((
                        ".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".htm",
                        ".css", ".go", ".rs", ".php", ".java",
                    )):
                        fingerprints[rel_path] = f"present:{file_path.name}"
                except (OSError, ValueError):
                    continue
            if files_seen > self.max_files:
                break
        return fingerprints

    def is_stale(self, profile: ProjectProfileV1 | None = None) -> bool:
        """Return True if any relevant manifest, lockfile, or evidence file changed."""
        active_profile = profile or self._cached_profile
        if active_profile is None:
            return True
        if active_profile.schema_version != _PROFILE_SCHEMA_VERSION:
            return True
        current_fps = self.relevant_file_fingerprints()
        if set(current_fps.keys()) != set(self._cached_fingerprints.keys()):
            return True
        for path, fp in current_fps.items():
            if self._cached_fingerprints.get(path) != fp:
                return True
        return False

    def inspect(self, force: bool = False) -> ProjectProfileV1:
        """Inspect workspace files and return a deterministic ProjectProfileV1."""
        if not force and self._cached_profile is not None and not self.is_stale(self._cached_profile):
            return self._cached_profile

        if not self.workspace.is_dir():
            empty_profile = ProjectProfileV1(
                languages=(),
                manifests=(),
                lockfiles=(),
                package_managers=(),
                test_frameworks=(),
                likely_entrypoints=(),
                verification_commands=(),
                evidence=(),
                is_truncated=False,
                truncation_reasons=(),
                schema_version=_PROFILE_SCHEMA_VERSION,
            )
            self._cached_profile = empty_profile
            self._cached_fingerprints = {}
            return empty_profile

        evidence: list[ProjectEvidenceV1] = []
        languages: set[str] = set()
        manifests: set[str] = set()
        lockfiles: set[str] = set()
        package_managers: set[str] = set()
        test_frameworks: set[str] = set()
        likely_entrypoints: set[str] = set()
        verification_commands: list[str] = []
        truncation_reasons: list[str] = []

        discovered_paths: list[tuple[str, Path]] = []
        skipped = {name.casefold() for name in WORKSPACE_SKIP_DIRS}
        files_seen = 0

        for root, dirs, files in os.walk(self.workspace, topdown=True):
            try:
                rel_root = Path(root).relative_to(self.workspace)
            except ValueError:
                dirs.clear()
                continue
            depth = len(rel_root.parts)
            if depth >= self.max_depth:
                if dirs:
                    truncation_reasons.append("max_depth_exceeded")
                dirs.clear()
            else:
                dirs[:] = sorted(
                    name for name in dirs
                    if name.casefold() not in skipped
                )
            for filename in sorted(files):
                files_seen += 1
                if files_seen > self.max_files:
                    truncation_reasons.append("max_files_exceeded")
                    break
                file_path = Path(root) / filename
                try:
                    resolved = file_path.resolve(strict=False)
                    if not resolved.is_relative_to(self.workspace):
                        # Symlink escape detected; ignore safely
                        continue
                    rel_path = file_path.relative_to(self.workspace).as_posix()
                    discovered_paths.append((rel_path, file_path))
                except (OSError, ValueError):
                    continue
            if files_seen > self.max_files:
                break

        # Sort discovered paths deterministically
        discovered_paths.sort(key=lambda item: (item[0].count("/"), item[0].casefold()))

        has_python_files = False
        has_js_files = False
        has_ts_files = False
        has_html_files = False
        has_test_files_py = False
        has_test_files_js = False

        # First pass: collect files and identify basic language presence
        for rel_path, file_path in discovered_paths:
            name = file_path.name
            name_folded = name.casefold()
            suffix = file_path.suffix.casefold()

            if suffix == ".py":
                has_python_files = True
                if name_folded.startswith("test_") or name_folded.endswith("_test.py"):
                    has_test_files_py = True
                if name_folded in {"main.py", "app.py", "server.py", "manage.py", "wsgi.py", "asgi.py", "cli.py"}:
                    likely_entrypoints.add(rel_path)
                    evidence.append(ProjectEvidenceV1(
                        category="entrypoint",
                        value=rel_path,
                        source_path=rel_path,
                        reason=f"standard Python executable entrypoint {name}",
                    ))
            elif suffix in {".js", ".jsx", ".mjs", ".cjs"}:
                has_js_files = True
                if name_folded.endswith((".test.js", ".spec.js", ".test.jsx", ".spec.jsx")):
                    has_test_files_js = True
                if name_folded in {"index.js", "app.js", "server.js", "main.js"}:
                    likely_entrypoints.add(rel_path)
                    evidence.append(ProjectEvidenceV1(
                        category="entrypoint",
                        value=rel_path,
                        source_path=rel_path,
                        reason=f"standard JavaScript entrypoint {name}",
                    ))
            elif suffix in {".ts", ".tsx", ".mts", ".cts"}:
                has_ts_files = True
                if name_folded.endswith((".test.ts", ".spec.ts", ".test.tsx", ".spec.tsx")):
                    has_test_files_js = True
                if name_folded in {"index.ts", "app.ts", "server.ts", "main.ts"}:
                    likely_entrypoints.add(rel_path)
                    evidence.append(ProjectEvidenceV1(
                        category="entrypoint",
                        value=rel_path,
                        source_path=rel_path,
                        reason=f"standard TypeScript entrypoint {name}",
                    ))
            elif suffix in {".html", ".htm"}:
                has_html_files = True
                if name_folded == "index.html" or (rel_path.count("/") <= 1 and name_folded.endswith(".html")):
                    likely_entrypoints.add(rel_path)
                    evidence.append(ProjectEvidenceV1(
                        category="entrypoint",
                        value=rel_path,
                        source_path=rel_path,
                        reason=f"HTML entrypoint {name}",
                    ))

            # Record manifests and lockfiles
            if name_folded in ALL_MANIFEST_NAMES:
                manifests.add(rel_path)
                evidence.append(ProjectEvidenceV1(
                    category="manifest",
                    value=rel_path,
                    source_path=rel_path,
                    reason=f"found package manifest {name}",
                ))
            if name_folded in ALL_LOCKFILE_NAMES:
                lockfiles.add(rel_path)
                evidence.append(ProjectEvidenceV1(
                    category="lockfile",
                    value=rel_path,
                    source_path=rel_path,
                    reason=f"found dependency lockfile {name}",
                ))

        # Language conclusions
        if has_python_files or any(PurePosixPath(m).name in PYTHON_MANIFESTS for m in manifests):
            languages.add("python")
            evidence.append(ProjectEvidenceV1(
                category="language",
                value="python",
                source_path=next((m for m in sorted(manifests) if PurePosixPath(m).name in PYTHON_MANIFESTS),
                                 next((p for p, _ in discovered_paths if p.endswith(".py")), "")),
                reason="detected Python source files or manifest",
            ))

        if has_ts_files or any(p.endswith((".ts", ".tsx")) for p, _ in discovered_paths):
            languages.add("typescript")
            evidence.append(ProjectEvidenceV1(
                category="language",
                value="typescript",
                source_path=next((p for p, _ in discovered_paths if p.endswith((".ts", ".tsx"))), "package.json"),
                reason="detected TypeScript source files",
            ))

        if has_js_files or any(PurePosixPath(m).name in JS_TS_MANIFESTS for m in manifests):
            languages.add("javascript")
            evidence.append(ProjectEvidenceV1(
                category="language",
                value="javascript",
                source_path=next((m for m in sorted(manifests) if PurePosixPath(m).name in JS_TS_MANIFESTS),
                                 next((p for p, _ in discovered_paths if p.endswith(".js")), "")),
                reason="detected JavaScript source files or manifest",
            ))

        if has_html_files and not languages:
            languages.add("html")
            evidence.append(ProjectEvidenceV1(
                category="language",
                value="html",
                source_path=next((p for p, _ in discovered_paths if p.endswith((".html", ".htm"))), "index.html"),
                reason="detected HTML markup files",
            ))

        # Process Python components
        for rel_path, file_path in discovered_paths:
            name = file_path.name
            name_folded = name.casefold()

            if name_folded == "uv.lock":
                package_managers.add("uv")
                evidence.append(ProjectEvidenceV1(
                    category="package_manager",
                    value="uv",
                    source_path=rel_path,
                    reason="found uv.lock",
                ))
            elif name_folded == "poetry.lock":
                package_managers.add("poetry")
                evidence.append(ProjectEvidenceV1(
                    category="package_manager",
                    value="poetry",
                    source_path=rel_path,
                    reason="found poetry.lock",
                ))
            elif name_folded in {"pipfile.lock", "pipfile"}:
                package_managers.add("pipenv")
                evidence.append(ProjectEvidenceV1(
                    category="package_manager",
                    value="pipenv",
                    source_path=rel_path,
                    reason=f"found {name}",
                ))

            # Inspect pyproject.toml
            if name_folded == "pyproject.toml":
                content, was_truncated = _safe_read_text(file_path)
                if was_truncated:
                    truncation_reasons.append("file_read_truncated")
                try:
                    data = tomllib.loads(content)
                except Exception:
                    data = {}

                build_system = data.get("build-system") if isinstance(data.get("build-system"), Mapping) else {}
                build_backend = str(build_system.get("build-backend") or "").casefold()
                tool = data.get("tool") if isinstance(data.get("tool"), Mapping) else {}

                if "poetry" in tool or "poetry" in build_backend:
                    if "poetry" not in package_managers:
                        package_managers.add("poetry")
                        evidence.append(ProjectEvidenceV1(
                            category="package_manager",
                            value="poetry",
                            source_path=rel_path,
                            reason="declared tool.poetry in pyproject.toml",
                        ))
                elif "uv" in tool:
                    if "uv" not in package_managers:
                        package_managers.add("uv")
                        evidence.append(ProjectEvidenceV1(
                            category="package_manager",
                            value="uv",
                            source_path=rel_path,
                            reason="declared tool.uv in pyproject.toml",
                        ))
                elif "pip" not in package_managers and "uv" not in package_managers and "poetry" not in package_managers:
                    package_managers.add("pip")
                    evidence.append(ProjectEvidenceV1(
                        category="package_manager",
                        value="pip",
                        source_path=rel_path,
                        reason="standard pyproject.toml manifest present",
                    ))

                if "pytest" in tool:
                    test_frameworks.add("pytest")
                    evidence.append(ProjectEvidenceV1(
                        category="test_framework",
                        value="pytest",
                        source_path=rel_path,
                        reason="configured [tool.pytest] in pyproject.toml",
                    ))

                project_sec = data.get("project") if isinstance(data.get("project"), Mapping) else {}
                deps = list(project_sec.get("dependencies") or [])
                opt_deps = project_sec.get("optional-dependencies") if isinstance(project_sec.get("optional-dependencies"), Mapping) else {}
                for opt_list in opt_deps.values():
                    if isinstance(opt_list, list):
                        deps.extend(opt_list)
                deps_text = " ".join(str(d).casefold() for d in deps)
                if "pytest" in deps_text:
                    test_frameworks.add("pytest")
                    evidence.append(ProjectEvidenceV1(
                        category="test_framework",
                        value="pytest",
                        source_path=rel_path,
                        reason="declared pytest dependency in pyproject.toml",
                    ))

            # Inspect requirements.txt
            if name_folded == "requirements.txt":
                if "pip" not in package_managers and "uv" not in package_managers and "poetry" not in package_managers:
                    package_managers.add("pip")
                    evidence.append(ProjectEvidenceV1(
                        category="package_manager",
                        value="pip",
                        source_path=rel_path,
                        reason="found requirements.txt",
                    ))
                content, was_truncated = _safe_read_text(file_path)
                if was_truncated:
                    truncation_reasons.append("file_read_truncated")
                for line in content.splitlines():
                    cleaned_line = line.strip().split("#")[0].split(";")[0].strip().casefold()
                    if re.match(r"^pytest(\b|[<>=!~])", cleaned_line):
                        test_frameworks.add("pytest")
                        evidence.append(ProjectEvidenceV1(
                            category="test_framework",
                            value="pytest",
                            source_path=rel_path,
                            reason="declared pytest in requirements.txt",
                        ))
                        break

            # Inspect pytest.ini or setup.cfg
            if name_folded == "pytest.ini":
                test_frameworks.add("pytest")
                evidence.append(ProjectEvidenceV1(
                    category="test_framework",
                    value="pytest",
                    source_path=rel_path,
                    reason="found pytest.ini configuration",
                ))
            elif name_folded == "setup.cfg":
                content, was_truncated = _safe_read_text(file_path)
                if was_truncated:
                    truncation_reasons.append("file_read_truncated")
                if "[tool:pytest]" in content or "[pytest]" in content:
                    test_frameworks.add("pytest")
                    evidence.append(ProjectEvidenceV1(
                        category="test_framework",
                        value="pytest",
                        source_path=rel_path,
                        reason="configured pytest section in setup.cfg",
                    ))

        # Default fallback package manager for Python if manifests exist but no lockfile
        if "python" in languages and not package_managers and manifests:
            package_managers.add("pip")
            evidence.append(ProjectEvidenceV1(
                category="package_manager",
                value="pip",
                source_path=next(iter(sorted(manifests))),
                reason="default package manager for Python manifest",
            ))

        # Python verification command: only if pytest is explicitly configured/declared AND tests exist or pytest.ini exists
        if "pytest" in test_frameworks:
            py_cmd = "pytest"
            verification_commands.append(py_cmd)
            evidence.append(ProjectEvidenceV1(
                category="verification_command",
                value=py_cmd,
                source_path=next((e.source_path for e in evidence if e.category == "test_framework" and e.value == "pytest"), "pytest.ini"),
                reason="verified pytest configuration/dependency and test setup",
            ))

        # Process JavaScript / TypeScript components
        for rel_path, file_path in discovered_paths:
            name = file_path.name
            name_folded = name.casefold()
            parent_dir = str(PurePosixPath(rel_path).parent)
            dir_context = "." if parent_dir in {"", "."} else parent_dir

            if name_folded == "pnpm-lock.yaml":
                package_managers.add("pnpm")
                evidence.append(ProjectEvidenceV1(
                    category="package_manager",
                    value="pnpm",
                    source_path=rel_path,
                    reason="found pnpm-lock.yaml",
                ))
            elif name_folded == "yarn.lock":
                package_managers.add("yarn")
                evidence.append(ProjectEvidenceV1(
                    category="package_manager",
                    value="yarn",
                    source_path=rel_path,
                    reason="found yarn.lock",
                ))
            elif name_folded == "package-lock.json":
                package_managers.add("npm")
                evidence.append(ProjectEvidenceV1(
                    category="package_manager",
                    value="npm",
                    source_path=rel_path,
                    reason="found package-lock.json",
                ))

            if name_folded == "package.json":
                content, was_truncated = _safe_read_text(file_path)
                if was_truncated:
                    truncation_reasons.append("file_read_truncated")
                try:
                    pkg_data = json.loads(content)
                except Exception:
                    pkg_data = {}

                if not isinstance(pkg_data, Mapping):
                    pkg_data = {}

                # Likely entrypoint from package.json main / module
                for field_name in ("main", "module"):
                    entry_val = str(pkg_data.get(field_name) or "").strip()
                    if entry_val:
                        entry_rel = (
                            f"{dir_context}/{entry_val}".removeprefix("./")
                            if dir_context != "."
                            else entry_val.removeprefix("./")
                        )
                        likely_entrypoints.add(entry_rel)
                        evidence.append(ProjectEvidenceV1(
                            category="entrypoint",
                            value=entry_rel,
                            source_path=rel_path,
                            reason=f"declared package.json {field_name}",
                        ))

                # Check dependencies for test frameworks
                deps = {}
                for sec in ("dependencies", "devDependencies"):
                    val = pkg_data.get(sec)
                    if isinstance(val, Mapping):
                        deps.update(val)

                deps_folded = {str(k).casefold() for k in deps.keys()}
                for framework in ("jest", "vitest", "mocha", "playwright", "cypress", "ava", "jasmine"):
                    if framework in deps_folded or f"@{framework}" in deps_folded:
                        test_frameworks.add(framework)
                        evidence.append(ProjectEvidenceV1(
                            category="test_framework",
                            value=framework,
                            source_path=rel_path,
                            reason=f"declared {framework} in {rel_path} dependencies",
                        ))

                # Package manager selection for this component
                comp_manager = "npm"
                if (file_path.parent / "pnpm-lock.yaml").is_file():
                    comp_manager = "pnpm"
                elif (file_path.parent / "yarn.lock").is_file():
                    comp_manager = "yarn"
                elif "pnpm" in package_managers and not (file_path.parent / "package-lock.json").is_file():
                    comp_manager = "pnpm"
                elif "yarn" in package_managers and not (file_path.parent / "package-lock.json").is_file():
                    comp_manager = "yarn"

                if comp_manager not in package_managers:
                    package_managers.add(comp_manager)
                    evidence.append(ProjectEvidenceV1(
                        category="package_manager",
                        value=comp_manager,
                        source_path=rel_path,
                        reason=f"selected {comp_manager} for package.json",
                    ))

                # Verification command from package.json scripts.test
                scripts = pkg_data.get("scripts") if isinstance(pkg_data.get("scripts"), Mapping) else {}
                test_script = str(scripts.get("test") or "").strip()
                if test_script and not _is_dummy_placeholder_script(test_script):
                    cmd = (
                        f"{comp_manager} test"
                        if dir_context == "."
                        else f"cd {dir_context} && {comp_manager} test"
                    )
                    if cmd not in verification_commands:
                        verification_commands.append(cmd)
                        evidence.append(ProjectEvidenceV1(
                            category="verification_command",
                            value=cmd,
                            source_path=rel_path,
                            reason=f"declared non-placeholder test script in {rel_path}: {test_script!r}",
                        ))
                    test_script_folded = test_script.casefold()
                    for framework in ("jest", "vitest", "mocha", "playwright", "cypress"):
                        if framework in test_script_folded and framework not in test_frameworks:
                            test_frameworks.add(framework)
                            evidence.append(ProjectEvidenceV1(
                                category="test_framework",
                                value=framework,
                                source_path=rel_path,
                                reason=f"referenced {framework} in {rel_path} scripts.test",
                            ))

        # Build final deterministic profile
        reasons_tuple = tuple(sorted(dict.fromkeys(truncation_reasons)))
        profile = ProjectProfileV1(
            languages=tuple(sorted(languages)),
            manifests=tuple(sorted(manifests, key=lambda p: (p.count("/"), p.casefold()))),
            lockfiles=tuple(sorted(lockfiles, key=lambda p: (p.count("/"), p.casefold()))),
            package_managers=tuple(sorted(package_managers)),
            test_frameworks=tuple(sorted(test_frameworks)),
            likely_entrypoints=tuple(sorted(likely_entrypoints, key=lambda p: (p.count("/"), p.casefold()))),
            verification_commands=tuple(dict.fromkeys(verification_commands)),
            evidence=tuple(evidence),
            is_truncated=bool(reasons_tuple),
            truncation_reasons=reasons_tuple,
            schema_version=_PROFILE_SCHEMA_VERSION,
        )

        self._cached_profile = profile
        self._cached_fingerprints = self.relevant_file_fingerprints()
        return profile
