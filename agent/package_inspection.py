"""Bounded, environment-correct inspection of installed Python package APIs."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import tempfile
from threading import RLock
from typing import Any, Mapping

from .python_environment import PythonEnvironmentV1, select_project_python_environment
from .safety import redact_text
from .tools.run_bash import _scrubbed_environment


MAX_METADATA_BYTES = 256_000
MAX_SOURCE_BYTES = 1_000_000
MAX_DOCSTRING_CHARS = 1_500
MAX_SIGNATURE_CHARS = 1_000
MAX_RUNTIME_OUTPUT_BYTES = 100_000
RUNTIME_TIMEOUT_SECONDS = 4
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:[.-][A-Za-z0-9_]+)*$")
_SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")


def _normalise_distribution(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).casefold()


def _bounded_text(path: Path, limit: int = MAX_METADATA_BYTES) -> tuple[str, bool]:
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    truncated = len(data) > limit
    return data[:limit].decode("utf-8", errors="replace"), truncated


def _bounded_annotations(values: Mapping[str, Any]) -> dict[str, str]:
    return {
        str(key)[:100]: str(value)[:500]
        for key, value in list(values.items())[:32]
    }


@dataclass(frozen=True, slots=True)
class _Distribution:
    name: str
    version: str
    root: Path
    imports: tuple[str, ...]


def _metadata_value(text: str, key: str) -> str:
    prefix = key.casefold() + ":"
    for line in text.splitlines():
        if line.casefold().startswith(prefix):
            return line.split(":", 1)[1].strip()
    return ""


class PackageInspectionService:
    """Static-first package API inspection for one active workspace."""

    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace).resolve(strict=True)
        self._lock = RLock()
        self._cache: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}

    def invalidate(self) -> None:
        with self._lock:
            self._cache.clear()

    @staticmethod
    def _distributions(environment: PythonEnvironmentV1) -> tuple[_Distribution, ...]:
        found: list[_Distribution] = []
        for site in environment.site_packages:
            try:
                entries = sorted(site.iterdir(), key=lambda item: item.name.casefold())[:20_000]
            except OSError:
                continue
            for entry in entries:
                if not entry.is_dir() or not entry.name.casefold().endswith(".dist-info"):
                    continue
                try:
                    entry = entry.resolve(strict=True)
                    if not entry.is_relative_to(site.resolve(strict=True)):
                        continue
                except OSError:
                    continue
                try:
                    metadata, _ = _bounded_text(entry / "METADATA")
                except OSError:
                    continue
                name = _metadata_value(metadata, "Name")
                version = _metadata_value(metadata, "Version")
                if not name:
                    continue
                imports: tuple[str, ...] = ()
                try:
                    top_level, _ = _bounded_text(entry / "top_level.txt", 32_768)
                    imports = tuple(dict.fromkeys(
                        line.strip() for line in top_level.splitlines()
                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", line.strip())
                    ))
                except OSError:
                    pass
                found.append(_Distribution(name, version, entry, imports))
        return tuple(found)

    @staticmethod
    def _resolve_distribution(
        requested: str,
        distributions: tuple[_Distribution, ...],
    ) -> tuple[_Distribution | None, str, bool]:
        normalized = _normalise_distribution(requested)
        by_distribution = [item for item in distributions if _normalise_distribution(item.name) == normalized]
        by_import = [
            item for item in distributions
            if any(name.casefold() == requested.casefold().replace("-", "_") for name in item.imports)
        ]
        matches = list(dict.fromkeys((*by_distribution, *by_import)))
        if not matches:
            return None, requested.replace("-", "_"), False
        ambiguous = len(matches) > 1
        selected = matches[0]
        import_candidates = selected.imports
        requested_import = requested.replace("-", "_")
        if any(item.casefold() == requested_import.casefold() for item in import_candidates):
            import_name = next(item for item in import_candidates if item.casefold() == requested_import.casefold())
        elif len(import_candidates) == 1:
            import_name = import_candidates[0]
        else:
            import_name = requested_import
            ambiguous = ambiguous or len(import_candidates) > 1
        return selected, import_name, ambiguous

    @staticmethod
    def _module_candidates(environment: PythonEnvironmentV1, import_name: str) -> tuple[tuple[Path, str], ...]:
        relative = Path(*import_name.split("."))
        candidates: list[tuple[Path, str]] = []
        for site in environment.site_packages:
            candidates.extend((
                (site / relative / "__init__.pyi", "stub"),
                (site / f"{relative.as_posix()}.pyi", "stub"),
                (site / relative / "__init__.py", "source"),
                (site / f"{relative.as_posix()}.py", "source"),
            ))
        safe: list[tuple[Path, str]] = []
        for path, method in candidates:
            try:
                resolved = path.resolve(strict=True)
                site = next(
                    root for root in environment.site_packages
                    if resolved.is_relative_to(root.resolve(strict=True))
                )
            except (OSError, StopIteration):
                continue
            if site:
                safe.append((resolved, method))
        return tuple(safe)

    @staticmethod
    def _node_signature(node: ast.AST) -> tuple[str | None, dict[str, str]]:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None, {}
        try:
            arguments = ast.unparse(node.args)
            returns = ast.unparse(node.returns) if node.returns is not None else ""
        except (ValueError, TypeError):
            return None, {}
        signature = f"({arguments})" + (f" -> {returns}" if returns else "")
        annotations: dict[str, str] = {}
        all_args = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        if node.args.vararg is not None:
            all_args = (*all_args, node.args.vararg)
        if node.args.kwarg is not None:
            all_args = (*all_args, node.args.kwarg)
        for item in all_args:
            if item.annotation is not None:
                annotations[item.arg] = ast.unparse(item.annotation)
        if node.returns is not None:
            annotations["return"] = ast.unparse(node.returns)
        return signature[:MAX_SIGNATURE_CHARS], annotations

    @staticmethod
    def _find_symbol(tree: ast.Module, symbol: str) -> tuple[ast.AST | None, str]:
        current: ast.AST = tree
        kind = "module"
        for part in symbol.split(".") if symbol else ():
            body = getattr(current, "body", ())
            matches = [node for node in body if getattr(node, "name", None) == part]
            if len(matches) != 1:
                return None, ""
            current = matches[0]
            if isinstance(current, ast.ClassDef):
                kind = "class"
            elif isinstance(current, ast.AsyncFunctionDef):
                kind = "async_method" if kind == "class" else "async_function"
            elif isinstance(current, ast.FunctionDef):
                kind = "method" if kind == "class" else "function"
            else:
                kind = type(current).__name__.removesuffix("Def").casefold()
        return current, kind

    @staticmethod
    def _safe_location(environment: PythonEnvironmentV1, path: Path) -> str:
        if environment.root is None:
            return ""
        try:
            return path.resolve(strict=True).relative_to(environment.root.resolve(strict=True)).as_posix()
        except (OSError, ValueError):
            return ""

    @staticmethod
    def _runtime_inspect(
        environment: PythonEnvironmentV1,
        import_name: str,
        symbol: str,
    ) -> tuple[dict[str, Any], str]:
        if environment.interpreter is None:
            return {}, "selected interpreter is unavailable"
        script = (
            "import importlib,importlib.util,inspect,json,os,sys\n"
            "def _audit(event,args):\n"
            "    if event.startswith(('socket.','subprocess.','os.system','os.remove','os.rename','os.rmdir','os.mkdir')): raise PermissionError('inspection side effect blocked')\n"
            "    if event == 'open' and len(args)>1 and any(c in str(args[1] or '') for c in 'wax+'): raise PermissionError('inspection write blocked')\n"
            "sys.addaudithook(_audit)\n"
            "spec=importlib.util.find_spec(sys.argv[1])\n"
            "origin=os.path.realpath(spec.origin) if spec and spec.origin not in (None,'built-in','frozen') else ''\n"
            "root=os.path.realpath(sys.argv[3])\n"
            "if not origin or os.path.commonpath((origin,root)) != root: raise ImportError('target is outside selected environment')\n"
            "m=importlib.import_module(sys.argv[1])\n"
            "o=m\n"
            "for p in filter(None,sys.argv[2].split('.')): o=getattr(o,p)\n"
            "try: s=str(inspect.signature(o))\n"
            "except (TypeError,ValueError): s=None\n"
            "a=getattr(o,'__annotations__',{})\n"
            "print(json.dumps({'kind':('class' if inspect.isclass(o) else 'function' if inspect.isfunction(o) else 'builtin' if inspect.isbuiltin(o) else type(o).__name__),'signature':s,'annotations':{str(k):repr(v) for k,v in a.items()} if isinstance(a,dict) else {},'docstring':inspect.getdoc(o) or ''}))\n"
        )
        environment_values = _scrubbed_environment()
        environment_values["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            with tempfile.TemporaryDirectory(prefix="ga3bad-inspect-package-") as directory:
                completed = subprocess.run(
                    [
                        str(environment.interpreter), "-I", "-c", script,
                        import_name, symbol, str(environment.root or ""),
                    ],
                    cwd=directory,
                    env=environment_values,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=RUNTIME_TIMEOUT_SECONDS,
                    check=False,
                )
        except subprocess.TimeoutExpired:
            return {}, "runtime inspection timed out"
        except OSError as exc:
            return {}, f"runtime inspection could not start: {type(exc).__name__}"
        stdout = completed.stdout[:MAX_RUNTIME_OUTPUT_BYTES].decode("utf-8", errors="replace")
        if completed.returncode != 0:
            return {}, "runtime inspection failed"
        try:
            payload = json.loads(stdout)
        except (TypeError, json.JSONDecodeError):
            return {}, "runtime inspection returned invalid JSON"
        return (dict(payload) if isinstance(payload, Mapping) else {}), ""

    def inspect(self, package: str, symbol: str = "") -> dict[str, Any]:
        requested = str(package).strip()
        query = str(symbol or "").strip()
        if not _NAME_RE.fullmatch(requested):
            raise ValueError("package must be a distribution or import name, not a filesystem path")
        if query and not _SYMBOL_RE.fullmatch(query):
            raise ValueError("symbol must be a qualified Python identifier")
        environment = select_project_python_environment(self.workspace)
        base = {
            "requested_package": requested,
            "resolved_distribution": None,
            "resolved_import_name": None,
            "installed": False,
            "installed_version": None,
            "selected_environment": environment.display_name,
            "selected_interpreter": environment.interpreter_display,
            "environment_fingerprint": environment.fingerprint or None,
            "queried_symbol": query or None,
            "symbol_found": False,
            "symbol_kind": None,
            "signature": None,
            "annotations": {},
            "docstring": None,
            "location": None,
            "inspection_method": "environment-selection",
            "ambiguous": environment.ambiguous,
            "truncated": False,
            "cache_hit": False,
            "reason": environment.reason or None,
        }
        if not environment.available:
            return base
        distributions = self._distributions(environment)
        distribution, import_name, ambiguous = self._resolve_distribution(requested, distributions)
        if distribution is None:
            return {**base, "resolved_import_name": import_name, "inspection_method": "distribution-metadata", "reason": "package is not installed in the selected environment"}
        cache_key = (
            environment.fingerprint,
            _normalise_distribution(distribution.name),
            distribution.version,
            requested.casefold(),
            query,
        )
        with self._lock:
            cached = self._cache.get(cache_key)
        if cached is not None:
            return {**cached, "cache_hit": True}
        result = {
            **base,
            "resolved_distribution": distribution.name,
            "resolved_import_name": import_name,
            "installed": True,
            "installed_version": distribution.version or None,
            "ambiguous": ambiguous,
            "inspection_method": "distribution-metadata",
            "reason": None,
        }
        if not query:
            with self._lock:
                self._cache[cache_key] = result
            return result
        candidates = self._module_candidates(environment, import_name)
        for path, method in candidates:
            try:
                source, source_truncated = _bounded_text(path, MAX_SOURCE_BYTES)
                tree = ast.parse(source, filename=path.name)
            except (OSError, SyntaxError, UnicodeError):
                continue
            node, kind = self._find_symbol(tree, query)
            if node is None:
                continue
            signature, annotations = self._node_signature(node)
            raw_docstring = ast.get_docstring(node, clean=True) or ""
            docstring = redact_text(raw_docstring, MAX_DOCSTRING_CHARS)
            doc_truncated = len(raw_docstring) > MAX_DOCSTRING_CHARS
            result.update({
                "symbol_found": True,
                "symbol_kind": kind,
                "signature": signature,
                "annotations": _bounded_annotations(annotations),
                "docstring": docstring[:MAX_DOCSTRING_CHARS] or None,
                "location": self._safe_location(environment, path) or None,
                "inspection_method": method,
                "truncated": source_truncated or doc_truncated,
            })
            break
        if not result["symbol_found"]:
            runtime, error = self._runtime_inspect(environment, import_name, query)
            if runtime:
                doc = redact_text(runtime.get("docstring") or "", MAX_DOCSTRING_CHARS)
                result.update({
                    "symbol_found": True,
                    "symbol_kind": runtime.get("kind") or None,
                    "signature": str(runtime.get("signature") or "")[:MAX_SIGNATURE_CHARS] or None,
                    "annotations": _bounded_annotations(dict(runtime.get("annotations") or {})),
                    "docstring": doc or None,
                    "inspection_method": "runtime-subprocess",
                    "truncated": len(str(runtime.get("docstring") or "")) > MAX_DOCSTRING_CHARS,
                })
            else:
                result["reason"] = error or "symbol was not found"
                result["inspection_method"] = "runtime-subprocess"
        with self._lock:
            self._cache[cache_key] = result
        return result


__all__ = ["PackageInspectionService"]
