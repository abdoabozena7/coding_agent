"""Deterministic selection and fingerprinting of project-local Python environments."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
from typing import Iterable

from .project_profile import WORKSPACE_SKIP_DIRS


@dataclass(frozen=True, slots=True)
class PythonEnvironmentV1:
    workspace: Path
    root: Path | None
    interpreter: Path | None
    kind: str
    fingerprint: str
    site_packages: tuple[Path, ...] = ()
    ambiguous: bool = False
    reason: str = ""

    @property
    def available(self) -> bool:
        return self.interpreter is not None and self.interpreter.is_file()

    @property
    def display_name(self) -> str:
        if self.root is None:
            return "unavailable"
        try:
            relative = self.root.relative_to(self.workspace).as_posix()
        except ValueError:
            return self.kind
        return relative or "."

    @property
    def interpreter_display(self) -> str:
        if self.interpreter is None:
            return "unavailable"
        try:
            return self.interpreter.relative_to(self.workspace).as_posix()
        except ValueError:
            return self.kind


def _interpreter(root: Path) -> Path:
    return root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _site_packages(root: Path) -> tuple[Path, ...]:
    candidates = [root / "Lib" / "site-packages"]
    candidates.extend(sorted((root / "lib").glob("python*/site-packages")))
    resolved_root = root.resolve(strict=False)
    resolved: list[Path] = []
    for path in candidates:
        if not path.is_dir():
            continue
        candidate = path.resolve(strict=False)
        if candidate.is_relative_to(resolved_root):
            resolved.append(candidate)
    return tuple(resolved)


def _fingerprint(interpreter: Path, root: Path, site_packages: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in (interpreter, root / "pyvenv.cfg"):
        digest.update(str(path.resolve(strict=False)).encode("utf-8", errors="replace"))
        try:
            info = path.stat()
            digest.update(f":{info.st_size}:{info.st_mtime_ns}".encode())
            if path.name == "pyvenv.cfg":
                digest.update(path.read_bytes()[:32_768])
        except OSError:
            digest.update(b":missing")
    # Dependency installation changes dist-info entries.  Hash a bounded,
    # deterministic inventory so cache invalidation does not depend only on
    # the interpreter executable timestamp.
    entries: list[tuple[str, int, int]] = []
    for site in site_packages:
        try:
            children = sorted(site.iterdir(), key=lambda item: item.name.casefold())[:20_000]
        except OSError:
            continue
        for child in children:
            if not child.name.casefold().endswith((".dist-info", ".egg-info", ".pth")):
                continue
            try:
                info = child.stat()
                entries.append((child.name, int(info.st_size), int(info.st_mtime_ns)))
            except OSError:
                entries.append((child.name, -1, -1))
    for entry in entries:
        digest.update(repr(entry).encode("utf-8", errors="replace"))
    return digest.hexdigest()


def _environment_roots(workspace: Path, *, max_depth: int = 3) -> tuple[Path, ...]:
    roots = [
        candidate.resolve(strict=False)
        for name in (".venv", "venv")
        if (candidate := workspace / name).is_dir() and _interpreter(candidate).is_file()
    ]
    if roots:
        return tuple(roots)
    visited = 0
    for current, dirs, _files in os.walk(workspace):
        visited += 1
        if visited > 10_000:
            break
        current_path = Path(current)
        try:
            relative = current_path.relative_to(workspace)
        except ValueError:
            dirs[:] = []
            continue
        depth = len(relative.parts)
        dirs[:] = sorted(
            name for name in dirs
            if name.casefold() not in WORKSPACE_SKIP_DIRS - {".venv", "venv"}
            and depth < max_depth
        )
        for name in tuple(dirs):
            if name.casefold() not in {".venv", "venv"}:
                continue
            root = (current_path / name).resolve(strict=False)
            if _interpreter(root).is_file():
                roots.append(root)
            dirs.remove(name)
    return tuple(dict.fromkeys(roots))


def select_project_python_environment(workspace: str | Path) -> PythonEnvironmentV1:
    root = Path(workspace).resolve(strict=True)
    candidates = _environment_roots(root)
    root_candidates = tuple(
        item for item in candidates if item.parent == root and item.name.casefold() in {".venv", "venv"}
    )
    selected: Path | None
    if len(root_candidates) == 1:
        selected = root_candidates[0]
    elif len(root_candidates) > 1:
        selected = next((item for item in root_candidates if item.name.casefold() == ".venv"), None)
    elif len(candidates) == 1:
        selected = candidates[0]
    elif len(candidates) > 1:
        return PythonEnvironmentV1(
            root, None, None, "project-venv", "", ambiguous=True,
            reason="multiple project-local Python environments were detected",
        )
    else:
        active = Path(sys.executable).resolve(strict=False)
        if active.is_relative_to(root):
            selected = Path(sys.prefix).resolve(strict=False)
        else:
            return PythonEnvironmentV1(
                root, None, None, "project-venv", "",
                reason="no project-local Python interpreter was detected",
            )
    interpreter = _interpreter(selected)
    if not interpreter.is_file() and Path(sys.executable).resolve(strict=False).is_relative_to(selected):
        interpreter = Path(sys.executable).resolve(strict=False)
    sites = _site_packages(selected)
    return PythonEnvironmentV1(
        root, selected, interpreter, "project-venv",
        _fingerprint(interpreter, selected, sites), sites,
    )


__all__ = ["PythonEnvironmentV1", "select_project_python_environment"]
