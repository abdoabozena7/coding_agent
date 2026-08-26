"""Reusable full-screen terminal UX primitives.

The module deliberately keeps navigation and rendering logic independent from
``prompt_toolkit``.  Callers can therefore snapshot the UI and exercise every
choice transition without owning a real terminal.  ``prompt_toolkit`` is an
optional enhancement: importing this module remains safe in minimal or
redirected environments.
"""

from __future__ import annotations

import os
import asyncio
import re
import sys
import textwrap
import time
from dataclasses import dataclass
from threading import Event, Thread
from typing import Any, Callable, Iterable, Mapping, Sequence, TextIO

from .ui_state import (
    ActivityStage,
    AttentionKind,
    ExperienceMode,
    WorkspaceSnapshot,
    WorkspaceUIStore,
)
from .tui_commands import CommandSpec, command_availability, matching_commands
from .plan_document import PlanDocumentError, parse_plan_document

try:  # Optional at import time; line-mode callers must keep working without it.
    from prompt_toolkit.application import Application, get_app
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import DynamicContainer, HSplit, Layout, VSplit, Window
    from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
    from prompt_toolkit.layout.dimension import Dimension
    from prompt_toolkit.layout.processors import ConditionalProcessor, PasswordProcessor
    from prompt_toolkit.mouse_events import MouseEventType
    from prompt_toolkit.data_structures import Point
    from prompt_toolkit.output.defaults import create_output
    from prompt_toolkit.styles import Style

    PROMPT_TOOLKIT_AVAILABLE = True
except ImportError:  # pragma: no cover - covered through the public fallback API.
    Application = get_app = Buffer = FormattedText = Condition = KeyBindings = None  # type: ignore[assignment]
    DynamicContainer = HSplit = Layout = VSplit = Window = None  # type: ignore[assignment]
    BufferControl = FormattedTextControl = Dimension = ConditionalProcessor = PasswordProcessor = MouseEventType = Point = Style = create_output = None  # type: ignore[assignment]
    PROMPT_TOOLKIT_AVAILABLE = False


_FALSE_ENV_VALUES = {"", "0", "false", "no", "off"}
_EXIT_SELECTION = object()
_UNUSABLE_OUTPUT = object()
NINE_DOT_STATES = (
    "discover",
    "search",
    "sync",
    "plan",
    "run",
    "review",
    "success",
    "warning",
    "error",
    "idle",
)
_NINE_DOT_TOPOLOGY = (0, 1, 2, 7, 8, 3, 6, 5, 4)
_ACCESS_COMMAND_CHOICES: tuple[CommandSpec, ...] = (
    CommandSpec(
        "/access normal",
        "ask before dependency, process, browser, and risky actions",
        "Session",
        live_safe=True,
    ),
    CommandSpec(
        "/access full",
        "continue the accepted task without further questions",
        "Session",
        live_safe=True,
    ),
)


def _env_enabled(name: str) -> bool:
    value = os.environ.get(name)
    return value is not None and value.strip().lower() not in _FALSE_ENV_VALUES


def _is_prompt_toolkit_executor_shutdown(context: Mapping[str, Any]) -> bool:
    """Identify the benign Windows input callback race during loop teardown.

    ``prompt_toolkit``'s Win32 input watcher can schedule its ``ready``
    callback after the asyncio default executor has begun shutting down.  The
    callback then raises ``RuntimeError('Executor shutdown has been called')``
    even though the application is already exiting normally.  Keep the
    suppression deliberately narrow: only that exact exception from a
    prompt-toolkit/Win32 callback is ignored; all other loop errors still use
    the normal exception handler.
    """

    exception = context.get("exception")
    if not isinstance(exception, RuntimeError):
        return False
    if str(exception) != "Executor shutdown has been called":
        return False
    callback_context = " ".join(
        str(context.get(key, "")) for key in ("message", "handle", "source_traceback")
    ).casefold()
    return "prompt_toolkit" in callback_context or "win32" in callback_context


def _install_prompt_toolkit_shutdown_handler() -> None:
    """Keep a narrow shutdown-race handler active until the event loop closes."""

    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()

    def handle_exception(
        active_loop: asyncio.AbstractEventLoop,
        context: dict[str, Any],
    ) -> None:
        if _is_prompt_toolkit_executor_shutdown(context):
            return
        if previous is not None:
            previous(active_loop, context)
        else:
            active_loop.default_exception_handler(context)

    loop.set_exception_handler(handle_exception)


def _isatty(stream: Any) -> bool:
    """Best-effort TTY detection, including common stream wrappers."""

    current = stream
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        method = getattr(current, "isatty", None)
        if callable(method):
            try:
                return bool(method())
            except (AttributeError, OSError, ValueError):
                return False
        current = getattr(current, "wrapped", None) or getattr(current, "stream", None)
    return False


def rich_terminal_available(
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
) -> bool:
    """Return whether a full-screen interactive application is appropriate.

    Explicit plain-UI settings and redirected streams always win.  Requiring
    the built-in ``input`` avoids unexpectedly taking over tests or embedders
    which supplied their own input callback.
    """

    if not PROMPT_TOOLKIT_AVAILABLE or input_func is not input:
        return False
    if _env_enabled("GA3BAD_PLAIN_UI") or os.environ.get("TERM", "").lower() == "dumb":
        return False
    if not (_isatty(sys.stdin) and _isatty(output)):
        return False
    if output is not sys.stdout and _prompt_output(output, None) is _UNUSABLE_OUTPUT:
        return False
    return True


class UserExitRequested(Exception):
    """Raised when Ctrl+Q requests leaving the whole interactive session."""


def terminal_supports_unicode(output: TextIO = sys.stdout) -> bool:
    """Conservatively determine whether fixed-width Unicode UI marks are safe."""

    encoding = str(getattr(output, "encoding", "") or "").lower()
    if not encoding:
        return os.name != "nt"
    try:
        # Test the complete fixed-width glyph vocabulary, not merely whether the
        # codec has a non-ASCII name.  Windows code pages such as cp1256 report
        # a valid encoding but cannot represent the selector or nine-dot marks.
        "›↑↓●∙·─✓×◇".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


@dataclass(frozen=True, slots=True)
class ChoiceItem:
    """One keyboard-selectable item.

    ``value`` is optional integration data.  Selectors return the full item so
    callers can use either its stable ``key`` or ``value`` without another
    lookup.
    """

    key: str
    label: str
    description: str = ""
    meta: str = ""
    value: Any = None
    disabled: bool = False
    disabled_reason: str = ""
    group: str = ""

    @property
    def resolved_value(self) -> Any:
        return self.key if self.value is None else self.value

    @property
    def search_text(self) -> str:
        return " ".join(
            str(value)
            for value in (self.key, self.label, self.description, self.meta, self.group)
            if value
        ).casefold()


@dataclass(slots=True)
class ChoiceListState:
    """Pure state machine shared by the renderer and full-screen selector."""

    items: tuple[ChoiceItem, ...]
    selected_index: int = -1
    query: str = ""
    page_size: int = 7
    filterable: bool = True
    feedback: str = ""

    def __post_init__(self) -> None:
        self.items = tuple(self.items)
        self.page_size = max(1, int(self.page_size))
        if not (0 <= self.selected_index < len(self.items)):
            self.selected_index = self._default_index(self.matching_indices)
        self._ensure_selected()

    @classmethod
    def create(
        cls,
        items: Iterable[ChoiceItem],
        *,
        initial_key: str | None = None,
        page_size: int = 7,
        filterable: bool = True,
    ) -> "ChoiceListState":
        values = tuple(items)
        selected = next(
            (index for index, item in enumerate(values) if item.key == initial_key),
            -1,
        )
        return cls(values, selected, page_size=page_size, filterable=filterable)

    @property
    def matching_indices(self) -> tuple[int, ...]:
        needle = self.query.strip().casefold()
        if not needle:
            return tuple(range(len(self.items)))
        return tuple(index for index, item in enumerate(self.items) if needle in item.search_text)

    @property
    def current(self) -> ChoiceItem | None:
        matches = self.matching_indices
        if self.selected_index not in matches:
            return None
        return self.items[self.selected_index]

    def _default_index(self, indices: Sequence[int]) -> int:
        return next((index for index in indices if not self.items[index].disabled), indices[0] if indices else -1)

    def _ensure_selected(self) -> None:
        matches = self.matching_indices
        if self.selected_index not in matches:
            self.selected_index = self._default_index(matches)

    def select_key(self, key: str) -> bool:
        for index in self.matching_indices:
            if self.items[index].key == key:
                self.selected_index = index
                self.feedback = ""
                return True
        return False

    def move(self, amount: int) -> None:
        matches = self.matching_indices
        if not matches:
            self.selected_index = -1
            return
        try:
            position = matches.index(self.selected_index)
        except ValueError:
            position = 0
        position = max(0, min(len(matches) - 1, position + int(amount)))
        self.selected_index = matches[position]
        self.feedback = ""

    def home(self) -> None:
        matches = self.matching_indices
        self.selected_index = matches[0] if matches else -1
        self.feedback = ""

    def end(self) -> None:
        matches = self.matching_indices
        self.selected_index = matches[-1] if matches else -1
        self.feedback = ""

    def page(self, direction: int) -> None:
        self.move((1 if direction >= 0 else -1) * self.page_size)

    def set_query(self, value: str) -> None:
        if not self.filterable:
            return
        self.query = " ".join(str(value).splitlines())
        self.feedback = ""
        self._ensure_selected()

    def append_query(self, value: str) -> None:
        if self.filterable and value and value.isprintable():
            self.set_query(self.query + value)

    def backspace(self) -> None:
        if self.filterable and self.query:
            self.set_query(self.query[:-1])

    def clear_query(self) -> None:
        self.set_query("")

    def activate(self) -> ChoiceItem | None:
        item = self.current
        if item is None:
            self.feedback = "No matching choice."
            return None
        if item.disabled:
            self.feedback = item.disabled_reason or f"{item.label} is unavailable."
            return None
        self.feedback = ""
        return item

    def viewport(self, size: int | None = None) -> tuple[tuple[int, ...], bool, bool]:
        """Return visible indices and whether rows exist above/below them."""

        matches = self.matching_indices
        limit = max(1, int(size or self.page_size))
        if len(matches) <= limit:
            return matches, False, False
        try:
            position = matches.index(self.selected_index)
        except ValueError:
            position = 0
        start = max(0, min(len(matches) - limit, position - limit // 2))
        end = start + limit
        return matches[start:end], start > 0, end < len(matches)


def _levels(*, high: Iterable[int] = (), medium: Iterable[int] = (), low: Iterable[int] = ()) -> tuple[int, ...]:
    cells = [0] * 9
    for index in low:
        cells[index] = max(cells[index], 1)
    for index in medium:
        cells[index] = max(cells[index], 2)
    for index in high:
        cells[index] = 3
    return tuple(cells)


def _trail_frames(path: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    frames: list[tuple[int, ...]] = []
    for position, head in enumerate(path):
        medium = (path[(position - 1) % len(path)],) if len(path) > 1 else ()
        low = (path[(position - 2) % len(path)],) if len(path) > 2 else ()
        frames.append(_levels(high=(head,), medium=medium, low=low))
    return tuple(frames)


_STATIC_NINE_DOT: dict[str, tuple[int, ...]] = {
    "discover": _levels(high=(0, 2, 4, 6, 8), low=(1, 3, 5, 7)),
    "search": _levels(high=(7, 8, 3), low=(0, 1, 2, 4, 5, 6)),
    "sync": _levels(medium=range(8), low=(8,)),
    "plan": _levels(high=(1, 3, 5, 7, 8), low=(0, 2, 4, 6)),
    "run": _levels(high=(0, 8, 4), low=(2, 6)),
    "review": _levels(high=(0, 2, 4, 6, 8), low=(1, 3, 5, 7)),
    "success": _levels(high=range(9)),
    "warning": _levels(high=(1, 8, 5), low=(0, 2, 4, 6)),
    "error": _levels(high=(0, 2, 4, 6, 8)),
    "idle": _levels(medium=(8,), low=range(8)),
}

_ANIMATED_NINE_DOT: dict[str, tuple[tuple[int, ...], ...]] = {
    "discover": _trail_frames((8, 0, 2, 4, 6, 1, 3, 5, 7)),
    "search": tuple(
        _levels(high=current, medium=previous)
        for current, previous in (
            ((0, 7, 6), ()),
            ((1, 8, 5), (0, 7, 6)),
            ((2, 3, 4), (1, 8, 5)),
            ((1, 8, 5), (2, 3, 4)),
        )
    ),
    "sync": _trail_frames(tuple(range(8))),
    "plan": (
        _levels(high=(8,)),
        _levels(high=(1, 3, 5, 7, 8), low=(0, 2, 4, 6)),
        _levels(high=range(9)),
        _levels(high=(1, 3, 5, 7, 8), low=(0, 2, 4, 6)),
    ),
    "run": (
        _levels(high=(0,)),
        _levels(high=(0, 8)),
        _levels(high=(0, 8, 4)),
        _levels(high=(2, 8, 6)),
    ),
    "review": (
        _levels(high=(0, 2, 4, 6, 8), low=(1, 3, 5, 7)),
        _levels(high=(1, 3, 5, 7, 8), low=(0, 2, 4, 6)),
    ),
    "success": (
        _levels(high=(8,)),
        _levels(high=(1, 3, 5, 7, 8)),
        _levels(high=range(9)),
    ),
    "warning": _trail_frames((0, 1, 2, 3, 2, 1)),
    "error": (
        _levels(high=(0, 2, 4, 6, 8)),
        _levels(low=(0, 2, 4, 6, 8)),
        _levels(high=(0, 2, 4, 6, 8)),
    ),
    "idle": (_STATIC_NINE_DOT["idle"],),
}

_STATE_ALIASES = {
    "discovering": "discover",
    "searching": "search",
    "syncing": "sync",
    "reconnecting": "sync",
    "planning": "plan",
    "thinking": "plan",
    "running": "run",
    "executing": "run",
    "reviewing": "review",
    "testing": "review",
    "verified": "success",
    "complete": "success",
    "completed": "success",
    "retry": "warning",
    "retrying": "warning",
    "recovering": "warning",
    "failed": "error",
    "paused": "idle",
    "waiting": "idle",
}
_STATE_COLORS = {
    "discover": "cyan",
    "search": "cyan",
    "sync": "cyan",
    "plan": "cyan",
    "run": "blue",
    "review": "magenta",
    "success": "green",
    "warning": "amber",
    "error": "red",
    "idle": "neutral",
}


@dataclass(frozen=True, slots=True)
class NineDotFrame:
    state: str
    cells: tuple[int, ...]
    color: str
    animated: bool

    def __post_init__(self) -> None:
        if len(self.cells) != 9 or any(level not in {0, 1, 2, 3} for level in self.cells):
            raise ValueError("a nine-dot frame must contain nine intensity levels from 0 to 3")


def _normalize_nine_dot_state(state: str) -> str:
    normalized = str(state).strip().lower().replace("-", "_")
    normalized = _STATE_ALIASES.get(normalized, normalized)
    if normalized not in NINE_DOT_STATES:
        choices = ", ".join(NINE_DOT_STATES)
        raise ValueError(f"unknown nine-dot state {state!r}; expected one of: {choices}")
    return normalized


def nine_dot_frame(
    state: str,
    tick: int = 0,
    *,
    reduced_motion: bool = False,
    no_color: bool = False,
) -> NineDotFrame:
    """Return a deterministic semantic animation frame.

    Success and error are finite animations which settle on their final static
    state.  Other active states loop.  Reduced-motion and no-color modes use a
    single state-specific static pattern and schedule no redraws.
    """

    normalized = _normalize_nine_dot_state(state)
    static = reduced_motion or no_color or normalized == "idle"
    if static:
        return NineDotFrame(normalized, _STATIC_NINE_DOT[normalized], "neutral" if no_color else _STATE_COLORS[normalized], False)

    frames = _ANIMATED_NINE_DOT[normalized]
    position = max(0, int(tick))
    finite = normalized in {"success", "error"}
    index = min(position, len(frames) - 1) if finite else position % len(frames)
    cells = frames[index]
    if finite and index == len(frames) - 1:
        cells = _STATIC_NINE_DOT[normalized]
    return NineDotFrame(normalized, cells, _STATE_COLORS[normalized], not finite or index < len(frames) - 1)


def inline_square_levels(
    state: str,
    tick: int = 0,
    *,
    reduced_motion: bool = False,
    no_color: bool = False,
) -> tuple[int, ...]:
    """Flatten the nine loader cells into one fixed-size horizontal row.

    The animation topology remains 3x3 internally, but layout is deliberately
    independent: only the loader occupies one row; surrounding activity text is
    free to wrap onto normal terminal rows.
    """

    frame = nine_dot_frame(
        state,
        tick,
        reduced_motion=reduced_motion,
        no_color=no_color,
    )
    return tuple(frame.cells[index] for index in _NINE_DOT_TOPOLOGY)


def loading_grid_levels(
    state: str,
    tick: int = 0,
    *,
    reduced_motion: bool = False,
    no_color: bool = False,
) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    """Return the semantic loader as a visible three-by-three square grid."""

    levels = inline_square_levels(
        state,
        tick,
        reduced_motion=reduced_motion,
        no_color=no_color,
    )
    return (
        (levels[0], levels[1], levels[2]),
        (levels[3], levels[4], levels[5]),
        (levels[6], levels[7], levels[8]),
    )


def render_nine_dot(
    state: str,
    tick: int = 0,
    *,
    reduced_motion: bool = False,
    no_color: bool = False,
    unicode: bool | None = None,
) -> str:
    """Render a semantic frame as three stable, ANSI-free text rows."""

    frame = nine_dot_frame(state, tick, reduced_motion=reduced_motion, no_color=no_color)
    if unicode is None:
        unicode = not no_color and terminal_supports_unicode(sys.stdout)
    glyphs = ("·", "∙", "•", "●") if unicode else (".", "o", "O", "@")
    ordered = [glyphs[frame.cells[index]] for index in _NINE_DOT_TOPOLOGY]
    return "\n".join(" ".join(ordered[offset : offset + 3]) for offset in range(0, 9, 3))


def _clean_line(value: Any) -> str:
    return " ".join(str(value or "").split())


def _fit(value: Any, width: int) -> str:
    text = _clean_line(value)
    if width <= 0:
        return ""
    if len(text) <= width:
        return text.ljust(width)
    if width <= 3:
        return text[:width]
    return text[: width - 3] + "..."


def _wrapped(value: Any, width: int, max_lines: int = 4) -> list[str]:
    lines = textwrap.wrap(_clean_line(value), max(1, width), break_long_words=True) or [""]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = _fit(lines[-1], width).rstrip()
        if width > 3:
            lines[-1] = lines[-1][: width - 3] + "..."
    return lines


def _choice_rows(state: ChoiceListState, width: int, *, unicode: bool = True) -> list[str]:
    visible, above, below = state.viewport()
    lines: list[str] = []
    if above:
        lines.append(_fit("  ↑ more" if unicode else "  [more above]", width))
    if not visible:
        lines.append(_fit("  No matching choices", width))
    previous_group: str | None = None
    for index in visible:
        item = state.items[index]
        if item.group and item.group != previous_group:
            lines.append(_fit(f"  [{item.group}]", width))
        previous_group = item.group
        marker = "›" if unicode and index == state.selected_index else ">" if index == state.selected_index else " "
        status = "Unavailable" if item.disabled else item.meta
        suffix = f"  {status}" if status else ""
        lines.append(_fit(f"{marker} {item.label}{suffix}", width))
    if below:
        lines.append(_fit("  ↓ more" if unicode else "  [more below]", width))
    return lines


def _choice_details(state: ChoiceListState, width: int) -> list[str]:
    item = state.current
    if item is None:
        return ["No choice selected", "", "Type to change the filter."]
    lines = [_fit(item.label, width).rstrip()]
    if item.meta:
        lines.append(_fit(item.meta, width).rstrip())
    lines.append("")
    lines.extend(_wrapped(item.description or "No additional details.", width, 6))
    if item.disabled:
        lines.extend(("", _fit("Unavailable", width).rstrip()))
        lines.extend(_wrapped(item.disabled_reason or "This choice cannot be selected.", width, 4))
    return lines


def _choice_footer(width: int, action_label: str, filterable: bool, unicode: bool) -> str:
    separator = " · "
    if width < 48:
        move = "↑↓" if unicode else "Keys"
        return separator.join((move, "Enter", "Esc", "Ctrl+Q"))
    if width < 72:
        move = "↑↓" if unicode else "Arrows"
        return separator.join((move, f"Enter {action_label}", "Esc", "Ctrl+Q Exit"))
    if width < 96:
        parts = ["↑↓ Move" if unicode else "Up/Down Move", "Home/End"]
        if filterable:
            parts.append("Type Filter")
        parts.extend((f"Enter {action_label}", "Esc Back", "Ctrl+Q Exit"))
        return separator.join(parts)
    parts = ["↑↓ Move" if unicode else "Up/Down Move", "Home/End", "PgUp/PgDn"]
    if filterable:
        parts.append("Type Filter")
    parts.extend((f"Enter {action_label}", "Esc Back", "Ctrl+Q Exit"))
    return separator.join(parts)


def render_choices(
    state: ChoiceListState,
    *,
    title: str,
    subtitle: str = "",
    step_label: str = "",
    action_label: str = "Choose",
    width: int = 100,
    height: int = 24,
    unicode: bool = True,
) -> str:
    """Pure, color-free selector snapshot used by tests and plain previews."""

    width = max(36, int(width))
    height = max(10, int(height))
    header = [line for line in (step_label, title, subtitle) if line]
    filter_line = f"Filter: {state.query}" if state.query else ""
    footer = _choice_footer(width, action_label, state.filterable, unicode)
    if width >= 88:
        left_width = max(30, int(width * 0.45))
        gap = 3
        right_width = width - left_width - gap
        left = _choice_rows(state, left_width, unicode=unicode)
        right = _choice_details(state, right_width)
        count = max(len(left), len(right))
        body = [
            _fit(left[index] if index < len(left) else "", left_width)
            + " " * gap
            + _fit(right[index] if index < len(right) else "", right_width).rstrip()
            for index in range(count)
        ]
    else:
        body = _choice_rows(state, width, unicode=unicode)
        body.extend(("", *_choice_details(state, width)))
    lines = [*header, ""]
    if filter_line:
        lines.extend((filter_line, ""))
    lines.extend(body)
    if state.feedback:
        lines.extend(("", f"! {state.feedback}"))
    while len(lines) < height - 2:
        lines.append("")
    lines.extend(("", _fit(footer, width).rstrip()))
    return "\n".join(lines[:height])


_WELCOME_GLYPHS: dict[str, tuple[str, ...]] = {
    # A compact 9x11 source grid leaves enough horizontal room to render every
    # pixel two or three columns wide on normal terminals.  Thick stems and a
    # deliberate inter-glyph gutter keep the six characters visually distinct.
    "G": (
        "111111111",
        "111111111",
        "111000000",
        "110000000",
        "110000000",
        "110001111",
        "110001111",
        "110000111",
        "111000111",
        "111111111",
        "111111111",
    ),
    "A": (
        "011111110",
        "011111110",
        "111000111",
        "111000111",
        "111000111",
        "111111111",
        "111111111",
        "111000111",
        "111000111",
        "111000111",
        "111000111",
    ),
    "3": (
        "111111111",
        "111111111",
        "000000111",
        "000000111",
        "111111111",
        "111111111",
        "000000111",
        "000000111",
        "000000111",
        "111111111",
        "111111111",
    ),
    "B": (
        "111111110",
        "111111111",
        "111000111",
        "111000111",
        "111111111",
        "111111110",
        "111000111",
        "111000111",
        "111000111",
        "111111111",
        "111111110",
    ),
    "D": (
        "111111110",
        "111111111",
        "111000011",
        "111000011",
        "111000011",
        "111000011",
        "111000011",
        "111000011",
        "111000011",
        "111111111",
        "111111110",
    ),
}


def _responsive_welcome_brand(
    brand: str,
    width: int,
    height: int,
    *,
    unicode: bool,
) -> str:
    """Render GA3BAD as a detailed numeric-pixel wordmark on roomy screens."""

    clean = _clean_line(brand)
    if clean.upper() != "GA3BAD" or width < 72 or height < 20:
        return brand
    glyph_width = len(next(iter(_WELCOME_GLYPHS.values()))[0])
    glyph_height = len(next(iter(_WELCOME_GLYPHS.values())))
    x_scale = 1
    for candidate in (3, 2):
        candidate_width = (
            len(clean) * glyph_width * candidate
            + (len(clean) - 1) * max(1, candidate - 1)
        )
        if candidate_width <= width:
            x_scale = candidate
            break
    y_scale = max(1, min(2, (height - 10) // glyph_height))
    base_width = len(clean) * glyph_width * x_scale
    available_gap = max(1, (width - base_width) // max(1, len(clean) - 1))
    gap = " " * min(6, available_gap)
    rows: list[str] = []
    for row_index in range(glyph_height):
        segments = []
        for character_index, character in enumerate(clean.upper()):
            pattern = _WELCOME_GLYPHS[character][row_index]
            pixels: list[str] = []
            for cell_index, cell in enumerate(pattern):
                for subpixel in range(x_scale):
                    digit = str((character_index * 7 + row_index * 3 + cell_index + subpixel) % 10)
                    pixels.append(digit if cell == "1" else " ")
            segments.append("".join(pixels))
        row = gap.join(segments).rstrip()
        rows.extend(row for _ in range(y_scale))
    return "\n".join(rows)


def _welcome_layout_lines(
    brand: str,
    subtitle: str,
    action_label: str,
    width: int,
    height: int,
) -> tuple[list[str], int, int]:
    brand_lines = brand.splitlines() or [""]
    content = [*brand_lines]
    if subtitle:
        content.extend(("", _clean_line(subtitle)))
    content.extend(("", "", _clean_line(action_label)))
    top = max(0, (max(1, height - 1) - len(content)) // 2)
    lines = [""] * top + content
    while len(lines) < height - 1:
        lines.append("")
    return lines[: max(0, height - 1)], top, len(brand_lines)


def render_welcome(
    *,
    brand: str = "GA3BAD",
    subtitle: str = "coding agent",
    action_label: str = "Press Enter to begin",
    width: int = 80,
    height: int = 24,
) -> str:
    """Return a centered, plain-text snapshot of the welcome screen."""

    width, height = max(24, int(width)), max(8, int(height))
    rendered_brand = _responsive_welcome_brand(brand, width, height, unicode=False)
    content, _top, _brand_rows = _welcome_layout_lines(
        rendered_brand, subtitle, action_label, width, height
    )
    lines = [line.center(width) for line in content]
    lines.append("Enter Begin · Esc / Ctrl+Q Exit".center(width))
    return "\n".join(lines[:height])


_COLOR_STYLE = {
    "welcome.brand": "bold #35d06f",
    "welcome.subtitle": "#35d06f",
    "welcome.action": "#a0a0a0",
    "welcome.shimmer": "bold #ffffff",
    "header.step": "#6c6c6c",
    "header.title": "bold #f0f0f0",
    "header.subtitle": "#999999",
    "choice": "#c8c8c8",
    "choice.meta": "#a0a0a0",
    "choice.selected": "bold #ffffff bg:#164e63",
    "choice.disabled": "#8a8a8a",
    "details.title": "bold #ffffff",
    "details.body": "#a8a8a8",
    "warning": "bold #f0b429",
    "filter": "#35d06f",
    "composer.prompt": "bold #35d06f",
    "composer.input": "#f0f0f0",
    "footer": "#a0a0a0",
    "loading.dots": "bold #35d06f",
    "loading.square.0": "#444444",
    "loading.square.1": "#707070",
    "loading.square.2": "#aaaaaa",
    "loading.square.3": "#f0f0f0",
    "loading.title": "bold #f0f0f0",
    "loading.detail": "#8a8a8a",
    "workspace.header": "bold #f0f0f0",
    "workspace.mode": "bold #35d06f",
    "workspace.user": "bold #35d06f",
    "workspace.assistant": "#e8e8e8",
    "workspace.muted": "#a0a0a0",
    "workspace.stage.done": "#35d06f",
    "workspace.stage.active": "bold #f0f0f0",
    "workspace.stage.pending": "#555555",
    "workspace.attention": "bold #f0b429",
    "workspace.option": "#b8b8b8",
    "workspace.option.selected": "bold #0b0b0b bg:#35d06f",
    "workspace.error": "bold #ff6b6b",
    "workspace.command.title": "bold #BE9765",
    "workspace.command": "#d0d0d0",
    "workspace.command.selected": "bold #ffffff bg:#71533D",
    "workspace.command.binary": "bold #8ab4f8",
    "workspace.command.flag": "#f38ba8",
    "workspace.command.pipe": "bold #2dd4bf",
    "workspace.activity.meta": "#707070",
    "workspace.project": "bold #BE9765",
    "workspace.phase": "bold #937152",
    "workspace.resource": "#808080",
    "workspace.agent": "#22d3ee",
    "workspace.actor.architect": "bold #E0A63A",
    "workspace.actor.reviewer": "bold #c084fc",
    "workspace.actor.implementer": "bold #2dd4bf",
    "workspace.actor.tool": "bold #BE9765",
    "workspace.actor.test": "bold #67e8f9",
    "workspace.ultra": "bold #D6AD3A",
    "workspace.success": "#35d06f",
    "workspace.warning": "#f0b429",
    "workspace.queue": "bold #60a5fa",
    "workspace.plan": "bold #c084fc",
    "workspace.shimmer": "bold #ffffff",
}
_NO_COLOR_SELECTIONS = {
    "choice.selected",
    "workspace.command.selected",
    "workspace.option.selected",
}
_NO_COLOR_HEADINGS = {
    "welcome.brand",
    "header.title",
    "details.title",
    "warning",
    "workspace.project",
    "workspace.ultra",
    "workspace.error",
    "workspace.warning",
}
_NO_COLOR_STYLE = {
    key: (
        "reverse bold"
        if key in _NO_COLOR_SELECTIONS
        else "bold"
        if key in _NO_COLOR_HEADINGS
        else ""
    )
    for key in _COLOR_STYLE
}


def _make_style(no_color: bool) -> Any:
    return Style.from_dict(_NO_COLOR_STYLE if no_color else _COLOR_STYLE) if Style is not None else None


def _prompt_output(output: TextIO, app_output: Any | None) -> Any | None:
    if app_output is not None:
        return app_output
    if output is sys.stdout or create_output is None:
        return None
    try:
        return create_output(stdout=output)
    except Exception:
        # Windows prompt_toolkit can raise NoConsoleScreenBufferError for a
        # TTY-like wrapper that is not the real console screen buffer.
        return _UNUSABLE_OUTPUT


def _workspace_copy(locale: str, key: str) -> str:
    values = {
        "en": {
            "understanding": "Understanding",
            "planning": "Planning",
            "building": "Building",
            "checking": "Checking",
            "done": "Done",
            "ready": "Ready",
            "simple": "Simple",
            "advanced": "Advanced",
            "write": "Write a message",
            "guide": "Send guidance while work continues",
            "details": "Details",
            "you": "You",
            "queued": "queued",
            "stop_hint": "Ctrl+C Stop safely",
            "clear_hint": "Ctrl+C Clear draft",
            "model": "Model",
            "permissions": "Permissions",
            "actions": "Actions",
            "custom": "Type a custom answer, or choose above",
        },
        "ar": {
            "understanding": "فهم الطلب",
            "planning": "التخطيط",
            "building": "التنفيذ",
            "checking": "التحقق",
            "done": "تم",
            "ready": "جاهز",
            "simple": "بسيط",
            "advanced": "متقدم",
            "write": "اكتب رسالة",
            "guide": "أرسل توجيهًا أثناء استمرار العمل",
            "details": "التفاصيل",
            "you": "أنت",
            "queued": "في الانتظار",
            "stop_hint": "Ctrl+C إيقاف آمن",
            "clear_hint": "Ctrl+C مسح المسودة",
            "model": "النموذج",
            "permissions": "الصلاحيات",
            "actions": "الإجراءات",
            "custom": "اكتب إجابة مخصصة أو اختر من الأعلى",
        },
    }
    return values.get(locale, values["en"]).get(key, values["en"].get(key, key))


def _workspace_stage_progress(
    stage: ActivityStage,
    *,
    completed: int = 0,
    total: int = 0,
    locale: str = "en",
) -> str:
    if stage in {ActivityStage.IDLE, ActivityStage.PAUSED, ActivityStage.PROBLEM} or total <= 0:
        return ""
    label = "خطوات الخطة" if locale == "ar" else "Plan steps"
    return f"{label}: {min(completed, total)}/{total} complete (not a time estimate)"


def _compact_duration(seconds: int | float | None) -> str:
    value = max(0, int(seconds or 0))
    if value < 60:
        return f"{value}s"
    minutes, remaining = divmod(value, 60)
    if minutes < 60:
        return f"{minutes}m {remaining:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def _compact_bytes(value: int | float | None) -> str:
    size = max(0.0, float(value or 0))
    if size < 1_024:
        return f"{int(size)} B"
    if size < 1_048_576:
        return f"{size / 1_024:.1f} KB"
    return f"{size / 1_048_576:.1f} MB"


def _progress_lines(snapshot: WorkspaceSnapshot, width: int) -> list[str]:
    progress = snapshot.progress
    activity = snapshot.activity
    elapsed = progress.elapsed_seconds or activity.elapsed_seconds()
    phase_value = progress.phase
    if not phase_value or (phase_value == "idle" and activity.stage is not ActivityStage.IDLE):
        phase_value = activity.stage.value
    phase = phase_value.replace("_", " ").upper()
    current = progress.current_task or activity.summary or "Waiting for the next step"
    if activity.stage is ActivityStage.PAUSED:
        estimate = "ETA paused"
    elif progress.eta_low_seconds is None or progress.eta_high_seconds is None:
        estimate = "ETA learning"
    else:
        estimate = f"ETA approx {_compact_duration(progress.eta_low_seconds)}–{_compact_duration(progress.eta_high_seconds)}"
    if width < 80:
        count = (
            f"{progress.completed}/{progress.total} done · {progress.remaining} left"
            if progress.total > 0
            else "progress total unknown"
        )
        operation = progress.active_operation or current
        issue = progress.blocker or progress.retry_reason
        final = f"elapsed {_compact_duration(elapsed)} · {estimate}"
        if progress.total_low_seconds is not None and progress.total_high_seconds is not None:
            final += (
                f" · total approx {_compact_duration(progress.total_low_seconds)}–"
                f"{_compact_duration(progress.total_high_seconds)}"
            )
        if issue:
            final += f" · {'blocked' if progress.blocker else 'retry'} {issue}"
        return [
            _fit(f"{phase} · {current}", width).rstrip(),
            _fit(f"{count} · now {operation}", width).rstrip(),
            _fit(final, width).rstrip(),
        ]

    lines = [_fit(f"{phase}  {current}  · elapsed {_compact_duration(elapsed)}", width).rstrip()]
    if progress.total > 0:
        lines.append(_fit(f"Project {progress.completed}/{progress.total} complete · {progress.remaining} remaining", width).rstrip())
    if progress.active_operation:
        lines.append(_fit(f"Now  {progress.active_operation}", width).rstrip())
    if progress.blocker:
        lines.append(_fit(f"Blocked  {progress.blocker}", width).rstrip())
    elif progress.retry_count or progress.retry_reason:
        issue = f"Retry {progress.retry_count or 1}"
        if progress.retry_reason:
            issue += f" · {progress.retry_reason}"
        lines.append(_fit(issue, width).rstrip())
    if estimate == "ETA learning":
        estimate = "ETA learning from completed work"
    elif estimate.startswith("ETA approx"):
        estimate += " remaining"
        if progress.total_low_seconds is not None and progress.total_high_seconds is not None:
            estimate += f" · total approx {_compact_duration(progress.total_low_seconds)}–{_compact_duration(progress.total_high_seconds)}"
    lines.append(_fit(estimate, width).rstrip())
    if activity.last_success:
        lines.append(_fit(f"✓ {activity.last_success}", width).rstrip())
    return lines


def _compact_progress_lines(snapshot: WorkspaceSnapshot, width: int) -> list[str]:
    """Render the current goal, actor, task, and operation without inventing progress."""

    progress = snapshot.progress
    activity = snapshot.activity
    elapsed = progress.elapsed_seconds or activity.elapsed_seconds()
    raw_phase = progress.phase or activity.stage.value
    normalized = raw_phase.casefold().replace("_", " ").strip()
    phase = {
        "architecture": "Planning architecture",
        "discovering": "Understanding the project",
        "reviewing": "Reviewing the result",
        "verifying": "Verifying the result",
        "running": "Building",
    }.get(normalized, normalized.title() or "Working")
    actor = str(snapshot.active_actor or "").replace("-", " ").replace("_", " ").strip()
    actor_label = {
        "semantic router": "Router",
        "semantic goal intake": "Goal intake",
        "plan reviewer": "Plan reviewer",
    }.get(actor.casefold(), actor.title())
    operation = progress.active_operation or activity.summary or "Waiting for the next runtime signal"
    if actor_label and actor_label.casefold() not in operation.casefold():
        operation = f"{actor_label} · {operation}"
    lines = [_fit(f"{phase} · {operation}", width).rstrip()]

    if snapshot.objective:
        lines.append(_fit(f"Goal · {snapshot.objective}", width).rstrip())

    facts: list[str] = []
    task = progress.current_task or snapshot.current_task
    if task:
        facts.append(f"Task · {task}")
    if progress.total > 0:
        facts.append(f"Step {progress.completed}/{progress.total} · {progress.remaining} remaining")
    elif snapshot.running and not task:
        facts.append("Plan size not known yet")
    changes = snapshot.changes
    if changes.files:
        facts.append(
            f"{changes.files} file{'s' if changes.files != 1 else ''} · "
            f"+{changes.additions} -{changes.deletions}"
        )
    facts.append(f"elapsed {_compact_duration(elapsed)}")
    if (
        activity.stage is not ActivityStage.PAUSED
        and progress.eta_low_seconds is not None
        and progress.eta_high_seconds is not None
    ):
        facts.append(
            f"ETA ~{_compact_duration(progress.eta_low_seconds)}–"
            f"{_compact_duration(progress.eta_high_seconds)}"
        )
    if facts:
        lines.append(_fit(" · ".join(facts), width).rstrip())
    if progress.blocker:
        lines.append(_fit(f"Blocked · {progress.blocker}", width).rstrip())
    elif progress.retry_reason:
        lines.append(
            _fit(f"Retry {progress.retry_count or 1} · {progress.retry_reason}", width).rstrip()
        )
    # A blocker is more important than the goal reminder; keep the current
    # action and exact task visible while replacing the least specific line.
    if len(lines) > 3 and (progress.blocker or progress.retry_reason):
        return [lines[0], lines[-2], lines[-1]]
    return lines[:3]


def _access_text(snapshot: WorkspaceSnapshot) -> str:
    """Render the public access contract, not the retired Sleep implementation."""

    return "Access FULL" if snapshot.sleep_enabled and snapshot.sleep_policy == "full" else "Access NORMAL"


def _telemetry_text(snapshot: WorkspaceSnapshot, width: int) -> str:
    resource = snapshot.resources
    if resource.execution_class == "cloud":
        used = resource.context_used_tokens
        remaining = resource.context_remaining_tokens
        context = (
            f"context {used / 1000:.1f}k · remaining {(remaining or 0) / 1000:.1f}k"
            if resource.context_window_tokens
            else f"context {used / 1000:.1f}k · remaining unavailable"
        )
        limits = resource.provider_limits or "provider limits unavailable"
        cloud_parts = [
            f"cloud {snapshot.model}",
            resource.model_activity,
            context,
            f"out {resource.output_tokens / 1000:.1f}k",
        ]
        if resource.cached_tokens:
            cloud_parts.append(f"cached {resource.cached_tokens / 1000:.1f}k")
        cloud_parts.extend((limits, _access_text(snapshot)))
        return _fit(" · ".join(cloud_parts), width).rstrip()
    if width < 80:
        parts: list[str] = []
        if resource.cpu_percent is not None:
            parts.append(f"CPU {resource.cpu_percent:.0f}%")
        if resource.memory_percent is not None:
            parts.append(f"RAM {resource.memory_percent:.0f}%")
        if resource.gpu_available:
            parts.append("GPU ?" if resource.gpu_percent is None else f"GPU {resource.gpu_percent:.0f}%")
        remaining = resource.context_remaining_tokens
        if resource.context_window_tokens:
            parts.append(f"ctx {resource.context_used_tokens / 1000:.1f}k left {(remaining or 0) / 1000:.1f}k")
        else:
            parts.append(f"ctx {resource.context_used_tokens / 1000:.1f}k left ?")
        activity = {
            "processing result": "result",
            "calling model": "call",
            "using tool": "tool",
        }.get(resource.model_activity, resource.model_activity)
        parts.append(f"mdl {activity[:8]}")
        parts.append(_access_text(snapshot))
        return _fit("  ".join(parts), width).rstrip()

    parts: list[str] = []
    if resource.cpu_percent is not None:
        parts.append(f"CPU {resource.cpu_percent:.0f}%")
    if resource.memory_percent is not None:
        if width >= 100 and resource.memory_used_gib is not None and resource.memory_total_gib is not None:
            parts.append(f"RAM {resource.memory_used_gib:.1f}/{resource.memory_total_gib:.1f}G ({resource.memory_percent:.0f}%)")
        else:
            parts.append(f"RAM {resource.memory_percent:.0f}%")
    if resource.process_memory_mib is not None and width >= 120:
        parts.append(f"proc {resource.process_memory_mib:.0f}MB")
    if resource.gpu_available:
        gpu = "GPU ?" if resource.gpu_percent is None else f"GPU {resource.gpu_percent:.0f}%"
        if width >= 110 and resource.gpu_memory_used_mib is not None and resource.gpu_memory_total_mib:
            gpu += f" {resource.gpu_memory_used_mib / 1024:.1f}/{resource.gpu_memory_total_mib / 1024:.1f}G"
        parts.append(gpu)
    used = resource.context_used_tokens
    remaining = resource.context_remaining_tokens
    if resource.context_window_tokens:
        parts.append(f"ctx {used / 1000:.1f}k · left {(remaining or 0) / 1000:.1f}k")
    else:
        parts.append(f"ctx {used / 1000:.1f}k · left ?")
    parts.append(f"model {resource.model_activity}")
    parts.append(_access_text(snapshot))
    return _fit(" · ".join(parts), width).rstrip()


def _contextual_footer_text(snapshot: WorkspaceSnapshot, width: int) -> str:
    """Return a short, context-sensitive set of currently useful controls."""

    if snapshot.attention is not None:
        if snapshot.attention.kind.value == "approval":
            value = "[Y] Allow once | [N] Deny | Arrows Select | Enter Confirm | /live"
        else:
            value = "Arrows Select | Enter Confirm | Esc Back | ? Help"
    elif snapshot.runtime_phase == "waiting_for_approval":
        value = "Approve in the prompt | F5 Activity | F7 Diff | ? Help"
    elif snapshot.runtime_phase == "waiting_for_process":
        value = "Waiting for process | Ctrl+T Tools | F9 Agents | /stop | Ctrl+C Pause | ? Help"
    elif snapshot.running:
        value = "Ctrl+T Tools | F9 Agents | /stop Stop | Ctrl+C Pause | F7 Diff | ? Help"
    elif str(snapshot.status).casefold() == "paused":
        value = "/resume Continue | Ctrl+T Tools | F9 Agents | F7 Diff | ? Help"
    elif str(snapshot.status).casefold() not in {"idle", "completed", "cancelled"}:
        value = "F5 Activity | /advanced-tracing Diagnose | /resume Retry | ? Help"
    else:
        target = "Simple" if snapshot.mode is ExperienceMode.ADVANCED else "Advanced"
        value = f"/ Commands | F2 {target} | Ctrl+T Tools | F9 Agents | ? Help"
    if snapshot.queued_count:
        value += f" | queued {snapshot.queued_count}"
    return _fit(value, width).rstrip()


def _workflow_mode_label(value: str) -> str:
    """Name the selected product mode without impersonating runtime state."""

    normalized = str(value or "ready").casefold()
    return {
        "working": "EXECUTION",
        "execution": "EXECUTION",
        "ultra": "EXECUTION",
        "plan": "ULTRA PLAN",
        "ultra-plan": "ULTRA PLAN",
        "ready": "READY",
    }.get(normalized, normalized.replace("_", " ").upper() or "READY")


def render_persistent_workspace(
    snapshot: WorkspaceSnapshot,
    *,
    width: int = 100,
    height: int = 30,
    now: float | None = None,
) -> str:
    """Render a deterministic plain-text snapshot of the persistent workspace."""

    width, height = max(44, int(width)), max(16, int(height))
    mode = _workspace_copy(snapshot.locale, snapshot.mode.value)
    workflow = _workflow_mode_label(snapshot.workflow_mode)
    header_left = (
        f"Mode {workflow} · Route {str(snapshot.route or 'pending').upper()} "
        f"· Execution {str(snapshot.execution_strategy or 'pending').upper()} · View {mode.upper()}"
    )
    status_label = str(snapshot.status).replace("_", " ").title()
    header_right = " · ".join(item for item in (f"Status {status_label}", snapshot.model) if item)
    header = _fit(
        header_left + " " * max(1, width - len(header_left) - len(header_right)) + header_right,
        width,
    ).rstrip()
    lines = [header, "─" * width if width > 50 else "-" * width]
    entries = snapshot.transcript[-8:]
    if not entries:
        lines.extend(("", _workspace_copy(snapshot.locale, "ready"), ""))
    for entry in entries:
        label = "You" if entry.role == "user" else "GA3BAD"
        lines.append(f"{label}  {textwrap.shorten(entry.text, width=max(12, width - len(label) - 2), placeholder='…')}")
        lines.append("")
    activity = snapshot.activity
    if snapshot.running or activity.stage is not ActivityStage.IDLE:
        lines.extend(_compact_progress_lines(snapshot, width))
        if snapshot.sleep_log:
            lines.append(_fit(f"Access automation  {snapshot.sleep_log[-1]}", width).rstrip())
    elif snapshot.sleep_log:
        lines.append(_fit(f"Access automation  {snapshot.sleep_log[-1]}", width).rstrip())
    if snapshot.attention is not None:
        lines.extend(("", f"! {snapshot.attention.title}"))
        if snapshot.attention.message:
            lines.extend(textwrap.wrap(snapshot.attention.message, width=width)[:3])
        options = []
        page_size = (
            4
            if snapshot.attention.kind is AttentionKind.PLAN_REVIEW
            or len(snapshot.attention.options) <= 4
            else 3
        )
        total_options = len(snapshot.attention.options)
        start = max(
            0,
            min(snapshot.attention_index - page_size // 2, max(0, total_options - page_size)),
        )
        end = min(total_options, start + page_size)
        if total_options > page_size:
            lines.append(f"Options {start + 1}-{end} of {total_options} · use ↑↓ to see all")
        for index in range(start, end):
            option = snapshot.attention.options[index]
            marker = "[" if index == snapshot.attention_index else " "
            closer = "]" if index == snapshot.attention_index else " "
            description = f" — {option.description}" if option.description else ""
            flags = []
            if option.recommended:
                flags.append("Recommended")
            if option.key == snapshot.attention.default_key:
                flags.append("Enter default")
            suffix = f" [{' · '.join(flags)}]" if flags else ""
            options.append(f"{marker}{option.label}{closer}{suffix}{description}")
        if options:
            lines.extend(options)
        if snapshot.attention_feedback:
            lines.append(f"! {snapshot.attention_feedback}")
    footer_space = 4
    lines = lines[: max(1, height - footer_space)]
    while len(lines) < height - footer_space:
        lines.append("")
    placeholder = (
        _workspace_copy(snapshot.locale, "guide")
        if snapshot.running
        else _workspace_copy(snapshot.locale, "write")
    )
    lines.extend(("› " + placeholder, "─" * width if width > 50 else "-" * width))
    lines.append(_fit(_telemetry_text(snapshot, width), width).rstrip())
    lines.append(_contextual_footer_text(snapshot, width))
    return "\n".join(lines[:height])


@dataclass(frozen=True, slots=True)
class WorkspaceInput:
    text: str = ""
    queued: bool = False
    kind: str = "message"
    target: str = ""
    mode: str = ""


class PersistentWorkspaceApp:
    """One long-lived prompt_toolkit application for the complete work session."""

    def __init__(
        self,
        store: WorkspaceUIStore,
        *,
        on_input: Callable[[WorkspaceInput], None],
        on_interrupt: Callable[[], None],
        on_exit: Callable[[], bool | None],
        output: TextIO = sys.stdout,
        no_color: bool = False,
        reduced_motion: bool = False,
        app_input: Any | None = None,
        app_output: Any | None = None,
    ) -> None:
        if not PROMPT_TOOLKIT_AVAILABLE:
            raise RuntimeError("prompt_toolkit is required for the persistent workspace")
        self.store = store
        self.on_input = on_input
        self.on_interrupt = on_interrupt
        self.on_exit = on_exit
        self.output = output
        self.no_color = no_color
        # Windows console hosts can visibly blink when a full-screen renderer
        # repaints animated frames at 10 Hz. Keep live state updates, but make
        # the terminal presentation static by default there. An explicit opt-
        # in restores the animation for users on a renderer that handles it.
        self._animate = (
            not no_color
            and not reduced_motion
            and not _env_enabled("GA3BAD_REDUCED_MOTION")
            and (os.name != "nt" or _env_enabled("GA3BAD_TERMINAL_ANIMATION"))
        )
        self._application: Any | None = None
        self._last_mode = store.snapshot().mode
        self._palette_open = False
        self._palette_index = 0
        self._palette_matches: tuple[CommandSpec, ...] = ()
        self._command_feedback = ""
        self._overlay_kind = ""
        self._overlay_title = ""
        self._overlay_text = ""
        self._editor_original = ""
        self._editor_warning = ""
        self._secret_provider = ""
        self._secret_feedback = ""
        self._swarm_snapshot: Mapping[str, Any] = {}
        self._swarm_state = SwarmInspectorState()
        self._buffer = Buffer(multiline=False, on_text_changed=self._on_buffer_changed)
        self._editor_buffer = Buffer(multiline=True)
        self._bindings = KeyBindings()
        self._install_bindings()

        transcript = Window(
            content=FormattedTextControl(
                self._transcript_fragments,
                show_cursor=False,
                get_cursor_position=self._transcript_cursor_position,
            ),
            wrap_lines=True,
            always_hide_cursor=True,
            height=Dimension(weight=1),
        )
        self._transcript_window = transcript
        self._follow_transcript = True
        narrow_activity = Window(
            content=FormattedTextControl(self._live_activity_fragments),
            wrap_lines=True,
            always_hide_cursor=True,
            # In stacked layouts this is the user's live work transcript, not
            # a one-line status widget.  Give it enough vertical room to keep
            # several completed tool blocks visible under the active one.
            height=Dimension(min=9, max=18, preferred=15),
        )
        wide_activity = Window(
            content=FormattedTextControl(self._live_activity_fragments),
            wrap_lines=True,
            always_hide_cursor=True,
            width=Dimension(min=38, max=56, preferred=46),
        )
        divider_char = "│" if terminal_supports_unicode(output) else "|"
        rule_char = "─" if terminal_supports_unicode(output) else "-"
        self._wide_workspace_body = VSplit(
            [
                transcript,
                Window(width=1, char=divider_char),
                wide_activity,
            ]
        )
        self._narrow_workspace_body = HSplit(
            [
                transcript,
                Window(height=1, char=rule_char),
                narrow_activity,
            ]
        )
        telemetry = Window(
            content=FormattedTextControl(self._telemetry_fragments),
            wrap_lines=False,
            always_hide_cursor=True,
            height=1,
        )
        attention = Window(
            content=FormattedTextControl(self._attention_fragments),
            wrap_lines=True,
            always_hide_cursor=True,
            height=Dimension(min=2, max=16, preferred=10),
        )
        composer = Window(
            content=BufferControl(
                buffer=self._buffer,
                focusable=True,
                input_processors=[
                    ConditionalProcessor(
                        PasswordProcessor(char="*"),
                        filter=Condition(lambda: bool(self._secret_provider)),
                    )
                ],
            ),
            height=Dimension(min=1, max=6, preferred=2),
            wrap_lines=True,
        )
        self._editor_control = BufferControl(buffer=self._editor_buffer, focusable=True)
        self._editor_root = HSplit(
            [
                Window(content=FormattedTextControl(self._editor_header_fragments), height=2),
                Window(content=self._editor_control, wrap_lines=True),
                Window(content=FormattedTextControl(self._editor_footer_fragments), height=2),
            ]
        )
        self._main_root = HSplit(
            [
                Window(content=FormattedTextControl(self._header_fragments), height=1),
                Window(height=1, char="─" if terminal_supports_unicode(output) else "-"),
                DynamicContainer(self._workspace_body_container),
                attention,
                DynamicContainer(self._palette_container),
                Window(content=FormattedTextControl(self._composer_prompt_fragments), height=1),
                composer,
                Window(height=1, char="─" if terminal_supports_unicode(output) else "-"),
                Window(content=FormattedTextControl(self._telemetry_fragments), height=1),
                Window(content=FormattedTextControl(self._footer_fragments), height=1),
            ]
        )
        self._overlay_window = Window(
            content=FormattedTextControl(self._overlay_fragments),
            wrap_lines=True,
            always_hide_cursor=True,
        )
        self._too_small_root = HSplit(
            [
                Window(content=FormattedTextControl(self._too_small_fragments)),
                Window(
                    content=FormattedTextControl(
                        lambda: FormattedText(
                            [("class:footer", " Ctrl+Q exit safely | resize to continue")]
                        )
                    ),
                    height=1,
                ),
            ]
        )
        root = DynamicContainer(self._root_container)
        kwargs: dict[str, Any] = {}
        prompt_output = _prompt_output(output, app_output)
        if prompt_output is _UNUSABLE_OUTPUT:
            raise RuntimeError("the terminal output cannot host the persistent workspace")
        if app_input is not None:
            kwargs["input"] = app_input
        if prompt_output is not None:
            kwargs["output"] = prompt_output
        self._application = Application(
            layout=Layout(root, focused_element=composer),
            key_bindings=self._bindings,
            style=_make_style(no_color),
            full_screen=True,
            mouse_support=True,
            # Static terminal mode redraws only when state changes. A periodic
            # repaint is unnecessary and is a common source of Windows-console
            # flicker during recovery screens.
            min_redraw_interval=0.08 if os.name == "nt" else None,
            refresh_interval=0.1 if self._animate else None,
            **kwargs,
        )
        store.subscribe(self.request_redraw)

    @property
    def application(self) -> Any:
        return self._application

    @property
    def overlay_kind(self) -> str:
        return self._overlay_kind

    def _root_container(self) -> Any:
        columns, rows = self._terminal_size()
        if columns < 80 or rows < 24:
            return self._too_small_root
        if self._overlay_kind == "plan_edit":
            return self._editor_root
        return self._overlay_window if self._overlay_kind else self._main_root

    def _workspace_body_container(self) -> Any:
        columns, _rows = self._terminal_size()
        return self._wide_workspace_body if columns >= 120 else self._narrow_workspace_body

    def _terminal_size(self) -> tuple[int, int]:
        try:
            application = self._application
            size = (
                application.output.get_size()
                if application is not None
                else get_app().output.get_size()
            )
            return int(size.columns), int(size.rows)
        except (AttributeError, RuntimeError, ValueError):
            return 100, 30

    def _too_small_fragments(self) -> Any:
        columns, rows = self._terminal_size()
        return FormattedText(
            [
                ("class:workspace.warning", "\n Terminal too small\n\n"),
                (
                    "class:workspace.assistant",
                    " Resize to at least 80 columns by 24 rows.\n",
                ),
                (
                    "class:workspace.muted",
                    f" Current size: {columns}x{rows}. Work continues safely in the background.",
                ),
            ]
        )

    def _editor_header_fragments(self) -> Any:
        warning = f"\n{self._editor_warning}" if self._editor_warning else ""
        return FormattedText(
            [("class:details.title", f" Edit plan · structured Markdown{warning}")]
        )

    def _editor_footer_fragments(self) -> Any:
        return FormattedText(
            [("class:footer", " Ctrl+S save new revision · Esc keep/discard · Ctrl+Q safe exit")]
        )

    def _palette_container(self) -> Any:
        if not self._palette_open:
            return Window(height=0)
        visible_rows = min(self._palette_page_size(), len(self._palette_matches))
        # One header plus one physical row per command.  The previous
        # container advertised a six-item logical page but allowed
        # prompt_toolkit to shrink it to four physical rows.  The selected
        # command could therefore sit below the clipped viewport and look as
        # if the highlight had disappeared.  Reserve exactly the rows the
        # fragment renderer promises.
        palette_height = max(2, visible_rows + 1)
        return Window(
            content=FormattedTextControl(self._palette_fragments),
            height=Dimension(
                min=palette_height,
                max=palette_height,
                preferred=palette_height,
            ),
            wrap_lines=False,
            always_hide_cursor=True,
        )

    def _palette_page_size(self) -> int:
        """Return a page size that remains fully visible at supported sizes."""

        _columns, rows = self._terminal_size()
        # At the 80x24 minimum the stacked activity area already owns the
        # useful work transcript.  Three commands plus the header fit without
        # clipping; roomier terminals can expose six at once.
        return 3 if rows < 36 else 6

    def _on_buffer_changed(self, _buffer: Any) -> None:
        value = self._buffer.text
        if value:
            self._command_feedback = ""
        normalized = value.strip().casefold()
        if value.casefold().startswith("/access ") and "\n" not in value:
            suffix = normalized.removeprefix("/access").strip()
            self._palette_matches = tuple(
                item
                for item in _ACCESS_COMMAND_CHOICES
                if not suffix or item.name.casefold().endswith(suffix)
            )
            self._palette_open = bool(self._palette_matches)
            self._palette_index = max(
                0,
                min(self._palette_index, max(0, len(self._palette_matches) - 1)),
            )
        elif value.startswith("/") and "\n" not in value:
            query = value.split(maxsplit=1)[0]
            self._palette_matches = matching_commands(query, snapshot=self.store.snapshot())
            self._palette_open = bool(self._palette_matches)
            self._palette_index = max(
                0,
                min(self._palette_index, max(0, len(self._palette_matches) - 1)),
            )
        else:
            self._palette_open = False
            self._palette_matches = ()
            self._palette_index = 0
        self.request_redraw()

    def _open_palette(self) -> None:
        if not self._buffer.text.startswith("/"):
            self._buffer.text = "/"
            self._buffer.cursor_position = 1
        self._palette_matches = matching_commands(
            self._buffer.text.split(maxsplit=1)[0], snapshot=self.store.snapshot()
        )
        self._palette_open = True
        self._palette_index = 0

    def _complete_palette(self, *, execute: bool) -> bool:
        if not self._palette_open or not self._palette_matches:
            return False
        spec = self._palette_matches[self._palette_index]
        availability = command_availability(spec, self.store.snapshot())
        if execute and not availability.enabled:
            self._palette_open = False
            self._buffer.reset()
            self.store.append_transcript(
                "assistant",
                availability.reason or "That command is not available in the current state.",
            )
            return True
        current = self._buffer.text.strip()
        parts = current.split(maxsplit=1)
        has_arguments = len(parts) > 1 and bool(parts[1].strip())
        requires_arguments = bool(spec.arguments and not spec.arguments.startswith("["))
        if execute and spec.name == "/access" and not has_arguments:
            # `/access` is a keyboard picker, not a swallowed optional
            # argument.  Keep the command palette open and replace it with the
            # two explicit session profiles; the next Enter dispatches the
            # highlighted complete command.
            self._buffer.text = "/access "
            self._buffer.cursor_position = len(self._buffer.text)
            self._palette_matches = _ACCESS_COMMAND_CHOICES
            self._palette_index = 0
            self._palette_open = True
            self._command_feedback = "Choose Normal or Full access"
            return True
        if execute and (not requires_arguments or has_arguments):
            value = current if has_arguments else spec.name
            self._buffer.reset()
            self._palette_open = False
            self.on_input(WorkspaceInput(text=value, kind="command"))
            # Make Enter observable immediately. The controller runs on a
            # background thread, so clearing the palette without a receipt
            # looked like a swallowed command whenever dispatch took a beat.
            self.store.observe_user_text(value)
            self.store.append_transcript(
                "user",
                value,
                event_key=f"palette-command:{time.monotonic_ns()}",
            )
            self._command_feedback = f"Command sent: {value}"
            return True
        self._buffer.text = spec.name + (" " if spec.arguments else "")
        self._buffer.cursor_position = len(self._buffer.text)
        self._palette_open = bool(spec.arguments)
        return not execute or not spec.arguments

    def acknowledge_command(self, value: str, *, completed: bool = False) -> None:
        """Replace the immediate palette receipt with truthful controller state."""

        label = "Command completed" if completed else "Running command"
        self._command_feedback = f"{label}: {str(value).strip()}"
        self.request_redraw()

    def open_swarm(
        self,
        snapshot: Mapping[str, Any],
        *,
        tab: str = "agents",
        target: str | None = None,
    ) -> None:
        self._swarm_snapshot = dict(snapshot)
        self._swarm_state = SwarmInspectorState(
            tab=tab if tab in {"agents", "tree"} else "agents"
        )
        if target:
            normalized = str(target).strip().casefold()
            nodes = list(self._swarm_snapshot.get("nodes") or ())
            for index, node in enumerate(nodes):
                node_id = str(_swarm_field(node, "id", "")).casefold()
                title = str(_swarm_field(node, "title", "")).casefold()
                if (
                    normalized in {str(index + 1), node_id, title}
                    or node_id.startswith(normalized)
                ):
                    self._swarm_state.selected_index = index
                    break
        self._overlay_kind = "swarm"
        self._overlay_title = "Specialists"
        self.request_redraw()

    def update_swarm(self, snapshot: Mapping[str, Any]) -> None:
        self._swarm_snapshot = dict(snapshot)
        self._swarm_state.clamp(self._swarm_snapshot)
        self.request_redraw()

    def _activity_timeline_text(self) -> str:
        snapshot = self.store.snapshot()
        lines = [
            f"NOW  {snapshot.runtime_phase.replace('_', ' ').title()} · "
            f"{snapshot.active_operation or snapshot.progress.active_operation or snapshot.current_task or 'Ready'}",
            (
                f"MODEL  {snapshot.model or 'unknown'} · {snapshot.liveness} · "
                f"{_compact_bytes(snapshot.received_bytes)} · "
                f"{snapshot.received_chunks} chunks · {snapshot.received_tokens} tokens"
            ),
        ]
        if snapshot.objective:
            lines.extend(("", f"GOAL  {snapshot.objective}"))
        if snapshot.current_task:
            lines.append(f"TASK  {snapshot.current_task}")
        lines.extend(("", "ACTIVITY"))
        for entry in snapshot.live_timeline:
            stamp = entry.timestamp[11:19] if len(entry.timestamp) >= 19 and "T" in entry.timestamp else "--:--:--"
            lines.append(
                f"{stamp}  {(entry.source or 'HARNESS').upper():<7}  {entry.message}"
            )
            if snapshot.mode is ExperienceMode.ADVANCED and entry.operation:
                lines.append(f"           {entry.state} · {entry.operation}")
        if not snapshot.live_timeline:
            lines.append("No runtime activity has been recorded yet.")
        return "\n".join(lines)

    @staticmethod
    def _tool_entries(snapshot: WorkspaceSnapshot) -> list[Any]:
        return [
            entry
            for entry in snapshot.live_timeline
            if entry.source == "TOOL" or entry.tool or entry.kind.startswith("tool")
        ]

    def _tool_transcript_text(self) -> str:
        entries = self._tool_entries(self.store.snapshot())
        if not entries:
            return "No tool activity has been recorded in this session yet."
        lines = [
            "Tool activity transcript · redacted · newest state is live",
            "",
        ]
        for entry in entries:
            state = str(entry.state or "active").casefold()
            mark = "[x]" if state == "completed" else "[!]" if state == "failed" else "[>]"
            actor = " ".join(str(entry.actor or "agent").replace("_", " ").split()).title()
            label = entry.detail or str(entry.tool or entry.message).replace("_", " ")
            duration = (
                f" · {entry.duration_seconds:.1f}s"
                if entry.duration_seconds is not None
                else ""
            )
            lines.append(f"{mark} {actor} · {state} · {label}{duration}")
            output = str(entry.output or "")
            if output:
                lines.extend(f"    {line}" for line in output.splitlines())
            elif state == "active":
                lines.append("    (waiting for the tool result)")
            lines.append("")
        return "\n".join(lines).rstrip()

    def open_details(self, title: str, value: str, *, kind: str = "details") -> None:
        self._overlay_kind = kind
        self._overlay_title = str(title)
        self._overlay_text = str(value or "(no details recorded)")
        self.request_redraw()

    def open_plan_editor(self, title: str, value: str) -> None:
        self._overlay_kind = "plan_edit"
        self._overlay_title = str(title)
        self._editor_original = str(value)
        self._editor_warning = ""
        self._editor_buffer.text = str(value)
        self._editor_buffer.cursor_position = 0
        try:
            if self._application is not None:
                self._application.layout.focus(self._editor_control)
        except (AttributeError, ValueError):
            pass
        self.request_redraw()

    def open_secret_input(self, provider: str) -> None:
        """Use the existing composer as a masked, non-transcript credential field."""

        self.close_overlay()
        self._palette_open = False
        self._secret_provider = str(provider).strip().casefold()
        self._secret_feedback = ""
        self._buffer.reset()
        try:
            if self._application is not None:
                self._application.layout.focus(self._buffer)
        except (AttributeError, ValueError):
            pass
        self.request_redraw()

    def close_overlay(self) -> None:
        self._overlay_kind = ""
        self._overlay_title = ""
        self._overlay_text = ""
        self._editor_warning = ""
        try:
            if self._application is not None:
                self._application.layout.focus(self._buffer)
        except (AttributeError, ValueError):
            pass
        self.request_redraw()

    def restore_composer(self, text: str, *, mode: str | None = None) -> None:
        """Restore a rejected submission without losing the user's draft."""

        self._buffer.text = str(text)
        self._buffer.cursor_position = len(self._buffer.text)
        if mode:
            self.store.set_composer_mode(mode)
        self.request_redraw()

    def _install_bindings(self) -> None:
        @self._bindings.add("c-e", eager=True)
        def _edit_plan(event: Any) -> None:
            if self._overlay_kind == "plan":
                self.open_plan_editor(self._overlay_title or "Plan", self._overlay_text)
                event.app.invalidate()

        @self._bindings.add("c-s", eager=True)
        def _save_plan(event: Any) -> None:
            if self._overlay_kind != "plan_edit":
                return
            try:
                parse_plan_document(self._editor_buffer.text)
            except PlanDocumentError as exc:
                self._editor_warning = str(exc)
                event.app.invalidate()
                return
            value = self._editor_buffer.text
            self._editor_original = value
            self._editor_warning = "Saving as a new revision…"
            self.on_input(WorkspaceInput(text=value, kind="plan_save"))
            event.app.invalidate()

        @self._bindings.add("f2", eager=True)
        def _toggle_mode(event: Any) -> None:
            self.store.toggle_mode()
            event.app.invalidate()

        @self._bindings.add("f3", eager=True)
        def _choose_model(event: Any) -> None:
            self.on_input(WorkspaceInput(kind="model"))

        @self._bindings.add("f5", eager=True)
        def _open_activity(event: Any) -> None:
            self.open_details(
                "Live workflow activity",
                self._activity_timeline_text(),
                kind="activity",
            )
            event.app.invalidate()

        @self._bindings.add("c-t", eager=True)
        def _open_tool_transcript(event: Any) -> None:
            if self._overlay_kind == "plan_edit":
                return
            self.open_details(
                "Tool activity transcript",
                self._tool_transcript_text(),
                kind="tool_transcript",
            )
            event.app.invalidate()

        @self._bindings.add("f7", eager=True)
        def _open_diff(event: Any) -> None:
            self.on_input(WorkspaceInput(kind="diff"))

        @self._bindings.add("f8", eager=True)
        def _open_folder(event: Any) -> None:
            self.on_input(WorkspaceInput(kind="explorer"))

        @self._bindings.add("f9", eager=True)
        def _open_agents(event: Any) -> None:
            if not self._overlay_kind:
                self.on_input(WorkspaceInput(kind="agents"))
                event.app.invalidate()

        @self._bindings.add("c-k", eager=True)
        def _open_actions(event: Any) -> None:
            if not self._overlay_kind:
                self._open_palette()
                event.app.invalidate()

        @self._bindings.add("/", eager=True)
        def _slash_palette(event: Any) -> None:
            """Open the palette immediately; do not wait for buffer callbacks."""

            if self._overlay_kind == "plan_edit":
                self._editor_buffer.insert_text("/")
                return
            if self._overlay_kind:
                return
            if not self._buffer.text:
                self._open_palette()
            else:
                self._buffer.insert_text("/")
            event.app.invalidate()

        @self._bindings.add("?", eager=True)
        def _show_help(event: Any) -> None:
            if self._overlay_kind == "plan_edit":
                self._editor_buffer.insert_text("?")
                return
            if self._buffer.text:
                self._buffer.insert_text("?")
                return
            if self.store.active_attention() is not None:
                self.store.set_attention_feedback(
                    "Arrows move; Enter uses the safe default; Esc backs out safely."
                )
                return
            if self._overlay_kind:
                return
            snapshot = self.store.snapshot()
            state = "running" if snapshot.running else str(snapshot.status or "idle")
            self.open_details(
                "Keyboard help",
                "\n".join(
                    (
                        f"Current context: {snapshot.workflow_mode.upper()} | {state}",
                        "",
                        "Essential",
                        "  / or Ctrl+K   command palette",
                        "  Arrows/Enter  navigate and select",
                        "  Esc           close the deepest view or request a safe pause",
                        "  Ctrl+Q        exit only at a safe checkpoint",
                        "",
                        "Inspect",
                        "  Ctrl+T tool transcript | F5 activity | F7 diff | F8 project folder",
                        "  F9 agents | /live | /advanced-tracing",
                        "",
                        "Session",
                        "  F2 Advanced/Simple | F3 model | /access normal|full",
                        "  /settings opens the complete configuration hub",
                    )
                ),
                kind="help",
            )
            event.app.invalidate()

        @self._bindings.add("pageup", eager=True)
        def _transcript_up(event: Any) -> None:
            if self._overlay_kind == "plan_edit":
                self._editor_buffer.cursor_up(count=8)
                event.app.invalidate()
                return
            if self._overlay_kind == "swarm":
                self._swarm_state.move(self._swarm_snapshot, -8)
                event.app.invalidate()
                return
            if self._overlay_kind:
                self._overlay_window.vertical_scroll = max(
                    0, int(self._overlay_window.vertical_scroll) - 8
                )
                event.app.invalidate()
                return
            self._follow_transcript = False
            self._transcript_window.vertical_scroll = max(
                0, int(self._transcript_window.vertical_scroll) - 8
            )
            event.app.invalidate()

        @self._bindings.add("pagedown", eager=True)
        def _transcript_down(event: Any) -> None:
            if self._overlay_kind == "plan_edit":
                self._editor_buffer.cursor_down(count=8)
                event.app.invalidate()
                return
            if self._overlay_kind == "swarm":
                self._swarm_state.move(self._swarm_snapshot, 8)
                event.app.invalidate()
                return
            if self._overlay_kind:
                self._overlay_window.vertical_scroll += 8
                event.app.invalidate()
                return
            self._transcript_window.vertical_scroll += 8
            snapshot = self.store.snapshot()
            width = self._current_width()
            estimated_lines = sum(
                max(2, (len(entry.text) // max(20, width - 4)) + entry.text.count("\n") + 2)
                for entry in snapshot.transcript
            )
            try:
                visible_lines = max(3, get_app().output.get_size().rows - 17)
            except (AttributeError, RuntimeError, ValueError):
                visible_lines = 8
            if self._transcript_window.vertical_scroll + visible_lines >= estimated_lines:
                self._follow_transcript = True
                self._transcript_window.vertical_scroll = 10**9
            event.app.invalidate()

        @self._bindings.add("end", eager=True)
        def _transcript_end(event: Any) -> None:
            if self._overlay_kind == "plan_edit":
                self._editor_buffer.cursor_position = len(self._editor_buffer.text)
                event.app.invalidate()
                return
            if self.store.active_attention() is not None:
                snapshot = self.store.snapshot()
                if snapshot.attention is not None and snapshot.attention.options:
                    self.store.select_attention_index(len(snapshot.attention.options) - 1)
            else:
                self._follow_transcript = True
                self._transcript_window.vertical_scroll = 10**9
            event.app.invalidate()

        @self._bindings.add("home", eager=True)
        def _attention_home(event: Any) -> None:
            if self._overlay_kind == "plan_edit":
                self._editor_buffer.cursor_position = 0
                event.app.invalidate()
                return
            snapshot = self.store.snapshot()
            if snapshot.attention is not None and snapshot.attention.options:
                self.store.select_attention_index(0)
            else:
                self._buffer.cursor_position = 0
            event.app.invalidate()

        @self._bindings.add("up", eager=True)
        def _attention_up(event: Any) -> None:
            if self._palette_open and self._palette_matches:
                self._palette_index = (self._palette_index - 1) % len(self._palette_matches)
                event.app.invalidate()
            elif self.store.active_attention() is not None:
                self.store.move_attention(-1)
                event.app.invalidate()
            elif self._overlay_kind == "plan_edit":
                self._editor_buffer.cursor_up(count=1)
                event.app.invalidate()
            elif self._overlay_kind == "swarm":
                self._swarm_state.move(self._swarm_snapshot, -1)
                event.app.invalidate()

        @self._bindings.add("down", eager=True)
        def _attention_down(event: Any) -> None:
            if self._palette_open and self._palette_matches:
                self._palette_index = (self._palette_index + 1) % len(self._palette_matches)
                event.app.invalidate()
            elif self.store.active_attention() is not None:
                self.store.move_attention(1)
                event.app.invalidate()
            elif self._overlay_kind == "plan_edit":
                self._editor_buffer.cursor_down(count=1)
                event.app.invalidate()
            elif self._overlay_kind == "swarm":
                self._swarm_state.move(self._swarm_snapshot, 1)
                event.app.invalidate()

        @self._bindings.add("left", eager=True)
        def _attention_left(event: Any) -> None:
            if self.store.active_attention() is not None:
                self.store.move_attention(-1)
                event.app.invalidate()
            elif self._overlay_kind == "plan_edit":
                self._editor_buffer.cursor_left(count=1)
            elif self._overlay_kind == "swarm":
                self._swarm_state.select_tab("agents")
                event.app.invalidate()
            else:
                self._buffer.cursor_left(count=1)

        @self._bindings.add("right", eager=True)
        def _attention_right(event: Any) -> None:
            if self.store.active_attention() is not None:
                self.store.move_attention(1)
                event.app.invalidate()
            elif self._overlay_kind == "plan_edit":
                self._editor_buffer.cursor_right(count=1)
            elif self._overlay_kind == "swarm":
                self._swarm_state.select_tab("tree")
                event.app.invalidate()
            else:
                self._buffer.cursor_right(count=1)

        @self._bindings.add("enter", eager=True)
        def _submit(event: Any) -> None:
            if self._overlay_kind == "plan_edit":
                self._editor_buffer.insert_text("\n")
                return
            if self._secret_provider:
                value = self._buffer.text.strip()
                if not value:
                    self._secret_feedback = "API key cannot be empty. Esc cancels without saving."
                    event.app.invalidate()
                    return
                provider = self._secret_provider
                self._secret_provider = ""
                self._secret_feedback = ""
                self._buffer.reset()
                self.on_input(
                    WorkspaceInput(text=value, kind="api_key", target=provider)
                )
                return
            value = self._buffer.text.strip()
            attention = self.store.active_attention()
            if self._palette_open and self._complete_palette(execute=True):
                event.app.invalidate()
                return
            if attention is not None and value:
                command_name = value.casefold().split(maxsplit=1)[0].replace(":", "/", 1)
                if command_name in {
                    "/stop", "/pause", "/resume", "/live", "/advanced-tracing"
                }:
                    # Control and recovery commands must remain usable even
                    # while an approval owns the normal composer. Otherwise
                    # the UI can instruct the user to open/stop and then
                    # reject the exact command it advertised.
                    self._buffer.reset()
                    self.on_input(WorkspaceInput(text=value))
                    return
            if attention is not None:
                if value and attention.allow_custom:
                    self._buffer.reset()
                    self.store.resolve_attention("custom", text=value)
                elif not value:
                    self.store.resolve_selected_attention()
                else:
                    normalized = value.casefold().lstrip("/").strip()
                    if attention.kind.value == "approval" and normalized in {
                        "allow", "approve", "approved", "yes", "y", "allow once",
                    }:
                        self._buffer.reset()
                        key = next(
                            (item.key for item in attention.options
                             if item.value in {"allow_once", "allow_session", "allow", "yes"}
                             or item.key in {"allow", "approve", "yes"}),
                            "",
                        )
                        if key:
                            self.store.resolve_attention(key)
                        else:
                            self.store.set_attention_feedback("Allow is not available for this action.")
                    elif attention.kind.value == "approval" and normalized in {
                        "deny", "reject", "rejected", "no", "n", "cancel",
                    }:
                        self._buffer.reset()
                        key = next(
                            (item.key for item in attention.options
                             if item.value in {"deny", "cancel", "no"}
                             or item.key in {"deny", "cancel", "no"}),
                            "",
                        )
                        if key:
                            self.store.resolve_attention(key)
                        else:
                            self.store.set_attention_feedback("Deny is not available for this action.")
                    else:
                        self.store.set_attention_feedback(
                            "This decision does not accept free text. Use Allow/Deny, a shown shortcut, or clear the input."
                        )
                return
            if self._overlay_kind == "swarm":
                self._swarm_state.prompt_expanded = not self._swarm_state.prompt_expanded
                event.app.invalidate()
                return
            if self._overlay_kind == "chat":
                if value:
                    self.close_overlay()
                    self._buffer.reset()
                    self.on_input(WorkspaceInput(text=value))
                return
            if self._overlay_kind:
                return
            if value:
                self._buffer.reset()
                self.on_input(WorkspaceInput(text=value))

        @self._bindings.add("tab", eager=True)
        def _queue(event: Any) -> None:
            if self._overlay_kind == "plan_edit":
                self._editor_buffer.insert_text("    ")
                return
            if self._overlay_kind == "swarm":
                self._swarm_state.select_tab(
                    "tree" if self._swarm_state.tab == "agents" else "agents"
                )
                event.app.invalidate()
                return
            if self._palette_open:
                self._complete_palette(execute=False)
                event.app.invalidate()
                return
            snapshot = self.store.snapshot()
            value = self._buffer.text.strip()
            if snapshot.mode is ExperienceMode.ADVANCED and snapshot.running and value:
                self._buffer.reset()
                self.on_input(
                    WorkspaceInput(text=value, queued=True, mode=snapshot.workflow_mode)
                )
                return
            if value:
                self._buffer.insert_text("\t")

        @self._bindings.add("c-c", eager=True)
        def _interrupt(event: Any) -> None:
            if self._secret_provider:
                self._secret_provider = ""
                self._secret_feedback = ""
                self._buffer.reset()
                event.app.invalidate()
            elif self.store.active_attention() is not None:
                self.store.cancel_attention()
            elif self._overlay_kind:
                self.close_overlay()
            elif self._palette_open:
                self._palette_open = False
                event.app.invalidate()
            elif self.store.snapshot().running:
                self.on_interrupt()
            elif self._buffer.text:
                self._buffer.reset()

        @self._bindings.add("escape", eager=True)
        def _back_or_interrupt(event: Any) -> None:
            if self._secret_provider:
                self._secret_provider = ""
                self._secret_feedback = ""
                self._buffer.reset()
                event.app.invalidate()
            elif self.store.active_attention() is not None:
                self._buffer.reset()
                self.store.cancel_attention()
            elif self._overlay_kind == "plan_edit":
                if self._editor_buffer.text != self._editor_original and not self._editor_warning.startswith("Unsaved"):
                    self._editor_warning = "Unsaved edits · press Esc again to discard, or Ctrl+S to save"
                    event.app.invalidate()
                else:
                    self.close_overlay()
            elif self._overlay_kind:
                self.close_overlay()
            elif self._palette_open:
                self._palette_open = False
                event.app.invalidate()
            elif self.store.snapshot().running:
                self.on_interrupt()
            elif self._buffer.text:
                self._buffer.reset()

        @self._bindings.add("c-q", eager=True)
        def _exit(event: Any) -> None:
            if self.on_exit() is not False:
                event.app.exit(result=None)

        for key in tuple("123456789") + tuple("abcdefghijklmnopqrstuvwxyz"):
            def _shortcut(event: Any, pressed: str = key) -> None:
                request = self.store.active_attention()
                if request is None:
                    if self._overlay_kind == "plan_edit":
                        self._editor_buffer.insert_text(pressed)
                        return
                    if self._overlay_kind == "chat":
                        self.close_overlay()
                        self._buffer.insert_text(pressed)
                        return
                    if self._overlay_kind == "swarm":
                        if pressed == "r":
                            self.on_input(WorkspaceInput(kind="overlay_refresh"))
                        return
                    if self._overlay_kind:
                        return
                    self._buffer.insert_text(pressed)
                    return
                if self._buffer.text or (request.allow_custom and not pressed.isdigit()):
                    self._buffer.insert_text(pressed)
                    return
                if request.kind.value == "approval":
                    aliases = {
                        "a": {"allow_once", "allow_session", "allow", "yes"},
                        "d": {"deny", "cancel", "no"},
                    }
                    targets = aliases.get(pressed.casefold())
                    if targets:
                        match = next(
                            (option for option in request.options
                             if option.key in targets or option.value in targets),
                            None,
                        )
                        if match is not None:
                            self.store.resolve_attention(match.key)
                            return
                match = next(
                    (
                        option
                        for index, option in enumerate(request.options, 1)
                        if option.shortcut.casefold() == pressed.casefold()
                        or str(index) == pressed
                    ),
                    None,
                )
                if match is not None:
                    self.store.resolve_attention(match.key)
                elif not request.allow_custom:
                    self.store.set_attention_feedback(
                        f"{pressed!r} is not a valid choice. Use a shown shortcut or arrow keys."
                    )

            self._bindings.add(key, eager=True)(_shortcut)

    def _palette_fragments(self) -> Any:
        page_size = self._palette_page_size()
        total = len(self._palette_matches)
        start = max(
            0,
            min(self._palette_index - page_size // 2, max(0, total - page_size)),
        )
        end = min(total, start + page_size)
        position = f" · {start + 1}-{end} of {total}" if total else ""
        fragments: list[tuple[str, str]] = [
            (
                "class:workspace.command.title",
                f" Commands{position}  ↑↓ select · Tab complete · Enter run · Esc close\n",
            )
        ]
        for index in range(start, end):
            spec = self._palette_matches[index]
            selected = index == self._palette_index
            availability = command_availability(spec, self.store.snapshot())
            style = (
                "class:workspace.command.selected"
                if selected
                else "class:workspace.command"
                if availability.enabled
                else "class:workspace.muted"
            )
            suffix = f" {spec.arguments}" if spec.arguments else ""
            marker = "›" if selected and terminal_supports_unicode(self.output) else ">" if selected else " "
            fragments.append((style, f" {marker} {spec.name}{suffix}"))
            description = spec.description
            if not availability.enabled and availability.reason:
                description += f" · Locked: {availability.reason}"
            # Keep the complete selected row highlighted, not only the
            # command token.  The marker also preserves focus in NO_COLOR and
            # low-contrast terminal themes.
            description_style = style if selected else "class:workspace.muted"
            fragments.append((description_style, f"  {description}\n"))
        if not self._palette_matches:
            fragments.append(("class:workspace.muted", "  No matching command\n"))
        return FormattedText(fragments)

    def _overlay_fragments(self) -> Any:
        width = self._current_width()
        try:
            height = max(16, int(get_app().output.get_size().rows) - 1)
        except (AttributeError, RuntimeError, ValueError):
            height = 32
        if self._overlay_kind == "swarm":
            body = render_swarm_inspector(
                self._swarm_snapshot,
                self._swarm_state,
                width=max(60, width - 1),
                height=height,
                unicode=terminal_supports_unicode(self.output),
                tick=int(time.monotonic() * 8),
                animate=self._animate,
            )
            fragments: list[tuple[str, str]] = []
            for line in body.splitlines():
                normalized = line.casefold()
                style = (
                    "class:details.title" if line.startswith("SWARM INSPECTOR")
                    else "class:workspace.error" if any(
                        token in normalized
                        for token in (" failed", " blocked", " attention", " uncertain")
                    )
                    else "class:workspace.success" if " completed" in normalized or " done" in normalized
                    else "class:workspace.agent" if any(
                        token in normalized
                        for token in (" running", " working", " reviewing", " testing")
                    )
                    else "class:workspace.muted" if line.startswith(("Path  ", "model ", "tokens ", "Last  "))
                    else "class:details.body"
                )
                fragments.append((style, line + "\n"))
            return FormattedText(fragments)
        if self._overlay_kind == "diff":
            fragments: list[tuple[str, str]] = [
                ("class:details.title", (self._overlay_title or "Project changes") + "\n"),
                ("class:workspace.muted", ("─" if terminal_supports_unicode(self.output) else "-") * max(8, width - 1) + "\n"),
            ]
            for line in self._overlay_text.splitlines() or [""]:
                style = (
                    "class:workspace.success"
                    if line.startswith("+") and not line.startswith("+++")
                    else "class:workspace.error"
                    if line.startswith("-") and not line.startswith("---")
                    else "class:workspace.actor.tool"
                    if line.startswith(("diff --git", "@@", "+++", "---"))
                    else "class:details.body"
                )
                fragments.append((style, line + "\n"))
            fragments.append(("class:footer", "Esc close · F7 refresh · Ctrl+Q exit safely"))
            return FormattedText(fragments)
        if self._overlay_kind == "ultra_details":
            fragments = [
                ("class:details.title", (self._overlay_title or "Execution details") + "\n"),
            ]
            for line in self._overlay_text.splitlines() or [""]:
                stripped = line.strip()
                if stripped == "ACTIVE AGENTS":
                    style = "class:workspace.agent"
                elif stripped == "PLAN":
                    style = "class:workspace.plan"
                elif stripped in {"LATEST TOOL", "LATEST PROJECT DIFF"}:
                    style = "class:workspace.actor.tool"
                elif stripped in {"ACTIVITY", "REDACTED REASONING SUMMARIES"}:
                    style = "class:workspace.queue"
                elif line.startswith("+") and not line.startswith("+++"):
                    style = "class:workspace.success"
                elif line.startswith("-") and not line.startswith("---"):
                    style = "class:workspace.error"
                elif line.startswith(("diff --git", "@@", "+++", "---")):
                    style = "class:workspace.actor.tool"
                elif " blocked" in line.casefold() or " failed" in line.casefold():
                    style = "class:workspace.error"
                elif " completed" in line.casefold():
                    style = "class:workspace.success"
                else:
                    style = "class:details.body"
                fragments.append((style, line + "\n"))
            return FormattedText(fragments)
        title = self._overlay_title or "Details"
        rule = "─" if terminal_supports_unicode(self.output) else "-"
        lines = [title, rule * max(8, width - 1)]
        for paragraph in self._overlay_text.splitlines() or [""]:
            lines.extend(textwrap.wrap(paragraph, width=max(20, width - 3)) or [""])
        controls = (
            "Ctrl+E edit · Esc close · Ctrl+Q exit safely"
            if self._overlay_kind == "plan"
            else "Esc close · Ctrl+Q exit safely"
        )
        lines.extend((rule * max(8, width - 1), controls))
        return FormattedText(
            [
                ("class:details.title", lines[0] + "\n"),
                ("class:details.body", "\n".join(lines[1:])),
            ]
        )

    def _header_fragments(self) -> Any:
        snapshot = self.store.snapshot()
        mode = _workspace_copy(snapshot.locale, snapshot.mode.value).upper()
        workflow = _workflow_mode_label(snapshot.workflow_mode)
        route = str(snapshot.route or "pending").upper()
        strategy = str(snapshot.execution_strategy or "pending").upper()
        project = os.path.basename(snapshot.workspace.rstrip("/\\")) or "GA3BAD"
        phase = (
            snapshot.progress.phase.replace("_", " ").title()
            if snapshot.progress.phase
            else snapshot.status
        )
        phase = str(phase).replace("_", " ").title()
        try:
            width = max(24, get_app().output.get_size().columns)
        except (AttributeError, RuntimeError, ValueError):
            width = 100
        show_view = width >= 100
        left = f" {project}  Mode {workflow} · Route {route} · Execution {strategy}"
        if show_view:
            left += f" · View {mode}"
        # Preserve operational state at the 80-column minimum. View mode and
        # model identity are progressively disclosed when width allows them.
        status_text = f"Status {phase}"
        model_suffix = f" · {snapshot.model}" if width >= 120 and snapshot.model else ""
        right = status_text + model_suffix
        remaining = max(0, width - len(left) - 1)
        if len(right) > remaining:
            right = status_text if len(status_text) <= remaining else textwrap.shorten(
                status_text,
                width=max(1, remaining),
                placeholder="…",
            )
        gap = " " * max(1, width - len(left) - len(right))
        fragments = [
            (
                "class:workspace.ultra"
                if snapshot.workflow_mode in {"execution", "ultra-plan", "working", "ultra", "plan"}
                else "class:workspace.project",
                f" {project}  Mode ",
            ),
            (
                "class:workspace.ultra"
                if snapshot.workflow_mode in {"execution", "ultra-plan", "working", "ultra", "plan"}
                else "class:workspace.mode",
                workflow,
            ),
            ("class:workspace.muted", " · Route "),
            ("class:workspace.queue", route),
            ("class:workspace.muted", " · Execution "),
            ("class:workspace.plan", strategy),
        ]
        if show_view:
            fragments.extend(
                [
                    ("class:workspace.muted", " · View "),
                    ("class:workspace.mode", mode),
                ]
            )
        fragments.append(("class:workspace.phase", gap + right))
        return FormattedText(fragments)

    def _transcript_fragments(self) -> Any:
        snapshot = self.store.snapshot()
        fragments: list[tuple[Any, ...]] = []
        if not snapshot.transcript:
            fragments.append(("class:workspace.muted", "\n Ready — describe what you want to build.\n"))
        for entry in snapshot.transcript[-80:]:
            rendered = entry.text
            if snapshot.mode is ExperienceMode.SIMPLE and (
                len(rendered) > 2_000 or rendered.count("\n") >= 12
            ):
                first_lines = [line for line in rendered.splitlines() if line.strip()][:2]
                preview = "\n ".join(first_lines)[:500]
                rendered = (
                    f"{preview}\n … {len(entry.text):,} chars collapsed "
                    f"· inspect in /advanced-tracing ({entry.id})"
                )
            if entry.role == "user":
                fragments.extend(
                    (("class:workspace.user", f"\n {_workspace_copy(snapshot.locale, 'you')}\n"), ("class:workspace.assistant", f" {rendered}\n"))
                )
            else:
                fragments.extend(
                    (("class:workspace.mode", "\n GA3BAD\n"), ("class:workspace.assistant", f" {rendered}\n"))
                )
        if snapshot.mode is ExperienceMode.ADVANCED and snapshot.advanced_log:
            fragments.append(("class:workspace.muted", f"\n {_workspace_copy(snapshot.locale, 'details')}\n"))
            fragments.extend(
                ("class:workspace.muted", f" · {line}\n")
                for line in snapshot.advanced_log[-10:]
                if not line.startswith("sleep.auto_choice:")
            )
        if snapshot.mode is ExperienceMode.ADVANCED and snapshot.sleep_log:
            fragments.append(("class:workspace.muted", "\n Full access automatic choices\n"))
            fragments.extend(
                ("class:workspace.muted", f" · {line}\n") for line in snapshot.sleep_log
            )
        return FormattedText(fragments)

    def _transcript_cursor_position(self) -> Any:
        """Anchor a following transcript to its newest rendered line.

        A non-focusable ``FormattedTextControl`` otherwise reports its cursor at
        the first line, and prompt_toolkit can silently clamp a manually large
        ``vertical_scroll`` back to the top during a resize/redraw. Returning a
        hidden end cursor makes completion and error handoffs remain visible;
        PageUp disables following and returns ``None`` so manual inspection is
        still stable.
        """

        if not self._follow_transcript or Point is None:
            return None
        rendered = self._transcript_fragments()
        text = "".join(
            str(fragment[1])
            for fragment in rendered
            if isinstance(fragment, tuple) and len(fragment) >= 2
        )
        lines = text.split("\n")
        return Point(x=len(lines[-1]) if lines else 0, y=max(0, len(lines) - 1))

    @staticmethod
    def _activity_actor_style(actor: str) -> str:
        normalized = str(actor).casefold()
        if any(token in normalized for token in ("review", "critic")):
            return "class:workspace.actor.reviewer"
        if any(token in normalized for token in ("test", "verify", "quality")):
            return "class:workspace.actor.test"
        if any(token in normalized for token in ("architect", "plan")):
            return "class:workspace.actor.architect"
        return "class:workspace.actor.implementer"

    @staticmethod
    def _command_fragments(value: str) -> list[tuple[str, str]]:
        fragments: list[tuple[str, str]] = []
        command_seen = False
        after_pipe = False
        for token in re.split(r"(\s+)", str(value)):
            if not token:
                continue
            stripped = token.strip()
            if not stripped:
                fragments.append(("class:workspace.assistant", token))
                continue
            if stripped in {"|", "&&", "||", ";"}:
                style = "class:workspace.command.pipe"
                after_pipe = True
            elif stripped.startswith("-"):
                style = "class:workspace.command.flag"
            elif not command_seen or after_pipe:
                style = "class:workspace.command.binary"
                command_seen = True
                after_pipe = False
            else:
                style = "class:workspace.assistant"
            fragments.append((style, token))
        return fragments

    def _tool_activity_block_fragments(
        self,
        entry: Any,
        *,
        width: int,
        compact: bool,
    ) -> list[tuple[str, str]]:
        state = str(entry.state or "active").casefold()
        unicode = terminal_supports_unicode(self.output)
        active_for = (
            0.0
            if entry.started_at is None
            else max(0.0, time.monotonic() - entry.started_at)
        )
        animate = self._animate and state == "active" and active_for >= 0.2
        pulse = ("·", "∙", "●", "∙") if unicode else (".", "o", "O", "o")
        marker = (
            pulse[int(time.monotonic() * 8) % len(pulse)]
            if animate
            else "●" if state == "completed" and unicode
            else "+" if state == "completed"
            else "■" if state == "failed" and unicode
            else "!" if state == "failed"
            else "!" if state in {"waiting", "paused"}
            else "○" if unicode
            else "o"
        )
        marker_style = (
            "class:workspace.success" if state == "completed"
            else "class:workspace.error" if state == "failed"
            else "class:workspace.warning" if state in {"waiting", "paused"}
            else "class:workspace.actor.tool"
        )
        tool = str(entry.tool or entry.message or "operation")
        is_command = tool in {"run_bash", "run_command", "shell_command", "start_process"}
        verb = (
            "Running" if state == "active" and is_command
            else "Using" if state == "active"
            else "Ran" if state == "completed" and is_command
            else "Used" if state == "completed"
            else "Awaiting approval for" if state in {"waiting", "paused"}
            else "Failed"
        )
        actor = " ".join(str(entry.actor or "agent").replace("_", " ").split()).title()
        detail = str(entry.detail or "")
        label = detail if is_command and detail else tool.replace("_", " ")
        if detail and not is_command:
            label += f" · {detail}"
        duration = (
            f" · {entry.duration_seconds:.1f}s"
            if entry.duration_seconds is not None and entry.duration_seconds >= 0.1
            else ""
        )
        fragments: list[tuple[str, str]] = [
            (marker_style, f" {marker} "),
            (self._activity_actor_style(actor), f"{actor} "),
            ("class:workspace.muted", f"· {verb} "),
        ]
        if is_command and detail:
            fragments.extend(self._command_fragments(label))
        else:
            fragments.append(("class:workspace.assistant", label))
        if duration:
            fragments.append(("class:workspace.activity.meta", duration))
        fragments.append(("", "\n"))

        preview = tuple(entry.output_preview or ())
        preview_limit = 1 if compact else 2
        shown = preview[:preview_limit]
        branch = "└" if unicode else "\\"
        if shown:
            for line in shown:
                output_style = (
                    "class:workspace.error" if state == "failed"
                    else "class:workspace.muted"
                )
                fragments.append(("class:workspace.activity.meta", f"   {branch} "))
                fragments.append((output_style, _fit(line or "(empty line)", max(12, width - 6)).rstrip() + "\n"))
        elif state == "active":
            fragments.append((
                "class:workspace.activity.meta",
                f"   {branch} waiting for result · agent remains active\n",
            ))
        elif state in {"waiting", "paused"}:
            fragments.append((
                "class:workspace.activity.meta",
                f"   {branch} waiting for your decision · no failure recorded\n",
            ))
        hidden = max(0, int(entry.hidden_lines or 0) + max(0, len(preview) - len(shown)))
        if hidden:
            ellipsis = "…" if unicode else "..."
            fragments.append((
                "class:workspace.activity.meta",
                f"     {ellipsis} +{hidden} lines · Ctrl+T transcript\n",
            ))
        return fragments

    def _event_activity_block_fragments(
        self,
        entry: Any,
        *,
        width: int,
        compact: bool,
    ) -> list[tuple[str, str]]:
        """Render one observable harness/model/process event as a live step."""

        state = str(entry.state or "active").casefold()
        marker = "+" if state == "completed" else "!" if state == "failed" else ">"
        marker_style = (
            "class:workspace.success" if state == "completed"
            else "class:workspace.error" if state == "failed"
            else "class:workspace.queue"
        )
        source = str(entry.source or "HARNESS").upper()
        actor = " ".join(str(entry.actor or "").replace("_", " ").replace("-", " ").split())
        actor_label = actor.title() if actor else {
            "HARNESS": "System",
            "MODEL": "Model",
            "PROCESS": "Process",
            "AGENT": "Worker",
            "USER": "You",
        }.get(source, source.title())
        message = " ".join(str(entry.message or entry.operation or "Working").split())
        fragments: list[tuple[str, str]] = [
            (marker_style, f" {marker} "),
            (self._activity_actor_style(actor_label), f"{actor_label} "),
            ("class:workspace.muted", "· "),
            ("class:workspace.assistant", _fit(message, max(12, width - len(actor_label) - 6)).rstrip() + "\n"),
        ]
        supporting = " ".join(str(entry.operation or "").split())
        if supporting and supporting.casefold() != message.casefold():
            fragments.append((
                "class:workspace.activity.meta",
                f"   \\ {_fit(supporting, max(12, width - 6)).rstrip()}\n",
            ))
        detail = " ".join(str(entry.detail or "").split())
        if detail and not compact:
            fragments.append((
                "class:workspace.muted",
                f"     {_fit(detail, max(12, width - 7)).rstrip()}\n",
            ))
        return fragments

    def _live_activity_fragments(self) -> Any:
        """Render a truthful live rail without exposing model scratch work."""

        snapshot = self.store.snapshot()
        # Use the same size source as the responsive container. This keeps
        # the rail contents and the actual wide/narrow layout in agreement,
        # including during resize events and deterministic PTY tests.
        terminal_width, terminal_height = self._terminal_size()
        wide = terminal_width >= 120
        width = min(54, max(34, terminal_width - 2)) if wide else max(34, terminal_width - 2)
        fragments: list[tuple[str, str]] = [
            ("class:workspace.stage.active", " NOW\n"),
        ]
        # Keep a permission boundary visible even if the terminal is narrow or
        # the attention window is pushed below the fold by a long activity rail.
        # The real AttentionRequest remains the interactive source of truth;
        # this is a redundant, high-salience affordance, not a second state.
        if snapshot.attention is not None and snapshot.attention.kind.value == "approval":
            request = snapshot.attention
            fragments.append(("class:workspace.attention", " APPROVAL REQUIRED\n"))
            fragments.append((
                "class:workspace.assistant",
                f" {_fit(request.title, width).rstrip()}\n",
            ))
            if request.message:
                fragments.append((
                    "class:workspace.muted",
                    f" {_fit(request.message, width).rstrip()}\n",
                ))
            fragments.append((
                "class:workspace.queue",
                " Decision required in Workspace / Open Web / terminal keys are emergency fallback (/allow or /deny)\n",
            ))
        phase = str(snapshot.runtime_phase or snapshot.progress.phase or "ready").replace("_", " ").title()
        operation = (
            snapshot.active_operation
            or snapshot.progress.active_operation
            or snapshot.current_task
            or "Ready for the next request"
        )
        now_lines = textwrap.wrap(
            f"{phase} / {' '.join(str(operation).split())}",
            width=max(24, width - 1),
        )[:2]
        fragments.append((
            "class:workspace.assistant",
            " " + "\n ".join(now_lines or [phase]) + "\n",
        ))

        signal_age = (
            max(0, int(time.time() - snapshot.last_signal_at))
            if snapshot.last_signal_at is not None else None
        )
        liveness = str(snapshot.liveness or "ready")
        structured_request = "structured response" in str(
            snapshot.active_operation or snapshot.progress.active_operation or ""
        ).casefold()
        if liveness == "receiving":
            evidence = (
                f"Receiving · {_compact_bytes(snapshot.received_bytes)} · "
                f"{snapshot.received_chunks} chunks"
            )
        elif liveness == "processing_response":
            evidence = "Response received · validating"
        elif liveness == "server_processing":
            evidence = "Ollama is actively generating · structured response is atomic"
        elif liveness == "network_unavailable":
            local_runner = snapshot.resources.execution_class != "cloud"
            evidence = (
                "Local model runner unavailable · saved stage unchanged"
                if local_runner
                else "Internet/provider unavailable · saved stage unchanged"
            )
        elif liveness == "request_sent":
            evidence = "Request open · no response bytes yet"
        elif liveness == "stalled":
            evidence = "No fresh runtime signal · inspect or retry"
        elif liveness in {"client_active", "waiting"}:
            evidence = "Worker heartbeat active"
        elif liveness == "paused":
            evidence = "Paused at a saved checkpoint"
        elif liveness == "completed":
            evidence = "Workflow completed"
        else:
            evidence = "Ready"
        if signal_age is not None and liveness not in {"ready", "completed"}:
            evidence += f" · signal {signal_age}s ago"
        if structured_request and liveness == "request_sent":
            evidence = "Structured response open - no content tokens yet"
        if snapshot.mode is ExperienceMode.ADVANCED and liveness not in {"ready", "completed"}:
            evidence += (
                f" - bytes {_compact_bytes(snapshot.received_bytes)}"
                f" - chunks {snapshot.received_chunks}"
                f" - tokens {snapshot.received_tokens}"
            )
        elif (
            snapshot.mode is ExperienceMode.SIMPLE
            and liveness in {"request_sent", "receiving", "processing_response", "client_active"}
        ):
            evidence += " - Toggle Advanced (F2) to see verified bytes/chunks/tokens"
        fragments.append((
            "class:workspace.error" if liveness in {"stalled", "network_unavailable"} else "class:workspace.muted",
            f" {_fit(evidence, width).rstrip()}\n",
        ))

        swarm = snapshot.swarm
        if swarm.total:
            fragments.append((
                "class:workspace.agent",
                (
                    f"\n AGENTS · {swarm.total} total · {swarm.running + swarm.reviewing} active"
                    f" · {swarm.completed} complete\n"
                ),
            ))
            pulse = ("·", "∙", "●", "∙") if terminal_supports_unicode(self.output) else (".", "o", "O", "o")
            active_mark = (
                pulse[int(time.monotonic() * 8) % len(pulse)]
                if self._animate
                else ">"
            )
            if swarm.agent_lines:
                visible_agents = 4 if wide else 3
                for agent in swarm.agent_lines[-visible_agents:]:
                    status = str(agent.status or "queued").casefold()
                    active = status in {
                        "running", "in_progress", "planning", "testing",
                        "reviewing", "verifying", "fixing", "integrating", "recovering",
                    }
                    mark = (
                        active_mark if active
                        else "✓" if status in {"completed", "done", "recovered"}
                        else "!" if status in {"failed", "blocked", "uncertain"}
                        else "○"
                    )
                    style = (
                        "class:workspace.error"
                        if status in {"failed", "blocked", "uncertain"}
                        else "class:workspace.success"
                        if status in {"completed", "done", "recovered"}
                        else "class:workspace.agent"
                    )
                    detail = agent.task or agent.phase or status.replace("_", " ")
                    identity = agent.display_name or agent.role
                    if agent.id:
                        short_id = agent.id if len(agent.id) <= 12 else agent.id[-6:]
                        identity += f" · {short_id}"
                    fragments.append((
                        style,
                        f" {mark} {_fit(f'{identity} · {status.replace('_', ' ')} · {detail}', max(12, width - 3)).rstrip()}\n",
                    ))
                    if wide and agent.summary:
                        fragments.append((
                            "class:workspace.muted",
                            f"   └ {_fit(agent.summary, max(12, width - 6)).rstrip()}\n",
                        ))
            else:
                labels = swarm.active_labels or (
                    f"{swarm.running} running · {swarm.reviewing} reviewing",
                )
                for label in labels[: (3 if wide else 1)]:
                    fragments.append((
                        "class:workspace.agent",
                        f" {active_mark} {_fit(label, max(12, width - 3)).rstrip()}\n",
                    ))
            if swarm.blocked:
                fragments.append((
                    "class:workspace.error",
                    f" ! {swarm.blocked} unresolved branch{'es' if swarm.blocked != 1 else ''} · F9 details · /live actions\n",
                ))

        if wide:
            if snapshot.objective:
                fragments.extend((
                    ("class:workspace.project", "\n CURRENT WORK\n"),
                    ("class:workspace.muted", f" Goal · {_fit(snapshot.objective, width - 8).rstrip()}\n"),
                ))
            if snapshot.current_task:
                fragments.append(("class:workspace.assistant", f" Task · {_fit(snapshot.current_task, width - 8).rstrip()}\n"))
            next_task = snapshot.next_task or "Determined by the harness after the current checkpoint"
            needs_you = "Decision required in Workspace" if snapshot.attention is not None else "Nothing right now"
            last = snapshot.live_timeline[-1].message if snapshot.live_timeline else "No milestone recorded yet"
            fragments.extend((
                ("class:workspace.muted", f" NEXT · {_fit(next_task, width - 8).rstrip()}\n"),
                ("class:workspace.muted", f" NEEDS YOU · {_fit(needs_you, width - 8).rstrip()}\n"),
                ("class:workspace.muted", f" LAST MILESTONE · {_fit(last, width - 17).rstrip()}\n"),
            ))

        if snapshot.mode is ExperienceMode.ADVANCED:
            if snapshot.task_items:
                fragments.append(("class:workspace.project", "\n TASK CHECKLIST\n"))
                progress = dict(snapshot.goal_progress or {})
                fragments.append((
                    "class:workspace.muted",
                    (
                        f" {int(progress.get('completion_percent') or 0)}% complete / "
                        f"{int(progress.get('verification_percent') or 0)}% evidence verified / "
                        f"/todo for every task and receipt\n"
                    ),
                ))
                status_marks = {
                    "verified": "[x]", "done": "[x]", "completed": "[x]", "skipped": "[-]",
                    "in_progress": "[>]", "running": "[>]", "verifying": "[?]",
                    "blocked": "[!]", "uncertain": "[!]",
                }
                prioritized = sorted(
                    snapshot.task_items,
                    key=lambda item: (
                        {"working": 0, "blocked": 1, "pending": 2, "done": 3}.get(
                            str(item.get("state") or "pending").casefold(), 4
                        ),
                        int(item.get("depth") or 0),
                    ),
                )
                for item in prioritized[:6]:
                    status = str(item.get("state") or item.get("status") or "pending").casefold()
                    mark = status_marks.get(status, "[ ]")
                    title = _fit(
                        str(item.get("title") or item.get("id") or "task"),
                        max(16, width - 8),
                    ).rstrip()
                    style = (
                        "class:workspace.success" if mark == "[x]"
                        else "class:workspace.error" if mark == "[!]"
                        else "class:workspace.assistant"
                    )
                    fragments.append((style, f" {mark} {title}\n"))
                    checklist = tuple(item.get("checklist") or ())
                    if checklist:
                        check = checklist[0]
                        check_state = str(check.get("state") or "pending").casefold()
                        check_mark = status_marks.get(check_state, "[ ]")
                        check_title = _fit(
                            str(check.get("title") or "check"),
                            max(14, width - 12),
                        ).rstrip()
                        fragments.append((
                            "class:workspace.muted",
                            f"     {check_mark} {check_title}\n",
                        ))
                if len(snapshot.task_items) > 6:
                    fragments.append((
                        "class:workspace.muted",
                        f"     +{len(snapshot.task_items) - 6} more tasks / open /todo\n",
                    ))
                if snapshot.next_task:
                    fragments.append(("class:workspace.muted", f" Next · {_fit(snapshot.next_task, width - 8).rstrip()}\n"))
            fragments.append(("class:workspace.project", "\n MODEL OUTPUT\n"))
            if snapshot.safe_stream_preview:
                preview = snapshot.safe_stream_preview[-1_200:].replace("\n", " ")
                fragments.append(("class:workspace.assistant", f" {_fit(preview, width - 2).rstrip()}\n"))
            elif snapshot.stream_kind in {"structured", "tool"} or snapshot.stream_state in {"active", "validating"}:
                fragments.append(("class:workspace.muted", " Structured response · text hidden until validation\n"))
            else:
                fragments.append(("class:workspace.muted", " No safe text stream available\n"))
            fragments.append((
                "class:workspace.muted",
                f" Transport · {_compact_bytes(snapshot.received_bytes)} · {snapshot.received_chunks} chunks · {snapshot.received_tokens} tokens\n",
            ))

        fragments.append(("class:workspace.queue", "\n LIVE ACTIVITY\n"))
        tool_entries = self._tool_entries(snapshot)
        if tool_entries:
            # Preserve the recent work ledger instead of replacing it with
            # only the newest call.  The cap follows terminal height so an
            # 80x24 terminal remains usable while ordinary Windows Terminal
            # sizes show a Codex-style stack of past and current operations.
            if wide:
                visible_tools = (
                    3
                    if swarm.total
                    else max(3, min(6, (terminal_height - 18) // 3))
                )
            else:
                visible_tools = (
                    2
                    if swarm.total
                    else max(2, min(3, (terminal_height - 12) // 3))
                )
            for entry in tool_entries[-visible_tools:]:
                fragments.extend(
                    self._tool_activity_block_fragments(
                        entry,
                        width=width,
                        compact=not wide,
                    )
                )
        else:
            current_operation = (
                snapshot.progress.active_operation
                or snapshot.activity.summary
                or "Preparing the request"
            )
            fragments.append((
                "class:workspace.muted",
                f" Current stage · {current_operation}\n",
            ))

        entries = [
            entry
            for entry in snapshot.live_timeline
            if not (entry.source == "TOOL" or entry.tool or entry.kind.startswith("tool"))
        ]
        if not wide:
            # Heartbeats prove liveness in the NOW block; reserve the compact
            # timeline for state transitions and evidence-bearing events.
            meaningful = [item for item in entries if "request is open" not in item.message.casefold()]
            entries = meaningful or entries
        # Keep factual progress visible in both responsive layouts. Provider
        # setup, repository retrieval, cache maintenance, and safe routing
        # summaries are real work even before the first callable tool appears.
        # Heartbeats remain summarized in NOW and do not crowd out milestones.
        non_heartbeat = [
            item for item in entries
            if item.kind != "heartbeat" and "request is open" not in item.message.casefold()
        ]
        entries = non_heartbeat or entries
        visible_events = 4 if wide else 3
        if swarm.total:
            visible_events = min(visible_events, 3 if wide else 2)
        entries = entries[-visible_events:]
        if entries:
            fragments.append(("class:workspace.queue", "\n RECENT STEPS\n"))
        for entry in entries:
            fragments.extend(
                self._event_activity_block_fragments(
                    entry,
                    width=width,
                    compact=not wide,
                )
            )
        return FormattedText(fragments)

    def _activity_fragments(self) -> Any:
        snapshot = self.store.snapshot()
        activity = snapshot.activity
        if not snapshot.running and activity.stage is ActivityStage.IDLE:
            lines = " Ready\n"
            return FormattedText([("class:workspace.muted", lines)])
        quiet = 0 if activity.last_signal_at is None else max(0, int(time.monotonic() - activity.last_signal_at))
        style = (
            "class:workspace.error"
            if activity.stage is ActivityStage.PROBLEM
            else "class:workspace.ultra"
            if snapshot.workflow_mode == "ultra"
            else "class:workspace.stage.active"
        )
        lines = _compact_progress_lines(snapshot, self._current_width())
        animate_now = False
        if snapshot.running:
            active_for = (
                999.0
                if activity.started_at is None
                else max(0.0, time.monotonic() - activity.started_at)
            )
            animate_now = self._animate and active_for >= 0.2
            spinner = "·" if not animate_now else "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(time.monotonic() * 8) % 10]
            lines[0] = f"{spinner} {lines[0]}"
        swarm = snapshot.swarm
        if swarm.running or swarm.reviewing or swarm.blocked:
            if swarm.active_labels:
                agent_line = "Agents · " + " | ".join(swarm.active_labels[:2])
            else:
                agent_line = (
                    f"Agents {swarm.total} · {swarm.running} running · "
                    f"{swarm.reviewing} reviewing"
                )
            if swarm.blocked:
                agent_line += f" · {swarm.blocked} blocked"
            lines.insert(min(2, len(lines)), agent_line)
        if snapshot.running and quiet >= 60:
            model_state = snapshot.resources.model_activity
            waiting_on = (
                "model call open"
                if model_state in {"calling model", "thinking", "streaming"}
                else f"worker active ({model_state})"
            )
            signal = (
                f"No runtime event for {_compact_duration(quiet)} · {waiting_on} · Esc/Ctrl+C pauses safely"
                if quiet >= 60
                else f"Still working · last runtime event {_compact_duration(quiet)} ago"
            )
            lines.insert(min(2, len(lines)), signal)
        fragments: list[tuple[str, str]] = []
        for index, line in enumerate(lines[:3]):
            line_style = style if index == 0 else (
                "class:workspace.error" if line.startswith("Blocked") else
                "class:workspace.agent" if line.startswith("Agents") else
                "class:workspace.muted"
            )
            if index == 0 and snapshot.running and animate_now:
                band = int(time.monotonic() * 10) % max(1, len(line) + 6) - 3
                fragments.append((line_style, " "))
                for position, character in enumerate(line):
                    character_style = (
                        "class:workspace.shimmer"
                        if band <= position < band + 3
                        else line_style
                    )
                    fragments.append((character_style, character))
                fragments.append((line_style, "\n"))
                continue
            actor_match = None
            if index == 0:
                actor_match = re.match(
                    r"^(?P<prefix>[^·:\[]+|\[[^\]]+\])(?P<sep>\s*[·:]\s*)(?P<body>.*)$",
                    line,
                )
            if actor_match:
                actor = actor_match.group("prefix")
                normalized_actor = actor.casefold()
                actor_style = (
                    "class:workspace.actor.architect"
                    if any(token in normalized_actor for token in ("architect", "planner", "planning"))
                    else "class:workspace.actor.reviewer"
                    if any(token in normalized_actor for token in ("review", "critic"))
                    else "class:workspace.actor.test"
                    if any(token in normalized_actor for token in ("test", "verify"))
                    else "class:workspace.actor.implementer"
                )
                fragments.extend(
                    (
                        (actor_style, f" {actor}"),
                        (line_style, actor_match.group("sep") + actor_match.group("body") + "\n"),
                    )
                )
            else:
                fragments.append((line_style, f" {line}\n"))
        return FormattedText(fragments)

    def _current_width(self) -> int:
        try:
            return max(24, get_app().output.get_size().columns)
        except (AttributeError, RuntimeError, ValueError):
            return 100

    def _telemetry_fragments(self) -> Any:
        snapshot = self.store.snapshot()
        resource = snapshot.resources
        hot = any(
            value is not None and value >= 90
            for value in (
                resource.cpu_percent,
                resource.memory_percent,
                resource.gpu_percent,
            )
        )
        style = "class:workspace.warning" if hot else "class:workspace.resource"
        return FormattedText(
            [(style, f" {_telemetry_text(snapshot, self._current_width())}\n")]
        )

    def _attention_fragments(self) -> Any:
        snapshot = self.store.snapshot()
        request = snapshot.attention
        if request is None:
            return FormattedText([("", "")])
        fragments: list[tuple[Any, ...]] = [
            ("class:workspace.attention", f" ! {request.title}\n"),
        ]
        if request.message:
            # Keep the actual decision controls in the first viewport.  Risky
            # command previews can be hundreds of characters long and used to
            # push Allow/Deny below the fold in Simple mode.  Advanced keeps a
            # compact multi-line preview; the full request remains available
            # in the details inspector and is never discarded.
            message_width = max(36, self._current_width() - 4)
            message_lines = textwrap.wrap(
                " ".join(str(request.message).split()),
                width=message_width,
            )
            limit = 2 if snapshot.mode is ExperienceMode.SIMPLE else 5
            preview = message_lines[:limit]
            if len(message_lines) > limit:
                preview[-1] = preview[-1].rstrip(" .") + " ..."
            fragments.append(("class:workspace.assistant", "   " + "\n   ".join(preview) + "\n"))
            if request.kind is AttentionKind.APPROVAL:
                fragments.append((
                    "class:workspace.muted",
                    "   Choose here or open /live; both resolve the same saved decision once.\n",
                ))

        page_size = (
            4
            if request.kind is AttentionKind.PLAN_REVIEW
            or request.kind is not AttentionKind.RECOVERY
            or len(request.options) <= 2
            else 2
        )
        total_options = len(request.options)
        start = max(
            0,
            min(snapshot.attention_index - page_size // 2, max(0, total_options - page_size)),
        )
        end = min(total_options, start + page_size)
        if total_options > page_size:
            fragments.append((
                "class:workspace.muted",
                f"   Options {start + 1}-{end} of {total_options} · use ↑↓ to see all\n",
            ))

        def handler_for(key: str) -> Callable[[Any], None]:
            def handler(mouse_event: Any) -> None:
                if MouseEventType is not None and mouse_event.event_type == MouseEventType.MOUSE_UP:
                    self.store.resolve_attention(key)
            return handler

        for index in range(start, end):
            option = request.options[index]
            selected = index == snapshot.attention_index
            style = "class:workspace.option.selected" if selected else "class:workspace.option"
            shortcut = option.shortcut.upper() if option.shortcut else str(index + 1)
            flags: list[str] = []
            if option.recommended:
                flags.append("Recommended")
            if option.key == request.default_key:
                flags.append("Enter default")
            flag = f"  [{' · '.join(flags)}]" if flags else ""
            fragments.append((style, f"  [{shortcut}] {option.label}{flag}", handler_for(option.key)))
            if option.description:
                fragments.append(("class:workspace.muted", f" — {option.description}"))
            fragments.append(("", "\n"))
        if request.allow_custom:
            fragments.append(("class:workspace.muted", "\n   Or type your answer below."))
        if snapshot.attention_feedback:
            fragments.append(("class:workspace.error", f"\n   {snapshot.attention_feedback}"))
        elif request.cancel_key:
            fragments.append(("class:workspace.muted", "\n   Esc goes back safely."))
        if snapshot.mode is ExperienceMode.ADVANCED and request.details:
            detail = textwrap.shorten(
                " ".join(request.details.split()), width=180, placeholder="…"
            )
            fragments.append(("class:workspace.muted", f"\n   Details: {detail}"))
        return FormattedText(fragments)

    def _composer_prompt_fragments(self) -> Any:
        snapshot = self.store.snapshot()
        if self._secret_provider:
            feedback = f" · {self._secret_feedback}" if self._secret_feedback else ""
            return FormattedText(
                [
                    ("class:composer.prompt", " › "),
                    (
                        "class:workspace.warning",
                        f"API key for {self._secret_provider} (masked; Enter saves, Esc cancels){feedback}",
                    ),
                ]
            )
        label = _workspace_copy(snapshot.locale, "guide" if snapshot.running else "write")
        if snapshot.attention is not None and snapshot.attention.allow_custom:
            label = _workspace_copy(snapshot.locale, "custom")
        # Execution/Ultra Plan is the stable public interaction mode. During an active
        # request, show the actual runtime phase in the composer so a planning
        # repair is not presented as generic successful "Working" activity.
        phase = str(snapshot.runtime_phase or "").casefold()
        phase_label = {
            "routing": "ROUTING",
            "planning": "PLANNING",
            "retrying": "RECOVERING",
            "paused": "PAUSED",
            "awaiting_approval": "APPROVAL",
            "waiting_for_approval": "APPROVAL",
            "waiting_for_process": "WAITING",
            "reviewing": "REVIEWING",
        }.get(phase)
        prompt_mode = phase_label or _workflow_mode_label(snapshot.workflow_mode)
        mode_style = (
            "class:workspace.plan"
            if prompt_mode == "ULTRA PLAN"
            else "class:workspace.ultra"
            if prompt_mode == "EXECUTION"
            else "class:workspace.queue"
        )
        return FormattedText(
            [
                ("class:composer.prompt", " › "),
                (mode_style, f"[{prompt_mode}] "),
                (
                    (
                        "class:workspace.success"
                        if self._command_feedback
                        else "class:workspace.muted"
                    ),
                    (self._command_feedback or label)
                    + (
                        " · dispatched; waiting for the selected action"
                        if self._command_feedback
                        else " · Workflow strategy is locked while work is active"
                        if snapshot.running
                        or str(snapshot.status).casefold()
                        not in {"idle", "completed", "cancelled"}
                        else " · Route and execution depth are selected after you send"
                    ),
                ),
            ]
        )

    def _footer_fragments(self) -> Any:
        snapshot = self.store.snapshot()
        return FormattedText(
            [
                (
                    "class:footer",
                    " " + _contextual_footer_text(snapshot, self._current_width()),
                )
            ]
        )

    def request_redraw(self) -> None:
        application = self._application
        if application is None:
            return
        loop = getattr(application, "loop", None)
        try:
            if self._follow_transcript:
                self._transcript_window.vertical_scroll = 10**9
            if loop is not None and getattr(application, "is_running", False):
                loop.call_soon_threadsafe(application.invalidate)
            else:
                application.invalidate()
        except (RuntimeError, AttributeError):
            return

    def stop(self) -> None:
        application = self._application
        if application is None:
            return
        loop = getattr(application, "loop", None)

        def close() -> None:
            if getattr(application, "is_running", False):
                application.exit(result=None)

        try:
            if loop is not None:
                loop.call_soon_threadsafe(close)
            else:
                close()
        except (RuntimeError, AttributeError):
            return

    def run(self) -> None:
        try:
            self._application.run(
                pre_run=_install_prompt_toolkit_shutdown_handler,
                set_exception_handler=False,
            )
        except (KeyboardInterrupt, asyncio.CancelledError):
            # Windows Terminal may deliver Ctrl+C/close as an asyncio
            # cancellation outside prompt_toolkit's normal key binding. Keep
            # that shutdown on the same safe-checkpoint path and never leak
            # asyncio's runner teardown traceback to the terminal.
            self.on_interrupt()


def _welcome_fragments(
    brand: str,
    subtitle: str,
    action_label: str,
    tick: int,
    animate: bool,
    width: int,
    height: int,
) -> Any:
    lines, brand_top, brand_rows = _welcome_layout_lines(
        brand, subtitle, action_label, width, height
    )
    # A single, fast light sweep crosses the wordmark and its subtitle.
    brand_band = tick % (width + 22) - 11
    action_band = tick % (len(action_label) + 8) - 4
    action_row = max(0, len(lines) - 1)
    for index in range(len(lines) - 1, -1, -1):
        if lines[index] == action_label:
            action_row = index
            break
    fragments: list[tuple[str, str]] = []
    for row_index, line in enumerate(lines):
        centered = line.center(width)
        if brand_top <= row_index < brand_top + brand_rows:
            for column, character in enumerate(centered):
                shimmer = animate and character != " " and abs(column - brand_band) <= 3
                animated_character = (
                    str((int(character) + tick + column) % 10)
                    if animate and character.isdigit()
                    else character
                )
                fragments.append(("class:welcome.shimmer" if shimmer else "class:welcome.brand", animated_character))
        elif line == subtitle and subtitle:
            for column, character in enumerate(centered):
                shimmer = animate and character != " " and abs(column - brand_band) <= 3
                fragments.append(("class:welcome.shimmer" if shimmer else "class:welcome.brand", character))
        elif row_index == action_row and animate and action_label:
            left = max(0, (width - len(line)) // 2)
            for column, character in enumerate(centered):
                local = column - left
                shimmer = 0 <= local < len(action_label) and action_band <= local < action_band + 3
                fragments.append(("class:welcome.shimmer" if shimmer else "class:welcome.action", character))
        else:
            style = "class:welcome.subtitle" if line else "class:welcome.action"
            fragments.append((style, centered))
        if row_index < len(lines) - 1:
            fragments.append(("", "\n"))
    return FormattedText(fragments)


def run_welcome_screen(
    *,
    brand: str = "GA3BAD",
    subtitle: str = "coding agent",
    action_label: str = "Press Enter to begin",
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    no_color: bool = False,
    reduced_motion: bool = False,
    force: bool = False,
    app_input: Any | None = None,
    app_output: Any | None = None,
) -> bool:
    """Show an alternate-screen welcome; Enter accepts, Esc/Ctrl+Q cancel."""

    if not PROMPT_TOOLKIT_AVAILABLE:
        return False
    if not force and not rich_terminal_available(input_func, output):
        return False
    animate = not reduced_motion and not no_color and not _env_enabled("GA3BAD_REDUCED_MOTION")
    started = time.monotonic()
    bindings = KeyBindings()

    @bindings.add("enter")
    def _accept(event: Any) -> None:
        event.app.exit(result=True)

    @bindings.add("escape")
    @bindings.add("c-q")
    @bindings.add("c-c")
    def _cancel(event: Any) -> None:
        event.app.exit(result=False)

    def content() -> Any:
        tick = int((time.monotonic() - started) / 0.065) if animate else 0
        try:
            size = get_app().output.get_size()
            width, height = max(24, size.columns), max(8, size.rows)
        except (AttributeError, RuntimeError, ValueError):
            width, height = 100, 30
        responsive_brand = _responsive_welcome_brand(
            brand,
            width,
            height,
            unicode=terminal_supports_unicode(output),
        )
        return _welcome_fragments(
            responsive_brand,
            subtitle,
            action_label,
            tick,
            animate,
            width,
            height,
        )

    main = Window(
        content=FormattedTextControl(content),
        align="LEFT",
        wrap_lines=False,
        always_hide_cursor=True,
        height=Dimension(weight=1),
    )
    root = HSplit(
        [
            main,
            Window(
                content=FormattedTextControl(
                    FormattedText([("class:footer", "Enter Begin · Esc / Ctrl+Q Exit")])
                ),
                align="CENTER",
                height=1,
                always_hide_cursor=True,
            ),
        ]
    )
    kwargs: dict[str, Any] = {}
    prompt_output = _prompt_output(output, app_output)
    if prompt_output is _UNUSABLE_OUTPUT:
        return False
    if app_input is not None:
        kwargs["input"] = app_input
    if prompt_output is not None:
        kwargs["output"] = prompt_output
    application = Application(
        layout=Layout(root),
        key_bindings=bindings,
        style=_make_style(no_color),
        full_screen=True,
        mouse_support=False,
        refresh_interval=0.11 if animate else None,
        **kwargs,
    )
    try:
        return bool(application.run())
    except (EOFError, KeyboardInterrupt):
        return False


def run_loading_task(
    task: Callable[[], Any],
    *,
    title: str,
    detail: str = "",
    state: str = "discover",
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    no_color: bool = False,
    reduced_motion: bool = False,
    force: bool = False,
    app_input: Any | None = None,
    app_output: Any | None = None,
) -> Any | None:
    """Run a bounded startup probe behind one full-screen semantic indicator.

    This is intentionally for read-only discovery/status work. Esc returns
    ``None``; Ctrl+Q raises :class:`UserExitRequested`. The daemon worker may
    finish its bounded probe, but its result is ignored after cancellation.
    """

    if not callable(task):
        raise TypeError("loading task must be callable")
    if not PROMPT_TOOLKIT_AVAILABLE or (
        not force and not rich_terminal_available(input_func, output)
    ):
        try:
            return task()
        except (EOFError, KeyboardInterrupt):
            return None

    animate = not reduced_motion and not no_color and not _env_enabled(
        "GA3BAD_REDUCED_MOTION"
    )
    started = time.monotonic()
    cancelled = Event()
    holder: dict[str, Any] = {}
    bindings = KeyBindings()

    @bindings.add("escape")
    @bindings.add("c-c")
    def _cancel(event: Any) -> None:
        cancelled.set()
        event.app.exit(result=False)

    @bindings.add("c-q")
    def _exit_session(event: Any) -> None:
        cancelled.set()
        event.app.exit(result=_EXIT_SELECTION)

    use_unicode = terminal_supports_unicode(output)

    def content() -> Any:
        elapsed = max(0, int(time.monotonic() - started))
        tick = int((time.monotonic() - started) / 0.12) if animate else 0
        grid = loading_grid_levels(
            state,
            tick,
            reduced_motion=reduced_motion,
            no_color=no_color,
        )
        # Keep discovery compact and top-aligned: copy first, then a small,
        # tightly packed 3x3 activity mark underneath it.
        square = "·" if use_unicode else "."
        fragments: list[tuple[str, str]] = [
            ("class:loading.title", f"  {_clean_line(title)}\n"),
        ]
        if detail:
            fragments.append(
                ("class:loading.detail", f"  {_clean_line(detail)} · {elapsed}s\n")
            )
        fragments.append(("", "\n"))
        for row_index, row in enumerate(grid):
            fragments.append(("", "  "))
            for level in row:
                fragments.append((f"class:loading.square.{level}", square))
            if row_index < len(grid) - 1:
                fragments.append(("", "\n"))
        return FormattedText(fragments)

    main = Window(
        content=FormattedTextControl(content),
        align="LEFT",
        always_hide_cursor=True,
        height=Dimension(preferred=7),
    )
    root = HSplit(
        [
            Window(height=2),
            main,
            Window(height=Dimension(weight=1)),
            Window(
                content=FormattedTextControl(
                    FormattedText([("class:footer", "Esc Back · Ctrl+Q Exit")])
                ),
                align="CENTER",
                height=1,
                always_hide_cursor=True,
            ),
        ]
    )
    kwargs: dict[str, Any] = {}
    prompt_output = _prompt_output(output, app_output)
    if prompt_output is _UNUSABLE_OUTPUT:
        return task()
    if app_input is not None:
        kwargs["input"] = app_input
    if prompt_output is not None:
        kwargs["output"] = prompt_output
    application = Application(
        layout=Layout(root),
        key_bindings=bindings,
        style=_make_style(no_color),
        full_screen=True,
        mouse_support=False,
        refresh_interval=0.12 if animate else 1.0,
        **kwargs,
    )

    def pre_run() -> None:
        loop = asyncio.get_running_loop()

        def worker() -> None:
            try:
                holder["value"] = task()
            except BaseException as exc:  # re-raised on the application thread
                holder["error"] = exc
            if not cancelled.is_set():
                loop.call_soon_threadsafe(lambda: application.exit(result=True))

        def start_worker() -> None:
            Thread(target=worker, name="ga3bad-startup-probe", daemon=True).start()

        # ``pre_run`` fires just before the Application marks itself running.
        # Defer one event-loop tick so even an instant probe can exit cleanly.
        loop.call_soon(start_worker)

    try:
        result = application.run(pre_run=pre_run)
    except (EOFError, KeyboardInterrupt):
        cancelled.set()
        return None
    if result is _EXIT_SELECTION:
        raise UserExitRequested()
    completed = bool(result)
    if not completed:
        return None
    if "error" in holder:
        raise holder["error"]
    return holder.get("value")


def _app_columns(default: int = 100) -> int:
    try:
        return int(get_app().output.get_size().columns)
    except (AttributeError, RuntimeError, ValueError):
        return default


def _swarm_field(item: Any, name: str, default: Any = "") -> Any:
    if item is None:
        return default
    value = item.get(name, default) if isinstance(item, Mapping) else getattr(item, name, default)
    return getattr(value, "value", value)


def _swarm_node_metadata(item: Any) -> Mapping[str, Any]:
    contract = _swarm_field(item, "contract", None)
    value = _swarm_field(contract, "metadata", {}) if contract is not None else {}
    return value if isinstance(value, Mapping) else {}


def swarm_agent_name(node: Any, nodes: Iterable[Any] = ()) -> str:
    """Return a short stable persona name derived from the specialist path."""

    metadata = _swarm_node_metadata(node)
    domain = str(metadata.get("specialist_domain") or "").strip(".")
    if domain:
        parts = [part.replace("_", " ").title() for part in domain.split(".")]
        return " · ".join(parts[-2:])
    title = str(_swarm_field(node, "title", _swarm_field(node, "id", "Agent")))
    title = title.replace(" specialist", "").replace(" Specialist", "").strip()
    parent_id = str(_swarm_field(node, "parent_id", "") or "")
    if parent_id:
        parent = next(
            (item for item in nodes if str(_swarm_field(item, "id")) == parent_id),
            None,
        )
        if parent is not None:
            parent_title = str(_swarm_field(parent, "title", "")).replace(" specialist", "").strip()
            if parent_title and parent_title.casefold() not in title.casefold():
                return f"{parent_title} · {title}"
    return title or "Agent"


@dataclass
class SwarmInspectorState:
    """Pure navigation state for the read-only live specialist inspector."""

    selected_index: int = 0
    tab: str = "agents"
    prompt_expanded: bool = False

    def clamp(self, snapshot: Mapping[str, Any]) -> None:
        nodes = list(snapshot.get("nodes") or ())
        self.selected_index = max(0, min(self.selected_index, max(0, len(nodes) - 1)))

    def move(self, snapshot: Mapping[str, Any], delta: int) -> None:
        self.clamp(snapshot)
        nodes = list(snapshot.get("nodes") or ())
        if nodes:
            self.selected_index = max(0, min(len(nodes) - 1, self.selected_index + int(delta)))

    def select_tab(self, value: str) -> None:
        if value in {"agents", "tree"}:
            self.tab = value


def _swarm_status_mark(
    status: str,
    unicode: bool,
    *,
    tick: int = 0,
    animate: bool = False,
) -> str:
    normalized = str(status).casefold()
    if normalized in {"running", "in_progress", "planning", "reviewing", "testing"}:
        if animate:
            frames = ("·", "∙", "●", "∙") if unicode else (".", "o", "O", "o")
            return frames[int(tick) % len(frames)]
        return "◉" if unicode else ">"
    if normalized in {"completed", "done"}:
        return "●" if unicode else "x"
    if normalized in {"failed", "blocked", "revision_required", "uncertain"}:
        return "!"
    if normalized in {"cancelled", "skipped"}:
        return "–" if unicode else "-"
    return "○" if unicode else "o"


def _swarm_latest_by_node(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    latest: dict[str, Any] = {}
    for agent in snapshot.get("agents") or ():
        node_id = str(_swarm_field(agent, "work_node_id", "") or "")
        if node_id:
            latest[node_id] = agent
    return latest


def _swarm_node_status(node: Any, latest: Mapping[str, Any]) -> str:
    node_id = str(_swarm_field(node, "id", ""))
    agent = latest.get(node_id)
    return str(_swarm_field(agent, "status", _swarm_field(node, "status", "pending")))


def _swarm_ancestry(node: Any, nodes: Sequence[Any]) -> str:
    by_id = {str(_swarm_field(item, "id")): item for item in nodes}
    path = [swarm_agent_name(node, nodes)]
    parent_id = str(_swarm_field(node, "parent_id", "") or "")
    seen: set[str] = set()
    while parent_id and parent_id not in seen and parent_id in by_id:
        seen.add(parent_id)
        parent = by_id[parent_id]
        path.append(swarm_agent_name(parent, nodes))
        parent_id = str(_swarm_field(parent, "parent_id", "") or "")
    return " › ".join(reversed(path))


def _swarm_tree_lines(
    nodes: Sequence[Any],
    *,
    selected_id: str,
    unicode: bool,
    latest: Mapping[str, Any] | None = None,
    tick: int = 0,
    animate: bool = False,
) -> list[str]:
    by_parent: dict[str | None, list[Any]] = {}
    for node in nodes:
        parent = _swarm_field(node, "parent_id", None)
        parent_key = str(parent) if parent not in {None, ""} else None
        by_parent.setdefault(parent_key, []).append(node)
    for children in by_parent.values():
        children.sort(key=lambda item: (int(_swarm_field(item, "position", 0) or 0), str(_swarm_field(item, "id"))))
    latest = dict(latest or {})
    lines: list[str] = []

    def visit(parent_id: str | None, prefix: str = "") -> None:
        children = by_parent.get(parent_id, [])
        for index, node in enumerate(children):
            last = index == len(children) - 1
            node_id = str(_swarm_field(node, "id"))
            branch = ("└─" if last else "├─") if unicode else ("`-" if last else "|-")
            continuation = "  " if last else ("│ " if unicode else "| ")
            selected = "›" if unicode and node_id == selected_id else ">" if node_id == selected_id else " "
            status = _swarm_node_status(node, latest)
            phase = str(_swarm_field(node, "checkpoint", _swarm_field(node, "phase", "")) or "")
            suffix = f" · {phase.replace('_', ' ')}" if phase else ""
            lines.append(
                f"{selected} {prefix}{branch} "
                f"{_swarm_status_mark(status, unicode, tick=tick, animate=animate)} "
                f"{swarm_agent_name(node, nodes)} · {status.replace('_', ' ')}{suffix}"
            )
            visit(node_id, prefix + continuation)

    visit(None)
    return lines


def render_swarm_inspector(
    snapshot: Mapping[str, Any],
    state: SwarmInspectorState,
    *,
    width: int = 120,
    height: int = 34,
    unicode: bool = True,
    tick: int = 0,
    animate: bool = False,
) -> str:
    """Render one responsive frame of the live read-only swarm inspector."""

    def finish(value: str) -> str:
        if unicode:
            return value
        return value.translate(
            str.maketrans(
                {
                    "·": "|",
                    "›": ">",
                    "│": "|",
                    "─": "-",
                    "↑": "^",
                    "↓": "v",
                    "←": "<",
                    "→": ">",
                    "…": "...",
                    "–": "-",
                    "◉": ">",
                    "●": "x",
                    "○": "o",
                }
            )
        )

    nodes = list(snapshot.get("nodes") or ())
    state.clamp(snapshot)
    latest = _swarm_latest_by_node(snapshot)
    selected = nodes[state.selected_index] if nodes else None
    selected_id = str(_swarm_field(selected, "id", ""))
    statuses = [_swarm_node_status(node, latest).casefold() for node in nodes]
    running = sum(item in {"running", "in_progress", "planning", "reviewing", "testing"} for item in statuses)
    completed = sum(item in {"completed", "done"} for item in statuses)
    failed = sum(item in {"failed", "blocked", "revision_required", "uncertain"} for item in statuses)
    tabs = "[AGENTS]  TREE" if state.tab == "agents" else " AGENTS  [TREE]"
    header = (
        f"SWARM INSPECTOR  ·  {tabs}  ·  {len(nodes)} agents  ·  "
        f"{running} working  ·  {completed} done"
        + (f"  ·  {failed} attention" if failed else "")
    )
    rule = "─" * max(8, width) if unicode else "-" * max(8, width)
    if not nodes:
        return finish("\n".join((header[:width], rule[:width], "No specialists have been materialized yet.", "Esc close · R refresh")))

    if state.tab == "tree":
        tree = _swarm_tree_lines(
            nodes,
            selected_id=selected_id,
            unicode=unicode,
            latest=latest,
            tick=tick,
            animate=animate,
        )
        body = tree[: max(4, height - 5)]
        hidden = len(tree) - len(body)
        if hidden > 0:
            body.append(f"… {hidden} more nodes" if unicode else f"... {hidden} more nodes")
        return finish("\n".join(
            [header[:width], rule[:width], *(_fit(line, width).rstrip() for line in body), rule[:width], "↑↓ select · ←→/Tab view · Enter prompt · R refresh · Esc close"]
        ))

    left_width = max(28, min(42, int(width * 0.36)))
    right_width = max(28, width - left_width - 3)
    list_height = max(7, height - 6)
    half = list_height // 2
    start = max(0, min(max(0, len(nodes) - list_height), state.selected_index - half))
    visible = nodes[start : start + list_height]
    left: list[str] = []
    for offset, node in enumerate(visible, start=start):
        node_id = str(_swarm_field(node, "id"))
        status = _swarm_node_status(node, latest)
        cursor = "›" if unicode and offset == state.selected_index else ">" if offset == state.selected_index else " "
        left.append(
            _fit(
                f"{cursor} {offset + 1:02d} "
                f"{_swarm_status_mark(status, unicode, tick=tick, animate=animate)} "
                f"{swarm_agent_name(node, nodes)}",
                left_width,
            ).rstrip()
        )

    profiles = snapshot.get("profiles") or {}
    traces = snapshot.get("traces") or {}
    profile = profiles.get(selected_id, {}) if isinstance(profiles, Mapping) else {}
    trace = traces.get(selected_id) if isinstance(traces, Mapping) else None
    agent = latest.get(selected_id)
    status = _swarm_node_status(selected, latest)
    phase = str(_swarm_field(agent, "phase", _swarm_field(selected, "checkpoint", "pending")))
    role = str(_swarm_field(agent, "role", _swarm_field(selected, "assigned_role", "specialist")))
    mission = str(profile.get("mission") or _swarm_field(selected, "objective", "")).strip()
    deliverable = str(profile.get("deliverable") or "Materialized, independently verified component package.").strip()
    expertise = list(profile.get("expertise") or ())
    interfaces = list(profile.get("owned_interfaces") or ())
    concerns = list(_swarm_node_metadata(selected).get("concern_ids") or ())
    capability_values = [*expertise[:3], *concerns[:3], *interfaces[:2]]
    capabilities = ", ".join(dict.fromkeys(str(item) for item in capability_values if str(item).strip())) or "Bounded implementation and verification"
    prompt = ""
    if trace is not None:
        prompt = str(_swarm_field(trace, "self_prompt", "") or _swarm_field(trace, "system_prompt", "")).strip()
    provider = str(_swarm_field(agent, "provider", "") or "")
    model = str(_swarm_field(agent, "model", "") or "")
    attempt = int(_swarm_field(agent, "attempt", 0) or 0)
    usage = _swarm_field(agent, "usage", {})
    usage = usage if isinstance(usage, Mapping) else {}
    input_tokens = int(usage.get("input_tokens", 0) or 0)
    output_tokens = int(usage.get("output_tokens", 0) or 0)
    started_at = _swarm_field(agent, "started_at", None)
    finished_at = _swarm_field(agent, "finished_at", None)
    elapsed = ""
    try:
        start_seconds = float(started_at.timestamp())
        end_seconds = float(finished_at.timestamp()) if finished_at is not None else time.time()
        elapsed = _compact_duration(max(0, int(end_seconds - start_seconds)))
    except (AttributeError, TypeError, ValueError, OSError):
        pass
    result = _swarm_field(agent, "result", None)
    result_summary = str(_swarm_field(result, "summary", "") or "").strip()
    error = str(_swarm_field(agent, "error", "") or "").strip()
    run_facts = [
        value
        for value in (
            f"model {provider}/{model}" if provider or model else "",
            f"attempt {attempt}" if attempt else "",
            f"elapsed {elapsed}" if elapsed else "",
        )
        if value
    ]
    token_facts = (
        f"tokens in {input_tokens:,} · out {output_tokens:,}"
        if input_tokens or output_tokens
        else ""
    )
    right: list[str] = [
        swarm_agent_name(selected, nodes).upper(),
        f"{_swarm_status_mark(status, unicode, tick=tick, animate=animate)} "
        f"{status.replace('_', ' ')}  ·  {role}/{phase}",
        f"Path  {_swarm_ancestry(selected, nodes)}",
        *( [" · ".join(run_facts)] if run_facts else [] ),
        *( [token_facts] if token_facts else [] ),
        *(textwrap.wrap(f"Last  {error or result_summary}", width=right_width)[:2] if error or result_summary else []),
        "",
        "CAN DO",
        *textwrap.wrap(capabilities, width=right_width)[:3],
        "",
        "ASSIGNMENT",
        *textwrap.wrap(mission or "Waiting for its typed assignment.", width=right_width)[:4],
        "",
        "DELIVERS",
        *textwrap.wrap(deliverable, width=right_width)[:2],
        "",
        "CURRENT PROMPT · REDACTED",
    ]
    prompt_rows = max(3, height - len(right) - 5) if state.prompt_expanded else 4
    right.extend(textwrap.wrap(" ".join(prompt.split()), width=right_width)[:prompt_rows] or ["(model call has not started yet)"])
    rows = max(len(left), len(right))
    body = [
        _fit(left[index] if index < len(left) else "", left_width)
        + " │ "
        + _fit(right[index] if index < len(right) else "", right_width).rstrip()
        for index in range(rows)
    ]
    return finish("\n".join(
        [header[:width], rule[:width], *body[: max(8, height - 4)], rule[:width], "↑↓ switch agent · ←→/Tab tree · Enter expand prompt · R refresh · Esc close"]
    ))


def run_swarm_inspector(
    snapshot_provider: Callable[[], Mapping[str, Any]],
    *,
    initial_tab: str = "agents",
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    no_color: bool = False,
    reduced_motion: bool = False,
    force: bool = False,
    app_input: Any | None = None,
    app_output: Any | None = None,
) -> None:
    """Open a live, keyboard-navigable, read-only swarm workspace."""

    if not PROMPT_TOOLKIT_AVAILABLE:
        return
    if not force and not rich_terminal_available(input_func, output):
        return
    state = SwarmInspectorState(tab=initial_tab if initial_tab in {"agents", "tree"} else "agents")
    holder: dict[str, Mapping[str, Any]] = {"snapshot": snapshot_provider()}
    unicode = terminal_supports_unicode(output)
    bindings = KeyBindings()

    def redraw(event: Any) -> None:
        state.clamp(holder["snapshot"])
        event.app.invalidate()

    @bindings.add("up")
    def _up(event: Any) -> None:
        state.move(holder["snapshot"], -1)
        redraw(event)

    @bindings.add("down")
    def _down(event: Any) -> None:
        state.move(holder["snapshot"], 1)
        redraw(event)

    @bindings.add("pageup")
    def _page_up(event: Any) -> None:
        state.move(holder["snapshot"], -8)
        redraw(event)

    @bindings.add("pagedown")
    def _page_down(event: Any) -> None:
        state.move(holder["snapshot"], 8)
        redraw(event)

    @bindings.add("left")
    def _left(event: Any) -> None:
        state.select_tab("agents")
        redraw(event)

    @bindings.add("right")
    def _right(event: Any) -> None:
        state.select_tab("tree")
        redraw(event)

    @bindings.add("tab")
    def _tab(event: Any) -> None:
        state.select_tab("tree" if state.tab == "agents" else "agents")
        redraw(event)

    @bindings.add("enter")
    @bindings.add("p")
    def _prompt(event: Any) -> None:
        state.prompt_expanded = not state.prompt_expanded
        redraw(event)

    @bindings.add("r")
    def _refresh(event: Any) -> None:
        holder["snapshot"] = snapshot_provider()
        redraw(event)

    @bindings.add("escape")
    @bindings.add("c-c")
    def _close(event: Any) -> None:
        event.app.exit(result=None)

    def frame() -> Any:
        try:
            size = get_app().output.get_size()
            width, height = int(size.columns), int(size.rows)
        except (AttributeError, RuntimeError, ValueError):
            width, height = 120, 34
        rendered = render_swarm_inspector(
            holder["snapshot"],
            state,
            width=max(60, width - 1),
            height=max(18, height - 1),
            unicode=unicode,
            tick=int(time.monotonic() * 8),
            animate=not reduced_motion,
        )
        return FormattedText([("class:details.body", rendered)])

    root = Window(
        content=FormattedTextControl(frame),
        wrap_lines=False,
        always_hide_cursor=True,
    )
    kwargs: dict[str, Any] = {}
    prompt_output = _prompt_output(output, app_output)
    if prompt_output is _UNUSABLE_OUTPUT:
        return
    if app_input is not None:
        kwargs["input"] = app_input
    if prompt_output is not None:
        kwargs["output"] = prompt_output
    application = Application(
        layout=Layout(root),
        key_bindings=bindings,
        style=_make_style(no_color),
        full_screen=True,
        mouse_support=False,
        **kwargs,
    )

    async def refresher() -> None:
        interval = 1.5 if reduced_motion else 0.75
        while True:
            await asyncio.sleep(interval)
            holder["snapshot"] = snapshot_provider()
            state.clamp(holder["snapshot"])
            get_app().invalidate()

    def pre_run() -> None:
        get_app().create_background_task(refresher())

    try:
        application.run(pre_run=pre_run)
    except (EOFError, KeyboardInterrupt):
        return


def _list_fragments(state: ChoiceListState, unicode: bool) -> Any:
    width = max(28, int(_app_columns() * (0.45 if _app_columns() >= 88 else 0.9)))
    fragments: list[tuple[str, str]] = []
    visible, above, below = state.viewport()
    if above:
        fragments.append(("class:choice.meta", _fit("  ↑ more" if unicode else "  [more above]", width) + "\n"))
    if not visible:
        fragments.append(("class:choice.disabled", _fit("  No matching choices", width)))
    previous_group: str | None = None
    for row, index in enumerate(visible):
        item = state.items[index]
        if item.group and item.group != previous_group:
            if fragments and not fragments[-1][1].endswith("\n"):
                fragments.append(("class:choice.meta", "\n"))
            fragments.append(("class:header.step", _fit(f"  [{item.group}]", width) + "\n"))
        previous_group = item.group
        selected = index == state.selected_index
        marker = "›" if unicode and selected else ">" if selected else " "
        status = "Unavailable" if item.disabled else item.meta
        text = f"{marker} {item.label}" + (f"  {status}" if status else "")
        style = "class:choice.selected" if selected else "class:choice.disabled" if item.disabled else "class:choice"
        fragments.append((style, _fit(text, width)))
        if row < len(visible) - 1 or below:
            fragments.append((style, "\n"))
    if below:
        fragments.append(("class:choice.meta", _fit("  ↓ more" if unicode else "  [more below]", width)))
    return FormattedText(fragments)


def _detail_fragments(state: ChoiceListState) -> Any:
    item = state.current
    if item is None:
        return FormattedText([("class:details.title", "No choice selected\n\n"), ("class:details.body", "Type to change the filter.")])
    fragments: list[tuple[str, str]] = [("class:details.title", item.label + "\n")]
    if item.meta:
        fragments.append(("class:choice.meta", item.meta + "\n"))
    fragments.append(("class:details.body", "\n" + (item.description or "No additional details.")))
    if item.disabled:
        fragments.extend(
            (
                ("class:warning", "\n\nUnavailable\n"),
                ("class:details.body", item.disabled_reason or "This choice cannot be selected."),
            )
        )
    return FormattedText(fragments)


def prompt_text(
    *,
    title: str,
    subtitle: str = "",
    step_label: str = "",
    initial: str = "",
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    no_color: bool = False,
    force: bool = False,
    app_input: Any | None = None,
    app_output: Any | None = None,
) -> str | None:
    """Collect one free-form answer in the same full-screen visual language."""

    def plain_fallback() -> str | None:
        try:
            value = input_func(f"{title}: ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        return value or None

    if not PROMPT_TOOLKIT_AVAILABLE:
        return plain_fallback()
    if not force and not rich_terminal_available(input_func, output):
        return plain_fallback()

    buffer = Buffer(multiline=False)
    buffer.text = str(initial)
    feedback = {"text": ""}
    bindings = KeyBindings()

    @bindings.add("enter")
    def _submit(event: Any) -> None:
        value = buffer.text.strip()
        if not value:
            feedback["text"] = "Write an answer before continuing."
            event.app.invalidate()
            return
        event.app.exit(result=value)

    @bindings.add("escape")
    @bindings.add("c-c")
    def _cancel(event: Any) -> None:
        event.app.exit(result=None)

    @bindings.add("c-q")
    def _exit_session(event: Any) -> None:
        event.app.exit(result=_EXIT_SELECTION)

    header_parts: list[tuple[str, str]] = []
    if step_label:
        header_parts.append(("class:header.step", step_label + "\n"))
    header_parts.append(("class:header.title", title + "\n"))
    if subtitle:
        header_parts.append(("class:header.subtitle", subtitle))
    header = Window(
        content=FormattedTextControl(FormattedText(header_parts)),
        height=1 + bool(step_label) + bool(subtitle),
        always_hide_cursor=True,
    )
    input_window = Window(
        content=BufferControl(buffer=buffer, focusable=True),
        style="class:composer.input",
        height=1,
    )
    composer = VSplit(
        [
            Window(
                content=FormattedTextControl(
                    FormattedText([("class:composer.prompt", "> ")])
                ),
                width=2,
                always_hide_cursor=True,
            ),
            input_window,
        ]
    )

    def feedback_fragments() -> Any:
        return FormattedText([("class:warning", feedback["text"])])

    root = HSplit(
        [
            header,
            Window(height=2),
            composer,
            Window(height=1),
            Window(
                content=FormattedTextControl(feedback_fragments),
                height=1,
                always_hide_cursor=True,
            ),
            Window(height=Dimension(weight=1)),
            Window(
                content=FormattedTextControl(
                    FormattedText([("class:footer", "Enter Save · Esc Back · Ctrl+Q Exit")])
                ),
                height=1,
                always_hide_cursor=True,
            ),
        ]
    )
    kwargs: dict[str, Any] = {}
    prompt_output = _prompt_output(output, app_output)
    if prompt_output is _UNUSABLE_OUTPUT:
        return plain_fallback()
    if app_input is not None:
        kwargs["input"] = app_input
    if prompt_output is not None:
        kwargs["output"] = prompt_output
    application = Application(
        layout=Layout(root, focused_element=input_window),
        key_bindings=bindings,
        style=_make_style(no_color),
        full_screen=True,
        mouse_support=False,
        **kwargs,
    )
    try:
        result = application.run()
    except (EOFError, KeyboardInterrupt):
        return None
    if result is _EXIT_SELECTION:
        raise UserExitRequested()
    return str(result) if isinstance(result, str) and result.strip() else None


def _horizontal_action_fragments(state: ChoiceListState) -> Any:
    fragments: list[tuple[str, str]] = []
    for index, item in enumerate(state.items):
        selected = index == state.selected_index
        style = (
            "class:choice.selected"
            if selected
            else "class:choice.disabled"
            if item.disabled
            else "class:choice"
        )
        label = f"  {item.label}  "
        fragments.append((style, label))
        if index < len(state.items) - 1:
            fragments.append(("", "   "))
    return FormattedText(fragments)


def select_horizontal_action(
    items: Iterable[ChoiceItem],
    *,
    title: str,
    body: str = "",
    subtitle: str = "",
    step_label: str = "",
    initial_key: str | None = None,
    shortcuts: Mapping[str, str] | None = None,
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    no_color: bool = False,
    force: bool = False,
    app_input: Any | None = None,
    app_output: Any | None = None,
    require_explicit_selection: bool = False,
    cancelable: bool = True,
) -> ChoiceItem | None:
    """Choose from a fixed horizontal action bar with Left/Right and Enter."""

    values = tuple(items)
    if not values:
        raise ValueError("horizontal action selector requires at least one item")
    if not PROMPT_TOOLKIT_AVAILABLE:
        return None
    if not force and not rich_terminal_available(input_func, output):
        return None

    state = ChoiceListState.create(
        values,
        initial_key=initial_key,
        page_size=len(values),
        filterable=False,
    )
    selection_armed = not require_explicit_selection
    bindings = KeyBindings()

    def redraw(event: Any) -> None:
        event.app.invalidate()

    def move(amount: int) -> None:
        nonlocal selection_armed
        indices = state.matching_indices
        if not indices:
            return
        try:
            position = indices.index(state.selected_index)
        except ValueError:
            position = 0
        for offset in range(1, len(indices) + 1):
            candidate = indices[(position + amount * offset) % len(indices)]
            if not state.items[candidate].disabled:
                state.selected_index = candidate
                state.feedback = ""
                selection_armed = True
                return

    @bindings.add("left")
    @bindings.add("s-tab")
    def _left(event: Any) -> None:
        move(-1)
        redraw(event)

    @bindings.add("right")
    @bindings.add("tab")
    def _right(event: Any) -> None:
        move(1)
        redraw(event)

    @bindings.add("enter")
    def _enter(event: Any) -> None:
        if not selection_armed:
            state.feedback = "Choose with Left/Right first, or press the highlighted letter."
            redraw(event)
            return
        selected = state.activate()
        if selected is not None:
            event.app.exit(result=selected)
        else:
            redraw(event)

    @bindings.add("escape")
    @bindings.add("c-c")
    def _cancel(event: Any) -> None:
        if cancelable:
            event.app.exit(result=None)
            return
        state.feedback = "Choose Yes or No explicitly; this request is still waiting."
        redraw(event)

    @bindings.add("c-q")
    def _exit_session(event: Any) -> None:
        event.app.exit(result=_EXIT_SELECTION)

    for shortcut, target_key in dict(shortcuts or {}).items():
        normalized = str(shortcut).strip().lower()
        if not normalized:
            continue

        def _shortcut(event: Any, key: str = str(target_key)) -> None:
            if not state.select_key(key):
                state.feedback = "That action is unavailable."
                redraw(event)
                return
            selected = state.activate()
            if selected is not None:
                event.app.exit(result=selected)
            else:
                redraw(event)

        bindings.add(normalized)(_shortcut)

    header_parts: list[tuple[str, str]] = []
    if step_label:
        header_parts.append(("class:header.step", step_label + "\n"))
    header_parts.append(("class:header.title", title + "\n"))
    if subtitle:
        header_parts.append(("class:header.subtitle", subtitle))
    header = Window(
        content=FormattedTextControl(FormattedText(header_parts)),
        height=1 + bool(step_label) + bool(subtitle),
        always_hide_cursor=True,
    )
    body_window = Window(
        content=FormattedTextControl(
            FormattedText([("class:details.body", str(body).strip())])
        ),
        wrap_lines=True,
        always_hide_cursor=True,
        height=Dimension(weight=1),
    )
    feedback = Window(
        content=FormattedTextControl(
            lambda: FormattedText([("class:warning", state.feedback)])
        ),
        height=1,
        always_hide_cursor=True,
    )
    actions = Window(
        content=FormattedTextControl(lambda: _horizontal_action_fragments(state)),
        align="CENTER",
        wrap_lines=True,
        height=2,
        always_hide_cursor=True,
    )
    shortcut_hint = ""
    if shortcuts:
        shortcut_hint = " · " + "/".join(str(key).upper() for key in shortcuts) + " Quick select"
    footer = Window(
        content=FormattedTextControl(
            FormattedText(
                [("class:footer", "←/→ Switch · Enter Select · Esc Back" + shortcut_hint)]
            )
        ),
        align="CENTER",
        height=1,
        always_hide_cursor=True,
    )
    root = HSplit(
        [
            header,
            Window(height=1),
            body_window,
            feedback,
            Window(height=1, char="─" if terminal_supports_unicode(output) else "-"),
            actions,
            footer,
        ]
    )
    kwargs: dict[str, Any] = {}
    prompt_output = _prompt_output(output, app_output)
    if prompt_output is _UNUSABLE_OUTPUT:
        return None
    if app_input is not None:
        kwargs["input"] = app_input
    if prompt_output is not None:
        kwargs["output"] = prompt_output
    application = Application(
        layout=Layout(root),
        key_bindings=bindings,
        style=_make_style(no_color),
        full_screen=True,
        mouse_support=False,
        **kwargs,
    )
    try:
        result = application.run()
    except (EOFError, KeyboardInterrupt):
        return None
    if result is _EXIT_SELECTION:
        raise UserExitRequested()
    return result if isinstance(result, ChoiceItem) else None


def select_choice(
    items: Iterable[ChoiceItem],
    *,
    title: str,
    subtitle: str = "",
    step_label: str = "",
    action_label: str = "Choose",
    initial_key: str | None = None,
    filterable: bool = True,
    page_size: int = 7,
    input_func: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    no_color: bool = False,
    reduced_motion: bool = False,
    force: bool = False,
    app_input: Any | None = None,
    app_output: Any | None = None,
    shortcuts: Mapping[str, str] | None = None,
) -> ChoiceItem | None:
    """Open a full-screen keyboard selector and return its item, or ``None``.

    Disabled choices remain focusable so their explanation is visible, but
    Enter cannot activate them.  Typing filters across labels, keys, metadata,
    and descriptions. Esc returns ``None``; Ctrl+Q raises
    :class:`UserExitRequested` to leave the whole session.
    """

    del reduced_motion  # The selector itself has no continuously animated region.
    if not PROMPT_TOOLKIT_AVAILABLE:
        return None
    if not force and not rich_terminal_available(input_func, output):
        return None
    unicode = terminal_supports_unicode(output)
    state = ChoiceListState.create(
        items,
        initial_key=initial_key,
        page_size=page_size,
        filterable=filterable,
    )
    bindings = KeyBindings()

    def redraw(event: Any) -> None:
        event.app.invalidate()

    @bindings.add("up")
    def _up(event: Any) -> None:
        state.move(-1)
        redraw(event)

    @bindings.add("down")
    def _down(event: Any) -> None:
        state.move(1)
        redraw(event)

    @bindings.add("home")
    def _home(event: Any) -> None:
        state.home()
        redraw(event)

    @bindings.add("end")
    def _end(event: Any) -> None:
        state.end()
        redraw(event)

    @bindings.add("pageup")
    def _page_up(event: Any) -> None:
        state.page(-1)
        redraw(event)

    @bindings.add("pagedown")
    def _page_down(event: Any) -> None:
        state.page(1)
        redraw(event)

    @bindings.add("backspace")
    def _backspace(event: Any) -> None:
        state.backspace()
        redraw(event)

    @bindings.add("c-u")
    def _clear(event: Any) -> None:
        state.clear_query()
        redraw(event)

    @bindings.add("enter")
    def _enter(event: Any) -> None:
        selected = state.activate()
        if selected is not None:
            event.app.exit(result=selected)
        else:
            redraw(event)

    @bindings.add("escape")
    @bindings.add("c-c")
    def _cancel(event: Any) -> None:
        event.app.exit(result=None)

    @bindings.add("c-q")
    def _exit_session(event: Any) -> None:
        event.app.exit(result=_EXIT_SELECTION)

    for shortcut, target_key in dict(shortcuts or {}).items():
        normalized_shortcut = str(shortcut).strip().lower()
        if not normalized_shortcut or normalized_shortcut in {
            "up", "down", "home", "end", "pageup", "pagedown", "enter",
            "escape", "c-c", "c-q", "backspace", "c-u",
        }:
            continue

        def _shortcut(event: Any, key: str = str(target_key)) -> None:
            if not state.select_key(key):
                state.feedback = "That shortcut is unavailable."
                redraw(event)
                return
            selected = state.activate()
            if selected is not None:
                event.app.exit(result=selected)
            else:
                redraw(event)

        bindings.add(normalized_shortcut)(_shortcut)

    @bindings.add("<any>")
    def _filter(event: Any) -> None:
        if filterable and event.data and event.data.isprintable():
            state.append_query(event.data)
            redraw(event)

    header_parts: list[tuple[str, str]] = []
    if step_label:
        header_parts.append(("class:header.step", step_label + "\n"))
    header_parts.append(("class:header.title", title + "\n"))
    if subtitle:
        header_parts.append(("class:header.subtitle", subtitle))
    header_height = 1 + bool(step_label) + bool(subtitle)
    header = Window(
        content=FormattedTextControl(FormattedText(header_parts)),
        height=header_height,
        always_hide_cursor=True,
    )

    def filter_fragments() -> Any:
        if not filterable:
            return FormattedText([])
        label = f"Filter: {state.query}" if state.query else "Type to filter"
        return FormattedText([("class:filter", label)])

    filter_window = Window(
        content=FormattedTextControl(filter_fragments),
        height=1 if filterable else 0,
        always_hide_cursor=True,
    )

    def make_list_window() -> Any:
        return Window(
            content=FormattedTextControl(lambda: _list_fragments(state, unicode)),
            wrap_lines=False,
            always_hide_cursor=True,
        )

    def make_detail_window() -> Any:
        return Window(
            content=FormattedTextControl(lambda: _detail_fragments(state)),
            wrap_lines=True,
            always_hide_cursor=True,
        )

    wide = VSplit(
        [make_list_window(), Window(width=2, char=" "), make_detail_window()],
        padding=1,
    )
    narrow = HSplit(
        [
            make_list_window(),
            Window(height=1, char="─" if unicode else "-"),
            make_detail_window(),
        ]
    )
    body = DynamicContainer(lambda: wide if _app_columns() >= 88 else narrow)

    def feedback_fragments() -> Any:
        return FormattedText([("class:warning", state.feedback)]) if state.feedback else FormattedText([])

    feedback = Window(
        content=FormattedTextControl(feedback_fragments),
        height=1,
        always_hide_cursor=True,
    )
    def footer_fragments() -> Any:
        shortcut_hint = ""
        if shortcuts:
            labels = ", ".join(str(key).upper() for key in shortcuts)
            shortcut_hint = f" · {labels} Quick action"
        return FormattedText(
            [
                (
                    "class:footer",
                    _fit(
                        _choice_footer(_app_columns(), action_label, filterable, unicode)
                        + shortcut_hint,
                        _app_columns(),
                    ).rstrip(),
                )
            ]
        )

    footer = Window(
        content=FormattedTextControl(footer_fragments),
        height=1,
        always_hide_cursor=True,
    )
    root = HSplit([header, Window(height=1), filter_window, Window(height=1), body, feedback, footer])
    kwargs: dict[str, Any] = {}
    prompt_output = _prompt_output(output, app_output)
    if prompt_output is _UNUSABLE_OUTPUT:
        return None
    if app_input is not None:
        kwargs["input"] = app_input
    if prompt_output is not None:
        kwargs["output"] = prompt_output
    application = Application(
        layout=Layout(root),
        key_bindings=bindings,
        style=_make_style(no_color),
        full_screen=True,
        mouse_support=False,
        **kwargs,
    )
    try:
        result = application.run()
    except (EOFError, KeyboardInterrupt):
        return None
    if result is _EXIT_SELECTION:
        raise UserExitRequested()
    return result if isinstance(result, ChoiceItem) else None


__all__ = [
    "ChoiceItem",
    "ChoiceListState",
    "SwarmInspectorState",
    "NINE_DOT_STATES",
    "NineDotFrame",
    "PROMPT_TOOLKIT_AVAILABLE",
    "PersistentWorkspaceApp",
    "UserExitRequested",
    "WorkspaceInput",
    "nine_dot_frame",
    "inline_square_levels",
    "loading_grid_levels",
    "render_choices",
    "render_nine_dot",
    "render_welcome",
    "render_persistent_workspace",
    "prompt_text",
    "select_horizontal_action",
    "rich_terminal_available",
    "run_loading_task",
    "run_swarm_inspector",
    "run_welcome_screen",
    "select_choice",
    "render_swarm_inspector",
    "swarm_agent_name",
    "terminal_supports_unicode",
]
