"""Automatic model routing: a light model for simple turns, a heavy one for the rest.

A machine with 24 GB holds one large model at a time, not two, so routing is
between exactly two local models. A greeting, a date or a quick reminder goes to
the light model and answers in a second or two; files, projects, code, long or
multi-step requests go to the heavy one.

The decision is made by rules on the message alone, never by asking a model:
an extra call would cost more than the light model saves.

Heavy when any of these holds (checked in this order; the first one is the
reason recorded on the reply):

- ``attachments``  -- files are attached (the web UI's ``[Attached files]`` format)
- ``project``      -- the chat belongs to a project (its documents are in play)
- ``follow_up``    -- the previous reply in this chat was orchestrated (several agents)
- ``code``         -- a code block or code-like lines (``def``, ``import``, ``{ ... ;``)
- ``long``         -- the message is longer than :data:`LONG_MESSAGE_CHARS`
- ``multi_step``   -- "y luego", "and then", a numbered list ...
- ``keyword:<w>``  -- analysis, comparison, report, plan, summary, programming,
  debugging; translation only when the text to translate is long
- ``long_chat``    -- the conversation already has :data:`LONG_CHAT_MESSAGES` messages

Light otherwise (``simple``): greetings, short questions, dates and times, quick
facts, creating a routine or reminder, small talk.

A turn can still move to the heavy model after it starts (``escalated:<why>``):
when the light model fails with an error, or when the planner decides the turn
needs several agents. See :meth:`TurnRoute.escalate`.

Routing applies only with the ``ollama`` provider; a cloud model is one model.
"""

from __future__ import annotations

import re
import unicodedata
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal

Route = Literal["light", "heavy"]

#: Longer than this and the request is not a quick one.
LONG_MESSAGE_CHARS = 400
#: Translating more than this is real work; a word or a phrase is not.
LONG_TRANSLATION_CHARS = 150
#: A conversation this long is more context than a small model keeps track of.
LONG_CHAT_MESSAGES = 40

_FILES_MARK = "[Attached files]\n"

#: Stems, matched at the start of a word on accent-free lowercase text.
_HEAVY_STEMS_ES = (
    "analiz", "analisis", "compara", "informe", "reporte", "planific", "plan de",
    "resum", "programacion", "codigo", "depur", "refactoriz", "excepcion",
)
_HEAVY_STEMS_EN = (
    "analy", "compare", "comparison", "report", "plan for", "planning", "summar", "programming",
    "code", "coding", "function", "debug", "bug", "refactor", "script",
    "exception", "traceback", "python", "javascript", "typescript", "sql",
)
_TRANSLATE_STEMS = ("traduc", "translat")

_MULTI_STEP = re.compile(
    r"\b(y luego|y despues|despues de eso|a continuacion|primero\b.*\bluego"
    r"|and then|, then|after that|first\b.*\bthen)\b",
    re.DOTALL,
)
_LIST_ITEM = re.compile(r"^\s*(\d+[.)]|[-*•])\s+\S", re.MULTILINE)
_CODE_LINE = re.compile(
    r"^\s*(def |class |import |from \S+ import |function |const |let |var "
    r"|public |private |#include|SELECT |<\w+[ >])",
    re.MULTILINE,
)
_CODE_END = re.compile(r"[{};]\s*$", re.MULTILINE)


def _plain(text: str) -> str:
    """Lowercase without accents, so 'Análisis' and 'analisis' match alike."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _first_stem(text: str, stems: tuple[str, ...]) -> str | None:
    for stem in stems:
        if re.search(rf"\b{re.escape(stem)}", text):
            return stem
    return None


def _looks_like_code(message: str) -> bool:
    if "```" in message:
        return True
    if _CODE_LINE.search(message):
        return True
    return len(_CODE_END.findall(message)) >= 2


def choose_model(
    message: str,
    *,
    has_attachments: bool = False,
    in_project: bool = False,
    history_len: int = 0,
    previous_orchestrated: bool = False,
) -> tuple[Route, str]:
    """Pick ``"light"`` or ``"heavy"`` for one chat turn, with the reason.

    Pure: no model call, no I/O. See the module docstring for the rules.
    """
    if has_attachments or message.startswith(_FILES_MARK):
        return "heavy", "attachments"
    if in_project:
        return "heavy", "project"
    if previous_orchestrated:
        return "heavy", "follow_up"
    if _looks_like_code(message):
        return "heavy", "code"
    if len(message) > LONG_MESSAGE_CHARS:
        return "heavy", "long"

    text = _plain(message)
    if _MULTI_STEP.search(text) or len(_LIST_ITEM.findall(message)) >= 2:
        return "heavy", "multi_step"
    stem = _first_stem(text, _HEAVY_STEMS_ES) or _first_stem(text, _HEAVY_STEMS_EN)
    if stem:
        return "heavy", f"keyword:{stem}"
    stem = _first_stem(text, _TRANSLATE_STEMS)
    if stem and len(message) > LONG_TRANSLATION_CHARS:
        return "heavy", f"keyword:{stem}"
    if history_len >= LONG_CHAT_MESSAGES:
        return "heavy", "long_chat"
    return "light", "simple"


# ── The route of the turn being run ──────────────────────────────────


@dataclass
class TurnRoute:
    """Which model this turn runs on, and why.

    Held in :data:`current_route`. It is a mutable object on purpose: LangGraph
    runs each node in a copy of the context, so a node that *set* the variable
    would change nothing for the next node; mutating the shared object does.
    Each chat turn runs in its own task with its own object, so concurrent
    chats never see each other's choice.
    """

    route: Route
    reason: str
    model: str
    heavy_model: str

    def escalate(self, why: str) -> bool:
        """Move a light turn to the heavy model. ``False`` if already heavy."""
        if self.route == "heavy" or self.model == self.heavy_model:
            return False
        self.route = "heavy"
        self.model = self.heavy_model
        self.reason = f"escalated:{why}"
        return True


current_route: ContextVar[TurnRoute | None] = ContextVar("nova_turn_route", default=None)


def escalate(why: str) -> bool:
    """Escalate the current turn, if it has a light route. ``False`` otherwise."""
    route = current_route.get()
    return route.escalate(why) if route is not None else False
