"""Run history a person can read.

``task_executions`` already records when a run started, how long it took, the
model's answer and the raw exception text. What it stores is fine for a log but
not for someone asking "did it work, and if not, why?": the answer can be two
thousand characters long and the error is whatever the failing library said
("All connection attempts failed"). This module turns a stored execution into
the short result and the plain-language reason the history view shows, without
changing what is stored.
"""

from __future__ import annotations

import re
from typing import Optional

from scheduler.schedule import normalise_lang

#: Stored as the error of a run that was still "running" when NOVA started
#: again: the process was closed (or crashed) before the run could finish.
INTERRUPTED = "interrupted"

_RESULT_LIMIT = 280
_DETAIL_LIMIT = 200

# First match wins, so the specific causes come before the vague ones.
_REASONS: list[tuple[re.Pattern[str], dict[str, str]]] = [
    (re.compile(rf"^{INTERRUPTED}$"), {
        "en": "NOVA was closed before this run finished.",
        "es": "NOVA se cerró antes de que terminara esta ejecución.",
    }),
    (re.compile(r"connection attempts failed|connect(ion)? ?(error|refused)|connecterror|"
                r"cannot connect|name or service not known|nodename nor servname|11434"), {
        "en": "NOVA could not reach the language model. Check that Ollama (or the provider "
              "chosen in Settings) is running and reachable.",
        "es": "NOVA no pudo conectar con el modelo de lenguaje. Comprueba que Ollama (o el "
              "proveedor elegido en Ajustes) está en marcha y accesible.",
    }),
    (re.compile(r"timed? ?out|timeout"), {
        "en": "The run took too long and was stopped before it finished.",
        "es": "La ejecución tardó demasiado y se detuvo antes de terminar.",
    }),
    (re.compile(r"rate.?limit|too many requests|\b429\b"), {
        "en": "The model provider is limiting requests right now. It will be tried again at the next run.",
        "es": "El proveedor del modelo está limitando las peticiones. Se volverá a intentar en la próxima ejecución.",
    }),
    (re.compile(r"invalid_grant|token (has )?(expired|been revoked)|reconnect|not connected|"
                r"no (google|microsoft|github) (account|connection)"), {
        "en": "A connected account needs to be connected again (see Connections).",
        "es": "Hay que volver a conectar una de las cuentas (mira Conexiones).",
    }),
    (re.compile(r"api.?key|unauthori[sz]ed|authentication|\b401\b|\b403\b|permission denied"), {
        "en": "The model provider rejected the credentials. Check the API key in Settings.",
        "es": "El proveedor del modelo rechazó las credenciales. Revisa la clave de API en Ajustes.",
    }),
    (re.compile(r"model .{0,80}not found|pull(ing)? the model|no such model|\b404\b"), {
        "en": "The selected model is not available. Choose or download a model in Settings.",
        "es": "El modelo seleccionado no está disponible. Elige o descarga un modelo en Ajustes.",
    }),
    (re.compile(r"llm (is )?not (initiali[sz]ed|configured)|no llm"), {
        "en": "No language model is configured. Choose one in Settings.",
        "es": "No hay ningún modelo de lenguaje configurado. Elige uno en Ajustes.",
    }),
]


def _one_line(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1].rstrip() + "…"


def short_result(summary: Optional[str]) -> Optional[str]:
    """The answer of a run, cut to a line or two for the history list."""
    if not summary or not summary.strip():
        return None
    return _one_line(summary, _RESULT_LIMIT)


def explain_failure(error: Optional[str], lang: str = "en") -> str:
    """Why a run failed, in words that suggest what to do about it."""
    lang = normalise_lang(lang)
    raw = (error or "").strip()
    lowered = raw.lower()
    for pattern, message in _REASONS:
        if pattern.search(lowered):
            return message[lang]
    if not raw:
        return ("La ejecución falló por un motivo desconocido." if lang == "es"
                else "The run failed for an unknown reason.")
    detail = _one_line(raw, _DETAIL_LIMIT)
    return f"La ejecución falló: {detail}" if lang == "es" else f"The run failed: {detail}"


def describe_execution(status: str, result_summary: Optional[str], error: Optional[str],
                       lang: str = "en") -> dict[str, object]:
    """The three things the history view needs: did it work, what came out, why not."""
    if status == "success":
        return {"succeeded": True, "result": short_result(result_summary), "failure_reason": None}
    if status == "running":
        return {"succeeded": None, "result": None, "failure_reason": None}
    return {"succeeded": False, "result": None, "failure_reason": explain_failure(error, lang)}
