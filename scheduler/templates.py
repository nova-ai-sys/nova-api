"""Ready-made automations.

An empty automations page asks the user to imagine what NOVA could do on a
schedule. A handful of templates answers that question and gets them to a first
working automation in two clicks. They are data, not tasks: the UI shows them,
the user adjusts the time and confirms, and only then is a task created through
the normal endpoint.

``requires`` names the connection a template needs ("google", "microsoft") so
the UI can offer to connect it first, or hide what cannot work yet.
"""

from __future__ import annotations

from typing import Any, Optional

from scheduler.schedule import Schedule, describe, normalise_lang

_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "email-summary-google",
        "requires": "google",
        "schedule": {"kind": "daily", "time": "08:00"},
        "name": {"en": "Daily email summary (Gmail)", "es": "Resumen diario del correo (Gmail)"},
        "prompt": {
            "en": "Summarise the emails that arrived in my Gmail inbox in the last 24 hours. "
                  "Group them by importance and tell me which ones need a reply.",
            "es": "Resume los correos que han llegado a mi bandeja de Gmail en las últimas 24 horas. "
                  "Agrúpalos por importancia y dime cuáles necesitan respuesta.",
        },
    },
    {
        "id": "email-summary-microsoft",
        "requires": "microsoft",
        "schedule": {"kind": "daily", "time": "08:00"},
        "name": {"en": "Daily email summary (Outlook)", "es": "Resumen diario del correo (Outlook)"},
        "prompt": {
            "en": "Summarise the emails that arrived in my Outlook inbox in the last 24 hours. "
                  "Group them by importance and tell me which ones need a reply.",
            "es": "Resume los correos que han llegado a mi bandeja de Outlook en las últimas 24 horas. "
                  "Agrúpalos por importancia y dime cuáles necesitan respuesta.",
        },
    },
    {
        "id": "tomorrow-agenda-google",
        "requires": "google",
        "schedule": {"kind": "daily", "time": "20:00"},
        "name": {"en": "Tomorrow's agenda (Google Calendar)", "es": "Agenda de mañana (Google Calendar)"},
        "prompt": {
            "en": "List tomorrow's events in my Google Calendar with their times and places, "
                  "and point out any that overlap.",
            "es": "Enumera los eventos de mañana en mi Google Calendar con sus horas y lugares, "
                  "y avísame si alguno se solapa.",
        },
    },
    {
        "id": "tomorrow-agenda-microsoft",
        "requires": "microsoft",
        "schedule": {"kind": "daily", "time": "20:00"},
        "name": {"en": "Tomorrow's agenda (Outlook)", "es": "Agenda de mañana (Outlook)"},
        "prompt": {
            "en": "List tomorrow's events in my Outlook calendar with their times and places, "
                  "and point out any that overlap.",
            "es": "Enumera los eventos de mañana en mi calendario de Outlook con sus horas y lugares, "
                  "y avísame si alguno se solapa.",
        },
    },
    {
        "id": "weekly-review",
        "requires": None,
        "schedule": {"kind": "weekly", "time": "17:00", "days": [4]},
        "name": {"en": "Weekly review", "es": "Revisión semanal"},
        "prompt": {
            "en": "Review what we worked on this week using your memory and notes: what got done, "
                  "what is still open, and three priorities for next week.",
            "es": "Repasa en qué hemos trabajado esta semana usando tu memoria y tus notas: qué se ha "
                  "hecho, qué sigue pendiente y tres prioridades para la semana que viene.",
        },
    },
    {
        "id": "month-end-reminder",
        "requires": None,
        "schedule": {"kind": "monthly", "time": "09:00", "day_of_month": 31},
        "name": {"en": "Month-end reminder", "es": "Recordatorio de fin de mes"},
        "prompt": {
            "en": "Remind me to review this month's invoices and expenses.",
            "es": "Recuérdame que revise las facturas y los gastos de este mes.",
        },
    },
]


def list_templates(lang: Optional[str] = "en") -> list[dict[str, Any]]:
    """The built-in templates in one language, each with its schedule in words."""
    lang = normalise_lang(lang)
    templates = []
    for entry in _TEMPLATES:
        schedule = Schedule(**entry["schedule"])
        templates.append({
            "id": entry["id"],
            "name": entry["name"][lang],
            "prompt": entry["prompt"][lang],
            "schedule": schedule.to_dict(),
            "human": describe(schedule, lang),
            "requires": entry["requires"],
        })
    return templates
