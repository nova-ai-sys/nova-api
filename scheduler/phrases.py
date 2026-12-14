"""Read a schedule out of a sentence, without a model.

"Remind me every Friday to check the invoices" and "cada lunes a las 9 resúmeme
el correo" follow a small number of patterns. Matching those with rules is
instant, costs nothing, gives the same answer every time and works when no
model is running -- so the rules go first and the model is only asked about the
sentences they cannot decide (see ``scheduler.interpret``).

How it works: the text is folded (lower case, no accents) and a list of rules
is run over it in order, most specific first. Each rule that matches records
what it learnt and which characters it used. At the end the facts are combined
into one ``Schedule``, and only the words that the chosen schedule actually used
are removed from the text -- so in "every evening tell me tomorrow's agenda",
"tomorrow" stays in the prompt where it belongs.

The rules never guess beyond the sentence: when two readings conflict, or
nothing about time is said, the answer is ``None`` and the caller decides.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable, Optional
from zoneinfo import ZoneInfo

from scheduler.schedule import Schedule

#: Used when a sentence names a day but no time ("every Friday ...").
DEFAULT_TIME = (9, 0)

_NAME_LIMIT = 60
_FILLER = "\x00"  # marks consumed text; not a space, so rules cannot bridge it


class PhraseError(ValueError):
    """The sentence was understood, but cannot become an automation as it stands.

    ``code`` is stable ("past", "need_time", "no_task"); the caller picks the
    message and its language.
    """

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass
class ParsedPhrase:
    """What the rules made of a sentence."""

    name: str
    prompt: str
    schedule: Schedule
    lang: str


# ── Vocabulary ───────────────────────────────────────────────────────

_NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "fifteen": 15, "twenty": 20, "thirty": 30, "forty-five": 45,
    "un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
    "quince": 15, "veinte": 20, "treinta": 30,
}
_NUM = r"(?:\d{1,3}|" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")"

_DAYS_EN = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_DAYS_ES = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]
_WD_EN = "(?:" + "|".join(_DAYS_EN) + ")"
_WD_ES = "(?:" + "|".join(_DAYS_ES) + ")"

_MONTHS_EN = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4,
    "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8,
    "september": 9, "sept": 9, "sep": 9, "october": 10, "oct": 10, "november": 11,
    "nov": 11, "december": 12, "dec": 12,
}
_MONTHS_ES = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
    "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11,
    "diciembre": 12,
}
_MON_EN = "(?:" + "|".join(sorted(_MONTHS_EN, key=len, reverse=True)) + ")"
_MON_ES = "(?:" + "|".join(sorted(_MONTHS_ES, key=len, reverse=True)) + ")"

# Parts of the day, for "every morning" and "a las 9 de la noche".
_DAYPART_TIMES = {
    "morning": (9, 0), "afternoon": (16, 0), "evening": (19, 0), "night": (21, 0),
    "manana": (9, 0), "tarde": (16, 0), "noche": (21, 0), "madrugada": (5, 0),
}

_AMPM = r"(a\.?\s?m\.?|p\.?\s?m\.?)"


def _fold(text: str) -> tuple[str, str]:
    """The text in NFC and a lower-case, accent-free copy of the same length.

    Equal length matters: rules match on the folded copy and their character
    positions are then used to cut the original.
    """
    original = unicodedata.normalize("NFC", text)
    folded = []
    for char in original:
        base = unicodedata.normalize("NFD", char)[0]
        lowered = base.lower()
        folded.append(lowered if len(lowered) == 1 else base)
    return original, "".join(folded)


def _number(token: str) -> Optional[int]:
    token = " ".join(token.split())
    if token.isdigit():
        return int(token)
    return _NUMBER_WORDS.get(token)


# ── What the rules learn ─────────────────────────────────────────────


@dataclass
class _Facts:
    now: datetime
    time: Optional[tuple[int, int]] = None
    time_is_exact: bool = True               # False for a bare "at 10": morning or night?
    part: Optional[str] = None               # "morning", "noche"...
    interval: Optional[int] = None
    offset: Optional[timedelta] = None       # "in 20 minutes"
    day_offset: Optional[int] = None         # "tomorrow", "in 3 days"
    explicit_date: Optional[tuple[Optional[int], int, int]] = None
    weekdays: set[int] = field(default_factory=set)
    once_weekday: Optional[int] = None
    strictly_next: bool = False              # "next Friday" said on a Friday
    day_of_month: Optional[int] = None
    daily: bool = False
    weekly: bool = False
    monthly: bool = False
    conflict: bool = False
    spans: list[tuple[int, int, str]] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)

    def set_time(self, hour: int, minute: int, exact: bool = True) -> bool:
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return False
        if self.time is not None and self.time != (hour, minute):
            self.conflict = True  # two different times: one schedule cannot say that
        self.time = (hour, minute)
        self.time_is_exact = exact
        return True

    def clock(self) -> tuple[int, int]:
        """The time of day to use: the one said, the part of day, or the default."""
        if self.time is None:
            return _DAYPART_TIMES[self.part] if self.part else DEFAULT_TIME
        if not self.time_is_exact and self.part:
            # "every night at 10" means 22:00, though nobody said "pm".
            return _clock(self.time[0], self.time[1], None, self.part) or self.time
        return self.time

    def set_day_of_month(self, day: int) -> bool:
        if not 1 <= day <= 31:
            return False
        if self.day_of_month is not None and self.day_of_month != day:
            self.conflict = True
        self.day_of_month = day
        return True


def _clock(hour: int, minute: int, meridiem: Optional[str], part: Optional[str]) -> Optional[tuple[int, int]]:
    """Turn "9", "pm"/"de la tarde" into a 24-hour time."""
    marker = re.sub(r"[.\s]", "", meridiem or "")
    if marker:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if marker == "pm" else 0)
    elif part in ("afternoon", "evening", "tarde") and 1 <= hour <= 11:
        hour += 12
    elif part in ("night", "noche"):
        if hour == 12:
            hour = 0
        elif 5 <= hour <= 11:
            hour += 12
    elif part in ("morning", "manana", "madrugada") and hour == 12:
        hour = 0
    return hour, minute


# Each handler returns a role ("time", "daily"...) when it accepts the match,
# or None to leave the text alone. The role decides later whether those words
# are removed from the prompt.
_Handler = Callable[[re.Match, _Facts], Optional[str]]


def _time_es(m: re.Match, f: _Facts) -> Optional[str]:
    hour = 1 if m.group(1) == "una" else int(m.group(1))
    minute = int(m.group(2)) if m.group(2) else 0
    if m.group(3) == "media":
        minute = 30
    elif m.group(3) == "cuarto":
        minute = 15
    if m.group(4):  # "menos cuarto"
        hour, minute = hour - 1, 45
    clock = _clock(hour, minute, m.group(5), m.group(6))
    exact = bool(m.group(5) or m.group(6))
    return "time" if clock and f.set_time(*clock, exact=exact) else None


def _time_en(m: re.Match, f: _Facts) -> Optional[str]:
    minute = int(m.group(2)) if m.group(2) else 0
    part = m.group(4) or m.group(5)
    clock = _clock(int(m.group(1)), minute, m.group(3), part)
    return "time" if clock and f.set_time(*clock, exact=bool(m.group(3) or part)) else None


def _time_bare(m: re.Match, f: _Facts) -> Optional[str]:
    minute = int(m.group(2)) if m.group(2) else 0
    clock = _clock(int(m.group(1)), minute, m.group(3), None)
    return "time" if clock and f.set_time(*clock, exact=bool(m.group(3))) else None


def _time_meridiem_only(m: re.Match, f: _Facts) -> Optional[str]:
    clock = _clock(int(m.group(1)), 0, m.group(2), None)
    return "time" if clock and f.set_time(*clock) else None


def _named_time(m: re.Match, f: _Facts) -> Optional[str]:
    hour = 0 if m.group(1) in ("midnight", "medianoche") else 12
    return "time" if f.set_time(hour, 0) else None


def _minutes(amount: Optional[str], unit: str) -> Optional[int]:
    if amount is None:
        count = 1.0
    elif amount.startswith(("half", "media")):
        count = 0.5
    elif amount == "other":
        count = 2.0
    else:
        number = _number(amount)
        if not number:
            return None
        count = float(number)
    per_unit = 60 if unit.startswith(("h", "hr")) else 1
    total = count * per_unit
    return int(total) if total >= 1 and total == int(total) else None


def _interval(m: re.Match, f: _Facts) -> Optional[str]:
    minutes = _minutes(m.group(1), m.group(2))
    if minutes is None:
        return None
    if f.interval is not None and f.interval != minutes:
        f.conflict = True
    f.interval = minutes
    return "interval"


def _hourly(m: re.Match, f: _Facts) -> Optional[str]:
    f.interval = 60
    return "interval"


def _offset(m: re.Match, f: _Facts) -> Optional[str]:
    amount, unit = m.group(1), m.group(2)
    if unit.startswith(("d", "w", "s")):  # days, weeks, días, semanas
        number = _number(amount)
        if not number:
            return None
        f.day_offset = number * (7 if unit.startswith(("w", "s")) else 1)
        return "day"
    minutes = _minutes(amount, unit)
    if minutes is None:
        return None
    f.offset = timedelta(minutes=minutes)
    return "offset"


def _monthly_day(m: re.Match, f: _Facts) -> Optional[str]:
    if not f.set_day_of_month(int(m.group(1))):
        return None
    f.monthly = True
    return "monthly"


def _monthly_edge(m: re.Match, f: _Facts) -> Optional[str]:
    f.set_day_of_month(1 if m.group(1) in ("first", "primer") else 31)
    f.monthly = True
    return "monthly"


def _month_end(m: re.Match, f: _Facts) -> Optional[str]:
    f.set_day_of_month(31)
    f.monthly = True
    return "monthly"


def _monthly_flag(m: re.Match, f: _Facts) -> Optional[str]:
    f.monthly = True
    return "monthly"


def _bare_day_of_month(m: re.Match, f: _Facts) -> Optional[str]:
    return "day_of_month" if f.set_day_of_month(int(m.group(1))) else None


def _set_date(f: _Facts, year: Optional[int], month: int, day: int) -> Optional[str]:
    try:
        date(year or 2024, month, day)  # 2024 is a leap year: 29 February is a date
    except ValueError:
        return None
    if f.explicit_date is not None:
        f.conflict = True
    f.explicit_date = (year, month, day)
    return "day"


def _date_day_month(months: dict[str, int]) -> _Handler:
    def handler(m: re.Match, f: _Facts) -> Optional[str]:
        year = int(m.group(3)) if m.group(3) else None
        return _set_date(f, year, months[m.group(2)], int(m.group(1)))
    return handler


def _date_month_day(m: re.Match, f: _Facts) -> Optional[str]:
    year = int(m.group(3)) if m.group(3) else None
    return _set_date(f, year, _MONTHS_EN[m.group(1)], int(m.group(2)))


def _date_iso(m: re.Match, f: _Facts) -> Optional[str]:
    return _set_date(f, int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _weekday_group(days: set[int]) -> _Handler:
    def handler(m: re.Match, f: _Facts) -> Optional[str]:
        f.weekdays |= days
        return "weekdays"
    return handler


def _weekday_range(names: list[str]) -> _Handler:
    def handler(m: re.Match, f: _Facts) -> Optional[str]:
        start, end = names.index(m.group(1)), names.index(m.group(2))
        day = start
        while True:  # wraps, so "Friday to Monday" works
            f.weekdays.add(day)
            if day == end:
                break
            day = (day + 1) % 7
        return "weekdays"
    return handler


def _weekday_list(names: list[str], recurring_prefixes: tuple[str, ...],
                  next_prefixes: tuple[str, ...]) -> _Handler:
    finder = re.compile("(" + "|".join(names) + ")(s?)")

    def handler(m: re.Match, f: _Facts) -> Optional[str]:
        prefix = " ".join((m.group(1) or "").split())
        found = finder.findall(m.group(2))
        days = {names.index(name) for name, _ in found}
        # "lunes" is its own plural, so in Spanish only the article tells.
        plural = any(suffix for name, suffix in found if not name.endswith("s"))
        if prefix in recurring_prefixes or plural or len(days) > 1:
            f.weekdays |= days
            return "weekdays"
        if f.once_weekday is not None and f.once_weekday not in days:
            f.conflict = True
        f.once_weekday = next(iter(days))
        trailing = m.group(3) if m.re.groups >= 3 else None
        f.strictly_next = prefix in next_prefixes or bool(trailing)
        return "once_weekday"
    return handler


def _daily(m: re.Match, f: _Facts) -> Optional[str]:
    f.daily = True
    return "daily"


def _daily_part(m: re.Match, f: _Facts) -> Optional[str]:
    f.daily = True
    f.part = m.group(1)
    return "daily"


def _weekly_flag(m: re.Match, f: _Facts) -> Optional[str]:
    f.weekly = True
    return "weekly"


def _daypart(m: re.Match, f: _Facts) -> Optional[str]:
    f.part = m.group(1) or "night"
    return "time"


def _today_part(m: re.Match, f: _Facts) -> Optional[str]:
    f.part = m.group(1) or "night"
    f.day_offset = 0
    return "day"


def _tomorrow_part(m: re.Match, f: _Facts) -> Optional[str]:
    f.part = m.group(1)
    f.day_offset = 1
    return "day"


def _relative_day(offset: int) -> _Handler:
    def handler(m: re.Match, f: _Facts) -> Optional[str]:
        if f.day_offset is not None and f.day_offset != offset:
            f.conflict = True
        f.day_offset = offset
        return "day"
    return handler


_DETERMINER = re.compile(r"\b(?:the|a|an|my|our|your|his|her|their|this|that)\s+$")


def _adverb(handler: _Handler) -> _Handler:
    """Accept "daily", "weekly"... as a schedule, but not as an adjective.

    In "write the weekly report" the word describes the report; removing it
    would change the task, and it says nothing about when to run.
    """
    def guarded(m: re.Match, f: _Facts) -> Optional[str]:
        if _DETERMINER.search(m.string[:m.start()]):
            return None
        return handler(m, f)
    return guarded


def _rule(pattern: str, lang: str, handler: _Handler) -> tuple[re.Pattern[str], str, _Handler]:
    return re.compile(pattern), lang, handler


_EVERY = r"(?:every|each)"
_CADA = r"(?:cada|tod[oa]s\s+l[oa]s)"
_SEP_EN = r"\s*(?:,\s*and|,|and|&|or)\s*(?:on\s+)?"
_SEP_ES = r"\s*(?:,\s*y|,|y|e|o)\s*(?:los\s+|el\s+)?"

# Order matters: a rule consumes its words, so the specific readings ("cada día
# 15", "de la mañana") must run before the general ones ("cada día", "mañana").
_RULES = [
    # "in 20 minutes", "dentro de 2 horas", "in 3 days"
    _rule(rf"\bin\s+({_NUM}|half\s+an?)\s+(minutes?|mins?|hours?|hrs?|days?|weeks?)\b(?:\s+time\b)?", "en", _offset),
    _rule(rf"\b(?:en|dentro\s+de)\s+({_NUM}|media)\s+(minutos?|mins?|horas?|dias?|semanas?)\b", "es", _offset),
    # "every 2 hours", "cada 15 minutos", "hourly"
    _rule(rf"\bevery\s+(?:({_NUM}|half(?:\s+an?)?|other)\s+)?(minutes?|mins?|hours?|hrs?)\b", "en", _interval),
    _rule(rf"\bcada\s+(?:({_NUM}|media)\s+)?(minutos?|mins?|horas?)\b", "es", _interval),
    _rule(r"\bhourly\b", "en", _adverb(_hourly)),
    # Times: "a las 9 y media de la tarde", "at 6.30pm", "18:30", "9am", "noon"
    _rule(r"\ba\s+las?\s+(\d{1,2}|una)(?:\s?[:.h]\s?(\d{2}))?(?:\s?(?:hs?|hrs|horas)\b)?"
          r"(?:\s+y\s+(media|cuarto)\b)?(\s+menos\s+cuarto\b)?(?:\s+en\s+punto\b)?"
          rf"(?:\s?{_AMPM}(?![a-z0-9]))?(?:\s+(?:de|por)\s+la\s+(manana|tarde|noche|madrugada)\b)?",
          "es", _time_es),
    _rule(rf"(?:\bat\s+|@\s?)(\d{{1,2}})(?:[:.h](\d{{2}}))?(?:\s?{_AMPM})?(?![a-z0-9])(?:\s?o'?clock\b)?"
          r"(?:\s+in\s+the\s+(morning|afternoon|evening)\b|\s+at\s+(night)\b)?", "en", _time_en),
    _rule(rf"\b(\d{{1,2}})[:h](\d{{2}})(?:\s?{_AMPM})?(?![a-z0-9])", "", _time_bare),
    _rule(rf"\b(\d{{1,2}})\s?{_AMPM}(?![a-z0-9])", "", _time_meridiem_only),
    _rule(r"\b(?:at\s+)?(noon|midday|midnight)\b", "en", _named_time),
    _rule(r"\b(?:al?\s+(?:la\s+)?)?(mediodia|medianoche)\b", "es", _named_time),
    # Monthly: "on the 15th of every month", "el día 1 de cada mes", "a fin de mes"
    _rule(rf"\b(?:on\s+)?the\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s+day)?\s+of\s+(?:{_EVERY}|the)\s+month\b", "en", _monthly_day),
    _rule(rf"\b(?:on\s+)?the\s+(first|last)\s+day\s+of\s+(?:{_EVERY}|the)\s+month\b", "en", _monthly_edge),
    _rule(rf"\b(?:at\s+)?(?:the\s+)?end\s+of\s+(?:{_EVERY}|the)\s+month\b", "en", _month_end),
    _rule(rf"\b(?:el|cada|los)\s+(?:dias?\s+)?(\d{{1,2}})\s+de\s+{_CADA}\s+mes(?:es)?\b", "es", _monthly_day),
    _rule(r"\bcada\s+dia\s+(\d{1,2})\b", "es", _monthly_day),
    _rule(r"\bel\s+(primer|ultimo)\s+dia\s+de(?:l|\s+cada)\s+mes\b", "es", _monthly_edge),
    _rule(r"\ba\s+fin(?:al|ales)?\s+de(?:l|\s+cada)?\s+mes\b", "es", _month_end),
    _rule(rf"\b{_EVERY}\s+month\b|\bonce\s+a\s+month\b", "en", _monthly_flag),
    _rule(r"\bmonthly\b", "en", _adverb(_monthly_flag)),
    _rule(rf"\b{_CADA}\s+mes(?:es)?\b|\bmensualmente\b|\buna\s+vez\s+al\s+mes\b", "es", _monthly_flag),
    # Dates: "on 25 December", "March 3rd, 2027", "el 25 de diciembre", "2027-01-05"
    _rule(rf"\b(?:on\s+)?(?:the\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MON_EN})\b(?:,?\s+(\d{{4}})\b)?", "en",
          _date_day_month(_MONTHS_EN)),
    _rule(rf"\b(?:on\s+)?({_MON_EN})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}})\b)?", "en", _date_month_day),
    _rule(rf"\b(?:el\s+)?(?:dia\s+)?(\d{{1,2}})\s+de\s+({_MON_ES})\b(?:\s+del?\s+(\d{{4}})\b)?", "es",
          _date_day_month(_MONTHS_ES)),
    _rule(r"\b(?:on\s+|el\s+)?(\d{4})-(\d{2})-(\d{2})\b", "", _date_iso),
    # Groups of days: "every weekday", "de lunes a viernes", "los fines de semana"
    _rule(rf"\b(?:{_EVERY}|on|during)\s+(?:week\s?days?|work(?:ing)?\s?days?|business\s+days?)\b|\bweekdays\b",
          "en", _weekday_group({0, 1, 2, 3, 4})),
    _rule(rf"\b(?:{_EVERY}|on|at|during)\s+(?:the\s+)?weekends?\b", "en", _weekday_group({5, 6})),
    _rule(rf"\bentre\s+semana\b|\b(?:(?:{_CADA}|los|en)\s+)?dias?\s+(?:laborables?|habil(?:es)?|de\s+diario)\b",
          "es", _weekday_group({0, 1, 2, 3, 4})),
    _rule(rf"\b(?:{_CADA}|los)\s+fin(?:es)?\s+de\s+semana\b", "es", _weekday_group({5, 6})),
    _rule(rf"\b(?:(?:{_EVERY}|from|on)\s+)?({_WD_EN})s?\s*(?:to|through|thru|until|-|–)\s*({_WD_EN})s?\b", "en",
          _weekday_range(_DAYS_EN)),
    _rule(rf"\b(?:todos\s+los\s+dias\s+)?(?:de|desde(?:\s+el)?)\s+({_WD_ES})\s+(?:al?|hasta(?:\s+el)?)\s+({_WD_ES})\b",
          "es", _weekday_range(_DAYS_ES)),
    # Named days: "every Friday", "on Mondays and Wednesdays", "next Tuesday",
    # "los lunes", "el viernes que viene"
    _rule(rf"\b(?:(every|each|on|next|this\s+coming|this)\s+)?({_WD_EN}s?(?:{_SEP_EN}{_WD_EN}s?)*)\b", "en",
          _weekday_list(_DAYS_EN, ("every", "each"), ("next",))),
    _rule(rf"\b(?:(cada|todos\s+los|los|el\s+proximo|este\s+proximo|proximo|el|este)\s+)?"
          rf"({_WD_ES}s?(?:{_SEP_ES}{_WD_ES}s?)*)\b(\s+que\s+viene\b|\s+proximo\b)?", "es",
          _weekday_list(_DAYS_ES, ("cada", "todos los", "los"), ("el proximo", "este proximo", "proximo"))),
    # Daily: "every day", "daily", "every morning", "todos los días", "cada noche"
    _rule(rf"\b{_EVERY}\s+(?:single\s+)?day\b|\beveryday\b|\bonce\s+a\s+day\b", "en", _daily),
    _rule(r"\bdaily\b", "en", _adverb(_daily)),
    _rule(rf"\b{_EVERY}\s+(morning|afternoon|evening|night)\b", "en", _daily_part),
    _rule(rf"\b{_CADA}\s+dias?\b|\bdiariamente\b|\ba\s+diario\b|\buna\s+vez\s+al\s+dia\b", "es", _daily),
    _rule(rf"\b{_CADA}\s+(manana|tarde|noche)s?\b", "es", _daily_part),
    # Weekly without a day: "every week", "semanalmente"
    _rule(rf"\b{_EVERY}\s+week\b|\bonce\s+a\s+week\b", "en", _weekly_flag),
    _rule(r"\bweekly\b", "en", _adverb(_weekly_flag)),
    _rule(rf"\b{_CADA}\s+semanas?\b|\bsemanalmente\b|\buna\s+vez\s+(?:a|por)\s+la\s+semana\b", "es", _weekly_flag),
    # Parts of the day: "in the morning", "tonight", "por la tarde", "esta noche"
    _rule(r"\bthis\s+(morning|afternoon|evening)\b|\btonight\b", "en", _today_part),
    _rule(r"\btomorrow\s+(morning|afternoon|evening|night)\b", "en", _tomorrow_part),
    _rule(r"\besta\s+(manana|tarde|noche)\b", "es", _today_part),
    _rule(r"\bin\s+the\s+(morning|afternoon|evening)\b|\bat\s+night\b", "en", _daypart),
    _rule(r"\bpor\s+la\s+(manana|tarde|noche)\b", "es", _daypart),
    # Relative days. "Tomorrow's agenda" and "la agenda de mañana" are about the
    # task, not about when it runs, so the possessive forms are left alone.
    _rule(r"\b(?:the\s+)?day\s+after\s+tomorrow\b", "en", _relative_day(2)),
    _rule(r"\btomorrow\b(?!['’]s)", "en", _relative_day(1)),
    _rule(r"\btoday\b(?!['’]s)", "en", _relative_day(0)),
    _rule(r"\bpasado\s+manana\b", "es", _relative_day(2)),
    _rule(r"(?<!\bde\s)(?<!\bla\s)\bmanana\b", "es", _relative_day(1)),
    _rule(r"(?<!\bde\s)\bhoy\b", "es", _relative_day(0)),
    # A day of the month on its own: "on the 15th", "el día 15"
    _rule(r"\bon\s+the\s+(\d{1,2})(?:st|nd|rd|th)\b", "en", _bare_day_of_month),
    _rule(r"\bel\s+dia\s+(\d{1,2})\b", "es", _bare_day_of_month),
]


def _collect(folded: str, now: datetime) -> _Facts:
    facts = _Facts(now=now)
    work = folded
    for pattern, lang, handler in _RULES:
        position = 0
        while True:
            match = pattern.search(work, position)
            if not match or match.end() == match.start():
                break
            role = handler(match, facts)
            if role is None:
                position = match.end()
                continue
            facts.spans.append((match.start(), match.end(), role))
            if lang:
                facts.languages.append(lang)
            work = work[:match.start()] + _FILLER * (match.end() - match.start()) + work[match.end():]
            position = match.end()
    return facts


# ── From facts to one schedule ───────────────────────────────────────


def _local(day: date, clock: tuple[int, int], tz: ZoneInfo) -> datetime:
    return datetime(day.year, day.month, day.day, clock[0], clock[1], tzinfo=tz)


def _next_day_of_month(day: int, clock: tuple[int, int], now: datetime, tz: ZoneInfo) -> datetime:
    year, month = now.year, now.month
    for _ in range(14):  # far enough to find the next 31st from any month
        try:
            candidate = _local(date(year, month, day), clock, tz)
        except ValueError:
            candidate = None
        if candidate and candidate > now:
            return candidate
        month += 1
        if month > 12:
            year, month = year + 1, 1
    raise PhraseError("past")


def _decide(facts: _Facts, tz: ZoneInfo) -> Optional[tuple[Schedule, set[str]]]:
    """Combine the facts into one schedule and say which roles it used."""
    if facts.conflict:
        return None
    now = facts.now
    clock = facts.clock()
    time_text = f"{clock[0]:02d}:{clock[1]:02d}"
    has_clock = facts.time is not None or facts.part is not None
    recurring_days = bool(facts.weekdays) or facts.daily or facts.weekly or facts.monthly

    if facts.offset is not None:
        if facts.interval is not None or recurring_days or has_clock:
            return None
        moment = (now + facts.offset).replace(second=0, microsecond=0)
        return Schedule(kind="once", at=moment.isoformat()), {"offset"}

    if facts.interval is not None:
        # "Every 2 hours on Mondays at 9" is more than an interval can say.
        if recurring_days or has_clock or facts.once_weekday is not None:
            return None
        return Schedule(kind="interval", every_minutes=facts.interval), {"interval"}

    if facts.monthly:
        if facts.weekdays or facts.once_weekday is not None:
            return None  # "the first Monday of every month" is beyond a plain schedule
        day = facts.day_of_month or 1
        return (Schedule(kind="monthly", time=time_text, day_of_month=day),
                {"monthly", "day_of_month", "time"})

    if facts.weekdays or facts.weekly:
        days = set(facts.weekdays)
        used = {"weekdays", "weekly", "time", "daily"}
        if not days and facts.once_weekday is not None:  # "every week on Friday"
            days = {facts.once_weekday}
            used.add("once_weekday")
        if not days:
            days = {now.weekday()}  # "every week" with no day: the day it was asked
        return Schedule(kind="weekly", time=time_text, days=sorted(days)), used

    if facts.daily:
        return Schedule(kind="daily", time=time_text), {"daily", "time"}

    # Everything below happens once.
    today = now.date()
    if facts.explicit_date is not None:
        year, month, day = facts.explicit_date
        try:
            moment = _local(date(year or today.year, month, day), clock, tz)
            if year is None and moment <= now:
                moment = _local(date(today.year + 1, month, day), clock, tz)
        except ValueError:
            return None
        used = {"day", "time"}
    elif facts.day_offset is not None:
        if facts.day_offset == 0 and not has_clock:
            raise PhraseError("need_time")
        moment = _local(today + timedelta(days=facts.day_offset), clock, tz)
        used = {"day", "time"}
    elif facts.once_weekday is not None:
        ahead = (facts.once_weekday - today.weekday()) % 7
        if ahead == 0 and facts.strictly_next:
            ahead = 7
        moment = _local(today + timedelta(days=ahead), clock, tz)
        if moment <= now:
            moment = _local(today + timedelta(days=ahead + 7), clock, tz)
        used = {"once_weekday", "time"}
    elif facts.day_of_month is not None:
        moment = _next_day_of_month(facts.day_of_month, clock, now, tz)
        used = {"day_of_month", "time"}
    elif facts.time is not None:
        moment = _local(today, clock, tz)
        if moment <= now:
            moment = _local(today + timedelta(days=1), clock, tz)
        used = {"time"}
    else:
        return None

    if moment <= now:
        raise PhraseError("past")
    return Schedule(kind="once", at=moment.isoformat()), used


# ── The words that are left: prompt and name ─────────────────────────

_POLITE = re.compile(
    r"^(?:(?:hey\s+|hola\s+|oye\s+)?nova\b[,:]?|please\b|can\s+you\b|could\s+you\b|would\s+you\b|"
    r"i\s+want\s+you\s+to\b|i\s+would\s+like\s+you\s+to\b|i'd\s+like\s+you\s+to\b|i\s+need\s+you\s+to\b|"
    r"por\s+favor\b|puedes\b|podrias\b|quiero\s+que\b|necesito\s+que\b|me\s+gustaria\s+que\b|and\b|y\b|then\b)"
    r"[\s,]*"
)
_REMINDER = re.compile(
    r"^(?:remind\s+me(?:\s+(?:to|that|about|of))?\b|tell\s+me\s+to\b|don'?t\s+let\s+me\s+forget\s+to\b|"
    r"recuerdame(?:\s+(?:que|de|lo\s+de))?\b|avisame(?:\s+(?:para|de|que))?\b|acuerdame\s+de\b|"
    r"hazme\s+acordar\s+de\b)[\s,]*"
)
_EDGES = " \t\r\n,;:.-–—?¿!¡"
_SPANISH_HINTS = re.compile(r"\b(?:el|la|los|las|de|que|mi|mis|para|por|recuerdame|avisame|correo|y|un|una)\b")
_ENGLISH_HINTS = re.compile(r"\b(?:the|to|my|and|remind|of|for|an|please|every|at|on)\b")


def _strip_start(text: str, pattern: re.Pattern[str]) -> str:
    """Remove leading phrases matched on the folded text, repeatedly."""
    while True:
        _, folded = _fold(text)
        match = pattern.match(folded)
        if not match or match.end() == 0:
            return text
        text = text[match.end():].lstrip(_EDGES)


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"(?:,\s*){2,}", ", ", text)
    text = text.strip(_EDGES)
    # A connector left hanging where the schedule used to be.
    text = re.sub(r"[\s,]+(?:and|y)$", "", text, flags=re.IGNORECASE)
    return text.strip(_EDGES)


def _capitalise(text: str) -> str:
    return text[:1].upper() + text[1:]


def make_name(prompt: str) -> str:
    """A short title for a task, from what it does."""
    name = (_strip_start(prompt, _REMINDER) or prompt).strip(_EDGES)
    if len(name) > _NAME_LIMIT:
        name = name[:_NAME_LIMIT].rsplit(" ", 1)[0].rstrip(_EDGES) + "…"
    return _capitalise(name)


def clean_prompt(text: str) -> str:
    """Tidy what is left of a sentence into the instruction NOVA will run."""
    return _capitalise(_strip_start(_tidy(text), _POLITE))


def detect_language(text: str, hints: Optional[list[str]] = None) -> str:
    """``"es"`` or ``"en"``, from the rules that matched or from common words."""
    hints = hints or []
    spanish, english = hints.count("es"), hints.count("en")
    if spanish == english:
        original, folded = _fold(text)
        if re.search(r"[áéíóúñ¿¡]", original.lower()):
            spanish += 1
        spanish += len(_SPANISH_HINTS.findall(folded))
        english += len(_ENGLISH_HINTS.findall(folded))
    return "es" if spanish > english else "en"


def parse_phrase(text: str, tz: ZoneInfo, now: Optional[datetime] = None) -> Optional[ParsedPhrase]:
    """Turn a sentence into a name, a prompt and a schedule.

    Returns ``None`` when the rules cannot decide (nothing about time was
    recognised, or two readings conflict). Raises ``PhraseError`` when the
    sentence was understood but cannot be scheduled as it stands: the moment
    has passed, "today" came without a time, or nothing is left to do.
    """
    now = (now or datetime.now(tz)).astimezone(tz)
    original, folded = _fold(text)
    facts = _collect(folded, now)
    if not facts.spans:
        return None

    decided = _decide(facts, tz)
    if decided is None:
        return None
    schedule, used_roles = decided

    # Remove only the words the schedule used, from the end so positions hold.
    remaining = original
    for start, end, role in sorted(facts.spans, reverse=True):
        if role in used_roles:
            remaining = remaining[:start] + " " + remaining[end:]

    prompt = clean_prompt(remaining)
    if not _strip_start(prompt, _REMINDER).strip(_EDGES):
        # "every Friday at 9" says when and not what. That is an answer to
        # "When?" in the form, so it is returned with nothing to do.
        return ParsedPhrase(
            name="",
            prompt="",
            schedule=schedule,
            lang=detect_language(text, facts.languages),
        )
    return ParsedPhrase(
        name=make_name(prompt),
        prompt=prompt,
        schedule=schedule,
        lang=detect_language(text, facts.languages),
    )
