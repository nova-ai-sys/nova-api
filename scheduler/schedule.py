"""Plain schedules: the shape people choose instead of a cron expression.

Nobody who wants "every Friday at nine" should have to learn cron, and the UI
should not have to know APScheduler. A ``Schedule`` is the small vocabulary the
picker, the chat and the templates all speak: once, daily, weekly, monthly or
every N minutes. This module is the only place that translates between that
vocabulary and APScheduler triggers, in both directions, and that turns a
schedule into a sentence.

It is pure on purpose (no database, no scheduler, no model), so every edge that
is easy to get wrong -- time zones, clock changes, short months -- is covered by
fast tests.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any, List, Literal, Optional, Tuple
from zoneinfo import ZoneInfo

from apscheduler.triggers.base import BaseTrigger
from apscheduler.triggers.combining import OrTrigger
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger
from pydantic import BaseModel, model_validator

#: An interval longer than a year is almost certainly a mistake (or a model
#: inventing a number), and APScheduler would accept it silently.
MAX_INTERVAL_MINUTES = 366 * 24 * 60

_UTC = ZoneInfo("UTC")
_TIME_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::\d{2})?\s*$")


def parse_iso(text: str) -> datetime:
    """Read an ISO date-time, accepting the trailing ``Z`` JavaScript writes."""
    text = text.strip()
    if text[-1:] in ("Z", "z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


class ScheduleError(ValueError):
    """A schedule (or time zone) that cannot be used, with a message for the user."""


class Schedule(BaseModel):
    """When an automation runs, in terms a person would use.

    ``days`` counts from Monday (0) to Sunday (6), like APScheduler and Python.
    ``at`` is an ISO date-time; without an offset it is read in the task's time
    zone. Fields that do not belong to the ``kind`` are dropped, so a picker can
    send its whole form state without tripping validation.
    """

    kind: Literal["once", "daily", "weekly", "monthly", "interval"]
    time: Optional[str] = None
    days: Optional[List[int]] = None
    day_of_month: Optional[int] = None
    every_minutes: Optional[int] = None
    at: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "Schedule":
        kind = self.kind
        if kind in ("daily", "weekly", "monthly"):
            if not self.time:
                raise ValueError(f"a {kind} schedule needs a time (HH:MM)")
            match = _TIME_RE.match(self.time)
            if not match or int(match.group(1)) > 23 or int(match.group(2)) > 59:
                raise ValueError("time must be HH:MM in 24-hour format")
            self.time = f"{int(match.group(1)):02d}:{match.group(2)}"
        else:
            self.time = None

        if kind == "weekly":
            if not self.days:
                raise ValueError("a weekly schedule needs at least one day (0=Monday..6=Sunday)")
            if any(isinstance(d, bool) or d < 0 or d > 6 for d in self.days):
                raise ValueError("days must be between 0 (Monday) and 6 (Sunday)")
            self.days = sorted(set(self.days))
        else:
            self.days = None

        if kind == "monthly":
            if self.day_of_month is None or not 1 <= self.day_of_month <= 31:
                raise ValueError("a monthly schedule needs day_of_month between 1 and 31")
        else:
            self.day_of_month = None

        if kind == "interval":
            if self.every_minutes is None or not 1 <= self.every_minutes <= MAX_INTERVAL_MINUTES:
                raise ValueError("an interval schedule needs every_minutes of at least 1")
        else:
            self.every_minutes = None

        if kind == "once":
            if not self.at:
                raise ValueError("a one-off schedule needs 'at' (an ISO date and time)")
            try:
                parse_iso(self.at)
            except ValueError:
                raise ValueError("'at' must be an ISO date and time, e.g. 2026-01-31T18:30") from None
            self.at = self.at.strip()
        else:
            self.at = None
        return self

    def to_dict(self) -> dict[str, Any]:
        """The schedule as the API returns it: only the fields that apply."""
        return self.model_dump(exclude_none=True)

    @property
    def hour_minute(self) -> Tuple[int, int]:
        hour, minute = (self.time or "00:00").split(":")
        return int(hour), int(minute)


# ── Time zones ───────────────────────────────────────────────────────


def local_timezone_name() -> str:
    """The machine's own time zone -- NOVA runs where its user lives."""
    try:
        import tzlocal

        return tzlocal.get_localzone_name() or "UTC"
    except Exception:
        return "UTC"


def resolve_timezone(name: Optional[str]) -> ZoneInfo:
    """An IANA zone by name; the machine's zone when none is given."""
    try:
        return ZoneInfo(name or local_timezone_name())
    except Exception:
        raise ScheduleError(f"Unknown time zone: {name!r}. Use an IANA name such as Europe/Madrid.") from None


def once_datetime(schedule: Schedule, tz: ZoneInfo) -> datetime:
    """The moment a one-off schedule fires, as an aware date-time."""
    moment = parse_iso(schedule.at or "")
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=tz)
    return moment


# ── Schedule -> trigger ──────────────────────────────────────────────


class WallClockTrigger(BaseTrigger):
    """Fire once per local time, even on the night the clocks go back.

    APScheduler's cron trigger fires at both 02:30s of the repeated hour. For a
    person "every day at 02:30" means once a day, so the second occurrence of
    the same wall-clock time is skipped.
    """

    def __init__(self, inner: BaseTrigger, tz: ZoneInfo) -> None:
        self.inner = inner
        self.tz = tz

    def _wall(self, moment: datetime) -> datetime:
        return moment.astimezone(self.tz).replace(tzinfo=None)

    def get_next_fire_time(self, previous_fire_time, now):
        upcoming = self.inner.get_next_fire_time(previous_fire_time, now)
        if (
            upcoming is not None
            and previous_fire_time is not None
            and self._wall(upcoming) == self._wall(previous_fire_time)
        ):
            # Compared in UTC: two times in the same zone compare by wall clock,
            # which is exactly what cannot tell the repeated hour apart.
            later = now if now.astimezone(_UTC) > upcoming.astimezone(_UTC) else upcoming
            upcoming = self.inner.get_next_fire_time(upcoming, later)
        return upcoming

    def __repr__(self) -> str:
        return f"<WallClockTrigger {self.inner!r}>"


def to_trigger(
    schedule: Schedule,
    tz: ZoneInfo,
    *,
    now: Optional[datetime] = None,
    allow_past: bool = False,
) -> BaseTrigger:
    """Build the APScheduler trigger for a schedule in the given time zone.

    A one-off in the past is refused unless ``allow_past`` is set (stored tasks
    that already ran must still load).
    """
    hour, minute = schedule.hour_minute

    if schedule.kind == "daily":
        return WallClockTrigger(CronTrigger(hour=hour, minute=minute, timezone=tz), tz)

    if schedule.kind == "weekly":
        days = ",".join(str(d) for d in schedule.days or [])
        return WallClockTrigger(
            CronTrigger(day_of_week=days, hour=hour, minute=minute, timezone=tz), tz
        )

    if schedule.kind == "monthly":
        day = schedule.day_of_month or 1
        if day <= 28:
            inner: BaseTrigger = CronTrigger(day=day, hour=hour, minute=minute, timezone=tz)
        elif day == 31:
            # "The 31st" in a 30-day month means its last day, not "skip it".
            inner = CronTrigger(day="last", hour=hour, minute=minute, timezone=tz)
        else:
            # 29 and 30 exist in every month but February, where the last day
            # stands in. In a leap year both triggers name the same moment and
            # OrTrigger returns it once.
            inner = OrTrigger([
                CronTrigger(day=day, hour=hour, minute=minute, timezone=tz),
                CronTrigger(month=2, day="last", hour=hour, minute=minute, timezone=tz),
            ])
        return WallClockTrigger(inner, tz)

    if schedule.kind == "interval":
        return IntervalTrigger(minutes=schedule.every_minutes or 1, timezone=tz)

    moment = once_datetime(schedule, tz)
    current = now or datetime.now(tz)
    if not allow_past and moment <= current:
        raise ScheduleError("That date and time has already passed. Choose a moment in the future.")
    return DateTrigger(run_date=moment, timezone=tz)


def next_fire_time(trigger: BaseTrigger, now: datetime) -> Optional[datetime]:
    """When a trigger that has never fired would next fire, or ``None``."""
    upcoming = trigger.get_next_fire_time(None, now)
    # A date trigger answers with its date even when that date is behind us.
    if upcoming is not None and isinstance(trigger, DateTrigger) and upcoming <= now:
        return None
    return upcoming


def to_legacy_trigger(schedule: Schedule, timezone: str) -> Tuple[str, dict[str, Any]]:
    """The old ``trigger_type``/``trigger_args`` pair for a schedule.

    Kept next to the schedule so clients that only read the old fields still see
    something truthful. It is informational: a task with a schedule is always
    run from the schedule (the cron form cannot say "30th, or the last day").
    """
    hour, minute = schedule.hour_minute
    if schedule.kind == "interval":
        return "interval", {"minutes": schedule.every_minutes}
    if schedule.kind == "once":
        return "date", {"run_date": once_datetime(schedule, ZoneInfo(timezone)).isoformat(), "timezone": timezone}
    args: dict[str, Any] = {"hour": hour, "minute": minute, "timezone": timezone}
    if schedule.kind == "weekly":
        args["day_of_week"] = ",".join(str(d) for d in schedule.days or [])
    elif schedule.kind == "monthly":
        args["day"] = "last" if schedule.day_of_month == 31 else schedule.day_of_month
    return "cron", args


def build_legacy_trigger(trigger_type: str, trigger_args: dict[str, Any]) -> Optional[BaseTrigger]:
    """Build a trigger from raw APScheduler arguments, or ``None`` if they are invalid."""
    try:
        if trigger_type == "cron":
            return CronTrigger(**trigger_args)
        if trigger_type == "interval":
            return IntervalTrigger(**trigger_args)
        if trigger_type == "date":
            return DateTrigger(**trigger_args)
    except Exception:
        return None
    return None


# ── Trigger -> schedule (best effort) ────────────────────────────────

_DOW_NAMES = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _is_any(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() in ("*", "?"))


def _step(value: Any) -> Optional[int]:
    """N for a ``*/N`` cron field, 1 for ``*``."""
    if isinstance(value, str):
        text = value.strip()
        if text == "*":
            return 1
        match = re.fullmatch(r"\*/(\d+)", text)
        if match and int(match.group(1)) > 0:
            return int(match.group(1))
    return None


def _parse_days_of_week(value: Any) -> Optional[List[int]]:
    def one(token: str) -> Optional[int]:
        token = token.strip().lower()
        if token in _DOW_NAMES:
            return _DOW_NAMES[token]
        number = _as_int(token)
        return number if number is not None and 0 <= number <= 6 else None

    if isinstance(value, int) and not isinstance(value, bool):
        return [value] if 0 <= value <= 6 else None
    if not isinstance(value, str):
        return None
    days: set[int] = set()
    for part in value.split(","):
        if "-" in part:
            first, _, last = part.partition("-")
            start, end = one(first), one(last)
            if start is None or end is None or start > end:
                return None
            days.update(range(start, end + 1))
        else:
            day = one(part)
            if day is None:
                return None
            days.add(day)
    return sorted(days) or None


def _cron_to_schedule(args: dict[str, Any]) -> Optional[Schedule]:
    if any(args.get(key) is not None for key in ("start_date", "end_date")):
        return None
    if not all(_is_any(args.get(key)) for key in ("year", "month", "week")):
        return None
    if args.get("second") is not None and _as_int(args.get("second")) != 0:
        return None

    day, dow = args.get("day"), args.get("day_of_week")
    hour, minute = args.get("hour"), args.get("minute")
    has_day, has_dow = not _is_any(day), not _is_any(dow)

    if not has_day and not has_dow:
        # "Every N minutes" and "every N hours" written the cron way.
        if _is_any(hour) and minute is not None:
            step = _step(minute)
            if step is not None and 60 % step == 0:
                return Schedule(kind="interval", every_minutes=step)
            if _as_int(minute) is not None:
                return Schedule(kind="interval", every_minutes=60)
            return None
        hour_step = _step(hour)
        if hour_step is not None and (minute is None or _as_int(minute) is not None):
            if 24 % hour_step == 0:
                return Schedule(kind="interval", every_minutes=hour_step * 60)
            return None

    # Cron fills the fields below the smallest one given with their minimum.
    hour_value = _as_int(hour) if hour is not None else (0 if has_day or has_dow else None)
    minute_value = _as_int(minute) if minute is not None else 0
    if hour_value is None or minute_value is None:
        return None
    if not (0 <= hour_value <= 23 and 0 <= minute_value <= 59):
        return None
    time = f"{hour_value:02d}:{minute_value:02d}"

    if has_day and has_dow:
        return None
    if has_dow:
        days = _parse_days_of_week(dow)
        return Schedule(kind="weekly", time=time, days=days) if days else None
    if has_day:
        if isinstance(day, str) and day.strip().lower() == "last":
            return Schedule(kind="monthly", time=time, day_of_month=31)
        number = _as_int(day)
        if number is None or not 1 <= number <= 31:
            return None
        return Schedule(kind="monthly", time=time, day_of_month=number)
    return Schedule(kind="daily", time=time)


def _interval_to_schedule(args: dict[str, Any]) -> Optional[Schedule]:
    if args.get("end_date") is not None:
        return None
    try:
        span = timedelta(
            weeks=float(args.get("weeks") or 0),
            days=float(args.get("days") or 0),
            hours=float(args.get("hours") or 0),
            minutes=float(args.get("minutes") or 0),
            seconds=float(args.get("seconds") or 0),
        )
    except (TypeError, ValueError):
        return None
    seconds = span.total_seconds()
    if seconds < 60 or seconds % 60 or seconds / 60 > MAX_INTERVAL_MINUTES:
        return None
    return Schedule(kind="interval", every_minutes=int(seconds // 60))


def from_trigger(trigger_type: str, trigger_args: Optional[dict[str, Any]]) -> Optional[Schedule]:
    """Express old trigger arguments as a schedule, or ``None`` if they say more.

    Best effort: anything a plain schedule cannot say faithfully (several times
    a day, seconds, a month list, an end date) is left as ``None`` so the UI can
    show it as a custom schedule instead of misdescribing it.
    """
    args = trigger_args or {}
    try:
        if trigger_type == "cron":
            return _cron_to_schedule(args)
        if trigger_type == "interval":
            return _interval_to_schedule(args)
        if trigger_type == "date":
            run_date = args.get("run_date")
            if isinstance(run_date, datetime):
                run_date = run_date.isoformat()
            return Schedule(kind="once", at=run_date) if isinstance(run_date, str) else None
    except ValueError:
        return None
    return None


# ── Schedule -> sentence ─────────────────────────────────────────────

_DAYS = {
    "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "es": ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"],
}
_MONTHS = {
    "en": ["January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December"],
    "es": ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
           "agosto", "septiembre", "octubre", "noviembre", "diciembre"],
}
_CUSTOM = {"en": "Custom schedule", "es": "Programación personalizada"}


def normalise_lang(lang: Optional[str]) -> str:
    """``"es"`` for any Spanish locale, ``"en"`` for everything else."""
    return "es" if (lang or "").strip().lower().startswith("es") else "en"


def _ordinal(number: int) -> str:
    if 10 <= number % 100 <= 20:
        return f"{number}th"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def _join(items: List[str], conjunction: str) -> str:
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} {conjunction} {items[-1]}"


def _at_es(time: str) -> str:
    # "a la 01:30" but "a las 09:00": one o'clock is singular in Spanish.
    return f"a la {time}" if time.startswith("01:") else f"a las {time}"


def describe(schedule: Optional[Schedule], lang: str = "en", tz: Optional[ZoneInfo] = None) -> str:
    """Say a schedule as a person would: "Every Friday at 09:00".

    ``None`` (a trigger no plain schedule can express) reads as a custom schedule.
    """
    lang = normalise_lang(lang)
    if schedule is None:
        return _CUSTOM[lang]
    spanish = lang == "es"
    time = schedule.time or ""
    at = _at_es(time) if spanish else f"at {time}"

    if schedule.kind == "daily":
        return f"Todos los días {at}" if spanish else f"Every day {at}"

    if schedule.kind == "weekly":
        days = schedule.days or []
        if len(days) == 7:
            return f"Todos los días {at}" if spanish else f"Every day {at}"
        if days == [0, 1, 2, 3, 4]:
            return f"De lunes a viernes {at}" if spanish else f"Every weekday {at}"
        names = [_DAYS[lang][d] for d in days]
        if spanish:
            return f"Cada {_join(names, 'y')} {at}"
        return f"Every {_join(names, 'and')} {at}"

    if schedule.kind == "monthly":
        day = schedule.day_of_month or 1
        if day == 31:
            return f"El último día de cada mes {at}" if spanish else f"On the last day of every month {at}"
        if spanish:
            text = f"El día {day} de cada mes {at}"
            return f"{text} (el último día en los meses más cortos)" if day > 28 else text
        text = f"On the {_ordinal(day)} of every month {at}"
        return f"{text} (the last day in shorter months)" if day > 28 else text

    if schedule.kind == "interval":
        minutes = schedule.every_minutes or 1
        if minutes % 60 == 0:
            hours = minutes // 60
            if hours == 1:
                return "Cada hora" if spanish else "Every hour"
            return f"Cada {hours} horas" if spanish else f"Every {hours} hours"
        if minutes == 1:
            return "Cada minuto" if spanish else "Every minute"
        return f"Cada {minutes} minutos" if spanish else f"Every {minutes} minutes"

    moment = parse_iso(schedule.at or "")
    if moment.tzinfo is not None and tz is not None:
        moment = moment.astimezone(tz)
    clock = f"{moment.hour:02d}:{moment.minute:02d}"
    month = _MONTHS[lang][moment.month - 1]
    if spanish:
        return f"Una vez, el {moment.day} de {month} de {moment.year} {_at_es(clock)}"
    return f"Once, on {moment.day} {month} {moment.year} at {clock}"
