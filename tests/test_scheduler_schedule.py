"""Plain schedules become the right triggers, and old triggers read back as schedules.

These are the edges that are easy to get wrong and invisible until a task
silently fails to run: time zones, the two clock changes, and short months.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from scheduler.schedule import (
    Schedule,
    ScheduleError,
    build_legacy_trigger,
    describe,
    from_trigger,
    next_fire_time,
    resolve_timezone,
    to_legacy_trigger,
    to_trigger,
)

MADRID = ZoneInfo("Europe/Madrid")
NEW_YORK = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")


def fire_times(trigger, start: datetime, count: int) -> list[datetime]:
    """The next ``count`` firings the way APScheduler asks for them."""
    times: list[datetime] = []
    previous, now = None, start
    for _ in range(count):
        upcoming = trigger.get_next_fire_time(previous, now)
        if upcoming is None:
            break
        times.append(upcoming)
        previous, now = upcoming, upcoming
    return times


def gap(earlier: datetime, later: datetime) -> timedelta:
    """Real elapsed time (two times in one zone subtract by wall clock)."""
    return later.astimezone(UTC) - earlier.astimezone(UTC)


def local(times: list[datetime], tz: ZoneInfo) -> list[str]:
    return [t.astimezone(tz).strftime("%Y-%m-%d %H:%M") for t in times]


# ── Validation ───────────────────────────────────────────────────────


@pytest.mark.parametrize("data", [
    {"kind": "daily"},                                        # no time
    {"kind": "daily", "time": "25:00"},
    {"kind": "daily", "time": "9am"},
    {"kind": "weekly", "time": "09:00"},                      # no days
    {"kind": "weekly", "time": "09:00", "days": []},
    {"kind": "weekly", "time": "09:00", "days": [7]},
    {"kind": "monthly", "time": "09:00"},                     # no day
    {"kind": "monthly", "time": "09:00", "day_of_month": 32},
    {"kind": "monthly", "time": "09:00", "day_of_month": 0},
    {"kind": "interval"},
    {"kind": "interval", "every_minutes": 0},
    {"kind": "interval", "every_minutes": 10**9},
    {"kind": "once"},
    {"kind": "once", "at": "next Tuesday"},
    {"kind": "yearly", "time": "09:00"},
])
def test_invalid_schedules_are_rejected(data):
    with pytest.raises(ValidationError):
        Schedule(**data)


def test_schedule_is_normalised_and_drops_fields_of_other_kinds():
    schedule = Schedule(kind="weekly", time="9:05", days=[4, 0, 4], day_of_month=3, every_minutes=5)
    assert schedule.to_dict() == {"kind": "weekly", "time": "09:05", "days": [0, 4]}


def test_once_accepts_the_z_suffix_javascript_writes():
    schedule = Schedule(kind="once", at="2027-01-05T17:30:00.000Z")
    trigger = to_trigger(schedule, MADRID, now=datetime(2026, 12, 13, tzinfo=MADRID))
    assert local(fire_times(trigger, datetime(2026, 12, 13, tzinfo=MADRID), 2), MADRID) == ["2027-01-05 18:30"]


def test_unknown_time_zone_is_refused():
    with pytest.raises(ScheduleError):
        resolve_timezone("Mars/Olympus_Mons")
    assert resolve_timezone(None) is not None  # the machine's own zone


# ── Schedule -> trigger ──────────────────────────────────────────────


def test_daily_fires_at_the_local_time_of_its_zone():
    schedule = Schedule(kind="daily", time="09:00")
    start = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
    madrid = fire_times(to_trigger(schedule, MADRID), start, 1)[0]
    new_york = fire_times(to_trigger(schedule, NEW_YORK), start, 1)[0]
    assert local([madrid], MADRID) == ["2026-12-14 09:00"]
    assert local([new_york], NEW_YORK) == ["2026-12-13 09:00"]
    assert gap(new_york, madrid) == timedelta(hours=18)


def test_weekly_fires_only_on_its_days():
    trigger = to_trigger(Schedule(kind="weekly", time="09:00", days=[4, 0]), MADRID)
    start = datetime(2026, 12, 13, 10, 0, tzinfo=MADRID)  # a Sunday
    assert local(fire_times(trigger, start, 4), MADRID) == [
        "2026-12-14 09:00", "2026-12-18 09:00", "2026-12-21 09:00", "2026-12-25 09:00",
    ]


def test_daily_keeps_its_wall_clock_time_across_both_clock_changes():
    trigger = to_trigger(Schedule(kind="daily", time="09:00"), MADRID)
    spring = fire_times(trigger, datetime(2026, 3, 28, 0, 0, tzinfo=MADRID), 3)
    autumn = fire_times(trigger, datetime(2026, 10, 24, 0, 0, tzinfo=MADRID), 3)
    assert local(spring, MADRID) == ["2026-03-28 09:00", "2026-03-29 09:00", "2026-03-30 09:00"]
    assert local(autumn, MADRID) == ["2026-10-24 09:00", "2026-10-25 09:00", "2026-10-26 09:00"]
    assert gap(spring[0], spring[1]) == timedelta(hours=23)  # the short day
    assert gap(autumn[0], autumn[1]) == timedelta(hours=25)  # the long day


def test_time_skipped_by_the_spring_clock_change_still_runs_once_that_day():
    # 02:30 does not exist on 29 March 2026 in Madrid.
    trigger = to_trigger(Schedule(kind="daily", time="02:30"), MADRID)
    times = fire_times(trigger, datetime(2026, 3, 28, 12, 0, tzinfo=MADRID), 2)
    assert [t.astimezone(MADRID).date().isoformat() for t in times] == ["2026-03-29", "2026-03-30"]
    assert gap(times[0], times[1]) == timedelta(hours=23)


def test_time_repeated_by_the_autumn_clock_change_runs_only_once():
    # 02:30 happens twice on 25 October 2026 in Madrid; a daily task runs once.
    trigger = to_trigger(Schedule(kind="daily", time="02:30"), MADRID)
    times = fire_times(trigger, datetime(2026, 10, 24, 12, 0, tzinfo=MADRID), 3)
    assert local(times, MADRID) == ["2026-10-25 02:30", "2026-10-26 02:30", "2026-10-27 02:30"]
    assert gap(times[0], times[1]) == timedelta(hours=25)


@pytest.mark.parametrize("day, expected", [
    (31, ["2027-01-31", "2027-02-28", "2027-03-31", "2027-04-30", "2027-05-31"]),
    (30, ["2027-01-30", "2027-02-28", "2027-03-30", "2027-04-30", "2027-05-30"]),
    (29, ["2027-01-29", "2027-02-28", "2027-03-29", "2027-04-29", "2027-05-29"]),
    (28, ["2027-01-28", "2027-02-28", "2027-03-28", "2027-04-28", "2027-05-28"]),
    (1, ["2027-01-01", "2027-02-01", "2027-03-01", "2027-04-01", "2027-05-01"]),
])
def test_monthly_runs_on_the_last_day_of_shorter_months(day, expected):
    trigger = to_trigger(Schedule(kind="monthly", time="09:00", day_of_month=day), MADRID)
    times = fire_times(trigger, datetime(2027, 1, 1, 0, 0, tzinfo=MADRID), 5)
    assert [t.astimezone(MADRID).date().isoformat() for t in times] == expected
    assert all(t.astimezone(MADRID).strftime("%H:%M") == "09:00" for t in times)


def test_monthly_on_the_29th_runs_once_in_a_leap_february():
    trigger = to_trigger(Schedule(kind="monthly", time="09:00", day_of_month=29), MADRID)
    times = fire_times(trigger, datetime(2028, 2, 1, 0, 0, tzinfo=MADRID), 2)
    assert local(times, MADRID) == ["2028-02-29 09:00", "2028-03-29 09:00"]


def test_interval_fires_every_n_minutes():
    trigger = to_trigger(Schedule(kind="interval", every_minutes=120), MADRID)
    times = fire_times(trigger, datetime.now(MADRID), 3)
    assert times[1] - times[0] == timedelta(hours=2) == times[2] - times[1]


def test_once_fires_a_single_time_in_the_task_zone():
    now = datetime(2026, 12, 13, 10, 0, tzinfo=MADRID)
    naive = to_trigger(Schedule(kind="once", at="2026-12-14T18:30"), NEW_YORK, now=now)
    aware = to_trigger(Schedule(kind="once", at="2026-12-14T18:30:00+01:00"), NEW_YORK, now=now)
    assert local(fire_times(naive, now, 3), NEW_YORK) == ["2026-12-14 18:30"]
    assert local(fire_times(aware, now, 3), MADRID) == ["2026-12-14 18:30"]


def test_once_in_the_past_is_rejected_unless_loading_a_stored_task():
    now = datetime(2026, 12, 13, 10, 0, tzinfo=MADRID)
    past = Schedule(kind="once", at="2026-12-13T09:59")
    with pytest.raises(ScheduleError):
        to_trigger(past, MADRID, now=now)
    stored = to_trigger(past, MADRID, now=now, allow_past=True)
    assert next_fire_time(stored, now) is None  # loads, but has nothing left to run


# ── Trigger -> schedule ──────────────────────────────────────────────


@pytest.mark.parametrize("trigger_type, args, expected", [
    ("interval", {"minutes": 30}, {"kind": "interval", "every_minutes": 30}),
    ("interval", {"hours": 2}, {"kind": "interval", "every_minutes": 120}),
    ("interval", {"days": 1, "hours": 1}, {"kind": "interval", "every_minutes": 1500}),
    ("interval", {"seconds": 300}, {"kind": "interval", "every_minutes": 5}),
    ("cron", {"hour": 9, "minute": 0}, {"kind": "daily", "time": "09:00"}),
    ("cron", {"hour": "9", "minute": "30"}, {"kind": "daily", "time": "09:30"}),
    ("cron", {"hour": 9}, {"kind": "daily", "time": "09:00"}),
    ("cron", {"day_of_week": "fri", "hour": 9, "minute": 0}, {"kind": "weekly", "time": "09:00", "days": [4]}),
    ("cron", {"day_of_week": "mon-fri", "hour": 8}, {"kind": "weekly", "time": "08:00", "days": [0, 1, 2, 3, 4]}),
    ("cron", {"day_of_week": "0,2,sun", "hour": 7, "minute": 15},
     {"kind": "weekly", "time": "07:15", "days": [0, 2, 6]}),
    ("cron", {"day_of_week": 4}, {"kind": "weekly", "time": "00:00", "days": [4]}),
    ("cron", {"day": 15, "hour": 10, "minute": 0}, {"kind": "monthly", "time": "10:00", "day_of_month": 15}),
    ("cron", {"day": "last", "hour": 10}, {"kind": "monthly", "time": "10:00", "day_of_month": 31}),
    ("cron", {"minute": "*/15"}, {"kind": "interval", "every_minutes": 15}),
    ("cron", {"hour": "*/2"}, {"kind": "interval", "every_minutes": 120}),
    ("cron", {"hour": 9, "minute": 0, "timezone": "Europe/Madrid", "second": 0}, {"kind": "daily", "time": "09:00"}),
    ("date", {"run_date": "2027-01-05T18:30:00+01:00"}, {"kind": "once", "at": "2027-01-05T18:30:00+01:00"}),
])
def test_old_triggers_read_back_as_schedules(trigger_type, args, expected):
    schedule = from_trigger(trigger_type, args)
    assert schedule is not None and schedule.to_dict() == expected


@pytest.mark.parametrize("trigger_type, args", [
    ("cron", {"hour": "9,17", "minute": 0}),                 # twice a day
    ("cron", {"hour": 9, "minute": 0, "second": 30}),
    ("cron", {"month": "1,7", "day": 1, "hour": 9}),         # twice a year
    ("cron", {"day": "1,15", "hour": 9}),
    ("cron", {"day": 1, "day_of_week": "mon", "hour": 9}),
    ("cron", {"day_of_week": "mon#1", "hour": 9}),
    ("cron", {"minute": "*/7"}),                             # not a steady interval
    ("cron", {"hour": 9, "end_date": "2027-01-01"}),
    ("cron", {}),
    ("interval", {"seconds": 45}),
    ("interval", {"minutes": 30, "end_date": "2027-01-01"}),
    ("interval", {"minutes": "soon"}),
    ("date", {}),
    ("webhook", {"url": "x"}),
])
def test_triggers_beyond_a_plain_schedule_read_back_as_none(trigger_type, args):
    assert from_trigger(trigger_type, args) is None


@pytest.mark.parametrize("data", [
    {"kind": "daily", "time": "09:00"},
    {"kind": "weekly", "time": "18:45", "days": [0, 2, 4]},
    {"kind": "monthly", "time": "07:00", "day_of_month": 12},
    {"kind": "monthly", "time": "07:00", "day_of_month": 31},
    {"kind": "interval", "every_minutes": 45},
    {"kind": "once", "at": "2031-05-04T12:00:00+02:00"},
])
def test_schedule_survives_the_round_trip_through_the_old_trigger_fields(data):
    schedule = Schedule(**data)
    trigger_type, trigger_args = to_legacy_trigger(schedule, "Europe/Madrid")
    assert from_trigger(trigger_type, trigger_args).to_dict() == schedule.to_dict()
    # ...and the old fields are real APScheduler arguments, not decoration.
    assert build_legacy_trigger(trigger_type, trigger_args) is not None


def test_invalid_old_trigger_arguments_build_nothing():
    assert build_legacy_trigger("cron", {"hour": 99}) is None
    assert build_legacy_trigger("cron", {"nonsense": 1}) is None
    assert build_legacy_trigger("webhook", {}) is None


# ── Schedule -> sentence ─────────────────────────────────────────────


@pytest.mark.parametrize("data, english, spanish", [
    ({"kind": "daily", "time": "09:00"}, "Every day at 09:00", "Todos los días a las 09:00"),
    ({"kind": "daily", "time": "01:30"}, "Every day at 01:30", "Todos los días a la 01:30"),
    ({"kind": "weekly", "time": "09:00", "days": [4]}, "Every Friday at 09:00", "Cada viernes a las 09:00"),
    ({"kind": "weekly", "time": "18:30", "days": [0, 2, 4]},
     "Every Monday, Wednesday and Friday at 18:30", "Cada lunes, miércoles y viernes a las 18:30"),
    ({"kind": "weekly", "time": "08:00", "days": [0, 1, 2, 3, 4]},
     "Every weekday at 08:00", "De lunes a viernes a las 08:00"),
    ({"kind": "weekly", "time": "11:00", "days": [5, 6]},
     "Every Saturday and Sunday at 11:00", "Cada sábado y domingo a las 11:00"),
    ({"kind": "weekly", "time": "08:00", "days": [0, 1, 2, 3, 4, 5, 6]},
     "Every day at 08:00", "Todos los días a las 08:00"),
    ({"kind": "monthly", "time": "10:00", "day_of_month": 1},
     "On the 1st of every month at 10:00", "El día 1 de cada mes a las 10:00"),
    ({"kind": "monthly", "time": "10:00", "day_of_month": 22},
     "On the 22nd of every month at 10:00", "El día 22 de cada mes a las 10:00"),
    ({"kind": "monthly", "time": "10:00", "day_of_month": 13},
     "On the 13th of every month at 10:00", "El día 13 de cada mes a las 10:00"),
    ({"kind": "monthly", "time": "10:00", "day_of_month": 30},
     "On the 30th of every month at 10:00 (the last day in shorter months)",
     "El día 30 de cada mes a las 10:00 (el último día en los meses más cortos)"),
    ({"kind": "monthly", "time": "10:00", "day_of_month": 31},
     "On the last day of every month at 10:00", "El último día de cada mes a las 10:00"),
    ({"kind": "interval", "every_minutes": 1}, "Every minute", "Cada minuto"),
    ({"kind": "interval", "every_minutes": 15}, "Every 15 minutes", "Cada 15 minutos"),
    ({"kind": "interval", "every_minutes": 60}, "Every hour", "Cada hora"),
    ({"kind": "interval", "every_minutes": 120}, "Every 2 hours", "Cada 2 horas"),
    ({"kind": "interval", "every_minutes": 90}, "Every 90 minutes", "Cada 90 minutos"),
    ({"kind": "once", "at": "2026-12-14T18:30:00+01:00"},
     "Once, on 14 December 2026 at 18:30", "Una vez, el 14 de diciembre de 2026 a las 18:30"),
])
def test_schedules_read_naturally_in_english_and_spanish(data, english, spanish):
    schedule = Schedule(**data)
    assert describe(schedule) == english  # English is the default
    assert describe(schedule, "es") == spanish
    assert describe(schedule, "es-ES") == spanish
    assert describe(schedule, "fr") == english  # unknown languages fall back


def test_a_one_off_is_described_in_the_task_zone():
    schedule = Schedule(kind="once", at="2026-12-14T23:30:00+00:00")
    assert describe(schedule, "en", MADRID) == "Once, on 15 December 2026 at 00:30"
    assert describe(schedule, "en", NEW_YORK) == "Once, on 14 December 2026 at 18:30"


def test_a_trigger_no_schedule_can_express_is_called_custom():
    assert describe(None) == "Custom schedule"
    assert describe(None, "es") == "Programación personalizada"
