"""The rules read common English and Spanish sentences without a model.

Every case is pinned to one moment -- Sunday 13 December 2026, 10:00 in Madrid --
so "tomorrow" and "next Friday" have one right answer.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from scheduler.phrases import PhraseError, detect_language, make_name, parse_phrase

MADRID = ZoneInfo("Europe/Madrid")
NOW = datetime(2026, 12, 13, 10, 0, tzinfo=MADRID)  # a Sunday


def weekly(time: str, *days: int) -> dict:
    return {"kind": "weekly", "time": time, "days": list(days)}


def daily(time: str) -> dict:
    return {"kind": "daily", "time": time}


def monthly(time: str, day: int) -> dict:
    return {"kind": "monthly", "time": time, "day_of_month": day}


def every(minutes: int) -> dict:
    return {"kind": "interval", "every_minutes": minutes}


def once(local_time: str) -> dict:
    return {"kind": "once", "at": f"{local_time}:00+01:00"}


ENGLISH = [
    # (sentence, schedule, prompt)
    ("remind me every Friday to check the invoices", weekly("09:00", 4), "Remind me to check the invoices"),
    ("Every Friday at 9:00 check the invoices", weekly("09:00", 4), "Check the invoices"),
    ("tomorrow at 18:30 remind me to call Ana", once("2026-12-14T18:30"), "Remind me to call Ana"),
    ("every 2 hours check the server", every(120), "Check the server"),
    ("check the server every 15 minutes", every(15), "Check the server"),
    ("every hour check the mail", every(60), "Check the mail"),
    ("every half hour check the queue", every(30), "Check the queue"),
    ("every other hour check the queue", every(120), "Check the queue"),
    ("hourly check the mail", every(60), "Check the mail"),
    ("Every weekday at 8am, please summarise my inbox", weekly("08:00", 0, 1, 2, 3, 4), "Summarise my inbox"),
    ("monday to friday at 7:45 give me the traffic", weekly("07:45", 0, 1, 2, 3, 4), "Give me the traffic"),
    ("on weekends at 11 remind me to water the plants", weekly("11:00", 5, 6), "Remind me to water the plants"),
    ("on Mondays and Wednesdays at 7:30 pm send me the gym plan", weekly("19:30", 0, 2), "Send me the gym plan"),
    ("every monday, wednesday and friday at 6 a.m. plan my run", weekly("06:00", 0, 2, 4), "Plan my run"),
    ("at 6.30pm every sunday plan my week", weekly("18:30", 6), "Plan my week"),
    ("Can you summarise my email every Monday at 9?", weekly("09:00", 0), "Summarise my email"),
    ("weekly on friday at 4pm write the weekly report", weekly("16:00", 4), "Write the weekly report"),
    ("every week send me a summary of my notes", weekly("09:00", 6), "Send me a summary of my notes"),
    ("every Friday send me the Monday report", weekly("09:00", 4), "Send me the Monday report"),
    ("every day at 9 give me the news", daily("09:00"), "Give me the news"),
    ("daily at 7 give me the weather", daily("07:00"), "Give me the weather"),
    ("send me the daily report every day at 17:00", daily("17:00"), "Send me the daily report"),
    ("every morning give me the news", daily("09:00"), "Give me the news"),
    ("every evening tell me tomorrow's agenda", daily("19:00"), "Tell me tomorrow's agenda"),
    ("every night at 10 remind me to lock the door", daily("22:00"), "Remind me to lock the door"),
    ("every day at noon remind me to stretch", daily("12:00"), "Remind me to stretch"),
    ("every day at midnight back up my notes", daily("00:00"), "Back up my notes"),
    ("every day at 12am back up my notes", daily("00:00"), "Back up my notes"),
    ("every day at 12pm remind me to eat", daily("12:00"), "Remind me to eat"),
    ("on the 15th of every month at 10:00 pay the rent", monthly("10:00", 15), "Pay the rent"),
    ("monthly on the 15th at 10:00 pay the rent", monthly("10:00", 15), "Pay the rent"),
    ("every month review my subscriptions", monthly("09:00", 1), "Review my subscriptions"),
    ("on the last day of every month at 9 remind me to send invoices", monthly("09:00", 31),
     "Remind me to send invoices"),
    ("at the end of every month summarise my expenses", monthly("09:00", 31), "Summarise my expenses"),
    ("on the first day of each month at 8 archive old notes", monthly("08:00", 1), "Archive old notes"),
    ("in 20 minutes remind me to take the pizza out", once("2026-12-13T10:20"), "Remind me to take the pizza out"),
    ("in an hour remind me to call back", once("2026-12-13T11:00"), "Remind me to call back"),
    ("in 3 days at 10 remind me to renew the domain", once("2026-12-16T10:00"), "Remind me to renew the domain"),
    ("today at 18:00 remind me to buy bread", once("2026-12-13T18:00"), "Remind me to buy bread"),
    ("tonight remind me to take out the bins", once("2026-12-13T21:00"), "Remind me to take out the bins"),
    ("tomorrow morning remind me to call the bank", once("2026-12-14T09:00"), "Remind me to call the bank"),
    ("the day after tomorrow at 5pm remind me to pack", once("2026-12-15T17:00"), "Remind me to pack"),
    ("next Friday at 5pm remind me to submit the report", once("2026-12-18T17:00"), "Remind me to submit the report"),
    ("on Tuesday remind me to call the dentist", once("2026-12-15T09:00"), "Remind me to call the dentist"),
    ("next Sunday at 12:00 remind me to call mum", once("2026-12-20T12:00"), "Remind me to call mum"),
    ("on Sunday at 12:00 remind me to call mum", once("2026-12-13T12:00"), "Remind me to call mum"),
    ("on Sunday at 8:00 remind me to call mum", once("2026-12-20T08:00"), "Remind me to call mum"),
    ("at 9 remind me to take my pills", once("2026-12-14T09:00"), "Remind me to take my pills"),
    ("at noon remind me to eat", once("2026-12-13T12:00"), "Remind me to eat"),
    ("on 25 December at 8 wish me a merry christmas", once("2026-12-25T08:00"), "Wish me a merry christmas"),
    ("on January 5th at 10:00 remind me about the tax return", once("2027-01-05T10:00"),
     "Remind me about the tax return"),
    ("on 1 December at 10 remind me to buy a calendar", once("2027-12-01T10:00"), "Remind me to buy a calendar"),
    ("on 2027-02-01 at 09:30 remind me to renew my passport", once("2027-02-01T09:30"),
     "Remind me to renew my passport"),
    ("on the 20th at 10 remind me to pay the plumber", once("2026-12-20T10:00"), "Remind me to pay the plumber"),
]

SPANISH = [
    ("cada lunes a las 9 resúmeme el correo", weekly("09:00", 0), "Resúmeme el correo"),
    ("recuérdame cada viernes revisar las facturas", weekly("09:00", 4), "Recuérdame revisar las facturas"),
    ("los martes y jueves a las 17h recuérdame ir al gimnasio", weekly("17:00", 1, 3), "Recuérdame ir al gimnasio"),
    ("todos los lunes a las 8:15 dame el plan de la semana", weekly("08:15", 0), "Dame el plan de la semana"),
    ("de lunes a viernes a las 8 resume mis correos", weekly("08:00", 0, 1, 2, 3, 4), "Resume mis correos"),
    ("entre semana a las 7 y media dime el tiempo", weekly("07:30", 0, 1, 2, 3, 4), "Dime el tiempo"),
    ("los fines de semana a las 11 recuérdame regar las plantas", weekly("11:00", 5, 6),
     "Recuérdame regar las plantas"),
    ("los sábados a las 10 de la mañana recuérdame hacer la compra", weekly("10:00", 5),
     "Recuérdame hacer la compra"),
    ("cada semana envíame un resumen de mis notas", weekly("09:00", 6), "Envíame un resumen de mis notas"),
    ("todos los días a las 9 y media de la mañana revisa el servidor", daily("09:30"), "Revisa el servidor"),
    ("cada día a las 8 de la tarde dime la agenda de mañana", daily("20:00"), "Dime la agenda de mañana"),
    ("cada noche a las 20 dime la agenda de mañana", daily("20:00"), "Dime la agenda de mañana"),
    ("todas las mañanas dame las noticias", daily("09:00"), "Dame las noticias"),
    ("cada día a las 7 menos cuarto despiértame con las noticias", daily("06:45"), "Despiértame con las noticias"),
    ("diariamente a las 12 de la noche haz copia de mis notas", daily("00:00"), "Haz copia de mis notas"),
    ("todos los días al mediodía recuérdame estirar", daily("12:00"), "Recuérdame estirar"),
    ("cada día a la una recuérdame comer", daily("01:00"), "Recuérdame comer"),
    ("cada 15 minutos comprueba el servidor", every(15), "Comprueba el servidor"),
    ("comprueba el servidor cada 2 horas", every(120), "Comprueba el servidor"),
    ("cada hora revisa el correo", every(60), "Revisa el correo"),
    ("cada media hora revisa la cola", every(30), "Revisa la cola"),
    ("el día 1 de cada mes a las 10 prepara el informe de gastos", monthly("10:00", 1),
     "Prepara el informe de gastos"),
    ("el 15 de cada mes a las 9 paga el alquiler", monthly("09:00", 15), "Paga el alquiler"),
    ("cada mes revisa mis suscripciones", monthly("09:00", 1), "Revisa mis suscripciones"),
    ("el último día del mes a las 18:00 recuérdame enviar las facturas", monthly("18:00", 31),
     "Recuérdame enviar las facturas"),
    ("a fin de mes resume mis gastos", monthly("09:00", 31), "Resume mis gastos"),
    ("recuérdame mañana a las 18:30 que llame a Ana", once("2026-12-14T18:30"), "Recuérdame que llame a Ana"),
    ("mañana por la mañana recuérdame llamar al banco", once("2026-12-14T09:00"), "Recuérdame llamar al banco"),
    ("mañana a las 9 de la mañana recuérdame la reunión", once("2026-12-14T09:00"), "Recuérdame la reunión"),
    ("pasado mañana por la tarde recuérdame comprar pan", once("2026-12-15T16:00"), "Recuérdame comprar pan"),
    ("hoy a las 18 recuérdame comprar pan", once("2026-12-13T18:00"), "Recuérdame comprar pan"),
    ("esta noche recuérdame sacar la basura", once("2026-12-13T21:00"), "Recuérdame sacar la basura"),
    ("dentro de 2 horas recuérdame llamar al médico", once("2026-12-13T12:00"), "Recuérdame llamar al médico"),
    ("en 10 minutos avísame de apagar el horno", once("2026-12-13T10:10"), "Avísame de apagar el horno"),
    ("el viernes a las 10 recuérdame la reunión", once("2026-12-18T10:00"), "Recuérdame la reunión"),
    ("el viernes que viene a las 10 recuérdame la reunión", once("2026-12-18T10:00"), "Recuérdame la reunión"),
    ("el próximo domingo a las 12 recuérdame llamar a mamá", once("2026-12-20T12:00"), "Recuérdame llamar a mamá"),
    ("el 25 de diciembre a las 8 felicítame la navidad", once("2026-12-25T08:00"), "Felicítame la navidad"),
    ("el 5 de enero a las 10:00 recuérdame la declaración", once("2027-01-05T10:00"), "Recuérdame la declaración"),
    ("por favor, a las 9 recuérdame tomar la pastilla", once("2026-12-14T09:00"), "Recuérdame tomar la pastilla"),
]


@pytest.mark.parametrize("sentence, schedule, prompt", ENGLISH)
def test_english_sentences(sentence, schedule, prompt):
    parsed = parse_phrase(sentence, MADRID, NOW)
    assert parsed is not None, "the rules should decide this one"
    assert parsed.schedule.to_dict() == schedule
    assert parsed.prompt == prompt
    assert parsed.lang == "en"


@pytest.mark.parametrize("sentence, schedule, prompt", SPANISH)
def test_spanish_sentences(sentence, schedule, prompt):
    parsed = parse_phrase(sentence, MADRID, NOW)
    assert parsed is not None, "the rules should decide this one"
    assert parsed.schedule.to_dict() == schedule
    assert parsed.prompt == prompt
    assert parsed.lang == "es"


@pytest.mark.parametrize("sentence", [
    "check the server",                               # nothing about when
    "resume mi correo",
    "what is the capital of France?",
    "every 2 hours on Mondays check the server",      # more than one schedule can say
    "every day at 9 and at 17 check mail",
    "the first Monday of every month at 9 plan the sprint",
    "tomorrow at 9 and on Friday at 10 remind me to call",
])
def test_sentences_the_rules_cannot_decide_are_left_to_the_caller(sentence):
    assert parse_phrase(sentence, MADRID, NOW) is None


@pytest.mark.parametrize("sentence, code", [
    ("today remind me to call Ana", "need_time"),
    ("hoy recuérdame llamar a Ana", "need_time"),
    ("today at 9 remind me to call Ana", "past"),
    ("on 2020-01-01 at 9 remind me to call Ana", "past"),
])
def test_sentences_that_are_understood_but_cannot_be_scheduled(sentence, code):
    with pytest.raises(PhraseError) as caught:
        parse_phrase(sentence, MADRID, NOW)
    assert caught.value.code == code


def test_the_name_is_the_task_without_the_reminder_wording():
    parsed = parse_phrase("remind me every Friday to check the invoices", MADRID, NOW)
    assert parsed.name == "Check the invoices"
    parsed = parse_phrase("recuérdame mañana a las 18:30 que llame a Ana", MADRID, NOW)
    assert parsed.name == "Llame a Ana"


def test_a_long_task_gets_a_short_name():
    name = make_name("Summarise every unread email from my three inboxes and group them by sender and urgency")
    assert len(name) <= 61 and name.endswith("…")
    assert name.startswith("Summarise every unread email")


def test_times_follow_the_given_time_zone():
    tokyo = ZoneInfo("Asia/Tokyo")
    now = datetime(2026, 12, 13, 10, 0, tzinfo=MADRID)  # already 18:00 in Tokyo
    parsed = parse_phrase("today at 17:00 remind me to call", MADRID, now)
    assert parsed.schedule.at == "2026-12-13T17:00:00+01:00"
    with pytest.raises(PhraseError):  # 17:00 has passed in Tokyo
        parse_phrase("today at 17:00 remind me to call", tokyo, now)
    parsed = parse_phrase("tomorrow at 8 remind me to call", tokyo, now)
    assert parsed.schedule.at == "2026-12-14T08:00:00+09:00"


def test_tomorrow_across_the_spring_clock_change_keeps_the_wall_clock_time():
    now = datetime(2026, 3, 28, 20, 0, tzinfo=MADRID)
    parsed = parse_phrase("tomorrow at 9 remind me to call", MADRID, now)
    assert parsed.schedule.at == "2026-03-29T09:00:00+02:00"


def test_language_detection_without_schedule_words():
    assert detect_language("resume mi correo de la mañana") == "es"
    assert detect_language("summarise the email for my boss") == "en"


@pytest.mark.parametrize("sentence", ["every Friday at 9", "remind me every Friday", "cada lunes a las 9"])
def test_a_sentence_that_only_says_when_has_nothing_to_do(sentence):
    parsed = parse_phrase(sentence, MADRID, NOW)
    assert parsed is not None and parsed.prompt == "" and parsed.name == ""
    assert parsed.schedule.kind == "weekly"
