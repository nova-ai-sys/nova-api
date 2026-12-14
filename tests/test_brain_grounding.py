"""The brain saves what NOVA did, and only real contradictions reach Review.

Every model is a fake: the write-ups and verdicts below are what a careless
model might answer, and the code must keep the brain honest anyway.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import actions
from brain import Note, NoteType, Vault, ledger, review, service, writer
from brain.index import BrainIndex
from tests.brain_fakes import FakeEmbeddings, FakeLLM

pytestmark = pytest.mark.asyncio


@pytest.fixture
def vault() -> Vault:
    v = Vault()
    v.ensure_layout()
    return v


@pytest.fixture
def index(vault, monkeypatch):
    idx = BrainIndex(vault, embeddings=FakeEmbeddings())
    monkeypatch.setattr(service, "_index", idx)
    monkeypatch.setattr(service, "_index_root", str(vault.root))
    return idx


@pytest.fixture
def no_checks(index, monkeypatch):
    checked: list[str] = []
    monkeypatch.setattr(review, "schedule_check", checked.append)
    return checked


# ── Writing up what happened ─────────────────────────────────────

CHAT = [
    {"role": "user", "content": "¿Cuándo se estrena Avengers: Secret Wars? Añade el cine a mi calendario el 17 de diciembre a las 21:45."},
    {"role": "assistant", "content": "Voy a crear el evento en tu calendario y generaré un documento con la información."},
]

#: A write-up as a careless model writes it: a promise as a fact, filler
#: decisions and a world fact from its own knowledge.
CARELESS = json.dumps({
    "title": "Información sobre Avengers: Secret Wars",
    "summary": "El usuario preguntó por el estreno de Avengers: Secret Wars. "
               "Se generará un documento en Google con la información solicitada "
               "y se añadirá el evento al calendario del usuario.",
    "decisions": ["No se tomó ninguna decisión adicional.", "No se añadió recordatorio.",
                  "Ir al cine a ver Avengers el 17 de diciembre."],
    "profile": [],
    "memories": [{"topic": "Avengers Secret Wars", "fact": "El estreno es el 17 de diciembre de 2027.",
                  "source": "model"}],
})

CALL = {"id": "c1", "name": "google_create_calendar_event",
        "args": {"summary": "Cine: Avengers", "start": "2026-12-17T21:45"}}


def _turn(session: str) -> tuple[list, str]:
    """The messages of a turn whose calendar call waited for confirmation."""
    actions.current_session.set(session)
    action = actions.record(CALL["name"], dict(CALL["args"]))
    reply = f"{ledger.PENDING_MARKER}: nothing has been done yet.\n[action id: {action['id']}]"
    messages = [
        HumanMessage(content=CHAT[0]["content"]),
        AIMessage(content="", tool_calls=[CALL]),
        ToolMessage(content=reply, name=CALL["name"], tool_call_id="c1"),
        AIMessage(content=CHAT[1]["content"]),
    ]
    return messages, action["id"]


def _assert_honest(body: str) -> None:
    assert "se añadirá" not in body and "Se generará" not in body
    assert "No se tomó" not in body and "No se añadió" not in body
    assert "Ir al cine a ver Avengers el 17 de diciembre." in body


async def test_an_executed_action_is_recorded_as_done(vault, no_checks):
    messages, action_id = _turn("s-done")
    actions._resolve(
        action_id, "done",
        "Event 'Cine: Avengers' created. Show the user the Markdown link "
        "[Cine: Avengers](https://calendar.example/event?eid=abc) so they can open it.",
    )
    llm = FakeLLM(CARELESS)
    note = await writer.remember_conversation(
        "s-done", CHAT, llm=llm, ledger=ledger.from_messages(messages)
    )
    assert "DONE" in llm.prompts[0] and "google_create_calendar_event" in llm.prompts[0]
    assert "## Actions" in note.body
    assert (
        "- Creó [Cine: Avengers](https://calendar.example/event?eid=abc) en Google Calendar "
        "el jue 17 dic 2026, 21:45"
    ) in note.body
    assert "google_create_calendar_event" not in note.body
    _assert_honest(note.body)


async def test_a_cancelled_action_is_recorded_as_not_done(vault, no_checks):
    messages, action_id = _turn("s-cancel")
    actions.cancel(action_id)
    llm = FakeLLM(CARELESS)
    note = await writer.remember_conversation(
        "s-cancel", CHAT, llm=llm, ledger=ledger.from_messages(messages)
    )
    assert "the user cancelled it" in llm.prompts[0]
    assert "Propuso crear «Cine: Avengers»" in note.body
    assert "el usuario lo canceló y no se hizo" in note.body
    assert "Creó" not in note.body
    _assert_honest(note.body)


async def test_an_action_never_called_is_not_recorded(vault, no_checks):
    llm = FakeLLM(CARELESS)
    messages = [HumanMessage(content=CHAT[0]["content"]), AIMessage(content=CHAT[1]["content"])]
    note = await writer.remember_conversation(
        "s-none", CHAT, llm=llm, ledger=ledger.from_messages(messages)
    )
    assert "Actions: none" in llm.prompts[0]
    assert "## Actions" not in note.body and "Creó" not in note.body
    _assert_honest(note.body)


async def test_the_decisions_section_is_left_out_when_only_filler_remains(vault, no_checks):
    reply = json.loads(CARELESS)
    reply["decisions"] = ["No se tomó ninguna decisión adicional.", "No se añadió recordatorio.",
                          "No further decisions were made.", "Nothing else was decided."]
    note = await writer.remember_conversation("s1", CHAT, llm=FakeLLM(json.dumps(reply)))
    assert "## Decisions" not in note.body


async def test_a_users_own_negative_decision_is_kept(vault, no_checks):
    reply = json.loads(CARELESS)
    reply["decisions"] = ["No usar Docker para el despliegue."]
    note = await writer.remember_conversation("s1", CHAT, llm=FakeLLM(json.dumps(reply)))
    assert "- No usar Docker para el despliegue." in note.body


async def test_world_facts_from_the_models_own_knowledge_are_not_stored(vault, no_checks):
    reply = json.loads(CARELESS)
    reply["memories"] = [
        {"topic": "Avengers", "fact": "El estreno es el 17 de diciembre de 2027.", "source": "model"},
        # Claims the web, but nothing was looked up.
        {"topic": "Avengers", "fact": "Dura 150 minutos.", "source": "web"},
    ]
    await writer.remember_conversation("s1", CHAT, llm=FakeLLM(json.dumps(reply)), ledger=[])
    assert not vault.exists("memories/avengers.md")


async def test_facts_from_a_lookup_are_stored_and_marked(vault, no_checks):
    search = {"id": "w1", "name": "web_search", "args": {"query": "Avengers Secret Wars estreno"}}
    messages = [
        AIMessage(content="", tool_calls=[search]),
        ToolMessage(content="Avengers: Secret Wars se estrenará el 17 de diciembre de 2027.",
                    name="web_search", tool_call_id="w1"),
    ]
    reply = json.loads(CARELESS)
    reply["memories"] = [{"topic": "Avengers", "fact": "El estreno es el 17 de diciembre de 2027.",
                          "source": "web"}]
    llm = FakeLLM(json.dumps(reply))
    await writer.remember_conversation("s1", CHAT, llm=llm, ledger=ledger.from_messages(messages))
    assert "web_search" in llm.prompts[0] and "17 de diciembre de 2027" in llm.prompts[0]
    body = vault.read("memories/avengers.md").body
    assert "El estreno es el 17 de diciembre de 2027. (verificado en la web)" in body


async def test_an_action_confirmed_after_the_write_up_is_recorded_when_written_again(vault, no_checks):
    messages, action_id = _turn("s-later")
    entries = ledger.from_messages(messages)
    first = await writer.remember_conversation("s-later", CHAT, llm=FakeLLM(CARELESS), ledger=entries)
    assert "espera la confirmación del usuario, aún no se ha hecho" in first.body
    actions._resolve(action_id, "done", "Event created")
    again = await writer.remember_conversation("s-later", CHAT, llm=FakeLLM(CARELESS), ledger=entries)
    assert again.path == first.path
    assert "- Creó «Cine: Avengers»" in again.body and "espera la confirmación" not in again.body


async def test_an_orchestrated_turn_is_read_from_its_tasks(vault):
    actions.current_session.set("s-run")
    action = actions.record(CALL["name"], dict(CALL["args"]))
    actions._resolve(action["id"], "done", "Event created")
    run = {"results": [{"id": "t1", "tools": [
        {"name": "google_list_calendar_events", "result": "No events today"},
        {"name": CALL["name"], "result": ledger.PENDING_MARKER + ": nothing has been d"},
    ]}]}
    messages = [AIMessage(content="Hecho", additional_kwargs={"nova_run": run})]
    entries = ledger.resolve(ledger.from_messages(messages), "s-run")
    assert [(e["tool"], e["kind"], e["status"]) for e in entries] == [
        ("google_list_calendar_events", "lookup", "done"),
        (CALL["name"], "action", "done"),
    ]
    assert entries[1]["args"]["summary"] == "Cine: Avengers"


async def test_english_chats_get_english_action_lines():
    entry = {"tool": "google_send_email", "args": {"to": "ana@example.com", "subject": "Hi"},
             "kind": "action", "status": "done", "result": "", "action_id": None}
    lang = ledger.language([{"role": "user", "content": "Please send the email to Ana with the notes"}])
    assert lang == "en"
    assert ledger.describe(entry, lang) == "Sent «Hi» via Gmail to ana@example.com"


@pytest.mark.parametrize(
    ("tool", "lang", "service"),
    [
        ("google_create_calendar_event", "en", "Google Calendar"),
        ("google_send_email", "es", "Gmail"),
        ("google_create_document", "en", "Google Docs"),
        ("google_append_rows", "en", "Google Sheets"),
        ("microsoft_create_calendar_event", "en", "Outlook Calendar"),
        ("microsoft_create_calendar_event", "es", "Calendario de Outlook"),
        ("microsoft_send_email", "en", "Outlook"),
        ("github_create_issue", "en", "GitHub"),
        ("mcp__notion__create_page", "en", "Notion"),
        ("create_automation", "en", ""),
    ],
)
async def test_actions_name_the_service_as_the_app_does(tool, lang, service):
    assert ledger.service_name(tool, lang) == service


async def test_action_dates_are_human_and_in_the_users_time_zone(monkeypatch):
    from zoneinfo import ZoneInfo

    monkeypatch.setattr(ledger, "_user_tz", lambda: ZoneInfo("Europe/Madrid"))
    entry = {"tool": "google_create_calendar_event", "kind": "action", "status": "done",
             "args": {"summary": "Cine", "start": "2026-12-17T20:45:00Z"}, "result": "", "action_id": None}
    assert ledger.describe(entry, "en") == "Created «Cine» in Google Calendar on Thu 17 Dec 2026, 21:45"
    assert ledger.describe(entry, "es") == "Creó «Cine» en Google Calendar el jue 17 dic 2026, 21:45"
    # A time without an offset is the user's own local time; a bare date stays a date.
    entry["args"]["start"] = "2026-12-17T21:45"
    assert ledger.describe(entry, "es").endswith("el jue 17 dic 2026, 21:45")
    entry["args"]["start"] = {"date": "2026-12-17"}
    assert ledger.describe(entry, "en").endswith("on Thu 17 Dec 2026")
    entry["args"]["start"] = "next Thursday"
    assert ledger.describe(entry, "en").endswith("on next Thursday")


async def test_an_action_links_what_it_made():
    result = '{"id": "1", "webViewLink": "https://docs.example/d/1"}'
    entries = ledger.from_messages([
        AIMessage(content="", tool_calls=[{"id": "c9", "name": "google_create_document",
                                           "args": {"title": "Notas"}}]),
        ToolMessage(content=result, name="google_create_document", tool_call_id="c9"),
    ])
    assert entries[0]["link"] == "https://docs.example/d/1"
    assert ledger.describe(entries[0], "es") == "Creó [Notas](https://docs.example/d/1) en Google Docs"


async def test_lasting_facts_are_checked_not_the_conversation_log(vault, no_checks):
    reply = json.loads(CARELESS)
    reply["memories"] = [{"topic": "Cine", "fact": "Le gusta ir al cine los viernes.", "source": "user"}]
    note = await writer.remember_conversation("s1", CHAT, llm=FakeLLM(json.dumps(reply)))
    assert no_checks == ["memories/cine.md"] and note.path not in no_checks


def test_confirming_an_action_writes_the_chat_up_again(monkeypatch):
    from api.main import create_app

    scheduled: list[tuple] = []
    monkeypatch.setattr(writer, "schedule", lambda *a, **k: scheduled.append((a, k)))
    client = TestClient(create_app())
    actions.current_session.set("s-api")
    from api import routes

    session = routes._get_session("s-api")
    session["messages"] = [HumanMessage(content="Añade el cine"), AIMessage(content="Te dejo la tarjeta.")]
    action = actions.record("demo_create_event", {"summary": "Cine"})
    assert client.post(f"/api/v1/actions/{action['id']}/cancel").status_code == 200
    [(args, kwargs)] = scheduled
    assert args[0] == "s-api"
    assert [e["tool"] for e in ledger.resolve(kwargs["ledger"], "s-api")] == ["demo_create_event"]


# ── Only real contradictions ─────────────────────────────────────


def _note(vault, path, title, lines, kind=NoteType.MEMORY, updated=None):
    note = Note(path=path, body=f"# {title}\n\n" + "".join(f"- {l}\n" for l in lines)).stamp(kind)
    if updated:
        note.meta["updated"] = updated
    vault.write(note, force=True)


def _finding(**fields) -> str:
    base = {"passage": 1, "subject": "", "attribute": "", "statement_value": "", "passage_value": "",
            "same_time": True, "relation": "contradiction", "newer": "unknown", "summary": "x"}
    return json.dumps({"contradictions": [{**base, **fields}]})


#: What the old detector's model answered for the two real items.
SLOPPY = json.dumps({"contradictions": [{"passage": 1, "summary": "Una dice una cosa y otra, otra."}]})


async def test_conversation_logs_are_not_compared(vault, index):
    """Item 1: a plan in one chat and "no reminder was added" in another."""
    _note(vault, "conversations/2026/12/avengers.md", "Información sobre Avengers: Secret Wars",
          ["Se generará un documento en Google con la información solicitada y se añadirá "
           "el evento al calendario del usuario."], NoteType.CONVERSATION)
    _note(vault, "conversations/2026/12/agenda.md", "Consulta de calendario",
          ["No se tomó ninguna decisión adicional.", "No se añadió recordatorio al calendario del usuario."],
          NoteType.CONVERSATION)
    await index.sync()
    llm = FakeLLM(SLOPPY)
    for path in ("conversations/2026/12/avengers.md", "conversations/2026/12/agenda.md"):
        assert await review.check_note(path, llm=llm) == 0
    assert llm.prompts == []


async def test_a_plan_and_an_absence_are_not_claims_even_in_memories(vault, index):
    _note(vault, "memories/avengers.md", "Avengers",
          ["Se añadirá el evento de Avengers al calendario del usuario."])
    _note(vault, "memories/calendario.md", "Calendario",
          ["No se añadió recordatorio del evento de Avengers al calendario del usuario."])
    await index.sync()
    llm = FakeLLM(SLOPPY)
    assert await review.check_note("memories/avengers.md", llm=llm) == 0
    assert await review.check_note("memories/calendario.md", llm=llm) == 0
    assert llm.prompts == [] and await review.count_open() == 0


async def test_a_release_date_and_a_cinema_date_are_not_compared(vault, index):
    """Item 2: two dates, two different things."""
    _note(vault, "memories/avengers.md", "Avengers: Secret Wars",
          ["El estreno de Avengers: Secret Wars es el 17 de diciembre de 2027."])
    _note(vault, "memories/planes.md", "Planes", ["Se confirmó el evento de cine el 27 de diciembre."])
    await index.sync()
    llm = FakeLLM(SLOPPY)
    assert await review.check_note("memories/avengers.md", llm=llm) == 0
    assert await review.check_note("memories/planes.md", llm=llm) == 0
    assert llm.prompts == []  # no shared subject: the model is never asked


@pytest.mark.parametrize("reply", [
    SLOPPY,
    # A subject that is not in the other text.
    _finding(subject="estreno de Secret Wars", attribute="fecha",
             statement_value="17 de diciembre de 2027", passage_value="27 de diciembre"),
    # Different times.
    _finding(subject="Avengers", attribute="fecha", statement_value="17 dic", passage_value="27 dic",
             same_time=False),
    # Both values the same.
    _finding(subject="Avengers", attribute="fecha", statement_value="17 dic", passage_value="17 dic"),
])
async def test_a_finding_that_cannot_name_one_subject_and_attribute_is_dropped(vault, index, reply):
    _note(vault, "memories/avengers.md", "Avengers: Secret Wars",
          ["El estreno de Avengers: Secret Wars es el 17 de diciembre de 2027."])
    _note(vault, "memories/planes.md", "Planes",
          ["Ir al cine a ver Avengers el 27 de diciembre con Ana."])
    await index.sync()
    llm = FakeLLM(reply)
    assert await review.check_note("memories/planes.md", llm=llm) == 0
    assert await review.count_open() == 0


async def test_the_prompt_teaches_both_false_conflicts():
    assert "release date" in review.PROMPT and "No reminder was added" in review.PROMPT


async def test_a_real_contradiction_between_lasting_facts_is_raised(vault, index):
    _note(vault, "memories/oficina.md", "Oficina", ["La oficina del usuario está en la calle Mayor 12."])
    _note(vault, "memories/trabajo.md", "Trabajo", ["La oficina del usuario está en la calle Alcalá 7."])
    await index.sync()
    llm = FakeLLM(_finding(subject="la oficina del usuario", attribute="dirección",
                           statement_value="calle Alcalá 7", passage_value="calle Mayor 12"))
    assert await review.check_note("memories/trabajo.md", llm=llm) == 1
    [item] = await review.list_reviews("open")
    assert {s["path"] for s in item["sources"]} == {"memories/oficina.md", "memories/trabajo.md"}


async def test_a_newer_fact_replaces_an_older_one_without_asking(vault, index):
    _note(vault, "memories/casa.md", "Casa", ["El usuario vive en Madrid."], updated="2026-01-10T00:00:00+00:00")
    _note(vault, "memories/mudanza.md", "Mudanza", ["El usuario se mudó a Valencia en marzo."],
          updated="2026-04-02T00:00:00+00:00")
    await index.sync()
    llm = FakeLLM(_finding(subject="el usuario", attribute="ciudad donde vive",
                           statement_value="Valencia (desde marzo)", passage_value="Madrid",
                           relation="update", newer="statement",
                           summary="Vivía en Madrid; se mudó a Valencia en marzo."))
    assert await review.check_note("memories/mudanza.md", llm=llm) == 0
    assert await review.count_open() == 0
    [item] = await review.list_reviews("resolved")
    assert item["resolved_by"] == "nova" and "Valencia" in item["comment"]
    [ruling] = [n for n in vault.notes() if n.type is NoteType.RESOLUTION]
    assert ruling.path.startswith("reviews/auto-") and ruling.meta["auto"] is True
    assert "el usuario — ciudad donde vive: Valencia (desde marzo)" in ruling.body
    # Asked again, nothing new happens.
    assert await review.check_note("memories/mudanza.md", llm=llm) == 0
    assert len([n for n in vault.notes() if n.type is NoteType.RESOLUTION]) == 1


async def test_the_newer_note_wins_when_the_model_cannot_tell(vault, index):
    _note(vault, "memories/casa.md", "Casa", ["El usuario vive en Madrid."], updated="2026-01-10T00:00:00+00:00")
    _note(vault, "memories/mudanza.md", "Mudanza", ["El usuario vive en Valencia."],
          updated="2026-04-02T00:00:00+00:00")
    await index.sync()
    llm = FakeLLM(_finding(subject="el usuario", attribute="ciudad", statement_value="Madrid",
                           passage_value="Valencia", relation="update", newer="unknown"))
    await review.check_note("memories/casa.md", llm=llm)
    [item] = await review.list_reviews("resolved")
    assert "Valencia" in item["comment"]


# ── Checking the open items again ────────────────────────────────


async def _raw_review(a: dict, b: dict) -> str:
    assert await review._open_review("x", a, b)
    return (await review.list_reviews("open"))[0]["id"]


async def test_check_again_sets_aside_what_no_longer_qualifies(vault, index):
    _note(vault, "conversations/a.md", "Información sobre Avengers: Secret Wars",
          ["El estreno de Avengers: Secret Wars es el 17 de diciembre de 2027."], NoteType.CONVERSATION)
    _note(vault, "conversations/b.md", "Calendario e issues de GitHub",
          ["Se confirmó el evento de cine el 27 de diciembre."], NoteType.CONVERSATION)
    _note(vault, "memories/oficina.md", "Oficina", ["La oficina del usuario está en la calle Mayor 12."])
    _note(vault, "memories/trabajo.md", "Trabajo", ["La oficina del usuario está en la calle Alcalá 7."])
    await index.sync()
    await _raw_review(
        {"path": "conversations/a.md", "title": "Información sobre Avengers: Secret Wars",
         "excerpt": "El estreno de Avengers: Secret Wars es el 17 de diciembre de 2027."},
        {"path": "conversations/b.md", "title": "Calendario e issues de GitHub",
         "excerpt": "Se confirmó el evento de cine el 27 de diciembre."},
    )
    await _raw_review(
        {"path": "memories/trabajo.md", "title": "Trabajo", "excerpt": "La oficina del usuario está en la calle Alcalá 7."},
        {"path": "memories/oficina.md", "title": "Oficina", "excerpt": "La oficina del usuario está en la calle Mayor 12."},
    )
    llm = FakeLLM(_finding(subject="la oficina del usuario", attribute="dirección",
                           statement_value="calle Alcalá 7", passage_value="calle Mayor 12"))
    counts = await review.recheck(llm=llm)
    assert counts == {"checked": 2, "kept": 1, "dismissed": 1, "resolved": 0}
    [kept] = await review.list_reviews("open")
    assert kept["sources"][0]["path"] == "memories/trabajo.md"
    [gone] = await review.list_reviews("dismissed")
    assert gone["resolved_by"] == "nova"
    assert len(llm.prompts) == 1  # the conversation pair never reached the model


async def test_check_again_dismisses_what_the_model_no_longer_finds(vault, index):
    _note(vault, "memories/a.md", "Cine", ["El usuario va al cine con Ana los viernes."])
    _note(vault, "memories/b.md", "Ocio", ["El usuario va al cine con Luis los sábados."])
    await index.sync()
    await _raw_review(
        {"path": "memories/a.md", "title": "Cine", "excerpt": "El usuario va al cine con Ana los viernes."},
        {"path": "memories/b.md", "title": "Ocio", "excerpt": "El usuario va al cine con Luis los sábados."},
    )
    counts = await review.recheck(llm=FakeLLM('{"contradictions": []}'))
    assert counts["dismissed"] == 1 and await review.count_open() == 0


async def test_check_again_keeps_items_when_the_model_fails(vault, index):
    class Broken:
        async def ainvoke(self, *_a, **_k):
            raise ConnectionError("model down")

    _note(vault, "memories/oficina.md", "Oficina", ["La oficina del usuario está en la calle Mayor 12."])
    _note(vault, "memories/trabajo.md", "Trabajo", ["La oficina del usuario está en la calle Alcalá 7."])
    await _raw_review(
        {"path": "memories/trabajo.md", "title": "Trabajo", "excerpt": "La oficina del usuario está en la calle Alcalá 7."},
        {"path": "memories/oficina.md", "title": "Oficina", "excerpt": "La oficina del usuario está en la calle Mayor 12."},
    )
    counts = await review.recheck(llm=Broken())
    assert counts["kept"] == 1 and await review.count_open() == 1


def test_check_again_over_http(vault, index, monkeypatch):
    from api.main import create_app

    async def fake(llm=None):
        return {"checked": 3, "kept": 1, "dismissed": 2, "resolved": 0}

    monkeypatch.setattr(review, "recheck", fake)
    response = TestClient(create_app()).post("/api/v1/brain/reviews/recheck")
    assert response.status_code == 200 and response.json()["dismissed"] == 2
