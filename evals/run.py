"""Run the eval cases against a real model and report what NOVA did.

    uv run python -m evals.run                      # every case, model from settings
    uv run python -m evals.run --model qwen3:8b     # another Ollama model
    uv run python -m evals.run --tag files -n 3     # one tag, three runs each
    uv run python -m evals.run --compare evals/results/a.json evals/results/b.json

Needs Ollama (or a provider key) and is never part of the test suite: tests
mock the model, these measure it. Every run uses a throwaway data directory and
workspace, so your chats, memory and connections are never read or written.
Results land in evals/results/ as JSON so two runs can be compared.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"


def _isolate(tmp: Path) -> None:
    """Point every store at ``tmp`` before any NOVA module is imported."""
    os.environ.update(
        MEMORY_DB_PATH=str(tmp / "memory.db"),
        SCHEDULER_DB_PATH=str(tmp / "scheduler.db"),
        CHROMA_PERSIST_DIR=str(tmp / "chroma"),
        CONNECTIONS_DB_PATH=str(tmp / "connections.db"),
        ACTIONS_PATH=str(tmp / "actions.json"),
        NOVA_WORKSPACE_DIR=str(tmp / "workspace"),
        NOVA_SYS_DIR=str(tmp / "nova-sys"),
        # The sandbox container is optional here; run code on this machine.
        CODE_EXEC_MODE=os.getenv("EVAL_CODE_EXEC_MODE", "subprocess"),
    )


# ── Checks ────────────────────────────────────────────────────────────

def _check(case: dict, outcome: dict) -> list[str]:
    """Return the failed checks for one run (empty means it passed)."""
    failures: list[str] = []
    tools: list[str] = outcome["tools"]
    answer: str = outcome["answer"]

    if outcome.get("error"):
        return [f"error: {outcome['error']}"]

    if "plan" in case:
        got = "split" if outcome["planned"] else "single"
        if got != case["plan"]:
            failures.append(f"plan: wanted {case['plan']}, got {got}")

    if case.get("tools_any") and not set(case["tools_any"]) & set(tools):
        failures.append(f"tools_any: none of {case['tools_any']} called (called {tools})")
    for name in case.get("tools_all", []):
        if name not in tools:
            failures.append(f"tools_all: {name} not called (called {tools})")
    for name in case.get("tools_none", []):
        if name == "*" and tools:
            failures.append(f"tools_none: expected no tools, called {tools}")
        elif name in tools:
            failures.append(f"tools_none: {name} was called")

    for pattern in case.get("answer_has", []):
        if not re.search(pattern, answer, re.I | re.M):
            failures.append(f"answer_has: /{pattern}/ not found")
    for pattern in case.get("answer_lacks", []):
        if re.search(pattern, answer, re.I | re.M):
            failures.append(f"answer_lacks: /{pattern}/ found")
    if not answer.strip():
        failures.append("empty answer")
    return failures


# ── One turn ──────────────────────────────────────────────────────────

async def _seed_brain(case: dict) -> None:
    """Reset the brain and write the case's notes, as if learnt in earlier chats."""
    import shutil

    from brain import Note, NoteType
    from brain.paths import brain_root
    from brain.service import current_project, get_index, get_vault

    for child in brain_root().iterdir():
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    vault = get_vault()
    for path, body in (case.get("brain") or {}).items():
        kind = {"profile.md": NoteType.PROFILE, "instructions.md": NoteType.INSTRUCTIONS}.get(path)
        if kind is None and path.startswith("reviews/"):
            kind = NoteType.RESOLUTION
        if kind is None:
            kind = NoteType.CONVERSATION if "conversations/" in path else (
                NoteType.DOCUMENT if "/documents/" in path else NoteType.MEMORY)
        vault.write(Note(path=path, body=body).stamp(kind), force=True)
    current_project.set(case.get("project"))
    await get_index().sync()


async def _run_case(case: dict, workspace: Path) -> dict:
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from agent import actions
    from agent.orchestrator import get_orchestrator_graph
    from api.routes import _content_to_text

    for leftover in workspace.iterdir():
        leftover.unlink()
    for name, content in (case.get("files") or {}).items():
        (workspace / name).write_text(content, encoding="utf-8")

    await _seed_brain(case)
    actions.current_session.set(f"eval-{uuid.uuid4().hex[:8]}")
    state = {
        "messages": [HumanMessage(content=case["prompt"])],
        "memory_context": "",
        "tool_results": [],
        "iteration_count": 0,
        "total_tokens": 0,
        "token_usage": None,
        "plan": [],
        "results": [],
    }
    started = time.monotonic()
    try:
        final = await get_orchestrator_graph().ainvoke(state)
    except Exception as exc:  # a crash is a result, not a reason to stop
        return {"error": f"{type(exc).__name__}: {exc}", "tools": [], "answer": "",
                "planned": False, "seconds": round(time.monotonic() - started, 1), "tokens": 0}

    tools = [m.name for m in final.get("messages", []) if isinstance(m, ToolMessage) and m.name]
    for result in final.get("results", []) or []:
        tools += [t.name for t in getattr(result, "tools", []) or []]
    answer = ""
    for msg in reversed(final.get("messages", [])):
        if isinstance(msg, AIMessage):
            answer = _content_to_text(msg.content)
            if answer:
                break
    return {
        "tools": tools,
        "answer": answer,
        "planned": bool(final.get("plan")),
        "seconds": round(time.monotonic() - started, 1),
        "tokens": final.get("total_tokens", 0) or 0,
    }


async def _main(args: argparse.Namespace) -> int:
    tmp = Path(tempfile.mkdtemp(prefix="nova-eval-"))
    _isolate(tmp)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from agent import llm
    from memory import init_memory
    from tools.workspace import workspace_root

    # Switching model writes settings.json; keep that write in the temp dir so
    # an eval never changes the model the app itself uses.
    llm._SETTINGS_PATH = tmp / "settings.json"
    if args.model and not llm.reinitialize_llm(model_name=args.model):
        print(f"could not load model {args.model}")
        return 2
    await init_memory()
    from connections import init_connections_db

    await init_connections_db()
    workspace = workspace_root()
    settings = llm.get_settings()
    model = f"{settings.get('provider')}:{settings.get('model_name')}"

    from evals.cases import CASES

    cases = [c for c in CASES if (not args.tag or args.tag in c.get("tags", []))
             and (not args.case or c["id"] in args.case)]
    print(f"NOVA evals · {model} · {len(cases)} cases × {args.repeat}\n")

    report = {"model": model, "started": datetime.now().isoformat(timespec="seconds"),
              "repeat": args.repeat, "cases": {}}
    for case in cases:
        runs = []
        for _ in range(args.repeat):
            outcome = await _run_case(case, workspace)
            outcome["failures"] = _check(case, outcome)
            runs.append(outcome)
        passed = sum(not r["failures"] for r in runs)
        mark = "PASS" if passed == len(runs) else ("FLAKY" if passed else "FAIL")
        secs = statistics.median(r["seconds"] for r in runs)
        print(f"  {mark:5} {case['id']:28} {passed}/{len(runs)}  {secs:5.1f}s")
        for failure in {f for r in runs for f in r["failures"]}:
            print(f"        - {failure}")
        report["cases"][case["id"]] = {"passed": passed, "runs": runs}

    all_runs = [r for c in report["cases"].values() for r in c["runs"]]
    total = len(all_runs)
    ok = sum(not r["failures"] for r in all_runs)
    seconds = sorted(r["seconds"] for r in all_runs) or [0]
    report["summary"] = {
        "pass_rate": round(ok / total, 3) if total else 0,
        "median_seconds": statistics.median(seconds),
        "p90_seconds": seconds[int(0.9 * (len(seconds) - 1))],
        "tokens": sum(r["tokens"] for r in all_runs),
    }
    s = report["summary"]
    print(f"\n  pass {ok}/{total} ({s['pass_rate']:.0%}) · median {s['median_seconds']}s · "
          f"p90 {s['p90_seconds']}s · {s['tokens']} tokens")

    RESULTS_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9.]+", "-", model.lower())
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M}-{slug}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  report: {out}")
    return 0 if ok == total else 1


def _compare(a_path: str, b_path: str) -> int:
    a, b = (json.loads(Path(p).read_text()) for p in (a_path, b_path))
    print(f"A {a['model']} {a['started']}\nB {b['model']} {b['started']}\n")
    for case_id in sorted(set(a["cases"]) | set(b["cases"])):
        ca, cb = a["cases"].get(case_id), b["cases"].get(case_id)
        fa = f"{ca['passed']}/{len(ca['runs'])}" if ca else "-"
        fb = f"{cb['passed']}/{len(cb['runs'])}" if cb else "-"
        flag = "" if fa == fb else ("  ▲" if (cb and ca and cb["passed"] > ca["passed"]) else "  ▼")
        print(f"  {case_id:28} {fa:>5} → {fb:<5}{flag}")
    for key in ("pass_rate", "median_seconds", "p90_seconds", "tokens"):
        print(f"  {key:15} {a['summary'][key]} → {b['summary'][key]}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="Ollama model to use instead of the saved setting")
    parser.add_argument("--tag", help="only cases with this tag")
    parser.add_argument("--case", action="append", help="only this case id (repeatable)")
    parser.add_argument("-n", "--repeat", type=int, default=1, help="runs per case")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two reports")
    args = parser.parse_args()
    if args.compare:
        sys.exit(_compare(*args.compare))
    sys.exit(asyncio.run(_main(args)))


if __name__ == "__main__":
    main()
