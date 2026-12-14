# NOVA API - Agent Instructions

## Project Overview
NOVA (Neural Orchestration & Virtual Agent) is a Python AI agent powered by
LangChain/LangGraph with a local Ollama LLM backend and a FastAPI REST API.
This repository holds the agent and the API; the web UI, the documentation and
the public site live in `nova-frontend`, `nova-docs` and `nova-landing`.

It runs on the user's own machine. There is no deployment and no login;
what protects the user is in the code instead: the API answers on 127.0.0.1 and to
loopback hosts only unless `NOVA_ALLOW_LAN=true` (`api/origin_guard.py`), inbound
A2A from another machine needs `NOVA_A2A_TOKEN` (local programs need none), file tools only read the workspace folder, generated
code runs in a sandbox (the container, or macOS `sandbox-exec`; unsandboxed runs
wait for confirmation), secrets at rest are encrypted with a key kept in the OS
keychain or a per-user key file outside `data/` (`connections/crypto.py`), and
service tools that send, create or delete wait for the user's confirmation
(`agent/actions.py`).

## Key Directories
- `agent/` - LangGraph single-agent graph, nodes, orchestrator, LLM client, the
  confirmation gate for acting tools (`actions.py`) and message helpers (`messages.py`)
- `api/` - FastAPI app, routes and schemas
- `tools/` - LangChain tools: calculator, datetime, workspace-confined file tools,
  web search, RAG search, code execution, token estimates
- `sandbox/` - The code runner and the sandbox container's HTTP server
- `nova_mcp/` - MCP server/client and the Google/Microsoft/GitHub servers
- `nova_a2a/` - Multi-agent orchestration (planner, executor, workers, A2A)
- `connections/` - OAuth connections to Google, Microsoft and GitHub
- `brain/` - NOVA's memory: a vault of linked Markdown notes (`nova-sys/brain`), its search index, recall, the write-up of conversations, projects, documents and the review panel
- `memory/` - The SQLite database for application state (projects, reviews) and BM25 keyword search
- `scheduler/` - APScheduler automations
- `evals/` - Behavioural evals against a real model (not part of the test suite)
- `tests/` - Python pytest tests

## Common Commands
- `uv run pytest tests/ -v` - Run Python tests
- `uv run uvicorn api.main:create_app --factory --reload` - Run API server
- `make test` - Run tests via Makefile
- `make dev` - API + ../nova-frontend dev server together (`scripts/dev.sh`)
- `make up` / `make down` - Run NOVA in containers (API, UI, sandbox)
- `make eval` - Run the evals against the configured model (needs Ollama)

## Testing
Every test mocks the model. No real Ollama, Anthropic or OpenAI calls belong in
the suite, in CI or locally.
