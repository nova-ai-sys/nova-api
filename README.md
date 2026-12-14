<div align="center">

<img src=".github/nova-logo.png" alt="NOVA logo" width="160" />

# NOVA API

The agent core and REST API of **Neural Orchestration & Virtual Agent**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Follow-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/thisisrobyn)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=for-the-badge&logo=github)](https://github.com/thisisrobyn)
[![Stars](https://img.shields.io/github/stars/nova-ai-sys/nova-api?style=for-the-badge&color=f59e0b)](https://github.com/nova-ai-sys/nova-api/stargazers)

</div>

## What this is

The brain of NOVA: the agent loop, the multi-agent orchestrator, the tools,
the brain (memory as Markdown notes), the scheduler, and the API the web UI talks to.

It runs **on your own machine, against your own Ollama**. There is no hosted
NOVA and no account to create.

## Install

You need [Ollama](https://ollama.com) running on your machine, with a chat model
and the embedding model pulled:

```bash
ollama pull qwen3:8b            # chat
ollama pull nomic-embed-text    # embeddings for the brain
```

**With Docker** (API, web UI and code sandbox; clone
[nova-frontend](https://github.com/nova-ai-sys/nova-frontend) next to this repo):

```bash
cp .env.example .env
make up                          # then open http://localhost:5173
```

**Natively**, with [uv](https://docs.astral.sh/uv/):

```bash
cp .env.example .env
make install
make dev                         # API on :8000 + UI on :5173, Ctrl+C stops both
```

The step-by-step guide, written for first-timers, is at
[nova.robyn.es/docs/setup](https://nova.robyn.es/docs/setup).

## Commands

| Command | What it does |
|---------|-------------|
| `make install` | Install dependencies |
| `make api` | Start the API on port 8000 |
| `make dev` | API and web UI natively, together (needs ../nova-frontend) |
| `make up` / `make down` | Start / stop NOVA in containers |
| `make logs` | Follow the containers' logs |
| `make test` | Run the tests (the model is always mocked) |
| `make eval` | Run the evals against your real model |
| `make mcp` | Start NOVA's MCP server |
| `make mcp-google` | Start the Gmail / Calendar / Drive server |
| `make mcp-microsoft` | Start the Outlook / Calendar / OneDrive server |
| `make mcp-github` | Start the GitHub server |

## The rest of NOVA

| Repository | What it is |
|------------|------------|
| [nova-frontend](https://github.com/nova-ai-sys/nova-frontend) | The web UI |
| [nova-docs](https://github.com/nova-ai-sys/nova-docs) | The documentation |
| [nova-landing](https://github.com/nova-ai-sys/nova-landing) | The public site |

Full documentation at **[nova.robyn.es/docs](https://nova.robyn.es/docs)**.

## License

MIT

---

<div align="center">
  Made with ❤️ by <a href="https://robyn.es">ROBYN</a>
</div>
