"""NOVA FastAPI application.

Run with::

    uvicorn api.main:create_app --factory --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError, version
from contextlib import asynccontextmanager

import structlog
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agent.logging_config import configure_logging
from api.middleware import CorrelationIdMiddleware
from api.routes import router
from api.routes_a2a import a2a_router as a2a_rpc_router
from api.routes_a2a import router as a2a_router
from api.routes_a2a import well_known_router as a2a_well_known_router
from api.routes_actions import router as actions_router
from api.routes_brain import router as brain_router
from api.routes_projects import router as projects_router
from api.routes_inbox import router as inbox_router
from api.routes_connections import router as connections_router

load_dotenv()

try:
    # One source of truth: pyproject.toml, which release-please bumps.
    __version__ = version("nova-api")
except PackageNotFoundError:  # running from a checkout that was never installed
    __version__ = "0.0.0"

# Configure structured logging before any log statements
configure_logging()

logger = structlog.stdlib.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup / shutdown of long-lived resources."""

    # ── Initialize memory database ────────────────────────────────
    try:
        from memory import init_memory

        await init_memory()
    except Exception as exc:
        logger.error("failed to initialize memory database", error=str(exc))

    # ── Watch the brain for notes edited outside NOVA ─────────────
    try:
        from brain import watcher

        watcher.start()
    except Exception as exc:
        logger.warning("brain watcher not started", error=str(exc))

    # ── Initialize external service connections ───────────────────
    try:
        from connections import init_connections_db

        await init_connections_db()
    except Exception as exc:
        logger.error("failed to initialize connections database", error=str(exc))

    # ── Bind Google / Microsoft / GitHub tools ────────────────────
    try:
        from agent.graph import reload_service_tools

        count = await reload_service_tools()
        logger.info("service tools registered in agent graph", count=count)
    except Exception as exc:
        logger.warning("service tools not loaded", error=str(exc))

    # ── Load MCP tools ────────────────────────────────────────────
    try:
        from nova_mcp.client import load_mcp_tools
        from agent.graph import set_mcp_tools

        tools = await load_mcp_tools()
        if tools:
            set_mcp_tools(tools)
            logger.info(
                "MCP tools registered in agent graph",
                tools=[t.name for t in tools],
            )
    except Exception as exc:
        logger.warning("MCP tools not loaded", error=str(exc))

    # ── Start scheduler ─────────────────────────────────────────
    try:
        from scheduler import get_scheduler

        scheduler = get_scheduler()
        await scheduler.start()
        logger.info("scheduler started")
    except Exception as exc:
        logger.warning("scheduler not started", error=str(exc))

    from tools.code_executor import get_mode
    from tools.workspace import workspace_root

    if get_mode() == "subprocess":
        logger.warning(
            "execute_python runs on this machine, not in a sandbox: it can "
            "reach your files and the network, so every run waits for your "
            "confirmation. Set CODE_EXEC_MODE=sandbox (the docker compose "
            "default) to isolate it."
        )
    logger.info("NOVA API started", workspace=str(workspace_root()), code_exec=get_mode())
    yield

    try:
        from brain import watcher

        await watcher.stop()
    except Exception:
        pass

    # ── Shutdown scheduler ────────────────────────────────────────
    try:
        from scheduler import get_scheduler

        get_scheduler().shutdown()
    except Exception:
        pass

    logger.info("NOVA API shutting down")


_CORS_ORIGIN_REGEX = (
    r"^https?://("
    r"localhost|127\.0\.0\.1|\[::1\]"
    r"|10(\.\d{1,3}){3}"
    r"|192\.168(\.\d{1,3}){2}"
    r"|172\.(1[6-9]|2\d|3[01])(\.\d{1,3}){2}"
    r"|[a-z0-9-]+\.local"
    r")(:\d+)?$"
)


def _extra_cors_origins() -> list[str]:
    """Origins outside the home network, from ``NOVA_CORS_ORIGINS`` (comma separated)."""
    raw = os.getenv("NOVA_CORS_ORIGINS", "")
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip() and o.strip() != "*"]


def create_app() -> FastAPI:
    """Application factory for ``uvicorn api.main:create_app --factory``."""

    application = FastAPI(
        title="NOVA Agent API",
        description="REST API for the NOVA conversational AI agent",
        version=__version__,
        lifespan=lifespan,
    )

    # ── Middleware (order matters: outermost first) ────────────────
    application.add_middleware(
        CORSMiddleware,
        # The UI reaches the API through the Vite proxy (same origin), so CORS
        # only matters for direct calls. Allow this machine and the home
        # network -- a phone on the same Wi-Fi -- and nobody else: with "*",
        # any website open in the browser could drive the agent's tools.
        allow_origin_regex=_CORS_ORIGIN_REGEX,
        allow_origins=_extra_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.add_middleware(CorrelationIdMiddleware)
    # Added last, so it runs first: nothing else sees a refused request.
    from api.origin_guard import OriginGuardMiddleware

    application.add_middleware(OriginGuardMiddleware)

    # ── Routes ────────────────────────────────────────────────────
    application.include_router(router)
    application.include_router(connections_router)
    application.include_router(actions_router)
    application.include_router(brain_router)
    application.include_router(projects_router)
    application.include_router(inbox_router)
    application.include_router(a2a_router)
    # No prefix: RFC 8615 pins the Agent Card to /.well-known on the origin,
    # so this one cannot sit under /api/v1 and still be discoverable. The RPC
    # endpoint joins it there because the card advertises {origin}/a2a, and a
    # peer must be able to post to the URL it was given.
    application.include_router(a2a_well_known_router)
    application.include_router(a2a_rpc_router)

    @application.get("/health")
    async def health() -> dict:
        """Health check endpoint with subsystem status."""
        subsystems: dict = {}

        # Scheduler status
        try:
            from scheduler import get_scheduler
            sched = get_scheduler()
            subsystems["scheduler"] = "running" if sched.is_running else "stopped"
        except Exception:
            subsystems["scheduler"] = "unavailable"

        # Memory status
        try:
            from brain.service import get_vault

            get_vault()
            subsystems["memory"] = "ok"
        except Exception:
            subsystems["memory"] = "unavailable"

        # Ollama connectivity
        try:
            import httpx

            from agent.llm import get_ollama_base_url

            ollama_url = get_ollama_base_url()
            async with httpx.AsyncClient(timeout=3) as client:
                resp = await client.get(f"{ollama_url}/api/tags")
                subsystems["ollama"] = "connected" if resp.status_code == 200 else "error"
        except Exception:
            subsystems["ollama"] = "unreachable"

        overall = "ok" if subsystems.get("ollama") == "connected" else "degraded"

        return {
            "status": overall,
            "service": "nova-agent",
            "version": __version__,
            "subsystems": subsystems,
        }

    return application


# Backwards-compatible module-level app for ``uvicorn api.main:app``
app = create_app()
