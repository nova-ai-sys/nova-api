"""Structured logging configuration using structlog.

- **development**: colored console renderer, human-readable output.
- **production**: JSON renderer for log aggregation.

Call ``configure_logging()`` once at application startup (before any
log statements) -- from ``api/main.py``.

Uses ``structlog.contextvars`` so that context bound in middleware
(e.g. correlation IDs) propagates through the entire async call chain.
"""

from __future__ import annotations

import logging
import os
import sys

import structlog


def configure_logging() -> None:
    """Set up structlog + stdlib logging integration."""

    env = os.getenv("NOVA_ENV", "development").lower()
    is_dev = env != "production"
    # INFO everywhere by default: DEBUG in development printed every SQL
    # statement aiosqlite runs. NOVA_LOG_LEVEL=DEBUG brings it back.
    log_level_name = os.getenv("NOVA_LOG_LEVEL", "INFO")
    log_level = getattr(logging, log_level_name.upper(), logging.INFO)

    # Shared processors applied to every log entry
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        # Several modules still log "... %s", value; without this the "%s"
        # was printed literally and the value went to positional_args.
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]
    # The console renderer formats exceptions itself (and warns when this
    # runs first); the JSON renderer needs them pre-formatted.
    if not is_dev:
        shared_processors.append(structlog.processors.format_exc_info)

    if is_dev:
        # Tracebacks without local variables: they would print whatever a
        # function was holding -- the text of a note, a document, a message.
        renderer: structlog.types.Processor = structlog.dev.ConsoleRenderer(
            colors=sys.stderr.isatty(),
            exception_formatter=structlog.dev.plain_traceback,
        )
    else:
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=[
            *shared_processors,
            # Prepare the event dict for stdlib's ProcessorFormatter
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # stdlib formatter driven by structlog processors
    formatter = structlog.stdlib.ProcessorFormatter(
        # Records from modules using plain `logging` get the same timestamp,
        # level and logger name as structlog's own.
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(log_level)

    # Silence noisy third-party loggers regardless of environment
    for name in (
        "httpx",
        "httpcore",
        "langsmith",
        "chromadb",
        "urllib3",
        "watchfiles",
        "aiosqlite",
        "asyncio",
        "apscheduler",
        "multipart",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)
