"""Pydantic models for scheduled tasks and execution records."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel


class ScheduledTask(BaseModel):
    """A user-defined recurring task executed autonomously by NOVA."""

    id: str
    name: str
    prompt: str
    trigger_type: str  # "cron", "interval" or "date"
    trigger_args: dict[str, Any]
    #: The plain schedule the user chose (see ``scheduler.schedule``). ``None``
    #: for tasks created with raw trigger arguments, which still run from those.
    schedule: Optional[dict[str, Any]] = None
    #: IANA zone the schedule's times are in; ``None`` means the machine's zone.
    timezone: Optional[str] = None
    enabled: bool = True
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    last_run_at: Optional[datetime] = None
    next_run_at: Optional[datetime] = None


class TaskExecution(BaseModel):
    """Record of a scheduled task execution."""

    id: str
    task_id: str
    started_at: datetime
    finished_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None
    status: str = "running"  # running | success | error | timeout
    result_summary: Optional[str] = None
    error: Optional[str] = None
    tokens_used: Optional[int] = None
    #: The whole answer, for the inbox; ``result_summary`` is cut for the log.
    result_text: Optional[str] = None
    #: When the user read it in the inbox; ``None`` while unread.
    read_at: Optional[datetime] = None
