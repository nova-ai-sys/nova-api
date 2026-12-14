"""Scheduler manager -- wraps APScheduler for autonomous task execution.

Uses ``AsyncIOScheduler`` with an in-memory job store; the tasks themselves
live in ``scheduled_tasks`` and are scheduled again on every start.
Tasks call ``run_agent_once()`` to execute prompts through the NOVA agent.

A task says when it runs in one of two ways. New tasks carry a plain
``schedule`` (see ``scheduler.schedule``) and a time zone, and are always run
from those. Older tasks, and clients that still send them, carry raw APScheduler
``trigger_type``/``trigger_args``; they keep running exactly as before.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime
from typing import Any, Optional

import structlog
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.jobstores.base import JobLookupError
from apscheduler.triggers.base import BaseTrigger

from scheduler.history import INTERRUPTED
from scheduler.models import ScheduledTask, TaskExecution
from scheduler.schedule import (
    Schedule,
    ScheduleError,
    build_legacy_trigger,
    describe,
    from_trigger,
    local_timezone_name,
    next_fire_time,
    resolve_timezone,
    to_legacy_trigger,
    to_trigger,
)
from scheduler.store import SchedulerStore

logger = structlog.stdlib.get_logger(__name__)

#: How late a run may start and still count: a night's sleep, not a holiday.
MISFIRE_GRACE_SECONDS = 12 * 60 * 60


class SchedulerManager:
    """Manages APScheduler lifecycle and task execution."""

    def __init__(self) -> None:
        self._store = SchedulerStore()
        self._scheduler: Optional[AsyncIOScheduler] = None
        # Runs started by hand ("Run now"), so one task is not started twice.
        self._running_now: set[str] = set()
        self._manual_jobs: set[asyncio.Task] = set()

    @property
    def store(self) -> SchedulerStore:
        return self._store

    async def start(self) -> None:
        """Initialize the scheduler and reload persisted tasks."""
        await self._store.init_db()
        # Runs that were under way when NOVA last stopped can never finish.
        await self._store.fail_unfinished_executions(INTERRUPTED)

        # In-memory job store on purpose. The tasks themselves live in
        # scheduled_tasks and are re-added below on every start, so a
        # persistent job store added nothing -- and it had to pickle each job,
        # which fails for a bound method of an object holding the scheduler:
        # every task creation raised "Schedulers cannot be serialized".
        self._scheduler = AsyncIOScheduler()
        self._scheduler.start()

        # Reload tasks from our metadata table
        tasks = await self._store.list_tasks()
        for task in tasks:
            if task.enabled:
                self._schedule_task(task)

        logger.info("scheduler started", active_tasks=len(tasks))

    def shutdown(self) -> None:
        """Shut down the scheduler gracefully."""
        if self._scheduler and self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            logger.info("scheduler shut down")

    @property
    def is_running(self) -> bool:
        return self._scheduler is not None and self._scheduler.running

    # ── Task management ──────────────────────────────────────────

    async def create_task(
        self,
        name: str,
        prompt: str,
        trigger_type: Optional[str] = None,
        trigger_args: Optional[dict] = None,
        enabled: bool = True,
        schedule: Optional[Schedule] = None,
        timezone: Optional[str] = None,
    ) -> ScheduledTask:
        """Create and schedule a new task.

        Give either a ``schedule`` or the raw trigger pair. Raises
        ``ScheduleError`` when neither describes a trigger that can run.
        """
        when = self._resolve_when(schedule, timezone, trigger_type, trigger_args)
        task = ScheduledTask(
            id=str(uuid.uuid4()),
            name=name,
            prompt=prompt,
            enabled=enabled,
            **when,
        )
        await self._store.create_task(task)

        if enabled and self._scheduler:
            self._schedule_task(task)

        logger.info("task created", task_id=task.id, name=name)
        return task

    async def update_task(self, task_id: str, **fields) -> Optional[ScheduledTask]:
        """Update task fields and reschedule if needed.

        Changing ``schedule`` (or only ``timezone``) rewrites the trigger pair
        to match; sending the raw trigger pair instead drops the schedule, so
        the two can never disagree. Raises ``ScheduleError`` for a "when" that
        cannot run.
        """
        current = await self._store.get_task(task_id)
        if not current:
            return None

        schedule = fields.pop("schedule", None)
        timezone = fields.pop("timezone", None)
        trigger_type = fields.pop("trigger_type", None)
        trigger_args = fields.pop("trigger_args", None)
        if isinstance(schedule, dict):
            schedule = Schedule(**schedule)

        if schedule is not None:
            fields.update(self._resolve_when(schedule, timezone or current.timezone, None, None))
        elif trigger_type is not None or trigger_args is not None:
            fields.update(self._resolve_when(
                None, None,
                trigger_type or current.trigger_type,
                trigger_args if trigger_args is not None else current.trigger_args,
            ))
        elif timezone is not None:
            if current.schedule is None:
                raise ScheduleError(
                    "This task uses raw trigger arguments; set its time zone there or give it a schedule."
                )
            fields.update(self._resolve_when(Schedule(**current.schedule), timezone, None, None))

        task = await self._store.update_task(task_id, **fields)
        if not task:
            return None

        # Remove existing job and reschedule
        if self._scheduler:
            try:
                self._scheduler.remove_job(task_id)
            except JobLookupError:
                pass  # not scheduled (disabled or never started)

            if task.enabled:
                self._schedule_task(task)

        return task

    async def delete_task(self, task_id: str) -> bool:
        """Delete a task and remove its scheduled job."""
        if self._scheduler:
            try:
                self._scheduler.remove_job(task_id)
            except JobLookupError:
                pass  # not scheduled (disabled or never started)

        return await self._store.delete_task(task_id)

    async def get_task(self, task_id: str) -> Optional[ScheduledTask]:
        return await self._store.get_task(task_id)

    async def list_tasks(self) -> list[ScheduledTask]:
        return await self._store.list_tasks()

    async def get_task_logs(
        self, task_id: str, limit: int = 20, offset: int = 0,
        status: Optional[str] = None,
    ) -> list[TaskExecution]:
        return await self._store.get_task_logs(task_id, limit, offset, status)

    # ── Internal scheduling ──────────────────────────────────────

    @staticmethod
    def _resolve_when(
        schedule: Optional[Schedule],
        timezone: Optional[str],
        trigger_type: Optional[str],
        trigger_args: Optional[dict],
    ) -> dict[str, Any]:
        """Validate a "when" and return the four columns that store it."""
        if schedule is not None:
            zone_name = timezone or local_timezone_name()
            to_trigger(schedule, resolve_timezone(zone_name))  # refuses a one-off in the past
            legacy_type, legacy_args = to_legacy_trigger(schedule, zone_name)
            return {
                "schedule": schedule.to_dict(),
                "timezone": zone_name,
                "trigger_type": legacy_type,
                "trigger_args": legacy_args,
            }
        if not trigger_type or trigger_args is None:
            raise ScheduleError("Give a schedule, or both trigger_type and trigger_args.")
        if build_legacy_trigger(trigger_type, trigger_args) is None:
            raise ScheduleError(f"Invalid {trigger_type} trigger arguments: {trigger_args!r}")
        zone = trigger_args.get("timezone")
        return {
            "schedule": None,
            "timezone": zone if isinstance(zone, str) else None,
            "trigger_type": trigger_type,
            "trigger_args": trigger_args,
        }

    @staticmethod
    def _timezone_of(task: ScheduledTask):
        try:
            return resolve_timezone(task.timezone)
        except ScheduleError:
            return resolve_timezone(None)

    def _trigger_for(self, task: ScheduledTask) -> Optional[BaseTrigger]:
        """The trigger a stored task runs from, or ``None`` if it has none left."""
        if task.schedule is None:
            return build_legacy_trigger(task.trigger_type, task.trigger_args)
        try:
            return to_trigger(Schedule(**task.schedule), self._timezone_of(task), allow_past=True)
        except (ValueError, ScheduleError):
            return None

    def _schedule_task(self, task: ScheduledTask) -> None:
        """Add a task to APScheduler."""
        if not self._scheduler:
            return

        trigger = self._trigger_for(task)
        if not trigger:
            logger.warning("invalid trigger config", task_id=task.id)
            return
        if next_fire_time(trigger, datetime.now(self._timezone_of(task))) is None:
            return  # a one-off whose moment has passed: nothing left to run

        self._scheduler.add_job(
            self._execute_task,
            trigger=trigger,
            id=task.id,
            args=[task.id, task.prompt],
            replace_existing=True,
            name=task.name,
            # A laptop sleeps: a run that came due while it was closed still
            # happens when it wakes, once, however many were missed.
            misfire_grace_time=MISFIRE_GRACE_SECONDS,
            coalesce=True,
        )

    def describe_task(self, task: ScheduledTask, lang: str = "en") -> dict[str, Any]:
        """What the UI shows about when a task runs.

        ``schedule`` is the stored one, or a best-effort reading of old trigger
        arguments (``None`` if they say more than a plain schedule can);
        ``human`` puts it in words; ``next_run`` is the next firing as an ISO
        string, or ``None`` when the task is disabled or has nothing left to run.
        """
        zone = self._timezone_of(task)
        schedule: Optional[Schedule]
        try:
            schedule = (
                Schedule(**task.schedule) if task.schedule is not None
                else from_trigger(task.trigger_type, task.trigger_args)
            )
        except ValueError:
            schedule = None

        upcoming: Optional[datetime] = None
        if task.enabled:
            job = self._scheduler.get_job(task.id) if self._scheduler else None
            if job is not None:
                upcoming = getattr(job, "next_run_time", None)
            else:
                trigger = self._trigger_for(task)
                if trigger is not None:
                    upcoming = next_fire_time(trigger, datetime.now(zone))

        return {
            "schedule": schedule.to_dict() if schedule else None,
            "human": describe(schedule, lang, zone),
            "next_run": upcoming.isoformat() if upcoming else None,
            "timezone": task.timezone,
        }

    async def run_now(self, task_id: str) -> str:
        """Start a task outside its schedule: "started", "running" or "missing"."""
        task = await self._store.get_task(task_id)
        if task is None:
            return "missing"
        if task_id in self._running_now:
            return "running"
        self._running_now.add(task_id)

        async def run() -> None:
            try:
                await self._execute_task(task.id, task.prompt)
            finally:
                self._running_now.discard(task_id)

        job = asyncio.get_running_loop().create_task(run())
        self._manual_jobs.add(job)
        job.add_done_callback(self._manual_jobs.discard)
        return "started"

    async def _execute_task(self, task_id: str, prompt: str) -> None:
        """Execute a scheduled task by running the agent with the prompt."""
        execution = TaskExecution(
            id=str(uuid.uuid4()),
            task_id=task_id,
            # With its UTC offset: the UI may run in another zone than the API
            # (a container on UTC, a browser in Madrid).
            started_at=datetime.now().astimezone(),
            status="running",
        )
        await self._store.save_execution(execution)
        await self._store.update_last_run(task_id, execution.started_at)

        start_time = time.monotonic()
        try:
            from agent import actions
            from agent.graph import run_agent_once

            # Runs with nobody watching: any action it tries waits in the UI's
            # pending list until the user confirms it.
            actions.current_session.set(None)
            actions.current_origin.set("automation")
            result = await run_agent_once(prompt)
            elapsed = round(time.monotonic() - start_time, 2)

            from agent.messages import last_ai_text

            response = last_ai_text(result.get("messages", []))

            await self._store.update_execution(
                execution.id,
                finished_at=datetime.now().astimezone(),
                duration_seconds=elapsed,
                status="success",
                result_summary=response[:2000] if response else None,
                result_text=response or None,
                tokens_used=result.get("total_tokens", 0),
            )
            logger.info("task executed", task_id=task_id, duration=elapsed)
            await self._announce(execution.id, task_id, "success", response or "")

        except Exception as exc:
            elapsed = round(time.monotonic() - start_time, 2)
            await self._store.update_execution(
                execution.id,
                finished_at=datetime.now().astimezone(),
                duration_seconds=elapsed,
                status="error",
                # Some exceptions (a bare TimeoutError) have no text at all.
                error=(str(exc) or type(exc).__name__)[:2000],
            )
            logger.error("task execution failed", task_id=task_id, error=str(exc) or type(exc).__name__)
            from scheduler.history import explain_failure

            await self._announce(execution.id, task_id, "error", explain_failure(str(exc) or type(exc).__name__))

    async def _announce(self, exec_id: str, task_id: str, status: str, text: str) -> None:
        """Tell the open interfaces a result reached the inbox. Never raises."""
        try:
            from api.events import publish

            task = await self._store.get_task(task_id)
            preview = " ".join(text.split())
            if len(preview) > 120:
                preview = preview[:119].rstrip() + "…"
            publish({
                "type": "inbox",
                "id": exec_id,
                "task_id": task_id,
                "task_name": task.name if task else "",
                "status": status,
                "preview": preview,
            })
        except Exception as exc:  # the run is stored; a missed event is not worth failing it
            logger.warning("inbox event not published", error=str(exc))
