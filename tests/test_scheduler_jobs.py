"""Scheduled tasks can be created, survive a restart, and be removed."""

from __future__ import annotations

import pytest

from scheduler.manager import SchedulerManager


@pytest.mark.asyncio
async def test_create_task_schedules_a_job_and_survives_restart():
    manager = SchedulerManager()
    await manager.start()
    try:
        task = await manager.create_task(
            name="digest", prompt="summarise", trigger_type="interval",
            trigger_args={"minutes": 30},
        )
        assert manager._scheduler.get_job(task.id) is not None
    finally:
        manager.shutdown()

    # A fresh process reloads the task from the metadata table.
    restarted = SchedulerManager()
    await restarted.start()
    try:
        assert restarted._scheduler.get_job(task.id) is not None
        assert await restarted.delete_task(task.id)
        assert restarted._scheduler.get_job(task.id) is None
    finally:
        restarted.shutdown()
