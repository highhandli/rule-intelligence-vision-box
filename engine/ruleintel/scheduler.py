"""Cooperative throughput scheduler with explicit admission and backpressure.

This is not pretend parallelism: jobs execute cooperatively in priority/cost
order.  Its discipline is that admission, deferral, rejection and completion
are all visible in the ledger; overload never becomes silent loss.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import time
from typing import Any, Callable


@dataclass
class ScheduledJob:
    job_id: str
    kind: str
    payload: Any
    handler: Callable[[Any], Any]
    priority: int
    cost: int
    enqueued_at: float = field(default_factory=time.time)
    status: str = "pending"
    started_at: float | None = None
    completed_at: float | None = None
    result: Any = None
    rejection_reason: str = ""
    failure: str = ""


@dataclass(frozen=True)
class CycleReport:
    cycle: int
    completed_job_ids: tuple[str, ...]
    used_cost: int
    remaining_pending: int


class SchedulerError(RuntimeError):
    pass


class ThroughputScheduler:
    def __init__(self, max_queue: int = 100, cost_budget_per_cycle: int = 10) -> None:
        if max_queue <= 0 or cost_budget_per_cycle <= 0:
            raise SchedulerError("max_queue and cost budget must be positive")
        self.max_queue = max_queue
        self.cost_budget_per_cycle = cost_budget_per_cycle
        self.jobs: dict[str, ScheduledJob] = {}
        self._ids = itertools.count(1)
        self.cycle_reports: list[CycleReport] = []
        self.rejected: list[ScheduledJob] = []

    def pending_jobs(self) -> list[ScheduledJob]:
        return [job for job in self.jobs.values() if job.status == "pending"]

    def submit(self, kind: str, payload: Any, handler: Callable[[Any], Any], priority: int, cost: int) -> ScheduledJob:
        if cost <= 0:
            raise SchedulerError("job cost must be positive")
        job = ScheduledJob(f"job-{next(self._ids)}", kind, payload, handler, priority, cost)
        if cost > self.cost_budget_per_cycle:
            job.status = "rejected"
            job.rejection_reason = f"cost {cost} exceeds cycle budget {self.cost_budget_per_cycle}; explicit refusal"
            self.jobs[job.job_id] = job
            self.rejected.append(job)
            return job
        if len(self.pending_jobs()) >= self.max_queue:
            pending = self.pending_jobs()
            lowest = min(pending, key=lambda item: (item.priority, -item.cost, item.enqueued_at)) if pending else None
            if lowest is not None and priority > lowest.priority:
                lowest.status = "rejected"
                lowest.rejection_reason = f"backpressure: preempted by higher-priority {kind}; displacement is explicit"
                self.rejected.append(lowest)
            else:
                job.status = "rejected"
                job.rejection_reason = "backpressure: scheduler queue full; input was not silently dropped"
                self.jobs[job.job_id] = job
                self.rejected.append(job)
                return job
        self.jobs[job.job_id] = job
        return job

    def run_cycle(self) -> CycleReport:
        budget = self.cost_budget_per_cycle
        completed: list[str] = []
        ordered = sorted(
            self.pending_jobs(),
            key=lambda job: (-job.priority, job.cost, job.enqueued_at, job.job_id),
        )
        for job in ordered:
            if job.status != "pending" or job.cost > budget:
                continue
            budget -= job.cost
            job.status = "running"
            job.started_at = time.time()
            try:
                job.result = job.handler(job.payload)
                job.status = "completed"
            except Exception as exc:  # ledgered failure, not silent loss
                job.failure = f"{type(exc).__name__}: {exc}"
                job.result = None
                job.status = "failed"
            job.completed_at = time.time()
            completed.append(job.job_id)
        report = CycleReport(
            cycle=len(self.cycle_reports) + 1,
            completed_job_ids=tuple(completed),
            used_cost=self.cost_budget_per_cycle - budget,
            remaining_pending=len(self.pending_jobs()),
        )
        self.cycle_reports.append(report)
        return report

    def run_until_idle(self, max_cycles: int = 100) -> list[CycleReport]:
        reports: list[CycleReport] = []
        for _ in range(max_cycles):
            if not self.pending_jobs():
                break
            report = self.run_cycle()
            reports.append(report)
            if not report.completed_job_ids:
                break
        return reports

    def metrics(self) -> dict[str, Any]:
        jobs = list(self.jobs.values())
        completed = [job for job in jobs if job.status == "completed"]
        failed = [job for job in jobs if job.status == "failed"]
        waits = [job.started_at - job.enqueued_at for job in completed + failed if job.started_at is not None]
        return {
            "submitted": len(jobs),
            "accepted": sum(1 for job in jobs if job.status in {"pending", "running", "completed", "failed"}),
            "completed": len(completed),
            "failed": len(failed),
            "failures": [job.failure for job in failed],
            "pending": len(self.pending_jobs()),
            "rejected": len(self.rejected),
            "rejection_reasons": [job.rejection_reason for job in self.rejected],
            "cycles": len(self.cycle_reports),
            "cost_completed": sum(job.cost for job in completed),
            "max_queue": self.max_queue,
            "cost_budget_per_cycle": self.cost_budget_per_cycle,
            "mean_wait_seconds": sum(waits) / len(waits) if waits else 0.0,
            "throughput_jobs_per_cycle": len(completed) / len(self.cycle_reports) if self.cycle_reports else 0.0,
            "throughput_cost_per_cycle": sum(job.cost for job in completed) / len(self.cycle_reports) if self.cycle_reports else 0.0,
        }
