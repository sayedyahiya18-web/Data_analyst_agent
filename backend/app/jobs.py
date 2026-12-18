"""Background job execution.

Jobs are registered by name. When REDIS_URL is configured, jobs are dispatched to Celery
workers (`celery -A app.jobs.celery_app worker`); otherwise they run in an in-process
thread pool. Either way, progress and results are persisted on the `jobs` table so the UI
can poll a single endpoint.
"""
import logging
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Callable

from .config import get_settings
from .db import SessionLocal
from .models import Job
from .utils import jsonable

log = logging.getLogger("jobs")
settings = get_settings()

REGISTRY: dict[str, Callable] = {}
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="job")

celery_app = None
if settings.redis_url:
    try:
        from celery import Celery

        celery_app = Celery("adip", broker=settings.redis_url, backend=settings.redis_url)

        @celery_app.task(name="adip.run_job")
        def _celery_run(job_id: str):
            execute(job_id)
    except ImportError:  # pragma: no cover
        log.warning("Celery not installed; falling back to in-process jobs")


def register(name: str):
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco


class Progress:
    def __init__(self, job_id: str):
        self.job_id = job_id

    def __call__(self, fraction: float, message: str = ""):
        with SessionLocal() as db:
            job = db.get(Job, self.job_id)
            if job:
                job.progress = max(0.0, min(1.0, fraction))
                if message:
                    job.message = message
                db.commit()


def execute(job_id: str):
    # Make sure job handlers are registered in worker processes too.
    from .services import job_handlers  # noqa: F401

    with SessionLocal() as db:
        job = db.get(Job, job_id)
        if not job:
            return
        job.status, job.message = "running", "Started"
        db.commit()
        kind, params, owner_id = job.kind, dict(job.params), job.owner_id
    try:
        result = REGISTRY[kind](params=params, owner_id=owner_id, progress=Progress(job_id))
        with SessionLocal() as db:
            job = db.get(Job, job_id)
            job.status, job.progress, job.message = "succeeded", 1.0, "Completed"
            job.result = jsonable(result or {})
            job.finished_at = datetime.now(timezone.utc)
            db.commit()
    except Exception as exc:  # noqa: BLE001 - surface all failures to the user
        log.exception("Job %s failed", job_id)
        with SessionLocal() as db:
            job = db.get(Job, job_id)
            job.status, job.message = "failed", str(exc)[:500]
            job.error = traceback.format_exc()[-4000:]
            job.finished_at = datetime.now(timezone.utc)
            db.commit()


def submit(kind: str, owner_id: int, params: dict) -> Job:
    if kind not in REGISTRY:
        from .services import job_handlers  # noqa: F401
    if kind not in REGISTRY:
        raise ValueError(f"Unknown job kind: {kind}")
    with SessionLocal() as db:
        job = Job(id=uuid.uuid4().hex, owner_id=owner_id, kind=kind, params=jsonable(params))
        db.add(job)
        db.commit()
        db.refresh(job)
    if celery_app is not None:
        celery_app.send_task("adip.run_job", args=[job.id])
    else:
        _pool.submit(execute, job.id)
    return job
