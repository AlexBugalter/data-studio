from django.db import transaction
from django.utils import timezone

from . import semantic
from .formats import MAX_BYTES
from .models import Job
from .quality import examine, report
from .services import Problem, access, current, event, ingest


@transaction.atomic
def enqueue(project, user, kind, args=None, raw=b""):
    access(project, user)
    if kind not in ("import", "quality", "semantic") or len(raw) > MAX_BYTES:
        raise Problem("Неверное задание или размер файла больше 64 МиБ.")
    job = Job.objects.create(
        project=project, author=user, kind=kind, args=args or {}, raw=raw
    )
    event(project, user, "enqueue", job)
    return job


def execute(job):
    access(job.project, job.author)
    if job.kind == "semantic":
        return semantic.scan(job.project)
    if job.kind == "import":
        batch, created = ingest(job.project, job.author, raw=bytes(job.raw), **job.args)
        return dict(
            batch=batch.pk,
            created=created,
            rows=batch.item_set.count(),
            summary=batch.summary,
        )
    rows = list(current(job.project))
    semantic.connect(job.project, rows)
    for row in rows:
        examine(row)
    return report(rows)


@transaction.atomic
def run_one():
    # Keep the job lock and all effects in one transaction. A dead worker releases both.
    job = (
        Job.objects.select_for_update(skip_locked=True)
        .filter(status="queued")
        .order_by("pk")
        .first()
    )
    if not job:
        return None
    job.attempts += 1
    try:
        with transaction.atomic():
            job.result = execute(job)
            job.status = "done"
    except Problem as err:
        job.result = {"error": str(err)}
        job.status = "failed"
    except Exception as err:
        job.result = {"error": type(err).__name__}
        if job.attempts >= 3:
            job.status = "failed"
    if job.status != "queued":
        job.finished = timezone.now()
        job.raw = b""
        event(job.project, job.author, "job_" + job.status, job)
    job.save()
    return job
