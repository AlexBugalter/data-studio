import time

from django.core.management.base import BaseCommand
from django.db import connection

from studio.local import ACTIVE, claim, cleanup, execute, heartbeat
from studio.models import LocalTask


class Command(BaseCommand):
    def add_arguments(self, parser):
        parser.add_argument("--once", action="store_true")

    def handle(self, **opts):
        with connection.cursor() as cursor:
            cursor.execute("SELECT pg_try_advisory_lock(81723510)")
            if not cursor.fetchone()[0]:
                return
            try:
                for task in LocalTask.objects.filter(status__in=ACTIVE):
                    cleanup(task)
                LocalTask.objects.filter(status__in=ACTIVE).update(
                    status="failed",
                    error="Сервис перезапущен. Повторите с последней точки.",
                )
                while True:
                    heartbeat()
                    task = claim()
                    if task:
                        execute(task)
                    if opts["once"]:
                        return
                    if not task:
                        time.sleep(1)
            finally:
                cursor.execute("SELECT pg_advisory_unlock(81723510)")
