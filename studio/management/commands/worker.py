import time

from django.core.management.base import BaseCommand
from django.db import OperationalError, close_old_connections

from studio.jobs import run_one


class Command(BaseCommand):
    help = "Обрабатывает импорт и отчёты из очереди PostgreSQL."

    def add_arguments(self, parser):
        parser.add_argument("--once", action="store_true")

    def handle(self, **options):
        while True:
            close_old_connections()
            try:
                job = run_one()
            except OperationalError:
                if options["once"]:
                    raise
                time.sleep(3)
                continue
            if options["once"]:
                return
            if not job or job.status == "queued":
                time.sleep(1)
