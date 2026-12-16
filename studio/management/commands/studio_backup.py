"""Encrypted logical snapshot of the local studio, excluding browser sessions."""

import io
import os
from datetime import datetime, timezone
from pathlib import Path

from cryptography.fernet import Fernet
from django.conf import settings
from django.core.management import call_command
from django.core.management.base import BaseCommand
from django.db import transaction


def keyfile():
    return Path(os.getenv("DS_BACKUP_KEY", settings.PRIVATE / "backup.key"))


def snapshot():
    output = io.StringIO()
    with transaction.atomic():
        # Project writers and release operations use the same lock.
        from studio.models import Job, Project

        list(Project.objects.select_for_update().order_by("pk"))
        if Job.objects.filter(status="queued").exists():
            from django.core.management.base import CommandError

            raise CommandError("Дождитесь завершения фоновых заданий.")
        call_command("dumpdata", "auth.user", "studio", stdout=output, verbosity=0)
    return output.getvalue().encode()


class Command(BaseCommand):
    help = "Создать зашифрованный снимок студии и локальных пользователей."

    def handle(self, **options):
        key = keyfile()
        if not key.exists():
            with key.open("xb") as f:
                f.write(Fernet.generate_key())
        dest = settings.PRIVATE / "backups"
        dest.mkdir(exist_ok=True)
        name = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        payload = Fernet(key.read_bytes()).encrypt(snapshot())
        path = dest / f"{name}.ds"
        with path.open("xb") as f:
            f.write(payload)
        self.stdout.write(str(path))
