import json
import secrets

from django.conf import settings
from django.contrib.auth.models import User
from django.core.management.base import BaseCommand
from django.db import transaction

from studio.models import Project
from studio.services import ingest


@transaction.atomic
def seed():
    project, _ = Project.objects.get_or_create(name="Контрольная партия")
    path = settings.PRIVATE / "accounts.json"
    if not path.exists():
        path.write_text(
            json.dumps(
                {name: secrets.token_urlsafe(14) for name in ["editor", "reviewer"]},
                indent=2,
            )
        )
    for name, password in json.loads(path.read_text()).items():
        user, new = User.objects.get_or_create(username=name)
        if new:
            user.set_password(password)
            user.save()
        if name == "editor":
            project.editors.add(user)
            editor = user
        else:
            project.reviewers.add(user)
    if not project.source_set.exists():
        for key, title in [
            ("main", "Основной корпус"),
            ("evaluation", "Оценка"),
            ("revoke", "Отзыв"),
        ]:
            ingest(
                project,
                editor,
                title,
                "Data Studio",
                "eval" if key == "evaluation" else "sft",
                (settings.BASE_DIR / "samples" / f"{key}.jsonl").read_bytes(),
            )
    return project


class Command(BaseCommand):
    def handle(self, **options):
        project = seed()
        self.stdout.write(f"{project.name} • private/accounts.json")
