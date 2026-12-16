from django.contrib.auth.models import User
from django.core.management.base import BaseCommand, CommandError

from studio.api import issue
from studio.models import Project


class Command(BaseCommand):
    help = "Локальный API-токен на один час. Не добавляйте токен в журналы."

    def add_arguments(self, parser):
        parser.add_argument("username")
        parser.add_argument("project", type=int)

    def handle(self, username, project, **options):
        p = Project.objects.get(pk=project)
        u = User.objects.get(username=username, is_active=True)
        if not (
            p.editors.filter(pk=u.pk).exists() or p.reviewers.filter(pk=u.pk).exists()
        ):
            raise CommandError("Нет доступа.")
        self.stdout.write(issue(u, p))
