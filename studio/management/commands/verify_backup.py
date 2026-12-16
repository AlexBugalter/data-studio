"""Restore only into a fresh, isolated local database. Never target the live DB."""

import copy
import uuid
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken
from django.core import serializers
from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError
from django.core.management.color import no_style
from django.db import connection, connections, transaction
from psycopg import sql

from studio.builds import verify
from studio.models import Assignment, Build, Decision, Item, Revision, Source

from .studio_backup import keyfile


def restore(raw, alias):
    db = connections[alias]
    models = set()
    with transaction.atomic(using=alias):
        with db.constraint_checks_disabled():
            for obj in serializers.deserialize("json", raw, using=alias):
                obj.save(using=alias)
                models.add(type(obj.object))
        db.check_constraints()
        with db.cursor() as cursor:
            for statement in db.ops.sequence_reset_sql(no_style(), models):
                cursor.execute(statement)
        # Overlay revocations that postdate the snapshot before checking artifacts.
        revoked = list(Source.objects.filter(revoked=True).values_list("pk", flat=True))
        Source.objects.using(alias).filter(pk__in=revoked).update(revoked=True)
        withdrawn = set(
            Build.objects.filter(state="revoked").values_list("pk", flat=True)
        )
        rejected = set(
            Decision.objects.filter(accepted=False).values_list(
                "revision_id", flat=True
            )
        )
        checked = blocked = 0
        for build in Build.objects.using(alias).filter(state="released"):
            if (
                build.pk in withdrawn
                or build.sources.using(alias).filter(revoked=True).exists()
                or any(e["revision"] in rejected for e in build.manifest["rows"])
            ):
                build.state = "revoked"
                build.save(using=alias, update_fields=["state"])
                blocked += 1
                continue
            for kind in ("training", "holdout"):
                verify(build, kind)
            checked += 1
        return dict(
            rows=Item.objects.using(alias).count(),
            revisions=Revision.objects.using(alias).count(),
            pins=Assignment.objects.using(alias).count(),
            checked=checked,
            blocked=blocked,
        )


class Command(BaseCommand):
    help = "Проверка снимка в новой временной базе с применением актуальных отзывов."

    def add_arguments(self, parser):
        parser.add_argument("snapshot")

    def handle(self, snapshot, **options):
        try:
            raw = Fernet(keyfile().read_bytes()).decrypt(Path(snapshot).read_bytes())
        except InvalidToken as exc:
            raise CommandError("Повреждённая копия или неверный ключ.") from exc
        name = "ds_verify_" + uuid.uuid4().hex
        alias = "isolated_restore"
        if alias in connections.databases:
            raise CommandError("Псевдоним занят.")
        with connection.cursor() as cur:
            cur.execute(
                sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(
                    sql.Identifier(name)
                )
            )
        try:
            connections.databases[alias] = dict(
                copy.deepcopy(connection.settings_dict), NAME=name
            )
            call_command("migrate", database=alias, verbosity=0, interactive=False)
            result = restore(raw, alias)
            self.stdout.write(str(result))
        finally:
            connections[alias].close()
            del connections[alias]
            del connections.databases[alias]
            with connection.cursor() as cur:
                cur.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
