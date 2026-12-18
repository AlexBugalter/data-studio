"""Create an isolated MBPP project from the pinned train/validation/test snapshot."""

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from studio import python_lab as lab
from studio import services
from studio.checks import encode
from studio.models import Project
from studio.preparation import pair


def download():
    import hashlib
    import json

    from studio import hf_data as hf

    if (
        not lab.MBPP.exists()
        or hashlib.sha256(lab.MBPP.read_bytes()).hexdigest() != lab.DIGEST
    ):
        raise CommandError("Установите исходный train.jsonl этапа 12.2.")
    meta = hf.inspect_dataset("google-research-datasets/mbpp")
    if meta["revision"] != "4bb6404fdc6cacfda99d4ac4205087b89d32030c":
        raise CommandError("Ревизия MBPP изменилась.")
    rows = [
        dict(x, split="train")
        for x in map(json.loads, lab.MBPP.read_bytes().splitlines())
    ]
    for split in ("validation", "test"):
        _, items = hf.page(dict(meta, split=split, config="full"), 0, 100)
        for item in items:
            if len(rows) == 500:
                break
            if item["text"] not in {x["text"] for x in rows}:
                rows.append(dict(item, split=split))
    raw = b"".join((json.dumps(x, ensure_ascii=False) + "\n").encode() for x in rows)
    if hashlib.sha256(raw).hexdigest() != lab.EXTENDED_SHA:
        raise CommandError("Изменилось содержимое MBPP.")
    with lab.EXTENDED.open("xb") as f:
        f.write(raw)


class Command(BaseCommand):
    def add_arguments(self, parser):
        parser.add_argument("--source", type=int, required=True)
        parser.add_argument("--editor", required=True)
        parser.add_argument("--download", action="store_true")

    @transaction.atomic
    def handle(self, *args, **kw):
        source = Project.objects.get(pk=kw["source"])
        editor = source.editors.get(username=kw["editor"])
        if kw["download"] and not lab.EXTENDED.exists():
            download()
        bank = list(lab.catalog().values())
        if len(bank) != 500:
            raise CommandError("Проверьте снимок mbpp500.jsonl.")
        name = "Python MBPP 500"
        p, created = Project.objects.get_or_create(name=name)
        if not created:
            raise CommandError("Проект уже существует. Данные не изменены.")
        p.editors.set(source.editors.all())
        p.reviewers.set(source.reviewers.all())
        for split, n in [("train", 374), ("validation", 90), ("test", 36)]:
            rows = [s for s in bank if s["split"] == split]
            if len(rows) != n:
                raise CommandError("Неверное разбиение.")
            raw = "".join(
                encode(pair(s["text"], s["code"])) + "\n" for s in rows
            ).encode()
            batch, _ = services.ingest(
                p,
                editor,
                "MBPP · full/" + split + " · 4bb6404fdc6c",
                "Google Research · CC BY 4.0",
                "sft" if split == "train" else "eval",
                raw,
            )
            self.stdout.write(f"{split} {batch.pk} {batch.item_set.count()}")
        current = list(lab.rows(p))
        index = {x["text"]: x for x in bank}
        if (
            len(current) != 500
            or len({lab.match(r, index)["task_id"] for r in current}) != 500
        ):
            raise CommandError("Потеряно соответствие задач.")
        self.stdout.write(f"Project {p.pk}")
