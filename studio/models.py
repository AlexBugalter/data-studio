from django.contrib.auth.models import User
from django.db import models as m


class Project(m.Model):
    model_preferences = m.JSONField(default=dict)
    name = m.CharField(max_length=100, unique=True)
    editors = m.ManyToManyField(User, related_name="editing")
    reviewers = m.ManyToManyField(User, related_name="reviewing")


class Source(m.Model):
    project = m.ForeignKey(Project, m.PROTECT)
    name = m.CharField(max_length=100)
    owner = m.CharField(max_length=100)
    purpose = m.CharField(
        max_length=12, choices=[("sft", "Обучение"), ("eval", "Только оценка")]
    )
    revoked = m.BooleanField(default=False)

    class Meta:
        unique_together = [("project", "name")]


class Batch(m.Model):
    source = m.ForeignKey(Source, m.PROTECT)
    digest = m.CharField(max_length=64)
    author = m.ForeignKey(User, m.PROTECT)
    created = m.DateTimeField(auto_now_add=True)
    original = m.BinaryField()
    summary = m.JSONField(default=dict)

    class Meta:
        unique_together = [("source", "digest")]


class Item(m.Model):
    batch = m.ForeignKey(Batch, m.PROTECT)
    line = m.PositiveIntegerField()
    origin = m.JSONField(default=dict)
    issue = m.CharField(max_length=20, blank=True)
    related = m.ForeignKey("self", m.PROTECT, null=True)
    version = m.PositiveIntegerField(default=1)

    class Meta:
        unique_together = [("batch", "line")]


class Revision(m.Model):
    item = m.ForeignKey(Item, m.PROTECT, related_name="revisions")
    number = m.PositiveIntegerField()
    data = m.JSONField()
    body_hash = m.CharField(max_length=64, blank=True, db_index=True)
    author = m.ForeignKey(User, m.PROTECT)
    created = m.DateTimeField(auto_now_add=True)
    tags = m.JSONField(default=list)
    domain = m.CharField(max_length=60, blank=True)
    language = m.CharField(max_length=8, blank=True)
    ratings = m.JSONField(default=dict)
    masked = m.PositiveIntegerField(default=0)

    class Meta:
        unique_together = [("item", "number")]


class Decision(m.Model):
    revision = m.OneToOneField(Revision, m.PROTECT, related_name="decision")
    reviewer = m.ForeignKey(User, m.PROTECT)
    accepted = m.BooleanField()
    critical = m.BooleanField(default=False)
    created = m.DateTimeField(auto_now_add=True)


class Release(m.Model):
    project = m.ForeignKey(Project, m.PROTECT)
    author = m.ForeignKey(User, m.PROTECT)
    created = m.DateTimeField(auto_now_add=True)
    digest = m.CharField(max_length=64)
    payload = m.BinaryField()
    manifest = m.JSONField()
    sources = m.ManyToManyField(Source)


class Event(m.Model):
    project = m.ForeignKey(Project, m.PROTECT)
    actor = m.ForeignKey(User, m.PROTECT)
    action = m.CharField(max_length=32)
    target = m.PositiveIntegerField()
    created = m.DateTimeField(auto_now_add=True)


class Comment(m.Model):
    revision = m.ForeignKey(Revision, m.PROTECT, related_name="comments")
    author = m.ForeignKey(User, m.PROTECT)
    body = m.TextField()
    created = m.DateTimeField(auto_now_add=True)


class Job(m.Model):
    project = m.ForeignKey(Project, m.PROTECT)
    author = m.ForeignKey(User, m.PROTECT)
    created = m.DateTimeField(auto_now_add=True)
    status = m.CharField(max_length=12, default="queued")
    kind = m.CharField(max_length=12)
    args = m.JSONField(default=dict)
    raw = m.BinaryField(default=bytes)
    attempts = m.PositiveSmallIntegerField(default=0)
    result = m.JSONField(default=dict)
    finished = m.DateTimeField(null=True)


class Build(m.Model):
    """One frozen candidate. Released bytes never change, even on revocation."""

    project = m.ForeignKey(Project, m.PROTECT)
    number = m.PositiveIntegerField()
    parent = m.ForeignKey("self", m.PROTECT, null=True)
    author = m.ForeignKey(User, m.PROTECT)
    created = m.DateTimeField(auto_now_add=True)
    changelog = m.TextField()
    plan = m.JSONField()
    state = m.CharField(max_length=16, default="draft")
    released = m.DateTimeField(null=True)
    publisher = m.ForeignKey(User, m.PROTECT, null=True, related_name="published")
    manifest = m.JSONField(default=dict)
    training = m.BinaryField(default=bytes)
    holdout = m.BinaryField(default=bytes)
    sources = m.ManyToManyField(Source)

    class Meta:
        unique_together = [("project", "number")]


class Assignment(m.Model):
    project = m.ForeignKey(Project, m.PROTECT)
    key = m.CharField(max_length=64)
    split = m.CharField(max_length=12)

    class Meta:
        unique_together = [("project", "key")]


class Embedding(m.Model):
    revision = m.OneToOneField(Revision, m.CASCADE, primary_key=True)
    model = m.CharField(max_length=64)
    vector = m.BinaryField()


class SemanticPair(m.Model):
    project = m.ForeignKey(Project, m.CASCADE)
    left = m.ForeignKey(Revision, m.CASCADE, related_name="nearest")
    right = m.ForeignKey(Revision, m.CASCADE, related_name="neighbors")
    score = m.FloatField()
    dismissed = m.BooleanField(default=False)

    class Meta:
        unique_together = [("left", "right")]


class ApiCall(m.Model):
    project = m.ForeignKey(Project, m.CASCADE)
    user = m.ForeignKey(User, m.CASCADE)
    key = m.CharField(max_length=120)
    digest = m.CharField(max_length=64)
    status = m.PositiveSmallIntegerField()
    response = m.JSONField()

    class Meta:
        unique_together = [("project", "user", "key")]


class TrainingRun(m.Model):
    project = m.ForeignKey(Project, m.CASCADE)
    author = m.ForeignKey(User, m.PROTECT)
    created = m.DateTimeField(auto_now_add=True)
    name = m.CharField(max_length=100)
    digest = m.CharField(max_length=64)
    report = m.JSONField()

    class Meta:
        constraints = [
            m.UniqueConstraint(
                fields=["project", "digest"], name="unique_training_report"
            )
        ]


class Adapter(m.Model):
    run = m.OneToOneField(TrainingRun, m.CASCADE)
    archive = m.BinaryField()
    checksum = m.CharField(max_length=64)
    created = m.DateTimeField(auto_now_add=True)
    archived = m.BooleanField(default=False)


class LocalTask(m.Model):
    project = m.ForeignKey(Project, m.CASCADE)
    author = m.ForeignKey(User, m.PROTECT)
    build = m.ForeignKey(Build, m.PROTECT, null=True)
    source = m.ForeignKey("self", m.PROTECT, null=True)
    run = m.ForeignKey(TrainingRun, m.PROTECT, null=True)
    config = m.JSONField(default=dict)
    progress = m.JSONField(default=dict)
    status = m.CharField(max_length=16, default="queued", db_index=True)
    error = m.TextField(blank=True)
    created = m.DateTimeField(auto_now_add=True)
    updated = m.DateTimeField(auto_now=True)


class TrainingProfile(m.Model):
    project = m.ForeignKey(Project, m.CASCADE)
    author = m.ForeignKey(User, m.PROTECT)
    name = m.CharField(max_length=90)
    config = m.JSONField()

    class Meta:
        constraints = [
            m.UniqueConstraint(
                fields=["project", "author", "name"], name="training_profile_name"
            )
        ]


class ChatThread(m.Model):
    project = m.ForeignKey(Project, m.CASCADE)
    author = m.ForeignKey(User, m.PROTECT)
    title = m.CharField(max_length=100)
    system = m.TextField(blank=True)
    turns = m.JSONField(default=list)
    version = m.PositiveIntegerField(default=1)
    archived = m.BooleanField(default=False)
    updated = m.DateTimeField(auto_now=True)


class HostedModel(m.Model):
    server = m.CharField(max_length=16)
    instance = m.CharField(max_length=512)
    task = m.ForeignKey(LocalTask, m.PROTECT)

    class Meta:
        constraints = [
            m.UniqueConstraint(fields=["server", "instance"], name="hosted_instance")
        ]


class MathCheck(m.Model):
    job = m.OneToOneField(Job, m.PROTECT)
    revision = m.ForeignKey(Revision, m.PROTECT)
    report = m.JSONField(default=dict)
    truth = m.CharField(max_length=10, blank=True)
    reviewer = m.ForeignKey(User, m.PROTECT, null=True)


class PrepTemplate(m.Model):
    project = m.ForeignKey(Project, m.PROTECT)
    author = m.ForeignKey(User, m.PROTECT)
    name = m.CharField(max_length=60)
    body = m.TextField()

    class Meta:
        unique_together = [("project", "author", "name")]


class Proposal(m.Model):
    job = m.OneToOneField(Job, m.PROTECT)
    original = m.ForeignKey(Revision, m.PROTECT, null=True, related_name="suggestions")
    output = m.OneToOneField(Revision, m.PROTECT, null=True, related_name="preparation")
    payload = m.JSONField(default=dict)
    status = m.CharField(max_length=12, default="waiting")
    dpo = m.BooleanField(default=False)
    decided_by = m.ForeignKey(User, m.PROTECT, null=True)
    decided = m.DateTimeField(null=True)


class HubOperation(m.Model):
    project = m.ForeignKey(Project, m.PROTECT)
    author = m.ForeignKey(User, m.PROTECT)
    kind = m.CharField(max_length=16)
    repo = m.CharField(max_length=128)
    state = m.CharField(max_length=32, default="pending")
    revision = m.CharField(max_length=64, blank=True)
    remote = m.CharField(max_length=128, blank=True)
    request_id = m.CharField(max_length=64, unique=True)
    details = m.JSONField(default=dict)
    created = m.DateTimeField(auto_now_add=True)
    updated = m.DateTimeField(auto_now=True)


class PythonVerdict(m.Model):
    run = m.ForeignKey(Job, m.PROTECT, related_name="verdicts")
    author = m.ForeignKey(User, m.PROTECT)
    task = m.PositiveIntegerField()
    position = m.PositiveIntegerField()
    decision = m.CharField(max_length=12)
    comment = m.CharField(max_length=500)
    created = m.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [m.Index(fields=["run", "task", "position"])]
