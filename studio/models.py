from django.contrib.auth.models import User
from django.db import models as m


class Project(m.Model):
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
