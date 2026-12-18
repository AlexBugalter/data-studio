import pytest
from django.contrib.auth.models import User

from studio import experiments, jobs
from studio.models import Project


@pytest.mark.django_db
@pytest.mark.parametrize("server", ["lmstudio", "unsloth"])
def test_lab(server, client, monkeypatch):
    project = Project.objects.create(name="Lab")
    editor = User.objects.create_user("editor")
    reviewer = User.objects.create_user("reviewer")
    project.editors.add(editor)
    project.reviewers.add(reviewer)
    monkeypatch.setattr(experiments, "models", lambda server: ["tiny"])

    def fake(messages, model, **kwargs):
        assert kwargs["port"] == experiments.SERVERS[server][1]
        return dict(answer="Dog." if len(messages) > 2 else "dog", tokens=4, ms=12)

    monkeypatch.setattr(experiments.experiment, "ask", fake)
    client.force_login(editor)
    url = f"/api/v1/projects/{project.pk}/"
    response = client.post(
        url + "experiments/",
        dict(server=server, model="tiny"),
        HTTP_IDEMPOTENCY_KEY="first",
    )
    assert response.status_code == 202
    job = jobs.run_one()
    assert job.status == "done"
    page = f"/?tab=experiments&id={job.pk}"
    result = url + f"experiments/{job.pk}/results/"
    assert "metrics" in client.get(result).json()
    assert client.post(page, dict(op="vote", position=0, choice="A")).status_code == 403
    client.force_login(reviewer)
    assert client.get(url + f"jobs/{job.pk}/").json()["result"] == {}
    assert "metrics" not in client.get(result).json()
    assert "key" not in client.get(result).json()["pair"]
    assert client.get(page).content.count(b'name="choice"') == 4
    latest = "/?tab=experiments"
    assert f'action="?tab=experiments&id={job.pk}"'.encode() in client.get(latest).content
    experiments.launch(project, editor, server, "tiny")
    newer = jobs.run_one()
    client.post(latest, dict(op="vote", position=0, choice="A"))
    for pos in range(20):
        args = dict(op="vote", position=pos, choice="tie")
        assert client.post(page, args).status_code == 302
        if pos == 0:
            client.post(page, args)
            assert client.get(result).json()["reviewed"] == 1
    assert client.get(result).json()["human"]["tie"] == 20
    newer.refresh_from_db()
    assert newer.result["votes"] == []
    assert client.get(page).status_code == 200
