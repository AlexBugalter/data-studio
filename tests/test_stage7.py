import hashlib
import io
import json
import zipfile

import pytest
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile

from studio import experiments
from studio.colab import kit, pack, selection
from studio.controls import parameters
from studio.formats import Problem
from studio.models import Adapter, Project
from studio.training import normalize


def sample():
    header = json.dumps(
        {"lora_A.weight": {"shape": [1], "dtype": "F32", "data_offsets": [0, 4]}}
    ).encode()
    weights = len(header).to_bytes(8, "little") + header + b"abcd"
    history = [
        dict(epoch=i, accuracy=0.5, val_loss=v, train_loss=4 - i)
        for i, v in enumerate([2, 1, 1.1, 1.2])
    ]
    report = dict(
        config=dict(epochs=8, model="tiny", patience=2, min_delta=0.01),
        history=history,
        completed_epochs=3,
        before=2,
        after=1.2,
        stopped_early=True,
        best_epoch=1,
        adapter_sha256=hashlib.sha256(weights).hexdigest(),
    )
    return report, weights


def test_selection():
    data, _ = sample()
    assert selection(data["history"], 2, 0.01) == (1, True)
    assert selection(data["history"], 0, 0.01) == (1, False)
    assert normalize(data)["best_epoch"] == 1
    data["best_epoch"] = 3
    with pytest.raises(ValueError):
        normalize(data)
    history = [{"val_loss": x, "epoch": i} for i, x in enumerate([1, 0.99, 0.98, 0.98])]
    assert selection(history, 2, 0.05) == (2, True)
    assert selection(history, 2, 0.015) == (2, False)


def test_kit():
    q = dict(
        epochs="20",
        max_length="2048",
        lr="0.0002",
        accumulation="4",
        patience="2",
        min_delta=".01",
        checkpoint_every="5",
    )
    raw = pack(
        {name + ".jsonl": b'{"messages":[]}' for name in ("train", "validation")}
    )
    archive = kit(raw, 2, parameters(q))
    notebook = json.loads(zipfile.ZipFile(io.BytesIO(archive)).read("train.ipynb"))
    ns = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, "notebook", "exec")
            if source.startswith(("config = ", "def ")):
                exec(source, ns)
    assert ns["config"]["epochs"] == 20 and ns["config"]["checkpoint_every"] == 5
    assert ns["selection"](sample()[0]["history"], 2, 0.01) == (1, True)
    for key, value in (
        ("epochs", 0),
        ("lr", "NaN"),
        ("checkpoint_every", 0),
        ("patience", -1),
    ):
        with pytest.raises(Problem):
            parameters({**q, key: value})


@pytest.mark.django_db
def test_registry(client, monkeypatch):
    project = Project.objects.create(name="test")
    user = User.objects.create_user("editor")
    project.editors.add(user)
    client.force_login(user)
    build = project.build_set.create(number=1, author=user, plan={}, state="released")
    assert (
        f"/versions/{build.pk}/colab/".encode() in client.get("/training-lab/").content
    )
    data, weights = sample()

    def upload(blob):
        z = pack(
            {
                "adapter_model.safetensors": blob,
                "report.json": json.dumps(data).encode(),
                "adapter_config.json": b'{"peft_type":"LORA"}',
                "unwanted": b"ignore",
            }
        )
        return client.post(
            "/training-lab/",
            dict(
                project=project.pk,
                register="on",
                report=SimpleUploadedFile("data.zip", z),
            ),
            follow=True,
        )

    upload(weights + b"1")
    assert not Adapter.objects.exists()
    assert "Лучший адаптер" in upload(weights).content.decode()
    upload(weights)
    obj = Adapter.objects.get()
    url = f"/training-lab/adapters/{obj.run_id}/"
    archive = zipfile.ZipFile(io.BytesIO(client.get(url).content))
    assert "unwanted" not in archive.namelist()
    assert archive.read("adapter_model.safetensors") == weights
    client.post(url, {"state": "archive"})
    assert client.get(url).status_code == 409
    client.post(url, {"state": "restore"})
    assert client.get(url).status_code == 200
    monkeypatch.setattr(experiments, "models", lambda server: ["alpha", "beta"])
    monkeypatch.setattr(
        experiments.experiment,
        "ask",
        lambda prompt, model, **kw: dict(answer=model + "-response"),
    )
    html = client.post(
        "/training-lab/compare/",
        dict(
            project=project.pk,
            prompt="demo",
            server1="lmstudio",
            server2="unsloth",
            model1="alpha",
            model2="beta",
        ),
    ).content
    assert b"alpha-response" in html and b"beta-response" in html
    reviewer = User.objects.create_user("reviewer")
    project.reviewers.add(reviewer)
    client.force_login(reviewer)
    assert client.get(url).status_code == 403
    other = User.objects.create_user("other")
    Project.objects.create(name="other").editors.add(other)
    client.force_login(other)
    assert client.get(url).status_code == 404
