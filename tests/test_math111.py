import pytest

from studio.math_verify import boxed, expression, verify


@pytest.mark.parametrize(
    "q,a,state",
    [
        ("2+2?", "4", "verified"),
        ("2+2?", "5", "conflict"),
        ("Solve 3*x + 1 = 10", r"\boxed{3}", "verified"),
        ("Solve x^2 = 4", r"\boxed{2}", "unknown"),
        ("Find the result", r"\[8+7=15\] \boxed{16}", "conflict"),
        ("Find the result", r"\[8+7=15\] \boxed{15}", "consistent"),
        ("Problem", r"\[8+7=16\] \boxed{16}", "conflict"),
        ("Unknown", "No solution", "unknown"),
        ("Test", r"<think>3+3=4</think>\[\frac{6}{2}=3\]\boxed{3}", "consistent"),
        ("Test", r"\boxed{1}\boxed{2}", "unknown"),
        ("Test", r"\boxed{3", "unknown"),
        ("Test", r"\[2+3=5\] Then add another 2. \boxed{7}", "unknown"),
    ],
)
def test_verify(q, a, state):
    assert verify(q, a)["state"] == state


def test_new_controls():
    from random import Random

    rng = Random(111)
    for _ in range(60):
        a, b, n = (rng.randint(1, 500) for _ in range(3))
        for error in (0, 1):
            expected = "conflict" if error else "verified"
            assert (
                verify(f"Solve {a}x + {b} = {a * n + b}", str(n + error))["state"]
                == expected
            )
            assert (
                verify(f"({a}+{b})*{n}", str((a + b) * n + error))["state"] == expected
            )
    assert verify("3+5", r"\[3+5=9\]\boxed{8}")["state"] == "conflict"


def test_parser():
    assert boxed(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert expression(r"\dfrac{1}{2}") == expression("0.5")
    assert expression(r"\sqrt{8}") == expression(r"2\sqrt{2}")
    for bad in [
        "__import__('os')",
        "1/0",
        "x.__class__",
        "9^99999",
        "1e999",
        "9^9^9",
        "[1]*99999",
        "1+True",
        "2%3",
    ]:
        with pytest.raises(ValueError):
            expression(bad)


def test_variants():
    assert (
        verify("Example", "\\(9-4=5\\).\n\n---\n\\[\\boxed{6}\\]")["state"]
        == "conflict"
    )
    for f, b in [(4, 1), (5, 2), (7, 6)]:
        for n in range(1, 50):
            q = f"For every {f} steps forward, she walks {b} steps back. The distance is {n} steps. How many steps?"
            x = t = 0
            while x < n:
                x += 1 if t % (f + b) < f else -1
                t += 1
            assert verify(q, str(t))["state"] == "consistent"
            assert verify(q, str(t + 1))["state"] == "conflict"
    assert (
        verify(
            "Free shipping over $75. How much more?", r"Subtotal = $65.00 \boxed{10}"
        )["state"]
        == "conflict"
    )
    assert (
        verify(
            "Free shipping for orders at least $75. How much more?",
            r"Subtotal = $65.00 \boxed{10}",
        )["state"]
        == "unknown"
    )


@pytest.mark.django_db
def test_math_ui(client, monkeypatch):
    from django.contrib.auth.models import User

    from studio import jobs, services
    from studio import math_center as center
    from studio.checks import encode
    from studio.models import MathCheck, Project
    from studio.preparation import pair

    p = Project.objects.create(name="Math")
    e, r = [User.objects.create_user(n) for n in ("math-editor", "math-reviewer")]
    p.editors.add(e)
    p.reviewers.add(r)
    batch, _ = services.ingest(
        p, e, "SFT", "Owner", "sft", encode(pair("8 - 3?", r"\boxed{7}")).encode()
    )
    monkeypatch.setattr(
        center.ai, "choices", lambda p: {k: dict(value=k) for k in ["a", "b"]}
    )
    calls = []

    def infer(model, system, data, schema, **kw):
        calls.append(data)
        return dict(answer="7")

    monkeypatch.setattr(center.ai, "infer", infer)
    client.force_login(e)
    resp = client.post(
        "/math/",
        dict(project=p.pk, op="manual", question="2+3?", answer="6"),
        follow=True,
    )
    assert "Независимый расчёт" in resp.content.decode()
    assert not MathCheck.objects.exists()
    form = dict(project=p.pk, op="queue", source=batch.source_id, models=["a", "b"])
    assert client.post("/math/", form).status_code == 302
    j = jobs.run_one()
    assert j.status == "done", j.result
    obj = MathCheck.objects.get()
    assert obj.report["state"] == "conflict" and obj.report["consensus"]
    assert calls == [dict(question="8 - 3?")] * 2
    assert "Расхождение" in client.get("/math/?state=conflict").content.decode()
    client.post("/math/", dict(project=p.pk, check=obj.pk, truth="error"))
    assert client.get("/math/").context["summary"]["precision"] == "100.0%"
    client.post("/math/", form)
    assert jobs.run_one().status == "done"
    assert client.get("/math/").context["summary"]["total"] == 1
    client.force_login(r)
    assert client.get("/math/").status_code == 403
    client.force_login(e)
    services.revoke(p, e, batch.source_id)
    assert client.get("/math/").context["summary"]["total"] == 0
