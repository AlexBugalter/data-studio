import pytest

from math_controls import cases
from studio.math_verify import verify


def test_pairs():
    for k, q, good, bad in cases(68193):
        a, b = verify(q, good), verify(q, bad)
        assert a["state"] in ("verified", "consistent"), (k, q, a)
        assert b["state"] == "conflict", (k, q, b)
        if b["draft"]:
            assert verify(q, b["draft"])["state"] in ("verified", "consistent"), (
                k,
                q,
                b,
            )


@pytest.mark.parametrize(
    "q,answer,state",
    [
        ("Solve 2x-5>7", "(6,inf)", "verified"),
        ("Solve x^2>9", r"(-\infty,-3)\cup(3,\infty)", "verified"),
        ("Solve system: 2x+3y=7; x-y=1", "(2,1)", "verified"),
        ("Solve system: 2x+3y=7; 4x+6y=14", "(2,1)", "unknown"),
        ("Solve x^2+1=0", r"\emptyset", "verified"),
        ("Convert 1 km to m", "1 kg", "conflict"),
        ("Convert 3 m^2 to cm^2", "30000 cm²", "verified"),
        ("Convert 3 m^2 to cm^2", "30000 cm", "conflict"),
        ("Convert 3 m to kg", "3 kg", "unknown"),
        ("Convert 1 h to min", "60 min", "verified"),
        ("Convert 1 l to ml", "1000 ml", "verified"),
        ("Find the greatest common divisor of 84 and 60", "12", "verified"),
        ("Find the least common multiple of 84 and 60", "420", "verified"),
        ("How many ways to choose 2 from 6?", "15", "verified"),
        ("Area of a circle with radius 7 m", r"\boxed{49\pi\text{ m}^2}", "verified"),
        (
            "Volume of a cone with radius 3 cm and height 5 cm",
            r"15*pi cm^3",
            "verified",
        ),
        (
            "A bag contains 3 red and 7 green balls. Probability of drawing a green ball?",
            r"70\%",
            "verified",
        ),
        (
            "A bag contains 3 red and 7 green balls. Probability of drawing a green ball?",
            r"30\%",
            "conflict",
        ),
        ("Check", r"\(2 \text{ m}=200 \text{ cm}\) \boxed{200}", "consistent"),
        ("Check", r"\(2 \text{ m}=2 \text{ cm}\) \boxed{2}", "conflict"),
        ("Check", "3+3=9\n7+1=8\n" + r"\boxed{8}", "conflict"),
        ("Check", r"\(2+2=4\) Then subtract two. \boxed{2}", "unknown"),
        ("Solve 1/x=0", "0", "unknown"),
        ('Evaluate __import__("os")', "5", "unknown"),
        ("Solve " + "x" * 800 + "=1", "1", "unknown"),
        ("What is the probability of a random event?", r"\boxed{0.5}", "unknown"),
        ("Check", r"\(1/3\approx0.33\)\boxed{0.33}", "unknown"),
        ("Solve x^2=4", r"\boxed{\{-2,2\}}", "verified"),
        ("Solve x^2=4", r"\boxed{\{2\}}", "conflict"),
        ("Переведите 5 км в м", "5000 м", "verified"),
        ("Найдите площадь круга радиуса 4 см", "16*pi см²", "verified"),
        ("Решите систему: x+y=9, x-y=3", "(6,3)", "verified"),
        ("Решите неравенство 3x-6>0", "(2,inf)", "verified"),
        ("Решите 2x+4=10", "3", "verified"),
    ],
)
def test_domains(q, answer, state):
    assert verify(q, answer)["state"] == state


def test_story_edits():
    for q, a in [
        ("Free shipping over $80. How much more?", r"Subtotal = $61.00. \boxed{19}"),
        (
            "Three steps forward, two steps backward. The distance is 23 steps. How many steps?",
            r"\boxed{115}",
        ),
    ]:
        before = verify(q, a)
        assert before["state"] == "conflict"
        assert before["draft"]
        assert verify(q, before["draft"])["state"] == "consistent"


@pytest.mark.django_db
def test_revise(client, monkeypatch):
    from django.contrib.auth.models import User

    from studio import jobs, math_center, services
    from studio.checks import encode
    from studio.models import MathCheck, Project
    from studio.preparation import pair

    p = Project.objects.create(name="Lab")
    u = User.objects.create_user("math")
    p.editors.add(u)
    batch, _ = services.ingest(
        p, u, "demo", "team", "sft", encode(pair("4+5?", r"\boxed{12}")).encode()
    )
    monkeypatch.setattr(math_center.ai, "choices", lambda p: {})
    client.force_login(u)
    client.post("/math/", dict(project=p.pk, op="queue", source=batch.source_id))
    assert jobs.run_one().status == "done"
    obj = MathCheck.objects.get()
    assert client.get("/math/?state=draft").context["page"].paginator.count == 1
    data = client.get("/math/?download=json").json()
    assert (
        data["summary"]["total"] == 1 and data["rows"][0]["report"]["version"] == "11.2"
    )
    assert data["rows"][0]["report"]["draft"] == r"\boxed{9}"
    form = dict(project=p.pk, op="revise", check=obj.pk, answer=obj.report["draft"])
    client.post("/math/", form)
    assert services.current(p).get().number == 1
    form["confirm"] = "on"
    client.post("/math/", {**form, "answer": "10"})
    assert services.current(p).get().number == 1
    client.post("/math/", form)
    rev = services.current(p).get()
    assert rev.number == 2 and not hasattr(rev, "decision")
    assert client.post("/math/", form).status_code == 404
    assert obj.revision.data[-1]["content"] == r"\boxed{12}"


@pytest.mark.parametrize(
    "q,good,bad",
    [
        ("A rectangle measures 5 cm by 8 cm. Find its perimeter.", "26 cm", "40 cm"),
        ("A cube has 3 mm edges. Find its surface area.", "54 mm²", "27 mm³"),
        ("Solve (x-8)^2=0", "8", "-8"),
        (
            "Найдите площадь треугольника с основанием 12 см и высотой 3 см",
            "18 см²",
            "36 см²",
        ),
        ("Find the solution set for 7x ≥ 14", "[2,inf)", "(2,inf)"),
        (
            "A right triangle has legs a and b and hypotenuse c. Find the largest possible value of "
            + r"\[\frac{3a+4b}{c}.\]",
            "5",
            "7",
        ),
        (
            "Let x,y be real numbers such that -1<x,y<1. Find the minimum value of "
            + r"\[\frac{3}{(1-x)(1-y)}+\frac{3}{(1+x)(1+y)}.\]",
            "6",
            "3",
        ),
    ],
)
def test_new_variants(q, good, bad):
    assert verify(q, good)["state"] == "verified"
    assert verify(q, bad)["state"] == "conflict"
