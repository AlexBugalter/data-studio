import pytest

from studio.math_eval import boxed, grade


def test_nested_and_last_box():
    assert boxed(r"\boxed{1} then \boxed{\frac{3}{4}}") == r"\frac{3}{4}"
    assert grade("27", r"\boxed{ 27 }") == "match"
    assert grade("-3", r"\boxed{3}") == "different"


@pytest.mark.parametrize(
    "output", ["27", r"\boxed{}", r"\boxed{27", r"\boxed{1}\boxed{"]
)
def test_missing_or_partial_answer(output):
    assert grade("27", output) == "format"


def test_invalid_reference():
    with pytest.raises(ValueError):
        grade(None, "anything")
