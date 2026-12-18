"""Independent arithmetic oracle for paired controls. No studio imports."""

import random
from fractions import Fraction
from math import comb, gcd


def cases(seed):
    rng = random.Random(seed)
    for _ in range(6):
        a, b, c = rng.sample(range(2, 25), 3)
        yield "system", f"Solve for x: x+y={a + b}, x-y={a - b}", str(a), str(b)
        yield (
            "inequality",
            f"Solve {a}x+{b} <= {a * c + b}",
            f"(-inf,{c}]",
            f"(-inf,{c})",
        )
        yield (
            "roots",
            f"Find all real roots of x^2-{a + b}x+{a * b}=0",
            f"{{{b},{a}}}",
            f"{{{a},{c}}}",
        )
        yield (
            "area",
            f"Area of a triangle with base {a} cm and height {b} cm",
            f"{Fraction(a * b, 2)} cm^2",
            f"{a * b} cm^2",
        )
        yield (
            "volume",
            f"Volume of a cylinder with radius {a} m and height {c} m",
            f"{a * a * c}*pi m^3",
            f"{a * c}*pi m^3",
        )
        yield "units", f"Convert {a} km to m", f"{1000 * a} m", f"{1000 * a} cm"
        yield (
            "probability",
            f"A bag has {a} red and {b} blue balls. Probability of drawing a red ball?",
            str(Fraction(a, a + b)),
            str(Fraction(b, a + b)),
        )
        yield (
            "combinations",
            f"How many ways to choose {a} from {a + b}?",
            str(comb(a + b, a)),
            str(comb(a + b, a) + 1),
        )
        yield (
            "gcd",
            f"Find the greatest common divisor of {a * c} and {b * c}.",
            str(gcd(a, b) * c),
            str(gcd(a, b) * c + 1),
        )
        yield (
            "steps",
            "Check the solution",
            rf"\({a}+{b}={a + b}\) \({a + b}+{c}={a + b + c}\) \boxed{{{a + b + c}}}",
            rf"\({a}+{b}={a + b + 1}\) \({a + b}+{c}={a + b + c}\) \boxed{{{a + b + c}}}",
        )
