"""Exact, bounded rules. Question solvers never receive an answer."""

import math
import re

import sympy as sp

from .math_verify import X, boxed, expression, value, visible

UNITS = {
    "mm": ("length", 1),
    "cm": ("length", 10),
    "m": ("length", 1000),
    "km": ("length", 1000000),
    "mg": ("mass", 1),
    "g": ("mass", 1000),
    "kg": ("mass", 1000000),
    "s": ("time", 1),
    "min": ("time", 60),
    "h": ("time", 3600),
    "ml": ("capacity", 1),
    "l": ("capacity", 1000),
}
U = r"(?:mm|cm|km|mg|kg|ml|min|m|g|s|h|l)(?:\^?[23])?"
N = r"(\d{1,7}(?:\.\d{1,6})?)"


def dimension(unit):
    unit = unit.lower().replace("^", "")
    base = unit.rstrip("23")
    family, scale = UNITS[base]
    power = int(unit[-1]) if base != unit else 1
    if power != 1 and family != "length":
        raise ValueError
    return (family, power), sp.Integer(scale) ** power


RU_UNITS = {
    "мм": "mm",
    "см": "cm",
    "м": "m",
    "км": "km",
    "мг": "mg",
    "г": "g",
    "кг": "kg",
    "с": "s",
    "мин": "min",
    "ч": "h",
    "мл": "ml",
    "л": "l",
}


def language(t):
    for src, dst in [
        ("площадь круга радиуса", "area of a circle with radius"),
        ("площадь круга с радиусом", "area of a circle with radius"),
        ("объём цилиндра с радиусом", "volume of a cylinder with radius"),
        ("объем цилиндра с радиусом", "volume of a cylinder with radius"),
        ("площадь треугольника с основанием", "area of a triangle with base"),
        (" и высотой ", " and height "),
        ("площадь прямоугольника с длиной", "area of a rectangle with length"),
        (" и шириной ", " and width "),
        ("длина окружности радиуса", "circumference of a circle with radius"),
        ("объём шара радиуса", "volume of a sphere with radius"),
        ("наибольший общий делитель", "greatest common divisor of"),
        ("наименьшее общее кратное", "least common multiple of"),
    ]:
        t = t.replace(src, dst)
    t = re.sub(
        r"(?<![a-zа-яё])(" + "|".join(RU_UNITS) + r")(?![a-zа-яё])",
        lambda m: RU_UNITS[m[0]],
        t,
    )
    t = re.sub(
        r"^(?:найдите|найти|вычислите|чему равна|чему равен) (?=area|volume|circumference|greatest|least)",
        "",
        t,
    )
    t = re.sub(r"(\d+) и (\d+)$", r"\1 and \2", t)
    return t


def plain(t):
    for a, b in [
        (r"\left", ""),
        (r"\right", ""),
        (r"\,", ""),
        (r"\;", ""),
        (r"\infty", "inf"),
        ("∞", "inf"),
        ("²", "^2"),
        ("³", "^3"),
        ("≤", "<="),
        ("≥", ">="),
        (r"\leq", "<="),
        (r"\geq", ">="),
        (r"\le", "<="),
        (r"\ge", ">="),
        ("−", "-"),
    ]:
        t = t.replace(a, b)
    return t.strip().strip("$").strip()


def read_answer(raw, kind="", unit=""):
    if not raw or len(raw) > 280:
        return None
    t = language(plain(raw))
    if kind == "interval":
        if t in (r"\emptyset", "∅", "{}"):
            return sp.EmptySet
        if t in ("R", r"\mathbb{R}"):
            return sp.S.Reals
        intervals = re.split(r"\\cup|∪", t)
        if 1 < len(intervals) <= 3:
            results = [read_answer(part.strip(), "interval") for part in intervals]
            if None in results:
                return None
            return sp.Union(*results)
        t = re.sub(r"^x\s*(?:\\in|∈)\s*", "", t)
        if len(t) < 5 or t[0] not in "([" or t[-1] not in ")]" or t.count(",") != 1:
            return None
        a, b = t[1:-1].split(",")
        lo = -sp.oo if a.strip() == "-inf" else value(a)
        hi = sp.oo if b.strip() in ("inf", "+inf") else value(b)
        if (
            lo is None
            or hi is None
            or (lo == -sp.oo and t[0] == "[")
            or (hi == sp.oo and t[-1] == "]")
        ):
            return None
        return sp.Interval(lo, hi, t[0] == "(", t[-1] == ")")
    if kind in ("set", "point"):
        t = t.replace(r"\{", "{").replace(r"\}", "}")
        if kind == "point" and not (t.startswith("(") and t.endswith(")")):
            return None
        if kind == "set" and t in (r"\emptyset", "∅", "{}"):
            return sp.EmptySet
        if kind == "set" and t.startswith("{") != t.endswith("}"):
            return None
        if kind == "set" and not t.startswith("{") and "," not in t:
            return None
        if t.startswith(("{", "(")) and t.endswith(("}", ")")):
            t = t[1:-1]
        parts = [value(re.sub(r"^\s*[xy]\s*=\s*", "", part)) for part in t.split(",")]
        if None in parts or len(parts) > 4:
            return None
        if kind == "point":
            return sp.Tuple(*parts) if len(parts) == 2 else None
        return sp.FiniteSet(*parts)
    if unit:
        t = (
            re.sub(r"\\(?:mathrm|text)\{([^{}]+)\}", r" \1", t)
            .replace("^{2}", "^2")
            .replace("^{3}", "^3")
        )
        m = re.fullmatch(r"(.+?)\s*(" + U + r")", t.lower())
        if m:
            v = value(m[1])
            if v is None:
                return None
            src, factor = dimension(m[2])
            dst, scale = dimension(unit)
            if src != dst:
                return "incompatible"
            return v * factor / scale
        if "\\text" in t or "\\mathrm" in t:
            return None
    return value(re.sub(r"^[xyz]\s*=\s*", "", t))


def linear(s):
    # Separate coefficients, no calls to sympify on data.
    if not re.fullmatch(r"[+\-\dxy=* ]{3,90}", s):
        raise ValueError
    left, right = s.replace(" ", "").split("=")

    def side(t):
        terms = re.findall(r"[+-]?[^+-]+", t)
        if "".join(terms) != t:
            raise ValueError
        out = [0, 0, 0]
        for term in terms:
            m = re.fullmatch(r"([+-]?)(?:(\d{1,8})\*?)?([xy]?)", term)
            if not m or term.endswith("*") or not (m[2] or m[3]):
                raise ValueError
            out[{"x": 0, "y": 1, "": 2}[m[3]]] += (-1 if m[1] == "-" else 1) * int(
                m[2] or 1
            )
        return out

    return [a - b for a, b in zip(side(left), side(right), strict=True)]


def algebra(t):
    eq = re.findall(
        r"(?<![\w^*/])([+-]?(?:\d{1,6}\*?)?[xy]\s*[+-]\s*(?:\d{1,6}\*?)?[xy]\s*=\s*-?\d{1,8})(?![\d.*/])",
        t,
    )
    if len(eq) == 2:
        target = re.search(r"(?:solve for|value of|find|найти)\s+([xy])\b", t)
        if len(re.findall(r"=", t)) != 2:
            return
        if not target and not re.search(r"(?:system|систем|solve)", t):
            return
        a, b, c = linear(eq[0])
        d, e, f = linear(eq[1])
        det = a * e - b * d
        if not det:
            return
        x, y = sp.Rational(b * f - c * e, det), sp.Rational(c * d - a * f, det)
        return (
            ("system", x if target[1] == "x" else y, "")
            if target
            else ("point", sp.Tuple(x, y), "")
        )
    t = re.sub(
        r"^(?:solve(?: for x)?|find all real roots of|find the solution set for|решите(?: неравенство)?)[: ]+",
        "",
        t,
    )
    m = re.fullmatch(r"([x\d+*/^(). -]{1,60})(<=|>=|<|>|=)([x\d+*/^(). -]{1,60})", t)
    if not m or "x" not in t or t.count("^") + t.count("**") > 2:
        return
    poly = sp.Poly(expression(m[1], True) - expression(m[3], True), X)
    if poly.degree() not in (1, 2) or not poly.domain.is_Exact:
        return
    if m[2] == "=":
        if poly.degree() != 2:
            return
        if poly.discriminant() == 0:
            return "root", -poly.nth(1) / (2 * poly.nth(2)), ""
        return "set", sp.solveset(poly.as_expr(), X, domain=sp.S.Reals), ""
    ans = sp.solve_poly_inequality(poly, m[2])
    return "interval", sp.Union(*ans), ""


def geometry(t):
    rectangle = re.fullmatch(
        r"(?:a |the )?rectangle measures "
        + N
        + r"\s*(cm|mm|m|km)? by "
        + N
        + r"\s*(cm|mm|m|km)?\. (?:what is|compute|find) its (area|perimeter)",
        t,
    )
    if rectangle and rectangle[2] == rectangle[4]:
        a, b = sp.Rational(rectangle[1]), sp.Rational(rectangle[3])
        unit = rectangle[2] or ""
        if rectangle[5] == "area":
            return "geometry", a * b, unit + "^2" if unit else ""
        return "geometry", 2 * (a + b), unit
    cube = re.fullmatch(
        r"(?:a |the )?cube has "
        + N
        + r"\s*(mm|cm|m|km)? edges\. (?:compute|find|what is) its (volume|surface area)",
        t,
    )
    if cube:
        x = sp.Rational(cube[1])
        power = 3 if cube[3] == "volume" else 2
        return (
            "geometry",
            (x**3 if power == 3 else 6 * x**2),
            cube[2] + "^" + str(power) if cube[2] else "",
        )

    for pattern, fn, power in [
        (r"area of a triangle with base ", lambda x, y: x * y / 2, 2),
        (r"area of a rectangle with (?:length|width) ", lambda x, y: x * y, 2),
        (r"volume of a cylinder with radius ", lambda x, y: sp.pi * x * x * y, 3),
        (r"volume of a cone with radius ", lambda x, y: sp.pi * x * x * y / 3, 3),
    ]:
        m = re.fullmatch(
            pattern
            + N
            + r"\s*(cm|mm|m|km)? and (?:height|length|width) "
            + N
            + r"\s*(cm|mm|m|km)?",
            t,
        )
        if m and m[2] == m[4]:
            return (
                "geometry",
                fn(sp.Rational(m[1]), sp.Rational(m[3])),
                (m[2] + "^" + str(power)) if m[2] else "",
            )
    m = re.fullmatch(
        r"(area|circumference|volume) of a (circle|sphere) with radius "
        + N
        + r"\s*(cm|mm|m|km)?",
        t,
    )
    if m:
        r = sp.Rational(m[3])
        v, k = {
            ("area", "circle"): (sp.pi * r * r, 2),
            ("circumference", "circle"): (2 * sp.pi * r, 1),
            ("volume", "sphere"): (4 * sp.pi * r**3 / 3, 3),
            ("area", "sphere"): (4 * sp.pi * r * r, 2),
        }[(m[1], m[2])]
        return "geometry", v, (m[4] + ("^" + str(k) if k > 1 else "")) if m[4] else ""
    m = re.search(r"circumference of .*?circle is (\d{1,6}) cm\b", t)
    if m and "area of the circle" in t:
        return "geometry", sp.Integer(m[1]) ** 2 / (4 * sp.pi), "cm^2"
    if "area of the parallelogram" in t:
        pts = [
            (int(a), int(b))
            for a, b in re.findall(r"\((-?\d{1,5}),\s*(-?\d{1,5})\)", t)
        ]
        if len(set(pts)) == len(pts) == 4:
            x, y = pts[0]
            for u, v in pts[1:]:
                (a, b), (c, d) = [z for z in pts[1:] if z != (u, v)]
                if (a + c, b + d) == (x + u, y + v):
                    area = abs((a - x) * (d - y) - (c - x) * (b - y))
                    if area:
                        return "geometry", sp.Integer(area), ""
    m = re.search(r"hypotenuse has length (\d{1,4})\b", t)
    if m and "integer" in t and "shorter leg" in t:
        h = int(m[1])
        legs = [
            x
            for x in range(1, h)
            if 2 * x * x <= h * h and math.isqrt(h * h - x * x) ** 2 == h * h - x * x
        ]
        if len(legs) == 1:
            return "geometry", sp.Integer(legs[0]), ""
    if "focus of the parabola" in t:
        m = re.search(r"y\s*=\s*([x0-9 ^+*-]+)", t)
        if m and len(m[1]) < 64:
            p = sp.Poly(expression(m[1], True), X)
            if p.degree() == 2:
                a, b = p.nth(2), p.nth(1)
                x = -b / (2 * a)
                return "point", sp.Tuple(x, p.eval(x) + 1 / (4 * a)), ""


def independent(question):
    t = (
        plain(question.split("Solve the problem.")[0])
        .lower()
        .rstrip(" ?.")
        .replace("$", "")
        .strip()
    )
    if len(t) > 800:
        return
    t = language(t)
    m = re.fullmatch(
        r"(?:convert|переведи(?:те)?)\s+"
        + N
        + r"\s*("
        + U
        + r")\s+(?:to|in|в)\s+("
        + U
        + ")",
        t,
    )
    if m:
        a, s = dimension(m[2])
        b, k = dimension(m[3])
        if a == b:
            return "conversion", sp.Rational(m[1]) * s / k, m[3]
        return
    m = re.fullmatch(
        r"(?:a bag has|a bag contains) (\d{1,6}) (\w+) (?:balls )?and (\d{1,6}) (\w+) balls\. (?:what is the )?probability of drawing (?:a |an )?(\w+)(?: ball)?",
        t,
    )
    if m and m[2] != m[4] and m[5] in (m[2], m[4]) and int(m[1]) + int(m[3]):
        return (
            "probability",
            sp.Rational(m[1] if m[2] == m[5] else m[3], int(m[1]) + int(m[3])),
            "",
        )
    m = re.fullmatch(
        r"how many ways (?:are there )?to choose (\d{1,3}) from (\d{1,3})", t
    )
    if m and int(m[1]) <= int(m[2]) <= 100:
        return "combinations", sp.Integer(math.comb(int(m[2]), int(m[1]))), ""
    if "coins" in t and "at most one" in t and "tails" in t:
        m = re.search(r"is (\\(?:d|t)?frac\{\d+\}\{\d+\})", t)
        if m:
            matches = [
                n for n in range(1, 51) if sp.Rational(n + 1, 2**n) == value(m[1])
            ]
            if len(matches) == 1:
                return "probability", sp.Integer(matches[0]), ""
    m = re.search(
        r"(greatest common (?:divisor|factor)|least common multiple) of (\d{1,9}) and (\d{1,9})$",
        t,
    )
    if m:
        return (
            "number",
            sp.Integer(
                (math.lcm if m[1].startswith("least") else math.gcd)(
                    int(m[2]), int(m[3])
                )
            ),
            "",
        )
    m = re.search(r"largest multiple of ([1-9]\d{0,6}) less than (\d{1,7})$", t)
    if m:
        return "number", sp.Integer((int(m[2]) - 1) // int(m[1]) * int(m[1])), ""
    m = re.search(r"how many distinct prime factors does ([1-9]\d{0,7}) have$", t)
    if m:
        return "number", sp.Integer(len(sp.factorint(int(m[1])))), ""
    m = re.search(
        r"positive multiple of ([1-9]\d{0,4}) and x\^2\s*>\s*(\d{1,7}),? but x\s*<\s*(\d{1,5})",
        t,
    )
    if m:
        step, bound, stop = map(int, m.groups())
        start = (math.isqrt(bound) // step + 1) * step
        if start < stop <= start + step:
            return "number", sp.Integer(start), ""
    m = re.search(r"parallel to ([-+0-9xy =]+)", t)
    if m and "slope" in t:
        a, b, _ = linear(m[1])
        if b:
            return "slope", sp.Rational(-a, b), ""
    m = re.search(
        r"(-?\d{1,4})\s*<\s*n\s*<\s*(\d{1,4}).*?\\tan n\^\\circ\s*=\s*\\tan (\d{1,5})\^\\circ",
        t,
    )
    if m:
        lo, hi, angle = map(int, m.groups())
        n = lo + 1 + (angle - lo - 1) % 180
        if n < hi <= n + 180:
            return "angle", sp.Integer(n), ""
    if "terms in the expansion" in t and "odd integers" in t and "are odd" in t:
        m = re.search(r"\(m\+n\)\^(\d{1,2})\b", t)
        if m:
            return "combinations", sp.Integer(2 ** int(m[1]).bit_count()), ""
    return geometry(t) or algebra(t) or families(t)


def checked_value(t):
    t = t.strip(" ,.;\n")
    t = t.replace(r"\displaystyle", "")
    t = re.sub(r"\\text\{[a-zA-Z /()+.-]{1,52}\}(?:\^2)?", "", t)
    t = t.strip().rstrip("/")
    if t.startswith("|") and t.endswith("|"):
        n = value(t[1:-1])
        return abs(n) if n is not None else None
    t = re.sub(r"(\d+(?:\.\d+)?)\\%", r"(\1/100)", t)
    return value(t)


def measurement(text):
    text = language(plain(text.strip().rstrip(".")).lower())
    text = re.sub(r"\\(?:text|mathrm)\{([^{}]+)\}", r" \1", text)
    m = re.fullmatch(r"(.{1,140}?)\s*(" + U + r")", text.strip())
    if not m:
        return
    amount = value(m[1])
    if amount is None:
        return
    try:
        family, factor = dimension(m[2])
        return amount, family, factor, m[2]
    except ValueError:
        return


def blocks(prefix):
    for m in re.finditer(
        r"\\\((.*?)\\\)|\\\[(.*?)\\\]|(?<!\\)\$([^$\n]+)\$|^([ \t0-9()+./*^=-]{3,280})$",
        prefix,
        re.S | re.M,
    ):
        yield next(g for g in m.groups() if g is not None), m.end()


def trace(text):
    out = []
    prefix = text.split(r"\boxed")[0]
    for block, end in blocks(prefix):
        if len(block) > 1800:
            continue
        block = re.sub(r"\\(?:begin|end)\{aligned\}|&", "", block)
        block = re.sub(r"\\\\\s*(?==)", "", block)
        for line in block.split(r"\\"):
            if (
                "=" not in line
                or len(line) > 620
                or any(
                    k in line
                    for k in (
                        "≈",
                        "\\approx",
                        "\\equiv",
                        "\\neq",
                        "\\pmod",
                        "\\mod",
                        "\\le",
                        "\\ge",
                    )
                )
            ):
                continue
            parts = line.split("=")
            if len(parts) > 10:
                continue
            prev = checked_value(parts[0])
            for left, right in zip(parts[:-1], parts[1:], strict=True):
                v = checked_value(right)
                left_measure, right_measure = measurement(left), measurement(right)
                if left_measure and right_measure:
                    same = left_measure[1] == right_measure[1]
                    converted = (
                        left_measure[0] * left_measure[2] / right_measure[2]
                        if same
                        else None
                    )
                    out.append(
                        dict(
                            equation=(left + " = " + right).strip(),
                            ok=same and converted == right_measure[0],
                            result=str(converted)
                            if same
                            else "Несовместимые размерности",
                            end=end,
                            unit=right_measure[3],
                        )
                    )
                elif prev is not None and v is not None:
                    out.append(
                        dict(
                            equation=(left + " = " + right).strip(),
                            ok=prev == v,
                            result=str(prev),
                            end=end,
                        )
                    )
                prev = v
                if len(out) >= 40:
                    return out
    return out


def explain(q, a, report):
    raw = boxed(a) if r"\boxed" in a else a
    steps = trace(a)
    report["steps"] = steps
    if raw and not report.get("final"):
        n = comparable(raw)
        if n is not None:
            report["final"] = str(n)
    if not raw:
        if any(not step["ok"] for step in steps):
            report.update(
                state="conflict", note="Есть неверное промежуточное равенство."
            )
        return
    try:
        rule = independent(q)
        if rule:
            kind, expected, unit = rule
            actual = read_answer(raw, kind, unit)
            report.update(
                method=kind,
                unit=unit,
                proof=str(expected) + (" " + unit if unit else ""),
            )
            if actual is not None:
                report.update(
                    state="verified" if actual == expected else "conflict",
                    final=str(actual),
                    note="Сверено по условию."
                    if actual != "incompatible"
                    else "Единицы имеют разные размерности.",
                )
            else:
                report.update(
                    state="unknown", note="Условие решено, формат ответа не распознан."
                )
        elif (
            steps
            and steps[-1].get("unit")
            and not a.split(r"\boxed")[0][steps[-1]["end"] :].strip(" .\n\\[")
            and report["method"] == "trace"
        ):
            step = steps[-1]
            n = read_answer(raw, "conversion", step["unit"])
            if n is not None and value(step["result"]) is not None:
                report.update(
                    state="consistent"
                    if n == value(step["result"]) and step["ok"]
                    else "conflict",
                    method="trace",
                    proof=step["result"] + " " + step["unit"],
                    final=str(n),
                    note="Сравнение после приведения к общим единицам.",
                )
        elif report["state"] == "unknown" and "\\boxed" in a:
            left = a.split(r"\boxed")[0].rstrip().removesuffix("\\[").strip()
            n = checked_value(raw)
            last = None
            if left.endswith("="):
                last = checked_value(
                    left[:-1].rsplit("\\[", 1)[-1].rsplit("\\(", 1)[-1].strip()
                )
            elif steps:
                trail = left[steps[-1]["end"] :].strip().strip(".,;:")
                if not trail or re.fullmatch(
                    r"(?:oz|seats|people)?[. \n]*(?:Thus|Hence|Therefore|So|Since)\b[^0-9=+?]{0,140}|(?:seats|people|oz)",
                    trail,
                    re.I,
                ):
                    last = value(steps[-1]["result"])
            if last is not None and n is not None:
                report.update(
                    state="consistent" if last == n else "conflict",
                    method="trace",
                    proof=str(last),
                    final=str(n),
                    note="Сопоставление с последним числовым шагом. Проверьте применимость шага.",
                )
    except (
        ValueError,
        TypeError,
        ArithmeticError,
        KeyError,
        sp.PolynomialError,
        NotImplementedError,
    ):
        report["limitation"] = "Правило не применимо."
    bad = [s for s in steps if not s["ok"]]
    if bad:
        report.update(
            state="conflict",
            note="Есть расхождение в промежуточном равенстве. Проверьте округление и единицы.",
        )
    if report["state"] == "conflict" and report["proof"] and not bad:
        candidate = report["proof"]
        if report["method"] == "interval" and rule:
            candidate = sp.latex(rule[1]).replace(r"\left", "").replace(r"\right", "")
        if report["method"] == "set" and rule and rule[1] is sp.EmptySet:
            candidate = r"\emptyset"
        report["suggestion"] = candidate


def families(t):
    # Bounded families with explicit premises. No selection by ID or by expected answer.
    compact = re.sub(r"\s+", "", t)
    m = re.fullmatch(
        r"the quantity (.{1,170}) can be expressed as \\sqrt\{n\}, where n is an integer\. find n",
        t,
    )
    if m:
        terms = re.split(r"\s+([+-])\s+", m[1])
        x = expression(terms[0])
        for sign, term in zip(terms[1::2], terms[2::2], strict=True):
            x += expression(term) * (1 if sign == "+" else -1)
        n = sp.expand(x**2)
        if n.is_Integer and x >= 0:
            return "radicals", n, ""
    m = re.fullmatch(
        r"ifx\(x\+y\)=(-?\d{1,8})andy\(x\+y\)=(-?\d{1,8}),whatisthevalueof\(x\+y\)\^2",
        compact,
    )
    if m and int(m[1]) + int(m[2]) > 0:
        return "system", sp.Integer(m[1]) + sp.Integer(m[2]), ""
    m = re.fullmatch(
        r"iftheparaboladefinedbyy=ax\^2([+-]\d{1,6})istangenttotheliney=(\d{0,5})x,thencalculatetheconstanta",
        compact,
    )
    if m and int(m[1]) and int(m[2] or 1):
        return "tangency", sp.Rational(int(m[2] or 1) ** 2, 4 * int(m[1])), ""
    m = re.fullmatch(
        r"forsomerealnumberr,thepolynomial([x0-9^+*-]{1,65})isdivisibleby\(x-r\)\^2\.findr",
        compact,
    )
    if m and m[1].count("^") <= 3 and "**" not in m[1]:
        p = sp.Poly(expression(m[1], True), X)
        if 2 <= p.degree() <= 5:
            g = p.gcd(p.diff())
            if g.degree() == 1:
                return "root", -g.nth(0) / g.nth(1), ""
    m = re.fullmatch(
        r"solveforx:\\?\\log_(\d{1,2})x\+\\log_(\d{1,2})x=(-?\d{1,2})", compact
    )
    if m:
        a, b, c = map(int, m.groups())
        if min(a, b) > 1:
            for exponent in range(1, 7):
                if a**exponent == b:
                    return (
                        "log",
                        sp.Integer(a) ** sp.Rational(c * exponent, exponent + 1),
                        "",
                    )
    m = re.fullmatch(
        r"(?:solvefort:)?(\d{1,4})\\cdot(\d{1,3})\^t\+\\sqrt\{(\d{1,6})\\cdot(\d{1,6})\^t\}=(\d{1,8})",
        compact,
    )
    if m:
        a, b, c, d, e = map(int, m.groups())
        if b > 1 and b * b == d and math.isqrt(c) ** 2 == c and a > 0:
            for k in range(-8, 10):
                if (a + math.isqrt(c)) * sp.Integer(b) ** k == e:
                    return "exponential", sp.Integer(k), ""
    m = re.fullmatch(
        r"let\\\[z=\\frac\{([+-]?\\sqrt\{\d{1,4}\})([+-])(\d{0,4})i\}\{([1-9]\d{0,3})\}\.\\\]computez\^(\d{1,2})",
        compact,
    )
    if m and 1 <= int(m[5]) <= 12:
        z = (expression(m[1]) + int(m[2] + (m[3] or "1")) * sp.I) / int(m[4])
        v = sp.expand(z ** int(m[5]))
        if v.is_real:
            return "complex", v, ""
    m = re.fullmatch(
        r"asxrangesoverallrealnumbers,findtherangeof\\\[f\(x\)=\\sin\^([2468])x\+\\cos\^([2468])x\.\\\]enteryouranswerusingintervalnotation",
        compact,
    )
    if m:
        g = X ** (int(m[1]) // 2) + (1 - X) ** (int(m[2]) // 2)
        return "interval", sp.calculus.util.function_range(g, X, sp.Interval(0, 1)), ""
    m = re.search(
        r"the product of the base (\w+) numbers (\d{1,7})_(\d) and (\d{1,7})_\3 is expressed in base \1\. what is the base \1 sum of the digits of this product$",
        t,
    )
    if m:
        base = int(m[3])
        if 2 <= base <= 9 and m[1] in (
            str(base),
            "zero one two three four five six seven eight nine".split()[base],
        ):
            n = int(m[2], base) * int(m[4], base)
            total = 0
            while n:
                n, remainder = divmod(n, base)
                total += remainder
            digits = ""
            while total:
                total, remainder = divmod(total, base)
                digits = str(remainder) + digits
            return "base", sp.Integer(digits or "0"), ""
    m = re.fullmatch(
        r"a two-digit integer ab equals \\frac\{(\d{1,3})\}\{(\d{1,3})\} of the three-digit integer aab, where a and b represent distinct digits from 1 to 9\. what is the (smallest|largest) possible value of the three-digit integer aab",
        t,
    )
    if m and int(m[2]):
        candidates = [
            110 * a + b
            for a in range(1, 10)
            for b in range(1, 10)
            if a != b and (10 * a + b) * int(m[2]) == (110 * a + b) * int(m[1])
        ]
        if candidates:
            return (
                "digits",
                sp.Integer((min if m[3] == "smallest" else max)(candidates)),
                "",
            )
    m = re.search(
        r"([1-9]\d*)\\cdotf\(x\)\+([1-9]\d*)\\cdotg\(x\)=h\(x\).*?polynomialsinx\.ifthedegreeoff\(x\)is(\d{1,3})andthedegreeofh\(x\)is(\d{1,3}),thenwhatistheminimumpossibledegreeofg\(x\)",
        compact,
    )
    if m and m[3] != m[4]:
        return "degree", sp.Integer(max(int(m[3]), int(m[4]))), ""

    # Cauchy-Schwarz: for positive weights equality occurs at a:b = u:v.
    m = re.fullmatch(
        r"arighttrianglehaslegsaandbandhypotenusec\.findthelargestpossiblevalueof\\\[\\frac\{([1-9]\d{0,3})?a\+([1-9]\d{0,3})?b\}\{c\}\.?(?:\\\])",
        compact,
    )
    if m:
        u, v = int(m[1] or 1), int(m[2] or 1)
        return "cauchy", sp.sqrt(u * u + v * v), ""
    # For paired reciprocal products with equal numerators, AM-GM is tight
    # at the origin because each factor (1-x_i^2) is positive and <= 1.
    m = re.fullmatch(
        r"let([a-z](?:,[a-z]){1,5})berealnumberssuchthat-1<\1<1\.findtheminimumvalueof\\\[\\frac\{([1-9]\d{0,4})\}\{([^{}]+)\}\+\\frac\{\2\}\{([^{}]+)\}\.?(?:\\\])",
        compact,
    )
    if m:
        variables = m[1].split(",")
        if all(
            m[j] == "".join("(1" + op + x + ")" for x in variables)
            for j, op in [(3, "-"), (4, "+")]
        ):
            return "amgm", 2 * sp.Integer(m[2]), ""


METHODS = {
    "cauchy": "Неравенство Коши. Максимум — длина вектора весов, когда катеты пропорциональны весам.",
    "amgm": "Среднее арифметическое не меньше геометрического. Каждый множитель 1−x² не больше 1. Равенство достигается в нуле.",
    "system": "Система уравнений",
    "interval": "Интервал решений",
    "set": "Множество корней",
    "point": "Координаты",
    "tangency": "Нулевой дискриминант",
    "radicals": "Радикалы",
    "root": "Общий корень многочлена и производной",
    "log": "Смена основания логарифма",
    "exponential": "Приведение к одному основанию",
    "complex": "Комплексная степень",
    "base": "Система счисления",
    "degree": "Старшая степень",
    "digits": "Перебор цифр",
    "number": "Теория чисел",
    "angle": "Периодичность угла",
    "slope": "Угловой коэффициент",
    "probability": "Вероятность",
    "combinations": "Комбинаторика",
    "conversion": "Перевод единиц",
    "geometry": "Геометрия",
    "trace": "Цепочка вычислений",
    "arithmetic": "Арифметика и уравнения",
    "walk": "Первое достижение цели",
    "shipping": "Строгий порог цены",
}


def correction(report, question, answer):
    if report["state"] != "conflict" or not report.get("suggestion"):
        return ""
    if report.get("method") == "trace":
        return ""
    if any(not step["ok"] for step in report["steps"]):
        return ""
    proof = report["suggestion"]
    if report["method"] == "shipping":
        n = value(proof)
        if n is None:
            return ""
        return (
            "Subtotal = $"
            + report["parameter"]
            + ". The purchase must exceed the stated threshold. Assuming prices in cents, the minimum additional amount is "
            + r"\boxed{\$"
            + f"{float(n):.2f}"
            + "}."
        )
    if report["method"] == "walk":
        return (
            "Stop on first arrival. After "
            + str(report["parameter"])
            + " complete cycles, finish the remaining distance without stepping back. Total steps: "
            + r"\boxed{"
            + proof
            + "}."
        )
    return r"\boxed{" + proof + "}"


def comparable(text, kind="", unit=""):
    """Accept one complete expression, never a cherry-picked numeral from prose."""
    t = visible(text).strip().rstrip(".")
    if not t or len(t) > 512:
        return None
    if r"\boxed" in t:
        t = boxed(t)
        if t is None:
            return None
    if t.startswith(r"\(") and t.endswith(r"\)"):
        t = t[2:-2]
    if t.startswith(r"\[") and t.endswith(r"\]"):
        t = t[2:-2]
    if not unit:
        t = re.sub(
            r"\s+(?:hours?|days?|dollars?|steps?|people|seconds?|eggs?|ounces?|minutes?|items?|trophies|books?|degrees?)$",
            "",
            t,
            flags=re.I,
        )
    try:
        n = read_answer(t, kind, unit)
        if n == "incompatible":
            return None
        return n
    except (KeyError, ValueError, TypeError, ArithmeticError, NotImplementedError):
        return None


def opinions(report, predictions):
    kind = report["method"]
    unit = report.get("unit", "")
    votes = []
    for m in predictions:
        n = comparable(m.get("answer", ""), kind, unit)
        match = "Нет сопоставимого значения"
        if n is not None and report["final"]:
            match = (
                "Совпадает с итогом"
                if str(n) == report["final"]
                else "Отличается от итога"
            )
        votes.append({**m, "number": str(n) if n is not None else "", "match": match})
    valid = {v["model"]: v["number"] for v in votes if v["number"]}
    report["votes"] = votes
    report["consensus"] = ""
    if len(valid) >= 2:
        values = set(valid.values())
        note = (
            "Совпадение распознанных ответов · " + next(iter(values))
            if len(values) == 1
            else "Модели расходятся"
        )
        report["consensus"] = f"{note} · сопоставлено {len(valid)} из {len(votes)}"
