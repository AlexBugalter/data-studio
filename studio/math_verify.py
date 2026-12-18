"""Conservative checks on untrusted text. No eval, sympify or parse_expr on input."""

import ast
import re

import sympy as sp

X = sp.Symbol("x", real=True)


def group(text, start):
    if start >= len(text):
        raise ValueError
    if text[start] != "{":
        if not text[start].isdigit():
            raise ValueError
        return text[start], start + 1
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        if depth > 10:
            raise ValueError
        if text[j] == "}":
            depth -= 1
            if not depth:
                return text[start + 1 : j], j + 1
    raise ValueError


def boxed(text):
    if text.count(r"\boxed") != 1:
        return None
    suffix = text.split(r"\boxed")[1].lstrip()
    if not suffix.startswith("{"):
        return None
    try:
        return group(suffix, 0)[0]
    except ValueError:
        return None


def latex(t):
    parts = []
    i = 0
    while i < len(t):
        if t.startswith(r"\frac", i):
            a, k = group(t, i + 5)
            b, i = group(t, k)
            parts.append("((" + latex(a) + ")/(" + latex(b) + "))")
        elif t.startswith(r"\sqrt", i):
            a, i = group(t, i + 5)
            parts.append("sqrt(" + latex(a) + ")")
        else:
            parts.append(t[i])
            i += 1
    return "".join(parts)


def expression(raw, variable=False):
    if not isinstance(raw, str) or len(raw) > 280:
        raise ValueError
    t = raw.strip().rstrip(".").strip()
    t = re.sub(r"\\(?:text|mathrm)\{[a-zA-Z /.-]{1,42}\}", "", t)
    t = re.sub(r"(?<=\d)(?:\{,\}|,)(?=\d{3}(?:\D|$))", "", t)
    t = re.sub(r"\\[dt]frac", r"\\frac", t)
    for a, b in [
        (r"\left", ""),
        (r"\right", ""),
        (r"\,", ""),
        (r"\;", ""),
        ("\\ ", ""),
        (r"\$", ""),
        ("$", ""),
        (r"\times", "*"),
        (r"\cdot", "*"),
        (r"\div", "/"),
        ("×", "*"),
        ("−", "-"),
        (r"\pi", "pi"),
        ("π", "pi"),
        ("^\\circ", ""),
        (r"\%", "%"),
    ]:
        t = t.replace(a, b)
    t = t.strip()
    if t.endswith("%"):
        t = "(" + t[:-1] + ")/100"
    if re.search(r"\d\s+\d", t):
        raise ValueError
    t = (
        latex(re.sub(r"\s+", "", t))
        .replace("{", "(")
        .replace("}", ")")
        .replace("^", "**")
    )
    t = re.sub(r"(?<=[0-9)])(?=x|pi|sqrt|\()", "*", t)
    if (
        not re.fullmatch(r"[0-9xpisqrt().+*/-]+", t)
        or re.search(r"\d{19}|//", t)
        or t.count("sqrt") > 2
        or t.count("**") > 3
    ):
        raise ValueError
    try:
        root = ast.parse(t, mode="eval")
        if len(list(ast.walk(root))) > 65:
            raise ValueError

        def visit(n):
            if isinstance(n, ast.Constant) and type(n.value) in (int, float):
                return sp.Rational(ast.get_source_segment(t, n))
            if isinstance(n, ast.Name):
                if n.id == "pi":
                    return sp.pi
                if n.id == "x" and variable:
                    return X
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
                v = visit(n.operand)
                return -v if isinstance(n.op, ast.USub) else v
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "sqrt"
                and len(n.args) == 1
                and not variable
            ):
                v = visit(n.args[0])
                if v.is_Rational and v >= 0 and max(abs(v.p), v.q) < 10**10:
                    return sp.sqrt(v)
            if isinstance(n, ast.BinOp):
                a, b = visit(n.left), visit(n.right)
                if isinstance(n.op, ast.Add):
                    return a + b
                if isinstance(n.op, ast.Sub):
                    return a - b
                if isinstance(n.op, ast.Mult):
                    return a * b
                if isinstance(n.op, ast.Div) and b.is_number and b.is_zero is False:
                    return a / b
                if (
                    isinstance(n.op, ast.Pow)
                    and isinstance(n.right, ast.Constant)
                    and b.is_Integer
                    and 1 <= b <= 8
                    and not a.has(sp.Pow)
                ):
                    return a**b
            raise ValueError

        result = visit(root.body)
        if result.is_real is not True:
            raise ValueError
        return result
    except (SyntaxError, ArithmeticError, TypeError, RecursionError):
        raise ValueError from None


def value(text):
    try:
        return expression(text)
    except ValueError:
        return None


def solve(question):
    t = (
        re.sub(
            r"^(?:solve(?: for x)?|compute|calculate|what is|решите|вычислите)\s*[: ]\s*",
            "",
            question.strip(),
            flags=re.I,
        )
        .rstrip("? .")
        .strip("$")
        .rstrip("=")
        .strip()
    )
    if len(t) > 260:
        return None
    if "=" not in t:
        return value(t) if re.search(r"[+*/^×−-]|\\(?:sqrt|frac)", t) else None
    if t.count("=") != 1 or "x" not in t:
        return None
    try:
        left, right = t.split("=")
        if t.count("**") + t.count("^") > 1:
            return None
        poly = sp.Poly(expression(left, True) - expression(right, True), X)
        if poly.degree() == 1:
            return -poly.nth(0) / poly.nth(1)
        if poly.degree() == 2 and poly.discriminant() == 0:
            return -poly.nth(1) / (2 * poly.nth(2))
    except (ValueError, sp.PolynomialError):
        pass
    return None


def visible(answer):
    return answer.rsplit("</think>", 1)[-1].strip()


def last_step(prefix):
    # Only adjacent math can serve as evidence for the final value.
    text = prefix.strip()
    text = re.sub(r"(?:\\\[|\\\(|\$+)\s*$", "", text).strip()
    text = re.sub(r"(?:^|\n)[ \t]*(?:-{3,}|\*{3,}|_{3,})$", "", text).strip()
    text = text.rstrip(" .,;:")
    for start, end in [(r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$")]:
        if text.endswith(end) and start in text[: -len(end)]:
            text = text[: -len(end)].rsplit(start, 1)[1]
            break
    else:
        text = text.split("\n")[-1]
    if len(text) > 650:
        return None, None
    parts = text.split("=")
    if len(parts) < 2:
        return None, None
    return value(parts[-2]), value(parts[-1])


def story(question, prefix):
    """Limited English patterns. Report assumptions alongside each result."""
    q = " ".join(question.lower().split())
    words = "zero one two three four five six seven eight nine ten".split()
    q = re.sub(r"\b(?:" + "|".join(words) + r")\b", lambda m: str(words.index(m[0])), q)
    walk = re.search(
        r"\b(\d{1,5}) steps? forward\b.{0,55}?\b(\d{1,5}) steps? back(?:ward)?s?\b", q
    )
    distance = re.search(r"\bdistance\b[^?]{0,100}?\b(\d{1,7}) steps?\b", q)
    if walk and distance and re.search("total number of steps|how many steps", q):
        f, b = map(int, walk.groups())
        n = int(distance[1])
        if n > 0 and f > b > 0:
            cycles = max(0, (n - f + f - b - 1) // (f - b))
            return (
                sp.Integer(n + 2 * b * cycles),
                "Остановка при первом достижении цели. Полных циклов до последнего прохода — "
                + str(cycles)
                + ".",
                "walk",
                cycles,
            )
    price = re.search(
        r"free shipping (?:for (?:purchases|orders) )?over \$(\d{1,7}(?:\.\d\d)?)\b", q
    )
    if price and re.search(r"how much (?:more|additional)", q):
        total = re.findall(
            r"(?:total cost|subtotal|total price)\s*=?[^\n]{0,140}?=\s*\\?\$(\d{1,7}(?:\.\d\d)?)\b",
            prefix.lower(),
        )
        if len(total) == 1:
            return (
                max(
                    sp.Integer(0),
                    sp.Rational(price[1]) + sp.Rational(1, 100) - sp.Rational(total[0]),
                ),
                "Строго выше порога, шаг один цент. Сумма покупки взята из решения.",
                "shipping",
                total[0],
            )
    return None, "", "trace", None


def verify(question, answer, predictions=()):
    a = visible(answer)
    raw = boxed(a) if "\\boxed" in a else a
    final = value(raw)
    expected = solve(question)
    assumption = ""
    method, parameter = "arithmetic", None
    if expected is None:
        expected, assumption, method, parameter = story(question, a.split("\\boxed")[0])
    state = "unknown"
    note = "Недостаточно данных для проверки."
    proof = ""
    if final is None:
        note = "Не удалось выделить единственный числовой итог."
    elif expected is not None:
        state = "verified" if final == expected else "conflict"
        proof = str(expected)
        note = assumption or "Независимый расчёт по условию."
        if assumption and state == "verified":
            state = "consistent"
    elif "\\boxed" in a:
        lhs, rhs = last_step(a.split("\\boxed")[0])
        if lhs is not None and rhs is not None:
            proof = str(lhs)
            if lhs != rhs:
                state = "conflict"
                note = "Последнее равенство неверно."
            elif final != rhs:
                state = "conflict"
                note = "Итог отличается от последнего вычисления."
            else:
                state = "consistent"
                note = "Итог согласуется с последним вычислением. Условие не проверено."
    if state in ("verified", "consistent") and "\\boxed" in a and expected is not None:
        lhs, rhs = last_step(a.split("\\boxed")[0])
        if lhs is not None and rhs is not None and (lhs != rhs or rhs != final):
            state = "conflict"
            note = "Итог совпал с расчётом, но последнее равенство противоречит ему."
    report = dict(
        method=method,
        parameter=parameter,
        state=state,
        note=note,
        proof=proof,
        final=str(final) if final is not None else "",
    )
    from .math_lab import METHODS, correction, explain, opinions

    explain(question, a, report)
    opinions(report, predictions)
    report["method_name"] = METHODS.get(report["method"], "Базовый расчёт")
    report["version"] = "11.2"
    report["draft"] = correction(report, question, a)
    report["checked_steps"] = len(report["steps"])
    report["bad_steps"] = sum(not step["ok"] for step in report["steps"])
    return report
