import ast


def interface(spec):
    call = next(
        n for n in ast.walk(ast.parse(spec["test_list"][0])) if isinstance(n, ast.Call)
    )
    assert isinstance(call.func, ast.Name)
    params = ", ".join(f"arg{i + 1}" for i in range(len(call.args)))
    return f"{call.func.id}({params})"


def prompt(spec):
    return spec["text"] + "\nRequired interface: " + interface(spec)


def extract(text):
    """First Python fence or raw response. Never complete or repair a solution here."""
    import re

    match = re.search(
        r"```(?:py(?:thon)?)?[ \t]*\r?\n(.*?)(?:```|\Z)", text, re.I | re.S
    )
    result = (match[1] if match else text).strip()
    return result if len(result) <= 16000 and "\x00" not in result else ""


def metrics(code):
    try:
        tree = ast.parse(code)
    except (SyntaxError, RecursionError, ValueError):
        return dict(lines=len(code.splitlines()), loops=None, branches=None)

    def depth(node):
        return int(isinstance(node, (ast.For, ast.While, ast.comprehension))) + max(
            (depth(c) for c in ast.iter_child_nodes(node)), default=0
        )

    try:
        loops = depth(tree)
    except RecursionError:
        loops = None
    return dict(
        lines=len(code.splitlines()),
        loops=loops,
        branches=sum(
            isinstance(n, (ast.If, ast.IfExp, ast.Match)) for n in ast.walk(tree)
        ),
    )


def edges(spec, text):
    """Accept literal checks only. No extra statements, helpers or arbitrary calls."""
    accepted = []
    name = interface(spec).split("(")[0]
    for line in text.splitlines():
        if not line.strip().startswith("assert ") or len(line) > 600:
            continue
        try:
            (stmt,) = ast.parse(line.strip()).body
            if not isinstance(stmt, ast.Assert) or stmt.msg:
                continue
            check = stmt.test
            if (
                not isinstance(check, ast.Compare)
                or len(check.ops) != 1
                or not isinstance(check.ops[0], ast.Eq)
            ):
                continue
            call = check.left
            if (
                not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Name)
                or call.func.id != name
                or len(call.args)
                != len(
                    next(
                        n
                        for n in ast.walk(ast.parse(spec["test_list"][0]))
                        if isinstance(n, ast.Call)
                    ).args
                )
                or call.keywords
            ):
                continue
            for arg in [*call.args, check.comparators[0]]:
                ast.literal_eval(arg)
            canonical = ast.unparse(stmt)
            if canonical not in accepted and canonical not in [
                ast.unparse(ast.parse(t)) for t in spec["test_list"]
            ]:
                accepted.append(canonical)
        except (SyntaxError, TypeError, ValueError, RecursionError):
            continue
    return accepted[:5]
