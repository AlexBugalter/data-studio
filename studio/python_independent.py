"""Evidence for independently tested Python revisions. Execution always goes through WASI."""

import ast
import json

from . import python_lab as lab
from .formats import Problem

SWAP = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Add,
    ast.And: ast.Or,
    ast.Or: ast.And,
}


def mutate(code):
    try:
        tree = ast.parse(code)
        nodes = list(ast.walk(tree))
        for node in nodes:
            if isinstance(node, (ast.Compare, ast.BinOp, ast.BoolOp)):
                old = node.ops[0] if isinstance(node, ast.Compare) else node.op
                change = SWAP.get(type(old))
                if not change:
                    continue
                if isinstance(node, ast.Compare):
                    node.ops[0] = change()
                else:
                    node.op = change()
                kind = type(old).__name__ + " → " + change.__name__
                break
        else:
            for node in nodes:
                if isinstance(node, ast.Return) and node.value is not None:
                    node.value = ast.UnaryOp(op=ast.Not(), operand=node.value)
                    kind = "return → not"
                    break
            else:
                return None
        return dict(code=ast.unparse(tree), line=node.lineno, kind=kind)
    except (ValueError, RecursionError, SyntaxError, TypeError):
        return None


def tests(s):
    return s["test_list"] + s.get("challenge_test_list", [])


def mutants(selected):
    cases = []
    records = {}
    for row, s in selected:
        m = mutate(lab.code(row))
        if m:
            cases.append(
                dict(
                    code=m.pop("code"),
                    setup=s["test_setup_code"],
                    tests=tests(s),
                    fail_fast=True,
                )
            )
            records[str(row.pk)] = m
    if cases:
        for record, out in zip(records.values(), lab.solve(cases), strict=True):
            record.update(last=out["results"][-1], ran=len(out["results"]))
    return records


def select(p, ids=None):
    bank = lab.catalog()
    if len(bank) != 500:
        raise Problem("Установите проверенный снимок MBPP 500.")
    qs = lab.rows(p)
    if ids is not None:
        qs = qs.filter(pk__in=ids)
    selected = [(r, lab.match(r, bank)) for r in qs.iterator() if lab.match(r, bank)]
    if not 1 <= len(selected) <= 500 or len({s["task_id"] for _, s in selected}) != len(
        selected
    ):
        raise Problem("Нужны от 1 до 500 уникальных задач MBPP.")
    if ids is not None and ids != [r.pk for r, _ in selected]:
        raise Problem("Изменились ответы или права. Запустите проверку заново.")
    return selected


def properties(selected, budget=12):
    import subprocess
    import sys

    from .python_properties import contracts
    from .python_tasks import interface

    domains = contracts()
    cases = {
        str(r.pk): dict(
            task=s["task_id"],
            code=lab.code(r),
            setup=s["test_setup_code"],
            function=interface(s).split("(")[0],
            budget=budget,
        )
        for r, s in selected
        if s["task_id"] in domains
    }
    if not cases:
        return {}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(lab.RUNNER.with_name("python_properties.py"))],
            input=json.dumps(list(cases.values())).encode(),
            capture_output=True,
            timeout=45 + len(cases) * budget * 2,
        )
    except subprocess.TimeoutExpired:
        raise Problem("Истекло время проверки свойств.") from None
    if proc.returncode or len(proc.stdout.splitlines()) != len(cases):
        raise Problem(
            "Сбой Hypothesis / WASI. Проверьте среду изолированного исполнителя."
        )
    return dict(zip(cases, map(json.loads, proc.stdout.splitlines()), strict=True))


def outcome(status):
    if status == ["passed", "OK", 0]:
        return "survived"
    if status[0] in ("runtime", "limit", "setup") or status[1] in (
        "MemoryError",
        "ImportError",
        "ModuleNotFoundError",
    ):
        return "inconclusive"
    return "killed"


def strengthen(selected, mutations, props):
    records = []
    cases = []
    for row, s in selected:
        key = str(row.pk)
        mut = mutations.get(key)
        if not mut or outcome(mut["last"]) != "survived" or key not in props:
            continue
        records.append(mut)
        cases.append(
            dict(
                code=lab.code(row),
                setup=s["test_setup_code"],
                tests=props[key]["tests"],
            )
        )
        cases.append(
            dict(
                code=mutate(lab.code(row))["code"],
                setup=s["test_setup_code"],
                tests=props[key]["tests"],
            )
        )
    if cases:
        results = lab.solve(cases)
        for m, original, changed in zip(
            records, results[::2], results[1::2], strict=True
        ):
            compare_mutant(m, original["results"], changed["results"])


def compare_mutant(record, original, changed):
    # A test that already fails on the original cannot detect a mutation.
    eligible = [
        (i, new)
        for i, (old, new) in enumerate(zip(original, changed, strict=True))
        if outcome(old) == "survived"
    ]
    record["eligible"] = len(eligible)
    if eligible:
        index, status = max(
            eligible,
            key=lambda pair: {"killed": 2, "inconclusive": 1, "survived": 0}[
                outcome(pair[1])
            ],
        )
        record.update(extra=status, extra_index=index, extra_ran=len(changed))


def differential(selected, props, bench):
    if not bench:
        return {}
    if (
        set(bench.args["revisions"]) != {r.pk for r, s in selected}
        or bench.result["mode"] != "bench"
    ):
        raise Problem("Для сравнения нужны те же редакции и задачи.")
    by_task = {r["revision"]: r for r in bench.result["rows"]}
    results = {}
    cases = []
    linked = []
    for r, s in selected:
        saved = by_task[r.pk]
        if saved["task"] != s["task_id"]:
            raise Problem("Нарушено соответствие вопросов.")
        results[r.pk] = []
        for name, answer in zip(bench.args["models"], saved["answers"], strict=True):
            entry = dict(
                name=name,
                passed=answer["success"],
                ok=answer["ok"],
                error=answer["error"],
                extra=None,
            )
            results[r.pk].append(entry)
            if answer["ok"] and str(r.pk) in props:
                cases.append(
                    dict(
                        code=answer["code"],
                        setup=s["test_setup_code"],
                        tests=props[str(r.pk)]["tests"],
                        fail_fast=True,
                    )
                )
                linked.append(entry)
    if cases:
        for entry, out in zip(linked, lab.solve(cases), strict=True):
            entry.update(extra=out["results"][-1], ran=len(out["results"]))
    return results


def rating(base, prop, status):
    # Evidence coverage, not a probability of correctness.
    score = round(60 * sum(c["ok"] for c in base) / len(base))
    if status == "killed":
        score += 15
    if prop and prop["count"] and not prop["failed"]:
        score += 25
    if not all(c["ok"] for c in base) or prop and prop["failed"]:
        return min(score, 49)
    return score


def assemble(selected, baseline, mutations, props, answers, budget):
    from collections import Counter

    base = {rec["revision"]: rec for rec in baseline["rows"]}
    records = []
    rules = contract_checks(selected)
    counts = Counter()
    for r, s in selected:
        key = str(r.pk)
        orig = base[r.pk]
        checks = orig["checks"]
        if [c["test"] for c in checks] != tests(s):
            raise Problem("Изменились базовые проверки.")
        m = mutations.get(key)
        prop = props.get(key)
        status = (
            outcome(m.get("extra", m["last"])) if m and orig["ok"] else "inconclusive"
        )
        counts[status] += 1
        counts["strengthened"] += int(bool(m and m.get("extra") and status == "killed"))
        if prop:
            counts["covered"] += 1
            counts["examples"] += prop["count"]
            counts["failing_examples"] += prop["failed"]
        checksums = rules.get(key, [])
        counts["official_compared"] += len(checksums)
        counts["official_disputed"] += sum(not c["ok"] for c in checksums)
        if any(not c["ok"] for c in checksums):
            grade = "conflict"
        elif not orig["ok"]:
            grade = "base"
        elif prop and prop["failed"]:
            grade = (
                "limit"
                if outcome(prop["error"]) == "inconclusive"
                else "counterexample"
            )
        elif status != "killed":
            grade = "weak"
        elif not prop:
            grade = "partial"
        else:
            grade = "verified"
        counts[grade] += 1
        records.append(
            dict(
                item=r.item_id,
                version=r.number,
                revision=r.pk,
                task=s["task_id"],
                split=s["split"],
                question=s["text"],
                base=sum(x["ok"] for x in checks),
                total=len(checks),
                mutation=m,
                mutation_status=status,
                prop=prop,
                grade=grade,
                contracts=checksums,
                score=0 if grade == "conflict" else rating(checks, prop, status),
                answers=answers.get(r.pk, []),
            )
        )
    return dict(
        rows=records,
        counts=dict(counts),
        baseline=baseline["passed"],
        success=baseline["success"],
        tests=baseline["tests"],
        budget=budget,
        seed=1729,
        mbpp=lab.EXTENDED_SHA,
        algorithm=1,
    )


def execute(job):
    from .models import Job

    selected = select(job.project, job.args["revisions"])
    budget = job.args["budget"]
    bench = (
        Job.objects.get(
            pk=job.args["bench"],
            project=job.project,
            status="done",
            kind="pyreview",
            args__mode="bench",
        )
        if job.args["bench"]
        else None
    )
    baseline = lab.execute(job)
    mutations = mutants(selected)
    props = properties(selected, budget)
    strengthen(selected, mutations, props)
    return assemble(
        selected,
        baseline,
        mutations,
        props,
        differential(selected, props, bench),
        budget,
    )


def contract_checks(selected):
    from .python_properties import contracts

    domains = contracts()
    results = {}
    for row, s in selected:
        if s["task_id"] not in domains:
            continue
        independent = domains[s["task_id"]][1]
        checks = []
        # Only the hash-pinned official statements reach this trusted calculator.
        for t in s["test_list"]:
            try:
                expr = ast.parse(t).body[0].test
                if len(expr.ops) != 1 or not isinstance(expr.ops[0], ast.Eq):
                    continue
                args = [ast.literal_eval(n) for n in expr.left.args]
                expected = ast.literal_eval(expr.comparators[0])
                calculated = independent(*args)
                if calculated is not None:
                    checks.append(
                        dict(test=t, ok=expected == calculated, value=repr(calculated))
                    )
            except (
                ValueError,
                TypeError,
                AttributeError,
                SyntaxError,
                ArithmeticError,
            ):
                continue
        results[str(row.pk)] = checks
    return results


GRADES = {
    "base": "Не прошли MBPP",
    "conflict": "Конфликт с условием",
    "counterexample": "Контрпример",
    "limit": "Лимит среды",
    "weak": "Слабое покрытие",
    "partial": "Без проверки свойств",
    "verified": "Проверено по свойствам",
}


def response_rows(result):
    for row in result["rows"]:
        row["title"] = GRADES[row["grade"]]
        row["outcome"] = {
            "killed": "Обнаружена",
            "survived": "Не обнаружена",
            "inconclusive": "Нет вывода",
        }[row["mutation_status"]]
        for answer in row["answers"]:
            if answer["extra"] and answer["extra"][0] != "passed":
                answer["failure"] = row["prop"]["tests"][answer["ran"] - 1]
        yield row
