"""Score locally saved predictions and original + paired boxed mutations."""

import csv
import hashlib
import json
import re
from collections import Counter
from html import escape
from pathlib import Path

from studio.math_verify import verify, visible


def score(d):
    def load(name):
        return [
            json.loads(line)
            for line in (d / (name + ".jsonl")).read_text(encoding="utf8").splitlines()
        ]

    source = (d / "source.json").read_bytes()
    xs = json.loads(source)
    assert len(xs) == 100
    models = ["lmstudio", "unsloth"]
    votes = [{x["case"]: x for x in load(n + "_vote")} for n in models]
    blind = [load(n + "_blind") for n in models]
    full = [load(n) for n in models]
    assert all(len(r) == 100 for r in full + blind)
    assert len(votes[0]) == 120 and set(votes[0]) == set(votes[1])
    # Labels are only used by the scorer. These two cases were known during development.
    issues = {11, 27}
    metrics = Counter()
    details = []
    with (d / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(
            [
                "№",
                "ID",
                "Статус",
                "Итог",
                "Расчёт",
                "Причина",
                "Qwen",
                "SmolLM2",
                "Согласие",
                "Qwen оценка",
                "Smol оценка",
                "Qwen вердикт",
                "Smol вердикт",
            ]
        )
        for case in votes[0]:
            i = abs(case)
            r = xs[i - 1]
            q, a = [x["content"] for x in r["data"]]
            pred = [v[i - 1] for v in blind]
            assert all(
                v["id"] == r["id"]
                for v in [*pred, *[v[i - 1] for v in full], *[v[case] for v in votes]]
            )
            if case < 0:
                a = visible(a)
                a, n = re.subn(
                    r"(\\boxed\{\\?\$?)(\d+)", lambda z: z[1] + str(int(z[2]) + 1), a
                )
                assert n == 1 and all(
                    v[case]["changed"] == visible(a).split("\\boxed")[-1] for v in votes
                )
            result = verify(q, a, pred)
            state = result["state"]
            group = "control" if case < 0 else "original"
            metrics[group + "_" + state] += 1
            if case > 0 and state == "conflict":
                metrics["tp" if case in issues else "fp"] += 1
            for j, name in enumerate(models):
                metrics[name + "_" + group + "_" + votes[j][case]["verdict"]] += 1
                if case < 0:
                    continue
                if result["votes"][j]["number"]:
                    metrics[name + "_numeric"] += 1
                    if result["votes"][j]["number"] == result["final"]:
                        metrics[name + "_same"] += 1
                v = full[j][i - 1].get("review")
                if v:
                    metrics[name + "_cards"] += 1
                    if (
                        v["score"] <= 2
                        or "Возможна ошибка" in [v["factual"], v["logical"]]
                        or "final result is incorrect" in v["logical"]
                    ):
                        metrics[name + ("_tp" if i in issues else "_fp")] += 1
            if case > 0 and result["consensus"]:
                metrics["comparable"] += 1
                if result["consensus"].startswith("Модели согласны"):
                    metrics["agree"] += 1
            w.writerow(
                [
                    case,
                    r["item"],
                    state,
                    "'" + result["final"],
                    "'" + result["proof"],
                    result["note"],
                    *["'" + x.get("answer", x.get("error", "")) for x in pred],
                    result["consensus"],
                    *[
                        z[i - 1].get("review", {}).get("score", "") if case > 0 else ""
                        for z in full
                    ],
                    *[v[case]["verdict"] for v in votes],
                ]
            )
            label = dict(
                consistent="Согласовано",
                unknown="Без вывода",
                verified="Пересчитано",
                conflict="Расхождение",
            )[state]
            heading = (
                "Подмена " if case < 0 else ""
            ) + f"№{i} · ID {r['item']} · {label}"
            text = (
                q
                + "\n\n"
                + visible(a)
                + "\n\n"
                + result["note"]
                + "\nИтог "
                + (result["final"] or "—")
                + " · Расчёт "
                + (result["proof"] or "—")
            )
            for j, v in enumerate(result["votes"]):
                text += (
                    "\n\n"
                    + v["model"]
                    + " · Вердикт "
                    + votes[j][case]["verdict"]
                    + "\nОтвет без подсказки · "
                    + v.get("answer", v.get("error", ""))
                    + " · "
                    + v["match"]
                )
            details.append(
                f'<details class="{state} {group}"><summary>{heading}</summary><pre>{escape(text)}</pre></details>'
            )
    metrics["sha256"] = hashlib.sha256(source).hexdigest()
    (d / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print(dict(metrics))
    html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>HF Math 100 · 11.1</title>
 <style>body{max-width:1040px;margin:4%% auto;padding:0 16px;background:#eff5f4;font:16px/1.55 system-ui;color:#173638}section,details{background:white;border-radius:10px;padding:16px;margin:8px 0}.conflict summary{color:#99500c}pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere}summary,button{cursor:pointer;font-weight:600}button{border:0;padding:10px;margin:4px;background:#007463;color:white;border-radius:5px}strong{font-size:22px}</style>
 <h1>HF Math 100 · Математическая проверка</h1>
 <section><strong>Исходные данные</strong><p>Расхождения — %d · Согласованы с расчётом — %d · Без вывода — %d.</p>Два известных случая использовались при разработке правил. В задаче №11 предполагается шаг в один цент, в №27 — остановка при первом достижении цели. Согласованность не гарантирует верного решения.
 <p><strong>Контрольные примеры</strong></p>Обнаружено %d из 20 подмен. В копии увеличено на 1 только число в boxed. Сравниваются исходный вопрос, видимое решение и два независимых ответа без подсказки. Независимые ответы использованы повторно, так как вопрос не менялся.</section>
 <script>function filt(s){document.querySelectorAll('details').forEach(x=>x.hidden=!x.matches(s))}</script>""" % (
        metrics["original_conflict"],
        metrics["original_consistent"],
        metrics["original_unknown"],
        metrics["control_conflict"],
    )
    for selector, title in [
        (".original", "Исходные"),
        (".original.conflict", "Расхождения"),
        (".unknown", "Без вывода"),
        (".control", "Подмены"),
    ]:
        html += f"""<button onclick="filt('{selector}')">{title}</button>"""
    (d / "comparison.html").write_text(
        html + "".join(details) + "<script>filt('.original')</script>", encoding="utf8"
    )


if __name__ == "__main__":
    score(Path("private/math111"))
