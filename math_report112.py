"""Local HTML companion to math_benchmark112.py."""

import json
from html import escape

from math_benchmark112 import MODELS, ROOT


def render():
    study = json.loads((ROOT / "report.json").read_text(encoding="utf8"))
    stats = study["stats"]
    page = [
        """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>HF Math 100 · Лаборатория 11.2</title>
<style>body{font:16px/1.55 Segoe UI,Arial,sans-serif;background:#f2f6f5;color:#163535;max-width:1050px;margin:auto;padding:24px}header{padding:26px;background:#103132;color:white;border-radius:16px}h1{font-size:30px;margin:10px 0}small{color:#567371}section,details{background:white;border-radius:10px;padding:16px;margin:10px 0}summary,button{cursor:pointer;font-weight:600}summary{overflow-wrap:anywhere}pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f8f6;padding:14px}button{border-radius:6px;padding:10px;border:1px solid #cee2dc;background:#fff;color:#145e50;margin:4px}button.active{background:#006857;color:white}table{border-collapse:collapse;width:100%;text-align:left}td,th{padding:9px;border-bottom:1px solid #dae3e1}.conflict summary{color:#99500c}section{overflow-x:auto}input{padding:12px;width:100%;box-sizing:border-box;border:1px solid #aec5be;border-radius:6px}b{color:#007661}</style>
<header>DATA STUDIO　 /　 ЭТАП 11.2<h1>Проверка математических решений</h1>100 исходных задач · 20 прежних подмен · 160 новых контрольных ответов</header>
<section><h2>Результаты верификатора</h2><table><tr><th>Выборка</th><th>Найдено ошибок</th><th>Ложные сигналы</th><th>Без вывода</th></tr>"""
    ]
    for k, title in [
        ("HF", "HF Math 100"),
        ("boxed", "Подмена boxed"),
        ("paired", "Парные контроли"),
        ("transfer", "Другие формулировки"),
    ]:
        s = stats[k]
        page.append(
            f"<tr><td>{title}</td><td>{s['tp']} из {s['tp'] + s.get('fn', 0)}</td><td>{s.get('fp', 0)}</td><td>{s.get('unknown', 0)}</td></tr>"
        )
    page.append("""</table><p>На HF Math 100 проверено 247 числовых равенств. Из 100 решений 27 пересчитаны по условию, 71 согласовано с вычислениями, 2 требуют исправления. Для №11 и №27 приняты допущения о минимальном шаге цены и моменте остановки. На этапе разработки эти примеры были известны.</p>
 <p>На других формулировках первый прогон выявил 12 из 20 ошибок. После исправлений на тех же задачах обнаружено 17. Три пары остались без вывода.</p></section>
 <section><h2>Ответы без подсказок</h2><table><tr><th>Модель Q4_K_M</th><th>Распознано из 100</th><th>Совпало из 100</th><th>Совпало из 54 новых</th></tr>""")
    for m in MODELS:
        x = stats[m + "_HF"]
        y = stats[m + "_controls"]
        page.append(
            f"<tr><td>Qwen{'3' if m == '4B' else '2.5-Math'} {m}</td><td>{x['parsed']}</td><td>{x['match']}</td><td>{y['match']}</td></tr>"
        )
    page.append("""</table><p>Совпадение по строгому разбору короткого ответа. Не удалось разобрать — совпадение не засчитывалось. Вопросы на поиск ошибки в цепочке шагов исключены из независимого решения. Сравнение относится к одному запуску с лимитом 56 токенов.</p></section>
 <nav><button data-filter=".HF">HF Math</button><button data-filter=".HF.conflict">Исправления</button><button data-filter=".boxed">Подмены</button><button data-filter=".paired">Парные</button><button data-filter=".transfer">Другие формулировки</button><button data-filter=".unknown">Без вывода</button></nav>
 <input placeholder="Поиск по вопросам и ответам" aria-label="Поиск"><p id="count"></p>""")
    for x in study["rows"]:
        r = x["report"]
        i = x["index"]
        g = x["group"]
        label = {
            "verified": "Пересчитано",
            "consistent": "Согласовано",
            "unknown": "Без вывода",
            "conflict": "Расхождение",
        }[r["state"]]
        text = (
            x["question"]
            + "\n\n"
            + x["answer"]
            + "\n\n"
            + r["note"]
            + "\nЭталон · "
            + x["expected"]
            + "\nРасчёт · "
            + (r["proof"] or "—")
        )
        for step in r["steps"]:
            text += "\n" + ("✓ " if step["ok"] else "× ") + step["equation"]
        if r["draft"]:
            text += "\n\nЧерновик для ревью\n" + r["draft"]
        if g == "HF":
            for m, v in study["blind"][str(i)].items():
                text += (
                    "\n\n"
                    + m
                    + " · "
                    + (
                        "Совпало"
                        if v["correct"]
                        else "Другое значение"
                        if v["parsed"]
                        else "Без разбора"
                    )
                    + "\n"
                    + (v["answer"] or v["error"])
                )
        page.append(
            f'<details class="{g} {r["state"]}"><summary>№{i} · {label} · {escape(r["method_name"])} <small> / {"ошибка в исходнике" if x["incorrect"] else "корректный пример"}</small></summary><pre>{escape(text)}</pre></details>'
        )
    page.append("""<script>
 let input=document.querySelector('input'),btn=document.querySelector('button');
 function show(){let n=0;document.querySelectorAll('details').forEach(e=>{e.hidden=!(e.matches(btn.dataset.filter)&&e.textContent.toLowerCase().includes(input.value.toLowerCase()));if(!e.hidden)n++});document.querySelector('#count').textContent='Показано · '+n}
 document.querySelectorAll('button').forEach(b=>b.onclick=()=>{btn.classList.remove('active');btn=b;btn.classList.add('active');show()});input.oninput=show;btn.click()
 </script></html>""")
    (ROOT / "comparison.html").write_text("".join(page), encoding="utf8")


if __name__ == "__main__":
    render()
