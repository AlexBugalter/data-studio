# Внутренний API v1

Адрес демопроекта — http://127.0.0.1:8765/api/v1/projects/1/. Все пути ниже относительны к проекту. Для автоматизации создайте локальный токен на час. Токен привязан к пользователю, паролю и проекту. Роль проверяется на каждом запросе. Не записывайте токен в журналы. В браузере поддерживаются штатная сессия и CSRF для POST.

~~~powershell
$base = 'http://127.0.0.1:8765/api/v1/projects/1'
$token = .venv/Scripts/python manage.py api_token editor 1
$headers = @{ Authorization = "Bearer $token" }
Invoke-RestMethod "$base/sessions/?limit=5" -Headers $headers
$body = @{query='Как изменить адрес заказа?'} | ConvertTo-Json
Invoke-RestMethod "$base/search/" -Method Post -Headers $headers -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($body))
~~~

Каждый изменяющий POST требует Idempotency-Key длиной 1–120 символов. Используйте новый UUID на операцию, сохраняйте тот же ключ для сетевого повтора. При повторе успешной операции возвращается прежний ответ. Другой запрос с занятым ключом получает 409. Для preview и search ключ не нужен. POST без параметров допускает пустое тело.

## Форматы и права

До 64 МиБ на файл, 50 000 диалогов на запрос, кодировка UTF-8 с необязательным BOM. Поддерживаются multipart/form-data с полем file и application/json с полем data. В multipart формат определяется по имени файла. В JSON объект и массив передаются напрямую, для строки укажите format. Пример тела POST imports/ для создания партии синтетических данных приведён ниже.

~~~json
{
  "name": "Тестовый импорт",
  "owner": "QA",
  "purpose": "eval",
  "consent": true,
  "data": [{"messages":[{"role":"user","content":"Где чек?"},{"role":"assistant","content":"В разделе заказов."}]}]
}
~~~

- JSON принимает объект messages, массив диалогов, обёртку {"data":[...]} или conversations с парами from/value и ролями human/gpt. JSONL содержит по объекту messages в строке.
- CSV распознаёт разделители запятую, точку с запятой и табуляцию. Допустимы user/assistant, question/answer, prompt/response, столбец messages с JSON-массивом либо session_id,role,content с объединением по идентификатору в порядке входа. Для других названий задайте mapping объектом или JSON-строкой, например {"user":"Запрос","assistant":"Ответ","system":"Правила"}. Для всех CSV в архиве применяется одно сопоставление.
- ZIP принимается файлом. Допускается до 100 элементов, до 128 МиБ суммарно после распаковки. Разрешены Store и Deflate. Повторные имена, вложенные архивы, шифрование, ссылки и выход из каталога отклоняются. Данные читаются в памяти.
- Источник имеет одну цель sft или eval. Разрешение выдаётся вместе с источником. Его grant_id совпадает с id источника. Отзыв необратим в интерфейсе. При использовании source_id вместо name, owner, purpose по-прежнему требуется consent.

## Маршруты

| Метод и путь | Параметры и результат |
|---|---|
| GET sources/ | Источники, цели и статус отзыва |
| POST sources/ | name, owner, purpose, consent. Возвращает id и grant_id |
| POST sources/{id}/grants/ | Подтверждение прежней цели через purpose и consent |
| POST grants/{id}/revoke/ | Закрывает доступ к данным и зависимым выпускам |
| POST preview/ | До пяти очищенных примеров без записи |
| POST imports/ | Возвращает 202 и job_id. Проверяйте завершение через jobs |
| POST quality/ и POST index/ | Фоновые задания отчёта и индексации |
| GET jobs/{id}/ | status принимает queued, running, done или failed. Для импорта result.summary содержит counts, formats, by_format, duplicates, quarantine |
| GET sessions/ | limit до 100, after из next, фильтры source, issue, eligible=1 для допуска к индексации |
| GET sessions/{id}/ | Текущая редакция и ETag |
| POST sessions/{id}/revisions/ | messages и заголовок If-Match с точным значением ETag вместе с кавычками |
| POST revisions/{id}/annotations/ | comment для редакции |
| POST revisions/{id}/reviews/ | decision со значением accept, reject или critical от независимого reviewer |
| POST search/ | query длиной до 4096 символов. Ответ содержит id, question, score |
| GET duplicates/ | До 100 пар за раз. Для продолжения передайте after с последним id пары |
| GET builds/ и POST builds/ | История и создание кандидата с description и rate от 10 до 20 |
| POST builds/{id}/validate/ и GET builds/{id}/report/ | Проверка состава и отчёт. Для кандидата доступны ready и очередь queue, если состав актуален |
| POST builds/{id}/release/ и POST builds/{id}/withdraw/ | Контролируемый выпуск и отзыв |
| POST builds/{id}/exports/ | Получить export_id опубликованной сборки |
| GET exports/{id}/download/ | format равен training, csv, json для editor или holdout для reviewer. Перед выдачей заново проверяются права и целостность. В CSV потенциальные формулы получают префикс апостроф |

Ошибки параметров возвращают 400, отсутствие входа или неверный токен — 401, нарушение прав или CSRF — 403, отсутствие объекта — 404, устаревший либо отсутствующий If-Match — 412, нарушение правил обработки — 422. У фоновой операции проверяйте result.error при failed. Формат 202 подтверждает постановку в очередь.

## Эксперименты

- POST experiments/ принимает server (lmstudio или unsloth) и model (идентификатор загруженной модели). Возвращает 202 и id задания.
- GET experiments/ возвращает последние 100 запусков.
- GET experiments/{id}/results/ возвращает статус, после генерации автор получает метрики и ответы, ревьюер получает очередную анонимную пару. После завершения голосования доступны итоговые результаты.
- POST experiments/{id}/votes/ принимает position (число ранее оценённых пар с нуля) и choice (A, B, tie, neither). Для каждого голоса задайте отдельный Idempotency-Key.

## Комплект Google Colab

GET exports/{id}/download/?format=colab доступен редактору для действующего выпуска. Возвращает ZIP с train.ipynb и dataset.zip. Вложенный архив содержит только train.jsonl и validation.jsonl. Ноутбук привязан к байтам архива и обеих выборок по SHA-256. Перед передачей в облако проверьте разрешение на такой способ обработки.
