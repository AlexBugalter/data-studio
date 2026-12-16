import json
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant", "system"]
    content: str = Field(max_length=16000)

    @field_validator("content")
    @classmethod
    def valid(cls, value):
        value = re.sub(r"[\u200b\ufeff\u00ad]", "", value)
        if not value.strip():
            raise ValueError("empty")
        value.encode("utf-8")
        if "\x00" in value:
            raise ValueError("invalid")
        return unicodedata.normalize(
            "NFC", value.replace("\r\n", "\n").replace("\r", "\n")
        )


class Chat(BaseModel):
    model_config = ConfigDict(extra="forbid")
    messages: list[Message] = Field(min_length=1, max_length=64)


RULES = {
    "EMAIL": r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.\w+",
    "TOKEN": r"\b(?:sk-[\w.-]{6,}|(bearer\s+|(?:access[_-]?token|token|password|пароль|api[_-]?key|secret)\s*[:=]\s*['\"]?)[^\s&'\"<>]{3,}|token[_-][\w.-]{6,})",
    "CARD": r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)",
    "ID": r"\b(?:инн|іпн|tax id)\s*[:=]?\s*\d{8,12}\b",
    "PHONE": r"(?<!\w)\+?\d(?:[ ()-]*\d){9,14}(?!\d)",
    "IP": r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])",
    "PERSON": r"(\b(?:зовут|звати|my name is|фио|піб)[ \t]*:?[ \t]+)[^\n,;.!?]+",
    "ADDRESS": r"\b(?:ул\.|вул\.|улица|вулиця)\s*[^,\n]+,\s*\d+\w*",
}
MARKER = re.compile(r"\[(" + "|".join(RULES) + r")_(\d+)\]")


def scrub(data):
    used = {n for msg in data for _, n in MARKER.findall(msg["content"])}
    mapping = {}
    for msg in data:
        for label, pattern in PATTERNS:

            def mask(match, label=label):
                prefix = (match.group(1) or "") if label in ("PERSON", "TOKEN") else ""
                value = match.group()[len(prefix) :]
                if MARKER.fullmatch(value):
                    return match.group()
                key = (label, value)
                if key not in mapping:
                    n = len(mapping) + 1
                    while str(n) in used:
                        n += 1
                    used.add(str(n))
                    mapping[key] = f"[{label}_{n}]"
                return prefix + mapping[key]

            msg["content"] = pattern.sub(mask, msg["content"])
    return len(mapping)


PATTERNS = [(name, re.compile(rule, re.IGNORECASE)) for name, rule in RULES.items()]
REASONS = {
    "json": "Повреждённый JSON",
    "empty": "Пустое сообщение",
    "role": "Неизвестная роль",
    "type": "Неверный тип или размер",
    "missing": "Нет обязательного поля",
    "duplicate": "Точная копия",
    "similar": "Похожий вопрос",
    "order": "Порядок ролей",
    "masked": "Данные скрыты",
    "": "Без замечаний",
}
BLOCKED = {"json", "empty", "role", "type", "missing", "duplicate"}


def parse(raw):
    try:
        chat = Chat.model_validate(json.loads(raw))
    except ValidationError as error:
        code = error.errors(include_input=False)[0]["type"]
        return (
            [],
            {"literal_error": "role", "missing": "missing", "value_error": "empty"}.get(
                code, "type"
            ),
            0,
        )
    except (ValueError, RecursionError):
        return [], "json", 0
    data = chat.model_dump()["messages"]
    count = scrub(data)
    roles = [m["role"] for m in data]
    if roles[0] == "system":
        roles.pop(0)
    valid = roles and roles == ["user", "assistant"] * (len(roles) // 2)
    return data, (("masked" if count else "") if valid else "order"), count


def encode(data):
    return json.dumps({"messages": data}, ensure_ascii=False, separators=(",", ":"))
