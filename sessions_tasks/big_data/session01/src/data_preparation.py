"""
Правила обработки иерархических меток, возраста и неполных дат.
"""

import re
from datetime import date

from .config import AGE_GROUPS

MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


def get_age_group(age: int | None) -> str:
    """
    Вернуть группу по наблюдаемому возрасту в полных годах.
    """

    # Не подставляем медиану при группировке, иначе вырастет группа 50-64
    if age is None or not 0 <= age <= 120:
        return AGE_GROUPS[-1]

    # Верхняя граница не входит в интервал, поэтому 18 лет попадает в 18-34
    for index, boundary in enumerate((18, 35, 50, 65)):
        if age < boundary:
            return AGE_GROUPS[index]

    return AGE_GROUPS[4]


def normalize_diagnosis(finding: str | None) -> str:
    """
    Выделить COVID-19 до объединения остальных подтипов пневмонии.
    """

    label = (finding or "").strip().lower()

    # Отсутствие разметки не означает, что на снимке нет находок
    if label in {"", "unknown", "todo"}:
        return "Не уточнено"

    # В иерархии Pneumonia/Viral/COVID-19 сначала проверяем конкретный диагноз
    parts = [part.strip() for part in label.split("/")]

    if any(re.fullmatch(r"covid[- ]?19", part) for part in parts):
        return "COVID-19"

    if "pneumonia" in parts:
        return "Другие пневмонии"

    return {
        "no finding": "Без находок",
        "normal": "Без находок",
        "tuberculosis": "Туберкулез",
    }.get(label, "Прочее")


def parse_period(value: str | None) -> str | None:
    """
    Сохранить точность даты в ISO-строке без подстановки месяца или дня.
    """

    text = (value or "").strip().lower().replace(",", "")

    try:
        # Не добавляем январь к году без месяца, чтобы не создать ложный пик
        if re.fullmatch(r"[1-9]\d{3}", text):
            return text

        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return date.fromisoformat(text).isoformat()

        # Числовые даты в источнике следуют формату США, например 03/16/20
        if re.fullmatch(r"\d{1,2}/\d{1,2}/(\d{2}|\d{4})", text):
            month, day, year = text.split("/")
            return date(
                int(year) + (2000 if len(year) == 2 else 0), int(month), int(day)
            ).isoformat()

        parts = text.split()

        if len(parts) not in (2, 3) or not re.fullmatch(r"\d{4}", parts[-1]):
            return None

        # Приводим записи вида 29 Feb 2020 к тому же порядку, что и Feb 29 2020
        if parts[0].isdigit() and len(parts) == 3:
            parts[0], parts[1] = parts[1], parts[0]

        month_id = MONTHS.index(parts[0][:3]) + 1

        if len(parts) == 2:
            return f"{parts[-1]}-{month_id:02d}"

        return date(int(parts[-1]), month_id, int(parts[1])).isoformat()
    # Ошибочная дата исключает снимок только из временного анализа
    except ValueError:
        return None
