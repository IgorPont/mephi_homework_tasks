"""Сквозная проверка локального сервиса экспериментов без записи в базу."""

import json
from time import monotonic, sleep
from uuid import UUID

import httpx

from ..api.scoring import ARTIFACTS, EXAMPLE
from ..drift.analysis import LIMITS, assign

SERVICE = "http://127.0.0.1:19102"


def verify(client: httpx.Client) -> dict:
    """
    Проверяет сценарии Evidently, A/B и поступление метрик.

    Аргументы:
        - client: HTTP-клиент локального стенда

    Возвращает:
        - Сводка без признаков отдельных участников
    """

    report = client.get(f"{SERVICE}/report").raise_for_status().json()
    if report["system"]["ok"] != 1:
        raise RuntimeError("Ожидание расчета | проверьте logs drift")

    # Инверсия меток не меняет входные данные
    if not (
        report["stable"]["data"] < LIMITS["data"] <= report["shift"]["data"]
        and report["stable"]["concept"]
        < LIMITS["concept"]
        <= report["inverted"]["concept"]
        and report["stable"]["decay"] < LIMITS["decay"] <= report["inverted"]["decay"]
        and report["A"]["labels"] + report["B"]["labels"]
        == report["shadow"]["pairs"]
        == 3000
    ):
        raise ValueError(f"Ошибка контрольного сценария | {report}")

    for scenario in ("stable", "shift"):
        page = client.get(f"{SERVICE}/html/{scenario}").raise_for_status()
        if "text/html" not in page.headers["content-type"] or len(page.content) < 1000:
            raise ValueError(f"Ошибка формирования HTML | {scenario}")

    # Проверяем оба варианта и повторный запрос с прежним идентификатором
    seen = set()
    for number in range(1, 50):
        key = str(UUID(int=number))
        url = f"{SERVICE}/experiment/{key}"
        first = client.post(url, json=EXAMPLE).raise_for_status().json()
        second = client.post(url, json=EXAMPLE).raise_for_status().json()
        if (
            first != second
            or first["arm"] != assign(key)
            or first["version"] != report["versions"][assign(key)]["version"]
            or not 0 <= first["probability"] <= 1
        ):
            raise ValueError("Нарушена маршрутизация A/B")
        seen.add(first["arm"])
        if seen == {"A", "B"}:
            break
    else:
        raise ValueError("Доступна только одна группа")

    result = (
        client.get(
            "http://127.0.0.1:19090/api/v1/query",
            params={"query": 'scoring_monitor{scenario="system",measure="ok"} == 1'},
        )
        .raise_for_status()
        .json()
    )
    if not result["data"]["result"]:
        raise RuntimeError("Ожидание метрик Prometheus")
    client.get(
        "http://127.0.0.1:13000/api/dashboards/uid/scoring-drift"
    ).raise_for_status()
    return report


def main() -> None:
    """
    Дожидается старта сервисов и сохраняет локальную сводку.

    Аргументы:
        - Нет

    Возвращает:
        - None при успешной проверке
    """

    deadline = monotonic() + 180
    with httpx.Client(timeout=10, trust_env=False) as client:
        while True:
            try:
                result = verify(client)
                break
            except (httpx.HTTPError, RuntimeError) as error:
                if monotonic() >= deadline:
                    raise
                print(f"Ожидание | {error}", flush=True)
                sleep(5)

    output = json.dumps(result, indent=4, ensure_ascii=False, allow_nan=False)
    (ARTIFACTS / "drift.json").write_text(output + "\n", encoding="utf-8")
    print(output)
    print("Evidently | A/B | Shadow | Prometheus | Grafana | OK")


if __name__ == "__main__":
    main()
