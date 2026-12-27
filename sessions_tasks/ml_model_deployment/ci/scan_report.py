"""Краткий отчет Trivy с путями к пакетам без содержимого найденных секретов."""

import json
import sys
from pathlib import Path


def summarize(report: dict) -> int:
    """
    Выводит расположение зависимостей внутри проверенного образа.

    Аргументы:
        - report: результат trivy image в формате JSON

    Возвращает:
        - Количество обнаруженных проблем
    """

    results = report.get("Results")
    if not results or not any(item.get("Type") == "python-pkg" for item in results):
        raise ValueError("Отсутствуют результаты сканирования пакетов Python")

    count = 0
    for item in results:
        # Для встроенных библиотек важен путь, а не только имя пакета
        for issue in item.get("Vulnerabilities") or []:
            print(
                issue["Severity"],
                issue["VulnerabilityID"],
                issue["PkgName"],
                issue["InstalledVersion"],
                issue.get("FixedVersion") or "-",
                issue.get("PkgPath") or item["Target"],
                sep=" | ",
            )
            count += 1

        # В журнал нельзя передавать Match и фрагменты исходного файла
        for secret in item.get("Secrets") or []:
            print("Секрет", secret["RuleID"], item["Target"], sep=" | ")
            count += 1

    print(f"Trivy | Найдено проблем {count}")
    return count


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sys.exit(1 if summarize(data) else 0)
