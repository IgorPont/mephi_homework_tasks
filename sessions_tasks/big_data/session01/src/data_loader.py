"""
Проверка небольшого CSV на драйвере и передача строк в Spark.
"""

import csv
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession

# Проверяем только поля, от которых зависят фильтры, ключи и расчеты
REQUIRED_COLUMNS = {
    "patientid", "folder", "filename", "age", "sex",
    "finding", "view", "date", "modality",
}


def read_metadata(path: Path) -> tuple[list[str], list[tuple[str | None, ...]]]:
    """
    Прочитать CSV без преобразования ID и проверить структуру до запуска задач.
    """

    if not path.is_file():
        raise FileNotFoundError(f"Загрузите metadata.csv по инструкции README в {path}")

    # Передаем обработку переносов строк парсеру CSV, включая поля в кавычках
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)

        header = next(reader, [])

        # У последнего столбца исходного файла нет имени, но он нужен для аудита
        columns = [name.strip() or f"unnamed_{i}" for i, name in enumerate(header)]

        # В Spark имена, отличающиеся лишь регистром, могут стать неоднозначными
        if len(set(map(str.lower, columns))) != len(columns):
            raise ValueError("Повторяющиеся имена столбцов CSV")

        missing = REQUIRED_COLUMNS.difference(columns)

        if missing:
            raise ValueError(f"Не хватает столбцов CSV: {sorted(missing)}")

        rows = []

        for row in reader:
            if not row:
                continue

            # Останавливаем загрузку, чтобы не принять сдвиг полей за пропуски
            if len(row) != len(columns):
                raise ValueError(
                    f"Строка {reader.line_num}: ожидалось {len(columns)} полей, "
                    f"получено {len(row)}"
                )

            # Сохраняем буквенные суффиксы ID, а пустые строки приводим к NULL
            rows.append(tuple(value.strip() or None for value in row))

    if not rows:
        raise ValueError("В CSV нет записей")

    return columns, rows


def load_metadata(spark: "SparkSession", path: Path) -> "DataFrame":
    """
    Задать строковую схему, в том числе для полностью пустых столбцов.
    """

    # Для проверки CSV и запуска тестов достаточно стандартной библиотеки
    from pyspark.sql.types import StringType, StructField, StructType

    columns, rows = read_metadata(path)
    # Тип пустого столбца нельзя надежно определить по значениям
    schema = StructType([StructField(name, StringType()) for name in columns])

    return spark.createDataFrame(rows, schema)
