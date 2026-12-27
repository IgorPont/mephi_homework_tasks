"""
Сборка отчета по результатам этапов 1.1-1.4.1 без повторного обучения.

Запуск из директории ml_model_deployment:
    python -m models.benchmark_report
"""

import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from string import Template
from tempfile import TemporaryDirectory

from .benchmark_figures import ENGINES, render

BASE_DIR = Path(__file__).resolve().parents[1]
SOURCES = (
    "training",
    "benchmark_torch",
    "validation_onnx",
    "validation_int8",
    "load_test",
    "sustained_load",
)


def number(value: float, digits: int = 0) -> str:
    """
    Форматирует число для русскоязычной таблицы.

    Аргументы:
        - value: значение метрики
        - digits: число знаков после запятой

    Возвращает:
        - str: число с разделителями разрядов
    """

    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def table(header: str, rows: list) -> str:
    """
    Выравнивает числовые столбцы Markdown по правому краю.

    Аргументы:
        - header: названия столбцов через вертикальную черту
        - rows: строки одинаковой ширины

    Возвращает:
        - str: таблица для GitHub
    """

    columns = header.split("|")
    if any(len(row) != len(columns) for row in rows):
        raise ValueError("Ширина строки не совпадает с заголовком таблицы")

    values = [columns, ["---"] + ["---:"] * (len(columns) - 1), *rows]

    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in values)


def read_reports(directory: Path) -> dict:
    """
    Отсекает несовместимые версии моделей и неполные эксперименты.

    Аргументы:
        - directory: каталог с шестью JSON-отчетами

    Возвращает:
        - dict: данные для построения таблиц и графиков

    Исключения:
        - ValueError при несогласованных данных или незавершенном тесте
    """

    reports = {
        key: json.loads((directory / f"{key}.json").read_text(encoding="utf-8"))
        for key in SOURCES
    }
    train, devices, fp, quant, load, sustained = reports.values()

    # Отчет можно собрать из Git без файлов весов и доступа к DVC
    hashes = load["model_sha256"]
    if (
        any(
            r["dataset_sha256"] != train["sha256"]
            or r["threshold"] != train["threshold"]
            for r in (fp, quant, load, sustained)
        )
        or not (
            fp["onnx_sha256"]
            == hashes["fp32"]
            == quant["fp32_sha256"]
            == sustained["onnx_sha256"]
        )
        or hashes["int8"] != quant["int8_sha256"]
        or train["features"] != fp["features"]
        or train["test"] != fp["torch_metrics"]
        or any(
            v != train["torch"]
            for v in (devices["torch"], load["torch"], fp["versions"]["torch"])
        )
        or any(
            v != load["onnxruntime"]
            for v in (
                fp["versions"]["onnxruntime"],
                quant["onnxruntime"],
                sustained["onnxruntime"],
            )
        )
        or any(r["platform"] != load["platform"] for r in (devices, quant, sustained))
    ):
        raise ValueError("Несовместимые модели, выборки, пороги или окружения")

    # Фиксируем протокол именно для отчета v3
    if (
        train["model"] != "v3"
        or len(train["features"]) != 23
        or sustained["seconds"] <= 10
        or any(
            r["batch"] != r["benchmark"]["int8"]["batch"]
            or r["test"]["rows"] != train["rows"][2]
            for r in quant["batches"]
        )
        or any(r["onnx"]["batch"] != r["torch"]["batch"] for r in fp["batches"])
        or any(
            (r["warmup"], r["repeats"]) != (devices["warmup"], devices["repeats"])
            for r in (fp, quant)
        )
        or fp["comparison"]["rows"] != train["rows"][2]
        or any(r["test_rows"] != train["rows"][2] for r in (load, sustained))
        or any(r["threads"] != 1 for r in (devices, fp, quant, sustained))
        or any(r["batch"] != 1 for r in (load, sustained))
        or sorted(r["batch"] for r in quant["batches"]) != [1, 32, 256]
        or sorted(r["torch"]["batch"] for r in fp["batches"]) != [1, 32, 256]
        or not isinstance(devices["results"]["cpu"], list)
        or any(
            sorted(r["batch"] for r in series) != [1, 32, 256]
            for series in devices["results"].values()
            if isinstance(series, list)
        )
    ):
        raise ValueError("Изменился протокол экспериментов v3")

    # Не допускаем дубли сценариев и потерю повторов при агрегации
    expected = set(product(ENGINES, (1, 2, 4), (1, 2, 4, 8, 16)))
    actual = [(r["model"], r["threads"], r["clients"]) for r in load["results"]]
    levels = (1, 4, 8, 16)
    runs = [(r["repeat"], r["clients"]) for r in sustained["results"]]

    if (
        len(actual) != len(expected)
        or set(actual) != expected
        or sorted(sustained["clients"]) != list(levels)
        or sustained["repeats"] < 2
        or sorted(runs) != list(product(range(1, sustained["repeats"] + 1), levels))
        or sum(r["requests"] for r in sustained["results"])
        != sustained["total_requests"]
        or any(r["duration_s"] < sustained["seconds"] for r in sustained["results"])
        or any(
            r["requests"] != load["passes"] * load["test_rows"] for r in load["results"]
        )
    ):
        raise ValueError("Неполная матрица нагрузочных тестов")

    for experiment in (load, sustained):
        if experiment["total_errors"] or any(
            r["errors"] or r["p99_ms"] is None or r["rps"] <= 0
            for r in experiment["results"]
        ):
            raise ValueError("Проверьте ошибки нагрузки и наличие P99")

    return reports


def build_markdown(reports: dict) -> str:
    """
    Рассчитывает производные показатели из отдельных прогонов.

    Аргументы:
        - reports: проверенные исходные отчеты

    Возвращает:
        - str: Markdown с относительными ссылками на графики и источники
    """

    train, devices, fp, quant, load, sustained = (reports[key] for key in SOURCES)
    batches = sorted(quant["batches"], key=lambda r: r["batch"])
    pairs = sorted(fp["batches"], key=lambda r: r["torch"]["batch"])
    rows = load["results"]
    runs = sustained["results"]
    n = number

    # Оцениваем размер пакета и число параллельных клиентов раздельно
    values = {
        "rows": " | ".join(map(n, train["rows"])),
        "total": n(sum(train["rows"])),
        "seed": train["seed"],
        "epoch": train["epoch"],
        "threshold": n(train["threshold"], 8),
        "platform": load["platform"],
        "cpus": load["logical_cpus"],
        "python": load["python"],
        "torch": load["torch"],
        "ort": load["onnxruntime"],
        "onnx": fp["versions"]["onnx"],
        "opset": fp["opset"],
        "device_runs": devices["repeats"],
        "device_warmup": devices["warmup"],
        "load_count": n(sum(r["requests"] for r in rows)),
        "load_rows": n(rows[0]["requests"]),
        "load_warmup": load["warmup_per_client"],
        "repeats": sustained["repeats"],
        "seconds": sustained["seconds"],
        "requests": n(sustained["total_requests"]),
        "interval": n(sustained["rss_interval_s"] * 1000),
        "overflow": n(sum(r["latency_overflow"] for r in runs)),
        "overflow_ms": n(sustained["overflow_ms"]),
        "bin_ns": sustained["latency_bin_ns"],
        "sources": "\n".join(
            f"- [{key}.json](../artifacts/{key}.json)" for key in SOURCES
        ),
        "sha": train["sha256"],
        "graph": fp["onnx_sha256"],
        "fp_size": n(quant["fp32_bytes"]),
        "int_size": n(quant["int8_bytes"]),
        "reduction": n(100 * (1 - quant["int8_bytes"] / quant["fp32_bytes"]), 2),
        "quality_status": "пройдены" if quant["quality_passed"] else "не пройдены",
        "max_error": f"{fp['comparison']['max_abs_error']:.3g}",
        "mean_error": f"{fp['comparison']['mean_abs_error']:.3g}",
        "atol": fp["atol"],
        "changes": fp["comparison"]["class_mismatches"],
        "single_changes": batches[0]["test"]["class_mismatches"],
        "large_changes": batches[-1]["test"]["class_mismatches"],
        "max_shift": n(
            100 * max(b["test"]["int8_vs_single"]["max_abs_error"] for b in batches), 2
        ),
        "export_ratio": n(pairs[0]["speedup_p50"], 2),
        "unavailable": ", ".join(
            k.upper() for k, v in devices["results"].items() if not isinstance(v, list)
        )
        or "нет",
    }

    # При сравнении качества используем режим одиночной заявки
    metrics = ["roc_auc", "average_precision", "precision", "recall", "f1"]
    quality = [train["test"], fp["onnx_metrics"], batches[0]["test"]["int8"]]
    values["quality"] = table(
        "Модель|ROC-AUC|AP|Precision|Recall|F1",
        [
            [name, *(n(score[k], 6) for k in metrics)]
            for name, score in zip(ENGINES.values(), quality, strict=True)
        ],
    )
    values["devices"] = table(
        "Устройство|Пакет|P50, мкс|P95, мкс|P99, мкс|Строк в секунду",
        [
            [
                key.upper(),
                r["batch"],
                *(n(1000 * r[k], 3) for k in ("p50_ms", "p95_ms", "p99_ms")),
                n(r["rows_per_second"]),
            ]
            for key, series in devices["results"].items()
            if isinstance(series, list)
            for r in series
        ],
    )
    values["conversion"] = table(
        "Пакет|PyTorch, мкс|FP32, мкс|Ускорение FP32",
        [
            [
                r["torch"]["batch"],
                n(1000 * r["torch"]["p50_ms"], 3),
                n(1000 * r["onnx"]["p50_ms"], 3),
                n(r["speedup_p50"], 2),
            ]
            for r in pairs
        ],
    )
    values["optimization"] = table(
        "Пакет|FP32, мкс|INT8, мкс|Ускорение INT8",
        [
            [
                r["batch"],
                n(1000 * r["benchmark"]["fp32"]["p50_ms"], 3),
                n(1000 * r["benchmark"]["int8"]["p50_ms"], 3),
                n(r["benchmark"]["speedup_p50"], 2),
            ]
            for r in batches
        ],
    )
    values["decisions"] = table(
        "Пакет|0 -> 1|1 -> 0|Всего к FP32|Доля, %|К одиночному INT8",
        [
            [
                r["batch"],
                t["zero_to_one"],
                t["one_to_zero"],
                t["class_mismatches"],
                n(100 * t["observed"]["mismatch_rate"], 3),
                t["int8_vs_single"]["class_mismatches"],
            ]
            for r in batches
            for t in [r["test"]]
        ],
    )

    # Считаем победы по пропускной способности только в одинаковых условиях
    grid = {(r["model"], r["threads"], r["clients"]): r for r in rows}
    clients = [1, 2, 4, 8, 16]
    values["wins"] = sum(
        grid["fp32", t, c]["rps"] == max(grid[k, t, c]["rps"] for k in ENGINES)
        for t, c in product((1, 2, 4), clients)
    )
    values["load"] = table(
        "Модель|Потоков|1 клиент|2 клиента|4 клиента|8 клиентов|16 клиентов",
        [
            [ENGINES[key], t, *(n(grid[key, t, c]["rps"]) for c in clients)]
            for key, t in product(ENGINES, (1, 2, 4))
        ],
    )
    values["resources"] = table(
        "Модель|P50, мкс|P95, мкс|P99, мкс|Ядра CPU|RSS, МиБ",
        [
            [
                ENGINES[key],
                *(n(1000 * r[k], 3) for k in ("p50_ms", "p95_ms", "p99_ms")),
                n(r["cpu_cores"], 2),
                n(r["rss_sampled_peak_mib"], 2),
            ]
            for key in ENGINES
            for r in [grid[key, 1, 1]]
        ],
    )

    # Независимо пересчитываем разброс по отдельным повторам
    summary = []
    grouped = {
        c: [r for r in runs if r["clients"] == c] for c in sorted(sustained["clients"])
    }
    for c, group in grouped.items():
        rates = [r["rps"] for r in group]
        summary.append(
            [
                c,
                n(min(rates)),
                n(mean(rates)),
                n(max(rates)),
                n(100 * stdev(rates) / mean(rates), 2),
                n(max(r["p99_ms"] for r in group), 4),
                n(mean(r["cpu_cores"] for r in group), 2),
                n(max(r["rss_sampled_peak_mib"] for r in group), 2),
            ]
        )
    values["stability"] = table(
        "Клиенты|Мин. RPS|Средний RPS|Макс. RPS|CV, %|Худший P99, мс|Ядра CPU|RSS, МиБ",
        summary,
    )
    values["rps_delta"] = n(
        100
        * (
            mean(r["rps"] for r in grouped[16]) / mean(r["rps"] for r in grouped[4]) - 1
        ),
        2,
    )
    values["tail_ratio"] = n(
        max(r["p99_ms"] for r in grouped[16]) / max(r["p99_ms"] for r in grouped[4]), 2
    )
    values["rss_delta"] = n(
        max(
            abs(b[-1][1] - next(y for t, y in b if t >= 10))
            for r in runs
            for b in [r["rss_time_s_mib"]]
        ),
        3,
    )

    # Выбор FP32 зависит от фактического результата последнего прогона
    best = max(ENGINES, key=lambda key: grid[key, 1, 1]["rps"])
    values["online"] = n(grid["fp32", 1, 1]["rps"])
    values["best_engine"] = ENGINES[best]
    values["recommendation"] = (
        "Для первого запуска API выбран ONNX FP32 с одним потоком на операцию."
        if best == "fp32" and not values["changes"] and pairs[0]["speedup_p50"] > 1
        else "Выбор движка требует повторного анализа качества и задержек."
    )
    template = Path(__file__).with_name("benchmark.md.template")

    return Template(template.read_text(encoding="utf-8")).substitute(values)


def run(directory: Path = BASE_DIR) -> Path:
    """
    Обновляет только файлы отчета после успешной сборки во временном каталоге.

    Аргументы:
        - directory: корень задания с каталогом artifacts

    Возвращает:
        - Path: путь к готовому документу
    """

    reports = read_reports(directory / "artifacts")
    markdown = build_markdown(reports)
    docs = directory / "docs"

    with TemporaryDirectory(dir=directory) as temporary:
        stage = Path(temporary)
        render(reports, stage)
        page = stage / "BENCHMARK.md"
        page.write_text(markdown, encoding="utf-8")

        # Не затрагиваем другие документы и изображения проекта
        figures = docs / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        for image in stage.glob("*.png"):
            image.replace(figures / image.name)

        page.replace(docs / page.name)

    return docs / "BENCHMARK.md"


if __name__ == "__main__":
    print(f"Отчет сформирован | {run()}")
