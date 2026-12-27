"""
Графики для отчета о кредитном скоринге без запуска графического интерфейса.
"""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

# Цвет модели сохраняется при переходе между экспериментами
NAVY = "#19324D"
TEAL = "#00796E"
ORANGE = "#C45420"
BLUE = "#3464B0"
COLORS = (NAVY, TEAL, ORANGE, BLUE)
ENGINES = {"torch": "PyTorch", "fp32": "ONNX FP32", "int8": "ONNX INT8"}


def chart(number: int, title: str, subtitle: str, panels: int = 1) -> Figure:
    """
    Создает общую рамку графика с заголовком и единицами измерения.

    Аргументы:
        - number: номер иллюстрации
        - title: основной заголовок
        - subtitle: условия эксперимента
        - panels: количество осей по горизонтали

    Возвращает:
        - Figure: фигура с подготовленными осями
    """

    figure = Figure(figsize=(11, 5), dpi=144, facecolor="white")
    figure.subplots(1, panels)
    figure.subplots_adjust(left=0.095, right=0.965, top=0.71, bottom=0.14, wspace=0.32)

    # Выделяем контекст опыта вне области данных
    figure.text(0.035, 0.9, f"{number:02d}", color=TEAL, weight="bold", size=17)
    figure.text(0.095, 0.9, title, size=17, weight="bold", color=NAVY)
    figure.text(0.095, 0.825, subtitle, size=11, color="#465C70")

    for axis in figure.axes:
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=7, labelsize=10, colors=NAVY)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#E0E7EF")
        axis.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:g}".replace(".", ","))
        )

    return figure


def bars(axis, labels: list, series: dict, colors: tuple, digits: int = 1) -> None:
    """
    Строит сгруппированные столбцы с числовыми подписями.

    Аргументы:
        - axis: область построения
        - labels: категории по горизонтали
        - series: значения по названиям серий
        - colors: цвета серий
        - digits: число знаков после запятой

    Возвращает:
        - None
    """

    width = 0.8 / len(series)
    positions = np.arange(len(labels))

    for index, (name, values) in enumerate(series.items()):
        offset = (index - (len(series) - 1) / 2) * width
        group = axis.bar(
            positions + offset, values, width * 0.93, color=colors[index], label=name
        )
        axis.bar_label(
            group,
            labels=[f"{v:.{digits}f}".replace(".", ",") for v in values],
            padding=4,
            fontsize=9,
            color=NAVY,
        )

    # Оставляем место над столбцами для прямых подписей
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, max(max(v) for v in series.values()) * 1.18 or 1)
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=4)


def render(reports: dict, directory: Path) -> None:
    """
    Строит восемь графиков по тем же данным, что и таблицы отчета.

    Аргументы:
        - reports: проверенные результаты шести экспериментов
        - directory: временная директория PNG

    Возвращает:
        - None
    """

    def save(figure: Figure, name: str) -> None:
        """
        Сохраняет график без метки времени.

        Аргументы:
            - figure: подготовленная фигура
            - name: имя файла без расширения

        Возвращает:
            - None
        """

        figure.savefig(directory / f"{name}.png", metadata={"Software": "Matplotlib"})
        figure.clear()

    fp = reports["validation_onnx"]
    quant = reports["validation_int8"]
    load = reports["load_test"]["results"]
    sustained = reports["sustained_load"]
    batches = sorted(quant["batches"], key=lambda row: row["batch"])
    labels = [str(row["batch"]) for row in batches]

    # Малые различия оценок видны в таблице с шестью знаками после запятой
    fig = chart(
        1,
        "Качество на тестовой выборке",
        "Вероятность дефолта | Одна заявка за вызов | Единый порог",
    )
    scores = [fp["torch_metrics"], fp["onnx_metrics"], batches[0]["test"]["int8"]]
    metrics = ["roc_auc", "average_precision", "precision", "recall", "f1"]
    axis = fig.axes[0]
    for index, (name, values) in enumerate(zip(ENGINES.values(), scores, strict=True)):
        axis.bar(
            np.arange(5) + (index - 1) * 0.25,
            [values[k] for k in metrics],
            width=0.23,
            color=COLORS[index],
            label=name,
        )
    axis.set_xticks(range(5), ["ROC-AUC", "AP", "Precision", "Recall", "F1"])
    axis.set_ylim(0, 1)
    axis.legend(frameon=False, ncol=3, loc="upper right")
    save(fig, "model_quality")

    fig = chart(
        2,
        "Сравнение CPU и ускорителей",
        "PyTorch | Медианная задержка пакета, мкс | По горизонтали - размер пакета",
    )
    devices = reports["benchmark_torch"]["results"]
    series = {
        key.upper(): [
            1000 * r["p50_ms"] for r in sorted(rows, key=lambda x: x["batch"])
        ]
        for key, rows in devices.items()
        if isinstance(rows, list)
    }
    bars(fig.axes[0], labels, series, COLORS)
    save(fig, "cpu_gpu_latency")

    # Каждая пара измерялась отдельно на одном потоке CPU
    fig = chart(
        3,
        "Задержка до и после преобразования",
        "P50, мкс | Слева - экспорт, справа - квантизация | Ось X - размер пакета",
        2,
    )
    pairs = sorted(fp["batches"], key=lambda row: row["torch"]["batch"])
    bars(
        fig.axes[0],
        labels,
        {
            "PyTorch": [1000 * r["torch"]["p50_ms"] for r in pairs],
            "ONNX FP32": [1000 * r["onnx"]["p50_ms"] for r in pairs],
        },
        (NAVY, TEAL),
    )
    bars(
        fig.axes[1],
        labels,
        {
            "ONNX FP32": [1000 * r["benchmark"]["fp32"]["p50_ms"] for r in batches],
            "ONNX INT8": [1000 * r["benchmark"]["int8"]["p50_ms"] for r in batches],
        },
        (TEAL, ORANGE),
    )
    save(fig, "inference_latency")

    fig = chart(
        4,
        "Размер сериализованного графа",
        "ONNX | Размер файла в КиБ | Потребление памяти процесса измеряется отдельно",
    )
    axis = fig.axes[0]
    sizes = [quant[key + "_bytes"] / 1024 for key in ("fp32", "int8")]
    group = axis.barh(["FP32", "INT8"], sizes, color=[TEAL, ORANGE], height=0.55)
    axis.set_yticks([0, 1], ["ONNX FP32", "ONNX INT8"])
    axis.invert_yaxis()
    axis.grid(False)
    axis.grid(axis="x", color="#E0E7EF")
    axis.set_xlim(0, max(sizes) * 1.2)
    axis.bar_label(
        group, labels=[f"{v:.2f}".replace(".", ",") for v in sizes], padding=6
    )
    save(fig, "model_size")

    # Карта сравнения движков при одинаковом числе вычислительных потоков
    clients = sorted({row["clients"] for row in load})
    matrix = {(r["model"], r["threads"], r["clients"]): r for r in load}
    fig = chart(
        5,
        "Пропускная способность трех моделей",
        "Тысяч запросов в секунду | Один поток CPU | По горизонтали - число клиентов",
    )
    bars(
        fig.axes[0],
        clients,
        {
            name: [matrix[key, 1, n]["rps"] / 1000 for n in clients]
            for key, name in ENGINES.items()
        },
        COLORS,
    )
    save(fig, "throughput")

    fig = chart(
        6,
        "Влияние вычислительных потоков",
        "ONNX FP32 | Тысяч запросов в секунду | По горизонтали - число клиентов",
    )
    bars(
        fig.axes[0],
        clients,
        {
            f"Потоков: {t}": [matrix["fp32", t, n]["rps"] / 1000 for n in clients]
            for t in (1, 2, 4)
        },
        (TEAL, BLUE, NAVY),
    )
    save(fig, "concurrency")

    # Показываем каждый повтор, чтобы среднее не скрывало разброс
    rows = sustained["results"]
    levels = sorted(sustained["clients"])
    fig = chart(
        7,
        "Повторяемость нагрузки ONNX FP32",
        "Точки - отдельные запуски | По горизонтали - число клиентов",
        2,
    )
    for axis, key, scale, unit in zip(
        fig.axes,
        ("rps", "p99_ms"),
        (1000, 1),
        ("Тысяч запросов в секунду", "P99, мс"),
        strict=True,
    ):
        for index, n in enumerate(levels):
            values = [r[key] / scale for r in rows if r["clients"] == n]
            axis.scatter(
                index + np.linspace(-0.15, 0.15, len(values)),
                values,
                color=COLORS[index],
                clip_on=False,
                s=45,
            )
        axis.set_xticks(range(len(levels)), levels)
        axis.set_xlim(-0.5, len(levels) - 0.5)
        axis.set_ylim(bottom=0)
        axis.margins(y=0.1)
        axis.set_title(unit, loc="left", color=NAVY, fontsize=11, pad=10)
    save(fig, "sustained_load")

    fig = chart(
        8,
        "Память процесса во время нагрузки",
        "RSS, МиБ | Ось X - время, с | Каждая линия соответствует одному запуску",
    )
    axis = fig.axes[0]
    for index, n in enumerate(levels):
        for row in rows:
            if row["clients"] == n:
                x, y = np.asarray(row["rss_time_s_mib"]).T
                axis.plot(
                    x,
                    y,
                    color=COLORS[index],
                    lw=1.6,
                    alpha=0.85,
                    label=f"Клиентов: {n}" if row["repeat"] == 1 else None,
                )
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=4)
    axis.margins(x=0.01, y=0.1)
    save(fig, "memory_usage")
