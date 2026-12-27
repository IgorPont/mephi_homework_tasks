"""
Схемы проектной инфраструктуры кредитного скоринга для отчета Terraform.
"""

from ipaddress import IPv4Network
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle

NAVY = "#102B46"
TEAL = "#006D68"
BLUE = "#2056A4"
SLATE = "#455F77"
COLORS = (BLUE, TEAL, "#884611")


def canvas(number: int, title: str, subtitle: str) -> Axes:
    """
    Готовит общую сетку и заголовок схемы.

    Аргументы:
        - number: порядковый номер рисунка
        - title: название схемы
        - subtitle: границы интерпретации данных

    Возвращает:
        - Область рисунка с координатами от левого верхнего угла
    """

    figure = Figure(figsize=(13, 6), facecolor="#F5F8FC")
    ax = figure.add_axes((0, 0, 1, 1), xlim=(0, 130), ylim=(60, 0))
    ax.axis("off")

    # Единая шкала позволяет точно располагать подписи и соединители
    ax.text(
        4,
        5,
        f"КРЕДИТНЫЙ СКОРИНГ   |   ИНФРАСТРУКТУРА   |   0{number}",
        color=TEAL,
        weight="bold",
        size=10,
    )
    ax.text(4, 11, title, size=23, color=NAVY, weight="bold")
    ax.text(4, 15, subtitle, size=12, color=SLATE)
    return ax


def card(ax: Axes, x: float, y: float, label: str, detail: str, color: str) -> None:
    """
    Рисует компонент с кратким описанием.

    Аргументы:
        - ax: область рисунка
        - x, y: координаты левого верхнего угла
        - label: название компонента
        - detail: назначение компонента
        - color: цвет группы

    Возвращает:
        - None
    """

    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            35,
            9.5,
            boxstyle="round,pad=0.1,rounding_size=0.9",
            fc="white",
            ec="#CDDAE8",
        )
    )
    ax.add_patch(Rectangle((x, y + 1), 0.45, 7.5, color=color))
    ax.text(x + 1.6, y + 3.9, label, size=13, weight="bold", color=color)
    ax.text(x + 1.6, y + 7.3, detail, size=11, color=NAVY)


def diagram(directory: Path, modules: bool) -> None:
    """
    Показывает зависимости модулей или потоки облачной архитектуры.

    Аргументы:
        - directory: каталог PNG
        - modules: выбрать схему Terraform вместо облачных сервисов

    Возвращает:
        - None
    """

    if modules:
        ax = canvas(
            3,
            "Зависимости Terraform",
            "Стрелка показывает передачу параметра. Имя бакета состояния передается при инициализации.",
        )
        rows = [
            (
                "bootstrap",
                "Отдельный корневой проект",
                "storage | state",
                "Имя бакета состояния",
                "Backend S3",
                "Ключ выбранного окружения",
            ),
            (
                "network",
                "VPC, подсети и CIDR",
                "kubernetes",
                "Идентификатор кластера",
                "monitoring",
                "Панели Kubernetes",
            ),
            (
                "Основной проект",
                "Окружение и каталог",
                "storage | dvc",
                "Имя бакета моделей",
                "monitoring",
                "Панели Object Storage",
            ),
        ]
        filename = "terraform_modules.png"
    else:
        ax = canvas(
            1,
            "Облачная архитектура",
            "Целевая схема для одного окружения. Доставка моделей и приложение относятся к следующим этапам.",
        )
        rows = [
            (
                "Автоматизация",
                "Terraform | клиент backend",
                "Object Storage",
                "Версии состояния Terraform",
                "Восстановление",
                "Предыдущие версии до 90 дней",
            ),
            (
                "Обучение",
                "Публикация модели ONNX",
                "Бакет DVC",
                "Версии и артефакты модели",
                "Managed Kubernetes",
                "Доставка модели для API",
            ),
            (
                "Kubernetes и DVC",
                "Метрики ресурсов",
                "Monium",
                "Два дашборда на окружение",
                "Наблюдатель",
                "Чтение метрик и дашбордов",
            ),
        ]
        filename = "cloud_architecture.png"

    # Разделяем потоки состояния, артефактов и телеметрии
    for index, row in enumerate(rows):
        y = 19 + 13.2 * index
        for column, x in enumerate((4, 47.5, 91)):
            card(ax, x, y, row[column * 2], row[column * 2 + 1], COLORS[index])
            if column < 2:
                ax.annotate(
                    "",
                    (x + 43, y + 4.75),
                    (x + 35.5, y + 4.75),
                    arrowprops={"arrowstyle": "-|>", "color": COLORS[index], "lw": 1.8},
                )

    ax.figure.savefig(directory / filename, dpi=160)


def tables(directory: Path, topology: dict) -> None:
    """
    Формирует схемы подсетей и разрешений IAM.

    Аргументы:
        - directory: каталог изображений
        - topology: проверенные параметры сети для двух окружений

    Возвращает:
        - None
    """

    # Номера подсетей совпадают с привязкой зон в network/main.tf
    zones = ("ru-central1-a", "ru-central1-b", "ru-central1-d")
    names = ("staging", "production")
    network = [("Сегмент", "Staging", "Production")]
    for index, zone in enumerate(zones):
        row = []
        for name in names:
            profile = topology[name]
            subnet = IPv4Network(profile["nodes"])
            row.append(
                f"{subnet[index*256]}/24"
                if zone in profile["zones"]
                else "Не используется"
            )
        network.append((zone, *row))

    for key, title in (("pods", "Pod"), ("services", "Service")):
        network.append((title, *(topology[name][key] for name in names)))

    # Область назначения важна для различения ролей чтения и записи
    permissions = [
        ("Клиент", "Роль", "Область"),
        ("Мастер", "k8s.clusters.agent", "Каталог"),
        ("Узлы", "container-registry.images.puller", "Каталог"),
        ("Terraform", "storage.uploader", "Бакет состояния"),
        ("Обучение", "storage.uploader", "Бакет DVC"),
        ("Доставка", "storage.viewer", "Бакет DVC"),
        ("Мониторинг", "monium.metrics.reader + monium.dashboards.viewer", "Каталог"),
    ]
    for ax, rows, columns, filename in [
        (
            canvas(
                2,
                "Сетевая топология",
                "Отдельная VPC на окружение. Узлы выходят через NAT, публичные адреса мастера и узлов отключены.",
            ),
            network,
            (6, 43, 87),
            "network_topology.png",
        ),
        (
            canvas(
                4,
                "Сервисные аккаунты и права",
                "Роли, назначаемые модулями. Унаследованные права каталога проверяются отдельно.",
            ),
            permissions,
            (6, 33, 99),
            "iam_permissions.png",
        ),
    ]:
        step = 37 / len(rows)
        for index, row in enumerate(rows):
            y = 19 + index * step
            shade = NAVY if index == 0 else ("white" if index % 2 else "#E6EEF6")
            ax.add_patch(Rectangle((4, y), 122, step, fc=shade))
            for col, value in enumerate(row):
                ax.text(
                    columns[col],
                    y + step / 2,
                    value,
                    va="center",
                    size=11.5,
                    color="white" if index == 0 else (TEAL if col == 0 else NAVY),
                    weight="bold" if index == 0 or col == 0 else "normal",
                )
        ax.figure.savefig(directory / filename, dpi=160)
