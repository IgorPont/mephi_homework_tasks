"""
Локальная Spark-сессия с JDK из текущего окружения Poetry.
"""

import os
import subprocess
import sys
from pathlib import Path

from pyspark.sql import SparkSession

from .config import REPO_ROOT


def get_java_home() -> Path:
    """
    Найти единственный JDK 21 с Vector API в окружении ядра Jupyter.
    """

    # Ищем JDK в окружении выбранного ядра, не меняя системную Java
    jdk_dir = Path(sys.prefix) / "jdk"

    homes = []

    for java in sorted(jdk_dir.rglob("bin/java")):
        if not java.is_file() or not os.access(java, os.X_OK):
            continue

        # Сокращенные сборки Java могут не содержать требуемый Spark модуль
        result = subprocess.run(
            [str(java), "--list-modules"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )

        if any(
            line.startswith("jdk.incubator.vector@21.")
            for line in result.stdout.splitlines()
        ):
            homes.append(java.parent.parent)

    if not homes:
        raise FileNotFoundError(
            f"В {jdk_dir} нет JDK 21 с Vector API. "
            f"Проверьте ядро и раздел 2 README."
        )
    # При нескольких сборках порядок обхода файлов не должен определять версию
    if len(homes) > 1:
        raise RuntimeError(f"В окружении несколько подходящих JDK 21: {homes}")

    return homes[0]


def create_spark_session() -> SparkSession:
    """
    Запустить локальную сессию из нового ядра с общим Python для UDF.
    """

    # Задаем окружение до запуска JVM и используем интерпретатор ядра для UDF
    os.environ["JAVA_HOME"] = str(get_java_home())
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

    # Изменения sys.path в Jupyter не передаются дочерним процессам Python
    paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    paths = [path for path in paths if path and path != str(REPO_ROOT)]
    os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), *paths])

    # Для локальной выборки достаточно двух потоков и четырех разделов обмена
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("MEPhI-COVID-XRay")
        .config("spark.sql.shuffle.partitions", "4")
        # Расширяем вывод плана для всех 30 полей, оставляя предупреждения включенными
        .config("spark.sql.debug.maxToStringFields", "128")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark
