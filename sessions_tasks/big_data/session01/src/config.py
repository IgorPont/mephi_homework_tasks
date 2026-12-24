"""
Пути и параметры анализа метаданных рентгенограмм.
"""

from pathlib import Path

# Строим пути от файла модуля, так как рабочая папка ядра Jupyter может меняться
BASE_DIR = Path(__file__).resolve().parents[1]

# Для импорта sessions_tasks нужен каталог над пакетом
REPO_ROOT = BASE_DIR.parents[2]
METADATA_PATH = BASE_DIR / "data" / "raw" / "metadata.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "figures"

# Последняя группа предназначена для пропусков и ошибочных значений
AGE_GROUPS = ("0-17", "18-34", "35-49", "50-64", "65+", "Не указан")

# Неизвестные проекции учитываем отдельно, чтобы не менять частоты известных
PROJECTIONS = ("PA", "AP", "AP Supine", "AP Erect", "L")
