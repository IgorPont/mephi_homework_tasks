"""
Подключение к учебной базе вакансий HeadHunter в режиме чтения.
"""

import tomllib
from contextlib import closing
from pathlib import Path

import pandas as pd
import psycopg2
from psycopg2.extensions import connection as PgConnection

CONFIG_PATH = Path(__file__).resolve().parents[1] / "database.local.toml"
CONNECT_TIMEOUT_SECONDS = 10
STATEMENT_TIMEOUT_MS = 60_000


def connect_database() -> PgConnection:
    """
    Открывает соединение по локальным настройкам задания.

    Returns:
        Соединение PostgreSQL без открытой транзакции между запросами.

    Raises:
        ValueError: Если конфигурация недоступна или заполнена неверно.
        ConnectionError: Если подключение к базе не удалось.
    """

    # Не выводим содержимое файла и сообщения драйвера с реквизитами
    try:
        with CONFIG_PATH.open("rb") as source:
            settings = tomllib.load(source)["postgresql"]

        host = settings["host"]
        port = settings["port"]
        dbname = settings["dbname"]
        user = settings["user"]
        password = settings["password"]
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError(
            "Проверь database.local.toml по образцу database.example.toml"
        ) from None

    # Пустые параметры могут привести к использованию настроек libpq по умолчанию
    for value in (host, dbname, user, password):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Заполни все текстовые поля в database.local.toml")

    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Укажи порт целым числом от 1 до 65535")

    try:
        client = psycopg2.connect(
            host=host.strip(),
            port=port,
            dbname=dbname.strip(),
            user=user.strip(),
            password=password,
            connect_timeout=CONNECT_TIMEOUT_SECONDS,
            options=(
                f"-c statement_timeout={STATEMENT_TIMEOUT_MS} "
                "-c default_transaction_read_only=on"
            ),
        )
    except (psycopg2.Error, ValueError):
        raise ConnectionError("Проверь доступность БД и настройки входа") from None

    return client


def read_query(query: str, params: tuple[object, ...] | None = None) -> pd.DataFrame:
    """
    Выполняет один запрос и закрывает соединение до построения таблицы.

    Args:
        query: SQL-запрос на чтение.
        params: Значения для подстановки драйвером.

    Returns:
        Таблица с именами столбцов из результата PostgreSQL.

    Raises:
        ValueError: Если параметры подключения некорректны.
        ConnectionError: Если подключение к базе не удалось.
        psycopg2.Error: Если запрос или получение данных завершились ошибкой.
    """

    # Контекст самой connection в psycopg2 управляет только транзакцией
    with closing(connect_database()) as client:
        client.autocommit = True

        with client.cursor() as cursor:
            cursor.execute(query, params)
            columns = [field.name for field in cursor.description]
            rows = cursor.fetchall()

    # Все данные уже в памяти, соединение с базой больше не требуется
    return pd.DataFrame.from_records(rows, columns=columns)
