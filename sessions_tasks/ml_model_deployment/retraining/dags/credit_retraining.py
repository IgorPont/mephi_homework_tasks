"""Проверка новых меток и дрейфа с еженедельным плановым запуском."""

import json
from datetime import UTC, datetime, timedelta
from urllib.request import Request, urlopen

from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator


def invoke(step: str, payload: dict) -> dict:
    """
    Делегирует вычисления без доступа Airflow к БД скоринга.

    Аргументы:
        - step: операция обучающего сервиса
        - payload: режим и ключ снимка

    Возвращает:
        - Сводка завершенной операции
    """

    request = Request(
        f"http://trainer:9103/jobs/{step}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=900) as response:
        return json.load(response)


def plan(**context) -> bool:
    """
    Проверяет триггеры и останавливает цепочку при повторном снимке.

    Аргументы:
        - context: контекст запуска Airflow

    Возвращает:
        - Признак необходимости обучения
    """

    run = context["dag_run"]
    mode = (run.conf or {}).get("mode", "live")
    weekly = context["data_interval_end"].weekday() == 0
    decision = invoke("plan", {"mode": mode, "weekly": weekly})
    print(json.dumps(decision, ensure_ascii=False))
    context["ti"].xcom_push(
        key="snapshot", value={"mode": mode, "key": decision["key"]}
    )
    return decision["status"] == "ready"


def perform(step: str, **context) -> None:
    """
    Использует единый снимок для всех шагов и повторных попыток.

    Аргументы:
        - step: имя операции
        - context: контекст задачи

    Возвращает:
        - None
    """

    job = context["ti"].xcom_pull(task_ids="check_triggers", key="snapshot")
    print(json.dumps(invoke(step, job), ensure_ascii=False))


with DAG(
    dag_id="credit_scoring_retraining",
    start_date=datetime(2025, 1, 1, tzinfo=UTC),
    schedule="0 3 * * *",
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(seconds=30),
        "execution_timeout": timedelta(minutes=17),
    },
    tags=["scoring", "mlops"],
) as dag:
    check = ShortCircuitOperator(task_id="check_triggers", python_callable=plan)
    train = PythonOperator(
        task_id="train_and_export", python_callable=perform, op_kwargs={"step": "train"}
    )
    validate = PythonOperator(
        task_id="validate_candidate",
        python_callable=perform,
        op_kwargs={"step": "validate"},
    )
    register = PythonOperator(
        task_id="register_result",
        python_callable=perform,
        op_kwargs={"step": "register"},
    )

    check >> train >> validate >> register
