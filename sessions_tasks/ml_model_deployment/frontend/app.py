"""Локальная панель кредитного скоринга для учебных данных UCI."""

import os
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import httpx
import pandas as pd
import streamlit as st

API = os.getenv("SCORING_API", "http://127.0.0.1:8000")
SAMPLE = Path(__file__).with_name("example.csv")
st.set_page_config(page_title="Кредитный скоринг", page_icon="📊", layout="wide")


def request(path: str, method: str = "GET", payload=None, key: str | None = None):
    """
    Выполняет запрос к сервису и показывает безопасное сообщение при ошибке.

    Аргументы:
        - path, method: путь и метод API
        - payload: данные формы или пакета
        - key: ключ для повторного запроса

    Возвращает:
        - Ответ API в формате JSON
    """

    try:
        headers = {"Idempotency-Key": key} if key else {}
        response = httpx.request(
            method,
            API + path,
            json=payload,
            headers=headers,
            timeout=15,
            trust_env=False,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 422:
            st.error("Проверьте поля и допустимые значения.")
            st.json(exc.response.json()["detail"])
        elif exc.response.status_code == 409:
            st.error("Данные противоречат сохраненной записи.")
        else:
            st.error(f"Ошибка API | {exc.response.status_code}")
    except httpx.RequestError:
        st.error("Не удалось связаться с API. Проверьте состояние контейнеров.")
    st.stop()


def submit(path: str, data):
    """
    Сохраняет ключ до получения ответа для безопасного повторения запроса.

    Аргументы:
        - path: путь эндпоинта скоринга
        - data: заявка или массив заявок

    Возвращает:
        - Полученные прогнозы
    """

    pending = st.session_state.get("pending")
    if not pending or pending[:2] != (path, data):
        st.session_state.pending = (path, data, str(uuid4()))

    result = request(path, "POST", data, st.session_state.pending[2])
    del st.session_state.pending
    return result


def single(sample: dict) -> None:
    """
    Показывает анкету и результат классификации.

    Аргументы:
        - sample: исходные значения полей формы

    Возвращает:
        - None
    """

    st.subheader("Скоринг заемщика")
    st.caption(
        "Используйте учебные данные. Денежные суммы указаны в тайваньских долларах."
    )
    with st.form("application"):
        fields = {}
        names = ["Лимит", "Пол | 1-2", "Образование | 0-6", "Семья | 0-3", "Возраст"]
        for col, key, label in zip(st.columns(5), list(sample)[:5], names, strict=True):
            fields[key] = col.number_input(label, value=int(sample[key]), step=1)

        # Месяцы отображаются от последнего к более ранним
        for title, start in [
            ("Статус платежа | от -2 до 9", 5),
            ("Сумма счета", 11),
            ("Внесенный платеж", 17),
        ]:
            st.markdown(f"**{title}**")
            for col, key in zip(
                st.columns(6), list(sample)[start : start + 6], strict=True
            ):
                fields[key] = col.number_input(key, value=int(sample[key]), step=1)
        calculate = st.form_submit_button("Рассчитать вероятность", type="primary")

    if calculate:
        result = submit("/api/v1/predict", fields)
        a, b, c = st.columns(3)
        a.metric("Вероятность дефолта", f"{result['probability']:.2%}")
        b.metric("Порог модели", f"{result['threshold']:.2%}")
        c.metric("Прогноз", "Дефолт" if result["predicted_default"] else "Без дефолта")
        st.caption(f"Прогноз | {result['id']} | {result['batch_ms']:.3f} мс")


def batch(sample: dict) -> None:
    """
    Загружает CSV и предоставляет прогнозы для скачивания.

    Аргументы:
        - sample: контракт колонок UCI

    Возвращает:
        - None
    """

    st.subheader("Пакетный скоринг")
    st.download_button(
        "Скачать пример CSV", SAMPLE.read_bytes(), "example.csv", "text/csv"
    )
    file = st.file_uploader("До 256 заявок | 23 признака | до 1 МиБ", type="csv")
    if not file:
        return
    if file.size > 1024**2:
        st.error("Размер файла превышает 1 МиБ.")
        return

    try:
        table = pd.read_csv(BytesIO(file.getvalue()), nrows=257)
    except (ValueError, UnicodeError, pd.errors.EmptyDataError):
        st.error("Нужен CSV в UTF-8 с разделителем запятая.")
        return

    if (
        not 1 <= len(table) <= 256
        or set(table.columns) != set(sample)
        or not all(dtype.kind in "iuf" for dtype in table.dtypes)
        or not (table % 1 == 0).all().all()
    ):
        st.error(
            "Проверьте количество строк, заголовки и целые значения без пропусков."
        )
        return

    st.dataframe(table.head(5), hide_index=True)
    if st.button("Обработать пакет", type="primary"):
        result = pd.DataFrame(submit("/api/v1/predict/batch", table.to_dict("records")))
        st.dataframe(result, hide_index=True)
        st.download_button(
            "Скачать прогнозы",
            result.to_csv(index=False).encode("utf-8-sig"),
            "scores.csv",
            "text/csv",
            on_click="ignore",
        )


def local_time(values: pd.Series) -> pd.Series:
    """
    Приводит время прогнозов к единому формату для обзора и истории.

    Аргументы:
        - values: время расчета из журнала API

    Возвращает:
        - Строки с датой и временем по Москве
    """

    return (
        pd.to_datetime(values, utc=True, format="mixed")
        .dt.tz_convert("Europe/Moscow")
        .dt.strftime("%d.%m.%Y %H:%M:%S")
    )


def prediction_chart(visible: pd.DataFrame) -> None:
    """
    Показывает каждую заявку на отдельной шкале от 0 до 100%.

    Аргументы:
        - visible: прогнозы в порядке строк таблицы под графиком

    Возвращает:
        - None
    """

    # Размещаем подписи вне полос, чтобы они читались при любой вероятности
    bars = []
    for number, row in enumerate(visible.itertuples(index=False), start=1):
        probability = float(row.probability)
        threshold = float(row.threshold)
        color = "#e99042" if row.predicted_default else "#19a69b"
        decision = "На пороге и выше" if row.predicted_default else "Ниже порога"

        # Маркер привязан к историческому порогу конкретного прогноза
        bars.append(
            f"""
            <div style="padding:0.55rem 0.25rem">
              <div style="display:flex;flex-wrap:wrap;gap:0.3rem 1rem;
                          align-items:baseline;margin-bottom:0.45rem">
                <strong>Заявка {number}</strong>
                <span style="font-variant-numeric:tabular-nums">
                  {probability:.2%} | {decision}
                </span>
                <span style="margin-left:auto">Порог {threshold:.2%}</span>
              </div>
              <div style="position:relative;height:16px;border-radius:4px;
                          background:rgba(128,128,128,0.22)">
                <div style="width:{probability:.6%};height:100%;
                            background:{color};border-radius:4px"></div>
                <div style="position:absolute;top:-3px;left:{threshold:.6%};
                            width:2px;height:22px;transform:translateX(-50%);
                            background:#fff;box-shadow:0 0 0 1px #253248"></div>
              </div>
            </div>
            """
        )

    st.html("".join(bars))


def model_info() -> None:
    """
    Показывает готовность сервиса и параметры загруженной модели.

    Возвращает:
        - None
    """

    # Сверяем версию по двум ответам на случай обновления сервиса
    ready = request("/ready")
    info = request("/api/v1/model/info")
    st.subheader("Модель и сервис")
    if ready.get("status") != "ready" or ready.get("model") != info["model"]:
        st.warning("Проверьте готовность сервиса и обновите страницу.")
    else:
        st.success(f"Сервис готов | ONNX Runtime {info['runtime']}")

    # Основные параметры доступны без разбора ответа API
    model, threshold, features, batch_size = st.columns(4)
    model.metric("Модель", f"{info['model']} | {info['precision']}", border=True)
    threshold.metric("Порог", f"{info['threshold']:.2%}", border=True)
    features.metric("Признаков", len(info["features"]), border=True)
    batch_size.metric("Максимум заявок в пакете", info["max_batch"], border=True)

    with st.expander("Признаки в порядке подачи в модель"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Позиция": range(1, len(info["features"]) + 1),
                    "Признак": info["features"],
                }
            ),
            hide_index=True,
        )

    with st.expander("Диагностика | SHA-256 и ответы API"):
        st.code(info["onnx_sha256"], language=None)
        st.json(ready)
        st.json(info)


def history() -> None:
    """
    Показывает прогнозы и позволяет привязать подтвержденный исход.

    Возвращает:
        - None
    """

    rows = request("/api/v1/history?limit=256")
    st.subheader("История прогнозов")
    if not rows:
        st.info("Журнал пока пуст.")
        return

    # Отсутствие подтвержденного исхода нельзя приравнивать к отсутствию дефолта
    table = pd.DataFrame(rows)
    outcomes = {True: "Дефолт", False: "Без дефолта"}
    history_table = pd.DataFrame(
        {
            "Время | МСК": local_time(table["created_at"]),
            "Модель": table["model"],
            "Вероятность": table["probability"].map("{:.2%}".format),
            "Порог": table["threshold"].map("{:.2%}".format),
            "Прогноз": table["predicted_default"].map(outcomes),
            "Факт": table["actual_default"].map(outcomes).fillna("Нет данных"),
            "Время пакета | мс": table["batch_ms"],
            "ID прогноза": table["id"],
        }
    )
    st.dataframe(history_table, hide_index=True)

    # При смене заявки требуем заново указать исход
    pending = [r["id"] for r in rows if r["actual_default"] is None]
    if pending:
        with st.expander("Записать фактический результат"):
            identifier = st.selectbox("Идентификатор прогноза", pending)
            value = st.radio(
                "Фактический исход",
                ["Без дефолта", "Дефолт"],
                index=None,
                key=f"outcome_{identifier}",
            )
            st.caption("Подтвержденную метку нельзя заменить через API.")
            if st.button("Подтвердить исход", disabled=value is None):
                request(
                    f"/api/v1/history/{identifier}/outcome",
                    "PUT",
                    {"actual_default": value == "Дефолт"},
                )
                st.rerun()


def overview(info: dict, rows: list[dict]) -> None:
    """
    Сопоставляет вероятность дефолта с порогом каждого прогноза.

    Аргументы:
        - info: параметры активной модели
        - rows: последние прогнозы в порядке выдачи API

    Возвращает:
        - None
    """

    # При смене модели в журнале сохраняются исходные пороги и классы
    above = sum(row["predicted_default"] for row in rows)
    a, b, c, d = st.columns(4)
    a.metric("Активная модель", f"{info['model']} | {info['precision']}", border=True)
    b.metric("Текущий порог", f"{info['threshold']:.2%}", border=True)
    c.metric("Всего в выборке", len(rows), border=True)
    d.metric("На пороге и выше", above, border=True)
    st.caption(
        "Показатели рассчитаны по последним 256 прогнозам или всем доступным записям, если их меньше."
    )

    if not rows:
        st.info("Откройте раздел Заявка или загрузите CSV.")
        return

    # Строки одного пакета выводим в исходном порядке без соединяющей линии
    frame = pd.DataFrame(rows)
    frame["label"] = [f"Заявка {i + 1}" for i in range(len(rows))]
    frame["decision"] = frame["predicted_default"].map(
        {True: "На пороге и выше", False: "Ниже порога"}
    )
    frame["percent"] = frame["probability"].map("{:.2%}".format)
    visible = frame.head(10)

    with st.container(border=True):
        st.subheader("Вероятность дефолта по заявкам")
        st.caption(
            "До 10 последних прогнозов | Вертикальная отметка показывает порог на момент расчета."
        )
        prediction_chart(visible)

    # Дата и номер строки позволяют найти исходный прогноз в истории
    st.subheader("Детали прогнозов")
    details = pd.DataFrame(
        {
            "Заявка": visible["label"],
            "Строка пакета": visible["position"] + 1,
            "Модель": visible["model"],
            "Вероятность": visible["percent"],
            "Порог": visible["threshold"].map("{:.2%}".format),
            "Результат": visible["decision"],
            "Время | МСК": local_time(visible["created_at"]),
            "ID прогноза": visible["id"],
        }
    )
    st.dataframe(details, hide_index=True)
    st.caption("Прогноз учебной модели не является решением о выдаче кредита.")


st.title("Кредитный скоринг")
st.caption("УЧЕБНЫЙ СТЕНД | UCI CREDIT CARD | ПРОГНОЗ НА СЛЕДУЮЩИЙ МЕСЯЦ")
page = st.sidebar.radio(
    "Раздел", ["Обзор", "Заявка", "Пакет CSV", "История", "Модель и сервис"]
)
example = pd.read_csv(SAMPLE).iloc[0].to_dict()

if page == "Заявка":
    single(example)
elif page == "Пакет CSV":
    batch(example)
elif page == "История":
    history()
elif page == "Модель и сервис":
    model_info()
else:
    info = request("/api/v1/model/info")
    rows = request("/api/v1/history?limit=256")
    overview(info, rows)
