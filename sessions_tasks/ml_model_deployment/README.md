# Кредитный скоринг | От обучения до переобучения

[![GitHub Actions | Статус ветки main](https://github.com/IgorPont/mephi_homework_tasks/actions/workflows/scoring.yml/badge.svg?branch=main&event=push)](https://github.com/IgorPont/mephi_homework_tasks/actions/workflows/scoring.yml) · [Запуск №2](https://github.com/IgorPont/mephi_homework_tasks/actions/runs/52169997817)

**НИЯУ МИФИ · Автоматизация процессов доставки и развертывания моделей ML**

По 23 признакам анкеты модель оценивает вероятность дефолта в следующем месяце.
Стенд принимает одну заявку или CSV до 256 строк, сохраняет прогноз и позволяет
добавить фактический исход. Результат служит для учебной демонстрации.

[Демонстрация за 5 минут](docs/DEMO.md) · [Чек-лист заданий](#review) · [Архитектура](#architecture) · [Запуск](#start) · [Сервисы](#services) · [Диагностика](docs/RUNBOOK.md)

[![Streamlit | Модель v3 FP32, 62 прогноза, из них 31 на пороге или выше](docs/screenshots/overview.png)](docs/screenshots/overview.png)

<a id="review"></a>

## ✅ Чек-лист выполненных заданий

В чек-листе собраны результаты локальных проверок и GitHub Actions. Ссылки на отчеты,
код и снимки открываются без запуска стенда. Для повторения проверок см.
[инструкцию по запуску](#start) и [адреса сервисов](#services).

- [x] **[1. Обучение и оптимизация](#model)**. Модель обучена,
  проведены [замеры CPU и GPU](artifacts/benchmark_torch.json), [сравнение FP32 и INT8](docs/BENCHMARK.md#optimization)
  и [длительный нагрузочный тест](artifacts/sustained_load.json).
- [x] **[2. Инфраструктура](#infra)**. Описаны окружения staging и production.
  Пройдены [16 сценариев Terraform с подменой провайдера](docs/INFRASTRUCTURE_REPORT.md).
- [x] **[3. Развертывание](#delivery)**. Локально запущены
  API, [Streamlit](docs/screenshots/model.png) и PostgreSQL.
  Проверены [восстановление пяти файлов через DVC и схемы 17 ресурсов Kubernetes](docs/evidence/CHECKS.md#delivery).
- [x] **[4. CI/CD](#ci)**. Настроены [сборка](../../.github/workflows/scoring.yml)
  и [доставка](../../.github/workflows/scoring-deploy.yml).
  В [запуске №2](https://github.com/IgorPont/mephi_homework_tasks/actions/runs/52169997817)
  успешно прошли сборка, тесты и проверка безопасности.
- [x] **[5. Мониторинг](#monitoring)**.
  Проверены [метрики инференса](docs/screenshots/api.png), [журнал Loki](docs/screenshots/loki.png)
  и [доставка уведомления после пяти ответов HTTP 422](docs/evidence/CHECKS.md#monitoring).
- [x] **[6. Дрифт и сравнение версий](#drift)**. Evidently выявил сдвиг
  у [8 из 23 признаков](docs/screenshots/shift.png) в учебном сценарии.
  Рассчитаны [метрики при инверсии исходов, в группах A/B и при теневом сравнении](docs/evidence/drift.json).
- [x] **[7. Переобучение](#training)**.
  Запущен [DAG Airflow](docs/screenshots/airflow.png). [Кандидат допущен к рассмотрению, повторный снимок пропущен](docs/evidence/retraining.json).
  Основной осталась модель v3.
- [x] **[8. Документация](#start)**.
  Подготовлены [команды запуска](#start), [диагностика сбоев](docs/RUNBOOK.md)
  и [протокол проверок](docs/evidence/CHECKS.md#training). В прогоне с весами модели
  прошли 159 тестов.

**Границы проверки.** Приложение и мониторинг работали локально в Docker Compose.
Terraform проверен с подменой провайдера, Kubernetes на уровне схем.
Платные ресурсы Yandex Cloud не создавались. GitHub Actions подтвердил сборку,
тесты и сканирование образов. Публикация в GHCR и развертывание в кластере пропущены.

<details>
<summary>Открыть таблицу исходников, инструкций и подтверждений по всем этапам</summary>

| Этап                         | Что проверить                                               | Реализация и инструкция                                                                                                    | Подтверждение                                                                                                  |
|------------------------------|-------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------|
| [1. Модель](#model)          | Обучение, CPU/GPU, ONNX, INT8 и нагрузка                    | [Код](models/) · [Методика](docs/BENCHMARK.md#run)                                                                         | [Сравнение](docs/BENCHMARK.md) · [Длительная нагрузка](artifacts/sustained_load.json)                          |
| [2. Инфраструктура](#infra)  | Сети, Kubernetes, хранилище и мониторинг для двух окружений | [Terraform](infrastructure/main.tf) · [Запуск](docs/INFRASTRUCTURE.md)                                                     | [16 сценариев](docs/INFRASTRUCTURE_REPORT.md) · [JSON](artifacts/infrastructure_validation.json)               |
| [3. Доставка](#delivery)     | API, интерфейс, PostgreSQL, DVC и Kubernetes                | [API](docs/API.md) · [Доставка](docs/DELIVERY.md)                                                                          | [Восстановление и 17 манифестов](docs/evidence/CHECKS.md#delivery) · [Версия](deployment/dvc/release.json)     |
| [4. CI/CD](#ci)              | Проверки, сборка образов и условия публикации               | [CI](../../.github/workflows/scoring.yml) · [CD](../../.github/workflows/scoring-deploy.yml) · [Инструкция](docs/CI_CD.md) | [GitHub Actions](docs/screenshots/actions-summary.png) · [Локальный прогон](docs/evidence/CHECKS.md#ci)        |
| [5. Мониторинг](#monitoring) | Метрики, журналы и доставка уведомлений                     | [Конфигурация](monitoring/) · [Инструкция](docs/MONITORING.md)                                                             | [30 запросов и алерт](docs/evidence/CHECKS.md#monitoring)                                                      |
| [6. Дрифт](#drift)           | Evidently, A/B и теневое сравнение                          | [Код](drift/) · [Методика](docs/DRIFT.md)                                                                                  | [Метрики по сценариям](docs/evidence/drift.json)                                                               |
| [7. Переобучение](#training) | Триггеры, обучение, проверка и регистрация                  | [DAG](retraining/dags/credit_retraining.py) · [Критерии](docs/RETRAINING.md)                                               | [Кандидат и повторный запуск](docs/evidence/retraining.json) · [Итог тестов](docs/evidence/CHECKS.md#training) |
| 8. Документация              | Воспроизведение и устранение сбоев                          | [Порядок запуска](#start) · [Справочник](docs/RUNBOOK.md)                                                                  | [Протокол проверок](docs/evidence/CHECKS.md) · [Тесты](tests/)                                                 |

</details>

<a id="architecture"></a>

## 🧭 Архитектура локального стенда

```mermaid
flowchart TD
    UI["Streamlit"] --> API["FastAPI и ONNX Runtime"]
    API --> DB[("PostgreSQL")]
    API --> Events["Журнал HTTP"]
    Events --> Alloy["Alloy"] --> Loki["Loki"]
    DB --> Drift["Дрифт и сравнение версий"]
    Airflow["Airflow"] --> Trainer["Обучение и проверка"]
    Drift --> Trainer
    Trainer --> Registry[("Реестр кандидатов")]
    API --> Prom["Prometheus"]
    Drift --> Prom
    Trainer --> Prom
    Prom --> Grafana["Grafana"]
    Loki --> Grafana
    Prom --> Alerts["Alertmanager"]
    Loki --> Alerts
    Alerts --> Observer["Приемник уведомлений"]
```

Стрелки показывают передачу данных и запуск задач. Prometheus сам опрашивает
сервисы. Airflow передает команды внутреннему сервису обучения. Кандидат
остается в отдельном томе. Изменение рабочей версии требует отдельного решения.

<a id="model"></a>

## 1. Как выбрана модель

[UCI Credit Card](data/UCI_Credit_Card.csv) содержит 30 000 строк.
Из них 19 200 использованы для обучения, 4 800 для валидации и 6 000 для теста.
В [отчете обучения](artifacts/training.json) можно проверить параметры модели,
в [сравнении CPU и GPU](artifacts/benchmark_torch.json) - условия измерений.

Для API выбран **v3 ONNX FP32**. На тесте классы совпали с PyTorch.
Для одной строки медиана времени вызова PyTorch была в 4,23 раза выше.
INT8 уменьшил граф на 61,19%, но при пакете из 256 строк дал 32 расхождения
с FP32. Замеры движка исключают HTTP и запись в PostgreSQL.

[![Задержка инференса](docs/figures/inference_latency.png)](docs/BENCHMARK.md)

[Валидация FP32](artifacts/validation_onnx.json) · [Валидация INT8](artifacts/validation_int8.json) · [Короткий тест](artifacts/load_test.json) · [Все графики](docs/BENCHMARK.md)

<a id="infra"></a>

## 2. Что проверено в Terraform

Для staging и production проверены адресные диапазоны, права доступа,
планы сетей, кластера, бакетов и мониторинга. В [отчете](docs/INFRASTRUCTURE_REPORT.md)
перечислены сценарии и версии инструментов. Для повторения из корня репозитория
после подготовки окружения выполните

```bash
poetry run python -m sessions_tasks.ml_model_deployment.infrastructure.check_local
poetry run python -m sessions_tasks.ml_model_deployment.infrastructure.report
```

[![Проект облачной архитектуры](docs/figures/cloud_architecture.png)](docs/INFRASTRUCTURE.md)

[Модули](infrastructure/modules/) · [Окружения](infrastructure/environments/) · [Тестовые планы](infrastructure/tests/)

<a id="delivery"></a>

## 3. Как проверить прогноз и версию

1. В [интерфейсе](http://127.0.0.1:8501) откройте "Пакет CSV" и
   загрузите [две учебные заявки](frontend/example.csv). Нажмите "Обработать пакет",
   дождитесь таблицы результатов и кнопки "Скачать прогнозы".
2. Сравните результаты с порогом
   в [описании модели](http://127.0.0.1:8000/api/v1/model/info). В исходном прогоне
   вероятности составили 7,60% и 75,83% при пороге 25,88%.
3. В "Истории" найдите обе записи по ID. Проверить ответы напрямую можно
   в [Swagger](http://127.0.0.1:8000/docs). Повтор одного запроса с прежним
   Idempotency-Key проверяет [скрипт запуска](scripts/start.py).

[![Детали прогнозов | Версия, вероятность, порог, время и ID каждой записи](docs/screenshots/history.png)](docs/screenshots/history.png)

<details>
<summary>Сверить версию модели и график последних десяти прогнозов</summary>

[![Модель и сервис | ONNX Runtime, v3 FP32, 23 признака, до 256 строк](docs/screenshots/model.png)](docs/screenshots/model.png)

[![Обзор | Вертикальная линия показывает порог на момент расчета](docs/screenshots/probabilities.png)](docs/screenshots/probabilities.png)

</details>

Для проверки пакетного режима
откройте [протокол 30 запросов по две анкеты](docs/evidence/CHECKS.md#monitoring). В
каждой строке указан код ответа и время обработки.

[Сборка](compose.yaml) · [Миграции](api/migrations/) · [Обработчики](api/main.py) · [Интерфейс](frontend/app.py)

При публикации и восстановлении DVC через MinIO сверены пять файлов.
[Указатели](deployment/dvc/pointers/) фиксируют версию. Веса и том MinIO
в Git не входят. [Порядок воспроизведения](docs/DELIVERY.md) описывает
отдельную сборку образа из восстановленного графа. Для проверки
[манифестов](deployment/kubernetes/) без подключения к кластеру выполните

```bash
sh sessions_tasks/ml_model_deployment/scripts/check_manifests.sh
```

<a id="ci"></a>

## 4. Как проверить сборку

### GitHub Actions | Запуск №2

После
отправки [коммита b726494](https://github.com/IgorPont/mephi_homework_tasks/commit/b726494eeaa43e9397c2c3d401151ff7d73831de)
в
`main` [запуск №2](https://github.com/IgorPont/mephi_homework_tasks/actions/runs/52169997817)
завершился со статусом **Success** за **5 мин 48 с**.
Значок в начале README показывает текущий статус ветки. Снимки фиксируют этот запуск.

| Задание    | Что проверено                                           |      Время |
|------------|---------------------------------------------------------|-----------:|
| `build`    | Обучение, экспорт ONNX и сборка образов API и Streamlit | 2 мин 59 с |
| `test`     | Проверки кода, манифестов и взаимодействия сервисов     | 2 мин 34 с |
| `security` | Сканирование образов Trivy                              |       46 с |

После сборки задания `test` и `security` выполнялись параллельно.
Задания `publish`, `staging` и `production` получили статус `Skipped`.

[![GitHub Actions | Три успешных задания и три пропущенных](docs/screenshots/actions-summary.png)](docs/screenshots/actions-summary.png)

<details>
<summary>Артефакт сборки (286 МБ) и три предупреждения GitHub Actions</summary>

На момент запуска GitHub сохранил `scoring-images-52169997817` на два дня.
Три предупреждения относятся к запуску действий для Node.js 20 на Node.js 24.
Все три задания завершились успешно.

[![Артефакт scoring-images-52169997817 и предупреждения](docs/screenshots/actions-artifact.png)](docs/screenshots/actions-artifact.png)

</details>

### Локальная проверка

Из корня репозитория запустите
`poetry run bash sessions_tasks/ml_model_deployment/ci/local.sh`.
[Сценарий](ci/local.sh) собирает образы, поднимает временный проект Compose,
проверяет пакет и повторную отправку, затем сканирует образы.
В [протоколе](docs/evidence/CHECKS.md#ci)
видны SHA-256 и результаты по каждому образу. [Политика Trivy](ci/scan.sh)
учитывает HIGH и CRITICAL с доступным исправлением.

[История GitHub Actions](https://github.com/IgorPont/mephi_homework_tasks/actions/workflows/scoring.yml)
доступна при наличии прав на репозиторий.
Условия включения публикации, выкладки и отката описаны в [CI/CD](docs/CI_CD.md).

<a id="monitoring"></a>

## 5. Как проследить запрос до журнала и алерта

После отправки пакета откройте [метрики API](http://127.0.0.1:13000/d/scoring-api)
и [журнал](http://127.0.0.1:13000/d/scoring-logs). Сопоставьте заголовок
`X-Request-ID` с полем `trace`. При отсутствии свежих прогнозов панели
инференса могут быть пустыми. Проверка готовности сама модель не вызывает.

[![Grafana | Частота запросов и p95 инференса v3 около 825 мкс](docs/screenshots/api.png)](docs/screenshots/api.png)

<details>
<summary>Показать ошибки HTTP, готовность сервисов, ресурсы и уведомления</summary>

[![Loki | Пять ошибок в пятиминутном окне и готовность трех сервисов](docs/screenshots/readiness.png)](docs/screenshots/readiness.png)

[![Grafana | Сбор метрик, CPU, память и дескрипторы](docs/screenshots/resources.png)](docs/screenshots/resources.png)

[![PostgreSQL и счетчики уведомлений firing и resolved](docs/screenshots/alerts.png)](docs/screenshots/alerts.png)

[![Prometheus | 12 правил в трех группах без активных алертов](docs/screenshots/rules.png)](docs/screenshots/rules.png)

</details>

На снимке журнала видны два запроса к `/api/v1/model/info` и один к `/api/v1/history`.
Все три вернули HTTP 200. Чтобы найти новый запрос, выполните команду и найдите значение
заголовка `X-Request-ID` в поле `trace` после обновления Grafana. ID прогноза в таблице
Streamlit относится к отдельной записи.

```bash
curl -sS -D - -o /dev/null http://127.0.0.1:8000/api/v1/model/info
```

[![Loki | Три события HTTP 200 с идентификаторами запросов](docs/screenshots/loki.png)](docs/screenshots/loki.png)

Пять запросов с пустым телом JSON `{}` получили HTTP 422.
В [протоколе](docs/evidence/CHECKS.md#monitoring)
зафиксированы `ScoringInvalidInput` и ответ приемника 204.
[Правила Prometheus](monitoring/prometheus/alerts.yml)
и [настройки Loki](monitoring/loki/rules/fake/scoring.yml)
позволяют проверить условия срабатывания. После закрытия инцидента активный алерт
исчезает.

<a id="drift"></a>

## 6. Как отличить сдвиг данных от снижения качества

| Сценарий            | Наблюдение                                                | Где проверить                                          |
|---------------------|-----------------------------------------------------------|--------------------------------------------------------|
| Контроль            | Сдвиг у 0 из 23 признаков                                 | [Evidently stable](http://127.0.0.1:19102/html/stable) |
| Изменение признаков | 8 из 23, или 34,78%, выше порога 30%                      | [Evidently shift](http://127.0.0.1:19102/html/shift)   |
| Инверсия исходов    | ROC-AUC снизился с 0,7713 на эталоне до 0,2319            | [Сводка](docs/evidence/drift.json)                     |
| A/B                 | 1 493 участника в A и 1 507 в B                           | [Распределение](drift/analysis.py)                     |
| Теневой расчет      | FP32 и INT8 дали 2 разных решения на 3 000 общих примерах | [Результаты](docs/evidence/drift.json)                 |

[![Evidently | Сдвиг обнаружен у 8 из 23 признаков](docs/screenshots/shift.png)](docs/screenshots/shift.png)

<details>
<summary>Сравнить с контрольной выборкой, открыть детали сдвига, A/B и теневой расчет</summary>

[![Evidently | В контрольном сценарии сдвиг не обнаружен](docs/screenshots/stable.png)](docs/screenshots/stable.png)

[![Изменились лимит, возраст и шесть статусов платежа](docs/screenshots/features.png)](docs/screenshots/features.png)

[![Grafana | Сценарии сдвига и метрики групп A и B](docs/screenshots/experiment.png)](docs/screenshots/experiment.png)

[![Grafana | Рабочее окно и расхождения теневых прогнозов](docs/screenshots/shadow.png)](docs/screenshots/shadow.png)

[![Swagger | Отчет, HTML, эксперимент и метрики](docs/screenshots/swagger.png)](docs/screenshots/swagger.png)

</details>

В рабочем окне на момент проверки было 62 прогноза без сохраненных признаков
и исходов. Сообщение "Недостаточно данных" ожидаемо. Для оценки качества
нужны 200 исходов и минимум 20 примеров каждого класса.
[Методика](docs/DRIFT.md) объясняет ограничения косвенного индикатора
изменения связи между прогнозом и исходом.

<a id="training"></a>

## 7. Что произошло при переобучении

[Airflow](http://127.0.0.1:18080) проверяет условия ежедневно в 06:00 МСК.
В демонстрации искусственный инцидент на 600 анкетах вызвал сигнал дрейфа.
Для обучения отдельно имитировалось поступление 600 строк из исходной
обучающей выборки. Искаженные данные инцидента в обучение не попали.

| На одних и тех же 3 000 строках |      v3 | Кандидат v4-3e454d6efdc0 |
|---------------------------------|--------:|-------------------------:|
| ROC-AUC                         | 0,77126 |                  0,77326 |
| Precision                       | 0,51087 |                  0,51078 |
| Recall                          | 0,56712 |                  0,57164 |
| F1                              | 0,53753 |                  0,53950 |

В [сводке](docs/evidence/retraining.json) поле `last.accepted=true`
означает допуск к рассмотрению. При экспорте кандидата в ONNX нет расхождений
по классу. На повторном запуске `decision.status=duplicate` и `new_rows=0`.
Поэтому после проверки снимка пропущены три задачи. API продолжил использовать
v3. Небольшая разница на повторно используемой выборке не доказывает
превосходство на будущих данных.

[![Grafana | ROC-AUC, F1, допуск кандидата и пропуск повтора](docs/screenshots/candidate.png)](docs/screenshots/candidate.png)

<details>
<summary>Открыть Airflow и показатели учебного инцидента</summary>

[![Airflow | Три успешных запуска credit_scoring_retraining](docs/screenshots/airflow.png)](docs/screenshots/airflow.png)

Предупреждения Airflow относятся к SQLite и SequentialExecutor. Эти настройки
используются для локальной демонстрации.

[![Grafana | 600 сравнений и снижение числа новых анкет до нуля](docs/screenshots/retraining.png)](docs/screenshots/retraining.png)

</details>

[Логика отбора](retraining/pipeline.py) · [Критерии и вход в Airflow](docs/RETRAINING.md) · [Тесты](tests/test_retraining.py) · [К началу проверки](#review)

<a id="start"></a>

## 🚀 Воспроизведение из чистой копии

Все команды запускаются из корня `mephi_homework_tasks` в bash или zsh.
Понадобятся Python 3.13, Poetry, запущенный Docker с Compose v2 (поддержка `--wait` и
`!override`) и сеть для первой загрузки зависимостей.
Airflow, Terraform, DVC и мониторинг запускаются в контейнерах.
Облачные ключи не нужны. Используйте учебные данные, API доступен без авторизации.

### Только приложение

```bash
export POETRY_VIRTUALENVS_IN_PROJECT=true
poetry env use python3.13
poetry install --only main,dev,ml-deployment --no-root
poetry run python -m sessions_tasks.ml_model_deployment.scripts.start
```

Скрипт подготовит FP32 при отсутствии графа, создаст локальный `.env`,
применит миграции и проверит повторную отправку двух анкет.
Откройте [обзор](http://127.0.0.1:8501) и [готовность API](http://127.0.0.1:8000/ready).
Для существующей БД сохраните исходный `.env`.

### Дополнительно для этапов 5-7

Выполняйте блоки по порядку после запуска приложения. Новое обучение и экспорт
обновляют локальные результаты. Для сверки с исходными измерениями используйте
отдельную копию репозитория.

```bash
poetry run python -m sessions_tasks.ml_model_deployment.models.quantization
poetry run python -m sessions_tasks.ml_model_deployment.scripts.monitoring --test-alert
```

После успешной проверки мониторинга подключите сервис экспериментов.

```bash
(
    cd sessions_tasks/ml_model_deployment || exit 1
    docker compose -f compose.yaml -f compose.monitoring.yaml -f compose.drift.yaml \
        up -d --build --no-deps drift prometheus
) && poetry run python -m sessions_tasks.ml_model_deployment.scripts.check_drift
```

Затем запустите демонстрацию переобучения. Команда дважды запускает DAG
и проверяет доставку учебного уведомления. Для повторной проверки дождитесь
закрытия ScoringReplayDrift, иначе уведомления могут объединиться.

```bash
poetry run python -m sessions_tasks.ml_model_deployment.scripts.check_retraining --start
```

### Проверка кода

После установки зависимостей из корня репозитория можно проверить файлы
без запуска контейнеров. Команда проверяет lock-файл, конфигурацию Compose,
форматирование, тесты, ссылки и соответствие отчета манифесту API.

```bash
poetry run bash sessions_tasks/ml_model_deployment/scripts/preflight.sh
```

[Что проверяется локально и что требует кластера](docs/DEMO.md#scope).
Для запуска отдельных проверок используйте следующие команды.

```bash
poetry run pytest sessions_tasks/ml_model_deployment/tests -q -rs
poetry run black --check sessions_tasks/ml_model_deployment
poetry run ruff check --no-fix sessions_tasks/ml_model_deployment
```

Без весов прошли 156 тестов, три проверки артефактов пропущены.
С весами исходного релиза прошли все 159. Новая сборка может отличаться
по байтам, включая времена измерений в отчете ONNX. Если тест версии сообщает
о несовпадении, сверьте [контрольные суммы](deployment/dvc/release.json).
Для намеренно созданной новой версии следуйте разделу
3 [инструкции DVC](docs/DELIVERY.md).
Не обновляйте указатели только ради прохождения теста.

<a id="services"></a>

## 🔗 Сервисы на локальном стенде

| После запуска | Прямые ссылки                                                                                                                                          | Что должно быть видно                                |
|---------------|--------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------|
| Приложение    | [Streamlit](http://127.0.0.1:8501) · [Swagger](http://127.0.0.1:8000/docs) · [История](http://127.0.0.1:8000/api/v1/history?limit=5)                   | Модель, схема и последние прогнозы                   |
| Мониторинг    | [API](http://127.0.0.1:13000/d/scoring-api) · [Инфраструктура](http://127.0.0.1:13000/d/scoring-infra) · [Loki](http://127.0.0.1:13000/d/scoring-logs) | Задержки, ресурсы, журналы                           |
| Уведомления   | [Цели](http://127.0.0.1:19090/targets) · [Алерты](http://127.0.0.1:19090/alerts) · [Alertmanager](http://127.0.0.1:19093)                              | Доступность целей, правила, текущие события          |
| Дрифт         | [Grafana](http://127.0.0.1:13000/d/scoring-drift) · [Swagger](http://127.0.0.1:19102/docs) · [JSON](http://127.0.0.1:19102/report)                     | Версии, сценарии и качество                          |
| Переобучение  | [Airflow](http://127.0.0.1:18080) · [Grafana](http://127.0.0.1:13000/d/scoring-training)                                                               | DAG credit_scoring_retraining и решение по кандидату |

Локальный Airflow использует SQLite и SequentialExecutor. Вход под `admin`,
команда получения пароля приведена в [инструкции](docs/RETRAINING.md).
Пароль остается на компьютере владельца стенда.

### Остановка с сохранением данных

Для полного набора сервисов выполните команду ниже. При запуске только
приложения достаточно первого файла Compose. Для возобновления замените
`stop` на `start` для нужных сервисов. Не удаляйте тома PostgreSQL и реестра.

```bash
(
    cd sessions_tasks/ml_model_deployment || exit 1
    docker compose -f compose.yaml -f compose.monitoring.yaml \
        -f compose.drift.yaml -f compose.retraining.yaml stop
)
```

[Вернуться к чек-листу](#review) · [Что делать при сбое](docs/RUNBOOK.md)
