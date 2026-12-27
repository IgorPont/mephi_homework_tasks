# Демонстрация кредитного скоринга за 5 минут

[Чек-лист заданий](../README.md#review) · [Запуск стенда](../README.md#start) · [Диагностика](RUNBOOK.md)

Для демонстрации без Docker открывайте ссылки в последнем столбце.
Для интерактивного показа заранее запустите этапы 3 и 5-7.
Все адреса 127.0.0.1 относятся к машине с запущенным стендом.

| Время | Действие | Что показать без запуска |
| --- | --- | --- |
| 0:00-0:45 | Откройте [сравнение движков](BENCHMARK.md#optimization). Объясните выбор FP32 по совпадению классов с PyTorch и задержке. | [Результаты FP32](../artifacts/validation_onnx.json) и [INT8](../artifacts/validation_int8.json) |
| 0:45-1:45 | В [Streamlit](http://127.0.0.1:8501) выберите "Пакет CSV", скачайте пример и обработайте его. Две учебные записи появятся в истории. Сопоставьте прогнозы с порогом 25,88% версии v3. | [Версия модели](screenshots/model.png) и [прогнозы по обе стороны порога](screenshots/history.png) |
| 1:45-2:30 | В [Swagger](http://127.0.0.1:8000/docs) выполните GET /api/v1/model/info. Найдите X-Request-ID из заголовков ответа в поле trace [журнала Loki](http://127.0.0.1:13000/d/scoring-logs). Дождитесь обновления журнала. | [События API](screenshots/loki.png) и [получение алерта](evidence/CHECKS.md#monitoring) |
| 2:30-3:15 | Сравните [контроль](http://127.0.0.1:19102/html/stable) и [сдвиг](http://127.0.0.1:19102/html/shift). Доля изменилась с 0 до 8 из 23 признаков. Это учебный сценарий. | [Контроль](screenshots/stable.png), [сдвиг](screenshots/shift.png), [A/B и Shadow](evidence/drift.json) |
| 3:15-4:15 | В [Airflow](http://127.0.0.1:18080) откройте credit_scoring_retraining. Сопоставьте повторный запуск с [решением по кандидату](http://127.0.0.1:13000/d/scoring-training). Повтор того же снимка пропускается. Допуск кандидата не переключает API. | [Запуски DAG](screenshots/airflow.png), [сравнение моделей](screenshots/candidate.png) и [решение duplicate](evidence/retraining.json) |
| 4:15-5:00 | Откройте [проверки Terraform](INFRASTRUCTURE_REPORT.md), [описание доставки](DELIVERY.md) и [GitHub Actions](https://github.com/IgorPont/mephi_homework_tasks/actions/workflows/scoring.yml). Выберите запуск нужного коммита. | [Локальная сборка, Trivy](evidence/CHECKS.md#ci) и [проверки DVC и Kubernetes](evidence/CHECKS.md#delivery) |

<a id="scope"></a>

## Границы проверки

- **Инфраструктура.** В [Terraform](INFRASTRUCTURE.md) описаны сети, группы узлов, хранилище, мониторинг и удаленный state. Для 16 локальных сценариев провайдер подменен, backend отключен. Создание облачных ресурсов и запись удаленного state требуют отдельного запуска.
- **Kubernetes.** В [манифестах](../deployment/kubernetes/application/) заданы RollingUpdate, Ingress и HPA. Для API задано 2-8 реплик, для frontend 2-4. Проверка схем не измеряет масштабирование и доступность при обновлении. Для этого нужны кластер, Metrics Server и нагрузка.
- **CI/CD.** Для проверки [workflow](../../../.github/workflows/scoring.yml) откройте задания build, test и security. Публикация, staging и production зависят от [настроек](CI_CD.md). Статус skipped не подтверждает развертывание. При сбое предусмотрен откат Deployment. Миграции БД откатываются отдельно. Blue-Green и Canary через Istio в стенде не реализованы.
- **Эксперименты.** [A/B и теневое сравнение](DRIFT.md) реализованы в сервисе экспериментов. Метрики получены на учебной выборке. Seldon Core не разворачивался. Дрейф в демо не означает деградацию модели на рабочих заявках.
