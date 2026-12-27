# Кредитный скоринг | Проект облачной инфраструктуры

**НИЯУ МИФИ | Этап 2 | Terraform и Yandex Cloud**

Для сдачи выбрана локальная проверка конфигурации. Облачные ресурсы не создаются.
Названия staging и production обозначают два проектных профиля.
В этой версии реализованы модули VPC, Managed Kubernetes, Object Storage и мониторинга.

## 1. Границы проверки

| Проверка | Что подтверждает | Что остается за пределами |
| --- | --- | --- |
| Python и pytest | Согласованность диапазонов, состав команд и тестовых сценариев | Синтаксис HCL и схема провайдера |
| Terraform fmt и validate | Форматирование, синтаксис и согласованность со схемой установленного провайдера | Доступность API, права и квоты |
| Terraform test с mock_provider | Планируемые имена, зоны и адреса в двух профилях, отклонение неизвестного окружения | Фактическое создание ресурсов и связность |
| Облачная эксплуатация | Не проводится | Доступность GPU, отказоустойчивость, работа удаленного состояния и нагрузка API |

Для локальной проверки не используются платежный аккаунт, облачные токены,
статические ключи, Yandex Cloud CLI и существующие сети пользователя.
Запускать обычный terraform apply для этой работы не требуется.

## 2. Целевая архитектура

| Компонент | Проектное решение | Назначение |
| --- | --- | --- |
| VPC | Своя сеть на окружение, подсеть узлов в каждой выбранной зоне | Изоляция адресов |
| IAM | Разные сервисные аккаунты кластера, узлов и приложений | Раздельные права |
| Managed Kubernetes | Отдельный кластер для каждого профиля | Управление приложениями |
| CPU | Рабочая группа для API, frontend и мониторинга | Основной инференс |
| GPU | Дополнительная группа, выключена по умолчанию | Эксперименты с обучением |
| Object Storage | Раздельное хранение состояния Terraform и артефактов DVC | Версионирование и разграничение доступа |
| Container Registry | Раздельные образы API и frontend | Доставка по неизменяемой версии |
| Monitoring | Monium, Prometheus, Grafana и Loki | Контроль узлов, приложений и журналов |

Путь заявки в целевой системе:

```mermaid
flowchart TD
    Client["Клиент"] --> Edge["Ingress с TLS"]
    Edge --> Web["Frontend"]
    Edge --> API["FastAPI"]
    API --> Model["ONNX FP32 на CPU"]
    API --> Metrics["Метрики и журналы"]
```

[Измерения первого этапа](BENCHMARK.md) обосновывают старт с CPU.
Одна сессия ONNX Runtime на процесс, один поток на операцию.
Для [Pod API](../deployment/kubernetes/application/api.yaml) запрошены 200m CPU и 128Mi памяти,
лимит 1 CPU и 512Mi памяти. HPA допускает 2-8 реплик при цели 65% CPU. Масштабирование приложения и масштабирование
группы узлов должны проверяться отдельно. Показатели локального инференса
не определяют пропускную способность Kubernetes.

## 3. Адресный план

Источником параметров служит [topology.json](../infrastructure/modules/network/topology.json).
Его читают и [Terraform](../infrastructure/modules/network/main.tf), и
[локальная проверка](../infrastructure/check_local.py).

| Профиль | Блок узлов | Pod | Service |
| --- | --- | --- | --- |
| staging | 10.10.0.0/16 | 10.11.0.0/16 | 10.12.0.0/16 |
| production | 10.20.0.0/16 | 10.21.0.0/16 | 10.22.0.0/16 |

| Зона | staging | production |
| --- | --- | --- |
| ru-central1-a | 10.10.0.0/24 | 10.20.0.0/24 |
| ru-central1-b | не используется | 10.20.1.0/24 |
| ru-central1-d | не используется | 10.20.2.0/24 |

Каждой зоне присвоен постоянный номер подсети. Перестановка зон в JSON
не меняет адреса. Блоки Pod и Service резервируются для модуля Kubernetes.
Модуль возвращает идентификатор VPC, отображение зон в идентификаторы подсетей,
а также диапазоны Pod и Service. Ресурсы VPC описаны в HCL, но не созданы.

## 4. Managed Kubernetes

[Корневой модуль](../infrastructure/main.tf) передает в
[кластер](../infrastructure/modules/kubernetes/main.tf) сеть, подсети и CIDR.
Для каждого окружения нужен отдельный каталог Yandex Cloud и свое состояние.
В тестах используется условный идентификатор каталога.

| Профиль | Размещения мастера | Группы CPU | Узлы в группе | Всего CPU-узлов |
| --- | ---: | ---: | ---: | ---: |
| staging | 1 | 1 | 1-2 | 1-2 |
| production | 3 | 3 | 1-4 | 3-12 |

Каждая [группа CPU](../infrastructure/modules/kubernetes/nodes.tf) стартует
с одного узла на 4 vCPU, 8 ГиБ памяти и 64 ГиБ SSD. Это начальная оценка.
Для устойчивости при отказе зоны дополнительно потребуется распределить
реплики приложения по зонам и проверить запас ресурсов под нагрузкой.

По умолчанию enable_gpu = false. Сценарий gpu_training добавляет одну ВМ
gpu-standard-v3 в ru-central1-a с 1 GPU, 28 vCPU и 119 ГиБ памяти.
Для размещения задания нужны метка узла workload=training, допуск для
dedicated=gpu:NoSchedule и запрос nvidia.com/gpu. До реального запуска
проверяются квоты, доступность платформы в зоне и поддержка версии Kubernetes.
Версия в конфигурации не закреплена, для воспроизводимого развертывания
ее следует выбрать из доступных в облаке и согласовать с узлами.

### Права и доступ

- [Сервисные аккаунты](../infrastructure/modules/kubernetes/iam.tf) разделены.
  Мастер получает k8s.clusters.agent, узлы - container-registry.images.puller
  для Yandex Container Registry. Назначения действуют в пределах каталога.
- [Группы безопасности](../infrastructure/modules/kubernetes/security.tf)
  разрешают служебный обмен внутри общей группы, обмен с Pod и Service,
  проверки балансировщика и ICMP из частных сетей. Публичный вход закрыт.
  Для администрирования нужен отдельный доверенный маршрут и правило API.
- Узлы без публичных IP выходят через NAT-шлюз VPC. Исходящий трафик узлов
  разрешен на любые адреса. Перед эксплуатацией нужно уточнить необходимые
  назначения и ограничить исходящие подключения приложений.
- Включен Calico. Манифесты NetworkPolicy для конкретных Pod и правила
  доступа к Ingress относятся к этапу 3. Сама поддержка Calico не изолирует Pod.

## 5. Object Storage и состояние Terraform

В каждом окружении [модуль хранилища](../infrastructure/modules/storage/main.tf)
вызывается дважды из разных корневых конфигураций. В именах бакетов
используется префикс scoring, затем окружение, назначение и ID каталога.

| Назначение | Где создается | Кто работает с объектами | Старые версии |
| --- | --- | --- | ---: |
| state | [bootstrap](../infrastructure/bootstrap/main.tf) | backend - чтение и запись | 90 дней |
| dvc | [основной проект](../infrastructure/main.tf) | training - чтение и запись, serving - чтение | 30 дней |

Сроки выбраны для учебного проекта. Они отсчитываются с момента перехода
версии в неактуальное состояние. Для текущих объектов срок не задан.
Незавершенные составные загрузки отменяются через 7 дней. Для обоих бакетов
включено версионирование, отключены анонимное чтение, просмотр списка
и настроек. Установлены force_destroy = false и prevent_destroy = true.
Удаление самого ресурса из конфигурации снимает защиту prevent_destroy.

[Назначения IAM](../infrastructure/modules/storage/iam.tf) ограничены бакетом.
Роль storage.uploader используется для чтения и записи, storage.viewer для чтения.
Конфигурация управляет полным списком участников каждой указанной роли
на создаваемом бакете. Не назначайте эти же роли параллельно вручную.
Наследуемые права каталога требуют отдельной проверки. Выход dvc_remote
задает путь к моделям. Загрузка моделей будет на этапе интеграции DVC.

### Схема подключения для облачного окружения

В учебном режиме эти операции не выполняются. Обычная проверка запускает
только планы с подменой провайдера и инициализацию с -backend=false.

1. Для каждого окружения выделить отдельный каталог Yandex Cloud и отдельную
   рабочую директорию bootstrap. Передать environment и folder_id. Состояние
   bootstrap хранить отдельно от основного состояния, вне Git, с ограничением
   доступа и зашифрованной резервной копией. Бакет не хранит собственное
   исходное состояние.
2. После создания бакета взять выходы state_bucket и backend_account_id.
   Учетные данные для S3 передать через AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY
   из хранилища секретов. Учетные данные провайдера Yandex для управления
   ресурсами выдаются отдельно. В коде и выходных параметрах ключей нет.
3. Для [S3 backend](../infrastructure/backend.tf) передать при инициализации
   параметры `-backend-config="bucket=$STATE_BUCKET"` и
   `-backend-config="environments/$ENVIRONMENT/state.tfbackend"`.
   Использовать state_bucket из того же окружения. Профили
   [staging](../infrastructure/environments/staging/state.tfbackend) и
   [production](../infrastructure/environments/production/state.tfbackend)
   содержат только путь ключа. Для основного проекта изолировать рабочие
   каталоги и кеши .terraform по окружениям. При наличии локального состояния
   до миграции сделать резервную копию и проверить целевой бакет и ключ.
4. Для одного состояния разрешать только один процесс записи за раз.
   Распределенная блокировка в этой версии не настроена. Версионирование
   помогает восстановить данные, но не исключает конфликт параллельных записей.
   Перед автоматическим развертыванием нужна сериализация запусков по окружению.

Локальные тесты не проверяют уникальность имени в облаке, доступ по ключам,
запись состояния, восстановление из версии или фактическое исполнение IAM.

## 6. Мониторинг инфраструктуры

После перехода Yandex Monitoring в Monium в Terraform используется ресурс
yandex_monitoring_dashboard. [Модуль](../infrastructure/modules/monitoring/main.tf)
получает ID кластера и имя бакета DVC из основного плана. В каждом окружении
предусмотрены два дашборда. Выход dashboard_ids содержит их идентификаторы.

| Дашборд | Панели |
| --- | --- |
| Kubernetes | Загрузка CPU, доля памяти рабочего набора, число узлов с метриками CPU, память по узлам |
| Object Storage | Объем данных DVC в ГиБ и число объектов |

[Запросы](../infrastructure/modules/monitoring/queries.tf) используют метки
cluster_id и resource_id. CPU рассчитывается по изменению счетчика времени
в миллисекундах за секунду с учетом суммарного числа ядер. Для памяти
сумма рабочих наборов делится на общий объем. Это показатели кластера.
Среднее значение может скрыть перегрузку отдельного узла. Для space_usage
выбран storage_type = All, чтобы не складывать итог с отдельными классами.

[Сервисный аккаунт](../infrastructure/modules/monitoring/iam.tf) получает
monium.metrics.reader и monium.dashboards.viewer в каталоге окружения.
Права распространяются на метрики и дашборды всего каталога. Модуль
не выдает этому аккаунту доступ к содержимому бакетов.

### Пороги и локальная проверка

[Один файл порогов](../infrastructure/modules/monitoring/thresholds.json)
используется для линий на графиках и [проверки снимка](../infrastructure/monitoring.py).
Значения выбраны для демонстрации и требуют настройки по реальной нагрузке.

| Условие | staging | production |
| --- | ---: | ---: |
| CPU от указанного процента | 85 | 75 |
| Память от указанного процента | 90 | 80 |
| DVC от указанного объема, ГиБ | 10 | 50 |
| Минимальное число узлов | 1 | 3 |

Число узлов, передающих метрики CPU, служит индикатором потери телеметрии.
Для фактической проверки готовности локальный скрипт читает conditions
в nodes.items из снимка Kubernetes NodeList. Условия Ready=False, Unknown
или отсутствие Ready вызывают предупреждение по имени узла даже при
достаточном количестве других готовых узлов. Поле nodes можно заполнить
результатом kubectl get nodes -o json из своего кластера без передачи ключей.
Остальные поля содержат уже рассчитанные значения за тот же момент времени.

Воспроизведение на [синтетическом снимке](monitoring_example.json) из корня проекта:

```bash
module=sessions_tasks.ml_model_deployment.infrastructure.monitoring
sample=sessions_tasks/ml_model_deployment/docs/monitoring_example.json
poetry run python -m "$module" staging "$sample"
poetry run python -m "$module" production "$sample"
```

В staging все проверки дают OK. В production ожидаются WARN для CPU
(79% при пороге 75%) и готовности (два узла при минимуме три).
Код 0 означает норму, 1 - WARN или NO_DATA, 2 - ошибку входных данных.
Отсутствующее измерение дает NO_DATA. Пустой список узлов означает ноль
готовых узлов. Пример не обращается к облаку.

Линии порогов на дашбордах не отправляют уведомления. Постоянный сбор,
правила алертинга и доставка уведомлений относятся к этапу 5. Проверка
планов с mock_provider не исполняет запросы Monium и не подтверждает
наличие данных в облаке.

## 7. Воспроизведение

Все команды выполняются из корня репозитория в общем окружении Poetry.

### Адреса, ключи состояния, пороги и Python-тесты

```bash
poetry run python -m sessions_tasks.ml_model_deployment.infrastructure.check_local --offline
poetry run pytest sessions_tasks/ml_model_deployment/tests/test_infrastructure.py sessions_tasks/ml_model_deployment/tests/test_kubernetes.py sessions_tasks/ml_model_deployment/tests/test_storage.py sessions_tasks/ml_model_deployment/tests/test_monitoring.py -v
```

Этот режим не вызывает Terraform и не скачивает провайдер.

### Контейнерная проверка Terraform

Запустите Docker Desktop. Выполните из корня репозитория:

```bash
docker info --format '{{.ServerVersion}}'
docker compose version
poetry run python -m sessions_tasks.ml_model_deployment.infrastructure.check_local
```

[Compose](../infrastructure/compose.yaml) использует отдельное имя проекта
`mephi-scoring-iac`. Terraform 1.13.5 и провайдер Yandex 0.272.0 находятся
в образе. Установка Terraform, плагинов и Yandex Cloud CLI на macOS не нужна.

1. Python проверяет адреса и запускает проверку синтаксиса Compose.
2. [Dockerfile](../infrastructure/Dockerfile) берет образ HashiCorp.
   При сборке выполняется `terraform init -backend=false` только для versions.tf.
   Интернет нужен для скачивания образа и пакета провайдера.
3. После установки провайдера в образ копируются модули и тесты.
   Повторная инициализация регистрирует модули без backend. Для автономных
   тестов используется локальный пакет провайдера из корневого модуля.
   Контекст ограничен файлом .dockerignore. Домашний каталог, сокет Docker,
   ключи и каталог репозитория в контейнер не монтируются.
4. [Скрипт](../infrastructure/check_network.sh) выполняет fmt, validate и test.
   Для процесса с UID 10001 подключение к сети отключено. Корневая файловая
   система доступна только для чтения. Временные файлы находятся в tmpfs.
5. [Три сценария](../infrastructure/modules/network/tests/network.tftest.hcl)
   используют `mock_provider "yandex"` и `command = plan`. Два сценария
   проверяют профили, третий ожидает отклонения неизвестного окружения.
   [Еще три сценария](../infrastructure/modules/kubernetes/tests/kubernetes.tftest.hcl)
   проверяют приватность, права и GPU.
   [Тесты хранилища](../infrastructure/modules/storage/tests/storage.tftest.hcl)
   проверяют права, сроки и отклонение неизвестного назначения.
   [Тесты bootstrap](../infrastructure/bootstrap/tests/bootstrap.tftest.hcl)
   проверяют имена бакетов для обоих окружений.
   [Три сценария Monium](../infrastructure/modules/monitoring/tests/monitoring.tftest.hcl)
   проверяют состав дашбордов, выбор ресурсов и права чтения.
   [Два совместных плана](../infrastructure/tests/stack.tftest.hcl)
   проверяют передачу параметров между модулями. Все используют подмену и plan.
   Команда test вне этого проекта может создавать ресурсы.
6. Одноразовый контейнер удаляется после завершения. Образ и кеш сборки
   остаются в Docker Desktop для следующих запусков.

Если образ уже доступен, но загрузка провайдера из реестра не работает,
повторите сборку через зеркало Yandex Cloud:

```bash
poetry run python -m sessions_tasks.ml_model_deployment.infrastructure.check_local --mirror
```

Зеркало влияет только на загрузку провайдера. Оно не заменяет Docker Hub.
Пользовательские настройки Terraform на компьютере не меняются.

Ожидаемый результат контейнерной проверки - нулевой код возврата и 16
успешных сценариев Terraform (3 | 3 | 3 | 2 | 3 | 2). Отдельно фиксируются результаты pytest.
В случае сбоя форматирования diff выводится в терминал, исходные файлы
остаются без изменений. Не запускайте terraform apply для исправления ошибок.

## 8. Документация

- [Сеть Docker Compose](https://docs.docker.com/compose/how-tos/networking/)
- [Проверка конфигурации](https://developer.hashicorp.com/terraform/cli/commands/validate)
- [Подмена провайдера](https://developer.hashicorp.com/terraform/language/tests/mocking)
- [Команда terraform test](https://developer.hashicorp.com/terraform/cli/commands/test)
- [Настройка провайдера Yandex Cloud](https://yandex.cloud/ru/docs/terraform/quickstart)
- [VPC](https://yandex.cloud/en/docs/terraform/resources/vpc_network)
- [Подсети](https://yandex.cloud/en/docs/terraform/resources/vpc_subnet)
- [Удаленное состояние](https://yandex.cloud/ru/docs/tutorials/infrastructure-management/terraform-state-storage)

- [Кластер](https://yandex.cloud/ru/docs/terraform/resources/kubernetes_cluster)
- [Узлы](https://yandex.cloud/ru/docs/terraform/resources/kubernetes_node_group)
- [Права](https://yandex.cloud/ru/docs/managed-kubernetes/security/index)
- [Группы безопасности](https://yandex.cloud/ru/docs/managed-kubernetes/operations/connect/security-groups)
- [Платформы с GPU](https://yandex.cloud/ru/docs/compute/concepts/gpus)
- [Параметры бакета](https://yandex.cloud/ru/docs/terraform/resources/storage_bucket)
- [Управление ролями бакета](https://yandex.cloud/ru/docs/terraform/resources/storage_bucket_iam_binding)
- [Роли Object Storage](https://yandex.cloud/ru/docs/storage/security/)
- [Переход в Monium](https://yandex.cloud/ru/docs/monitoring/sunset)
- [Terraform для Monium](https://yandex.cloud/ru/docs/monium/tf-ref)
- [Показатели Kubernetes](https://yandex.cloud/ru/docs/monium/metrics-ref/managed-kubernetes-ref)
- [Показатели Object Storage](https://yandex.cloud/ru/docs/monium/metrics-ref/storage-ref)
- [Язык запросов](https://yandex.cloud/ru/docs/monium/concepts/querying-functions)
- [Права Monium](https://yandex.cloud/ru/docs/monium/security/)

## 9. Сводный отчет

[Отчет по инфраструктуре](INFRASTRUCTURE_REPORT.md) объединяет результаты
шести наборов Terraform, проверку профилей и четыре схемы.
[JSON](../artifacts/infrastructure_validation.json) содержит имена сценариев,
версии инструментов и SHA-256 входных файлов.

Из корня репозитория запустите одну команду с включенным Docker Desktop

```bash
poetry run python -m sessions_tasks.ml_model_deployment.infrastructure.report
```

При необходимости добавьте --mirror. Сборка использует сеть для загрузки
образа и провайдера. Контейнер проверки работает без сети.
Код 0 подтверждает успешную публикацию. При ненулевом коде имеющиеся
файлы не подтверждают текущий запуск. Дата в отчете означает время
его формирования. Исходный отчет собран по журналу этапа 2.4.
Новый запуск заменит этот источник результатами локальной проверки.

Хеш охватывает разрешенные файлы сборки, правила .dockerignore, Compose
и оба профиля backend. Схемы связей и IAM описывают проектные решения.
При изменении архитектуры обновите их подписи в report_figures.py.
