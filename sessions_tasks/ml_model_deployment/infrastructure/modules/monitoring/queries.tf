locals {
  # Область каждого запроса ограничена ресурсом текущего окружения
  nodes  = "service=\"managed-kubernetes\", cluster_id=\"${var.cluster_id}\""
  bucket = "service=\"storage\", resource_type=\"bucket\", resource_id=\"${var.bucket_name}\""

  limits = jsondecode(file("${path.module}/thresholds.json"))[var.environment]

  # Счетчик CPU задан в миллисекундах, производная приводится к доле всех ядер
  cpu_time = "non_negative_derivative({${local.nodes}, name=\"node.cpu.core_usage_time\"})"
  cores    = "{${local.nodes}, name=\"node.cpu.total_cores\"}"
  used     = "{${local.nodes}, name=\"node.memory.working_set_bytes\"}"
  total    = "{${local.nodes}, name=\"node.memory.total_bytes\"}"

  # Размер суммируется по типам объектов только в общем классе хранения
  charts = {
    kubernetes = [
      {
        title = "Загрузка CPU кластера, %"
        query = "100 * series_sum(${local.cpu_time}) / (1000 * series_sum(${local.cores}))"
        limit = local.limits.cpu_percent
      },
      {
        title = "Рабочий набор памяти кластера, %"
        query = "100 * series_sum(${local.used}) / series_sum(${local.total})"
        limit = local.limits.memory_percent
      },
      {
        title = "Узлы, передающие метрики CPU"
        query = "series_count(${local.cores})"
        limit = local.limits.min_nodes
      },
      {
        title = "Рабочий набор памяти по узлам, ГиБ"
        query = "${local.used} / 1073741824"
        limit = null
      }
    ]
    storage = [
      {
        title = "Объем хранилища DVC, ГиБ"
        query = "series_sum({${local.bucket}, name=\"space_usage\", storage_type=\"All\"}) / 1073741824"
        limit = local.limits.storage_gib
      },
      {
        title = "Количество объектов DVC"
        query = "series_sum({${local.bucket}, name=\"object_count\"})"
        limit = null
      }
    ]
  }
}
