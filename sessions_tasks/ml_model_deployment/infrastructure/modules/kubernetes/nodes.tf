locals {
  # Масштабирование задается отдельно для каждой зоны
  cpu_max = var.environment == "production" ? 4 : 2

  groups = merge(
    { for zone in keys(var.network.subnet_ids) : "cpu-${zone}" => zone },
    var.enable_gpu ? { gpu = "ru-central1-a" } : {}
  )
}

resource "yandex_kubernetes_node_group" "workers" {
  for_each = local.groups

  cluster_id  = yandex_kubernetes_cluster.scoring.id
  name        = "${local.prefix}-${each.key}"
  labels      = local.labels
  node_labels = { workload = each.key == "gpu" ? "training" : "inference" }

  # Обычные Pod не должны занимать узел с ускорителем
  node_taints = each.key == "gpu" ? ["dedicated=gpu:NoSchedule"] : []

  allocation_policy {
    location {
      zone = each.value
    }
  }

  instance_template {
    platform_id = each.key == "gpu" ? "gpu-standard-v3" : "standard-v3"

    resources {
      cores  = each.key == "gpu" ? 28 : 4
      memory = each.key == "gpu" ? 119 : 8
      gpus   = each.key == "gpu" ? 1 : 0
    }

    boot_disk {
      type = "network-ssd"
      size = each.key == "gpu" ? 128 : 64
    }

    container_runtime {
      type = "containerd"
    }

    dynamic "gpu_settings" {
      for_each = each.key == "gpu" ? [1] : []

      content {
        gpu_environment = "runc_drivers_cuda"
      }
    }

    network_interface {
      nat        = false
      subnet_ids = [var.network.subnet_ids[each.value]]

      security_group_ids = [
        yandex_vpc_security_group.internal.id,
        yandex_vpc_security_group.nodes.id
      ]
    }
  }

  # В каждый план группы попадает ровно одна политика масштабирования
  scale_policy {
    dynamic "auto_scale" {
      for_each = each.key == "gpu" ? [] : [1]

      content {
        min     = 1
        initial = 1
        max     = local.cpu_max
      }
    }

    dynamic "fixed_scale" {
      for_each = each.key == "gpu" ? [1] : []

      content {
        size = 1
      }
    }
  }
}
