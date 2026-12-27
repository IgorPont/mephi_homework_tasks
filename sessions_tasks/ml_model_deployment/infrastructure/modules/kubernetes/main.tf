locals {
  prefix = "credit-scoring-${var.environment}"
  labels = {
    project     = "credit-scoring"
    environment = var.environment
  }
}

resource "yandex_kubernetes_cluster" "scoring" {
  name                    = local.prefix
  folder_id               = var.folder_id
  network_id              = var.network.network_id
  cluster_ipv4_ranges     = [var.network.pod_cidr]
  service_ipv4_range      = var.network.service_cidr
  network_policy_provider = "CALICO"
  service_account_id      = yandex_iam_service_account.scoring["master"].id
  node_service_account_id = yandex_iam_service_account.scoring["nodes"].id
  labels                  = local.labels

  # Число размещений мастера определяется профилем VPC
  master {
    public_ip          = false
    security_group_ids = [yandex_vpc_security_group.internal.id]

    dynamic "master_location" {
      for_each = var.network.subnet_ids

      content {
        zone      = master_location.key
        subnet_id = master_location.value
      }
    }
  }

  depends_on = [yandex_resourcemanager_folder_iam_member.scoring]
}

output "cluster_id" {
  description = "Идентификатор Managed Kubernetes"
  value       = yandex_kubernetes_cluster.scoring.id
}

output "capacity" {
  description = "План размещения и пределы масштабирования CPU по зонам"

  value = {
    masters = length(var.network.subnet_ids)
    groups  = keys(yandex_kubernetes_node_group.workers)

    cpu = {
      for name, group in yandex_kubernetes_node_group.workers :
      name => one(one(group.scale_policy).auto_scale).max if name != "gpu"
    }
  }
}
