mock_provider "yandex" {}

# Фиктивные идентификаторы позволяют проверить модуль отдельно от сети
variables {
  folder_id   = "b1g00000000000000000"
  environment = "staging"
  network = {
    network_id   = "enp00000000000000000"
    subnet_ids   = { ru-central1-a = "e9b00000000000000000" }
    pod_cidr     = "10.11.0.0/16"
    service_cidr = "10.12.0.0/16"
  }
}

run "private_cluster" {
  command = plan

  assert {
    condition = (
      !one(yandex_kubernetes_cluster.scoring.master).public_ip &&
      length(one(yandex_kubernetes_cluster.scoring.master).master_location) == 1 &&
      yandex_kubernetes_cluster.scoring.network_policy_provider == "CALICO" &&
      one(yandex_kubernetes_cluster.scoring.cluster_ipv4_ranges) == var.network.pod_cidr &&
      yandex_kubernetes_cluster.scoring.service_ipv4_range == var.network.service_cidr
    )
    error_message = "Проверьте приватный мастер, диапазоны и Calico."
  }

  assert {
    condition = (
      length(yandex_kubernetes_node_group.workers) == 1 &&
      one(one(yandex_kubernetes_node_group.workers["cpu-ru-central1-a"].scale_policy).auto_scale).max == 2 &&
      !one(one(yandex_kubernetes_node_group.workers["cpu-ru-central1-a"].instance_template).network_interface).nat
    )
    error_message = "Для staging нужна одна приватная группа CPU."
  }
}

run "least_privilege" {
  command = plan

  assert {
    condition = (
      length(yandex_iam_service_account.scoring) == 2 &&
      yandex_resourcemanager_folder_iam_member.scoring["master"].role == "k8s.clusters.agent" &&
      yandex_resourcemanager_folder_iam_member.scoring["nodes"].role == "container-registry.images.puller"
    )
    error_message = "Проверьте разделение полномочий."
  }

  assert {
    condition = alltrue([
      for rule in yandex_vpc_security_group.internal.ingress :
      !contains(coalesce(tolist(rule.v4_cidr_blocks), tolist([])), "0.0.0.0/0")
    ])
    error_message = "Входящий доступ из интернета запрещен."
  }
}

run "gpu_training" {
  command = plan

  variables {
    enable_gpu = true
  }

  assert {
    condition = (
      length(yandex_kubernetes_node_group.workers) == 2 &&
      one(one(yandex_kubernetes_node_group.workers["gpu"].instance_template).resources).gpus == 1 &&
      one(one(yandex_kubernetes_node_group.workers["gpu"].scale_policy).fixed_scale).size == 1 &&
      contains(yandex_kubernetes_node_group.workers["gpu"].node_taints, "dedicated=gpu:NoSchedule")
    )
    error_message = "Проверьте количество GPU и изоляцию от обычных задач."
  }
}
