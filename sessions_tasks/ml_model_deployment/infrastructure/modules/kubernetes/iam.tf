# Права узлов не позволяют управлять кластером
locals {
  roles = {
    master = "k8s.clusters.agent"
    nodes  = "container-registry.images.puller"
  }
}

resource "yandex_iam_service_account" "scoring" {
  for_each = local.roles

  name      = "${local.prefix}-${each.key}"
  folder_id = var.folder_id
}

# Добавляем отдельных участников без замены других назначений в каталоге
resource "yandex_resourcemanager_folder_iam_member" "scoring" {
  for_each = local.roles

  folder_id = var.folder_id
  role      = each.value
  member    = "serviceAccount:${yandex_iam_service_account.scoring[each.key].id}"
}
