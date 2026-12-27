locals {
  # Общий источник адресов для Terraform и независимой проверки в Python
  profiles = jsondecode(file("${path.module}/topology.json"))
  profile  = local.profiles[var.environment]
  prefix   = "credit-scoring-${var.environment}"

  # Номер подсети привязан к зоне, независимо от порядка зон в списке
  zone_numbers = {
    ru-central1-a = 0
    ru-central1-b = 1
    ru-central1-d = 2
  }

  labels = {
    project     = "credit-scoring"
    environment = var.environment
  }
}

resource "yandex_vpc_network" "scoring" {
  name   = local.prefix
  labels = local.labels
}

# Адреса Pod и Service резервируются отдельно от подсетей узлов
resource "yandex_vpc_subnet" "nodes" {
  for_each = toset(local.profile.zones)

  network_id     = yandex_vpc_network.scoring.id
  route_table_id = yandex_vpc_route_table.nodes.id
  name           = "${local.prefix}-${each.key}"
  zone           = each.key
  v4_cidr_blocks = [cidrsubnet(local.profile.nodes, 8, local.zone_numbers[each.key])]
  labels         = local.labels
}

# Приватные узлы скачивают образы через общий исходящий шлюз
resource "yandex_vpc_gateway" "nodes" {
  name   = "${local.prefix}-nat"
  labels = local.labels

  shared_egress_gateway {}
}

resource "yandex_vpc_route_table" "nodes" {
  name       = "${local.prefix}-routes"
  network_id = yandex_vpc_network.scoring.id
  labels     = local.labels

  static_route {
    destination_prefix = "0.0.0.0/0"
    gateway_id         = yandex_vpc_gateway.nodes.id
  }
}
