# Общая группа разрешает служебный обмен только между ее участниками
resource "yandex_vpc_security_group" "internal" {
  name       = "${local.prefix}-internal"
  network_id = var.network.network_id
  labels     = local.labels

  ingress {
    protocol          = "ANY"
    predefined_target = "self_security_group"
  }

  ingress {
    protocol          = "TCP"
    predefined_target = "loadbalancer_healthchecks"
    from_port         = 0
    to_port           = 65535
  }

  ingress {
    protocol       = "ICMP"
    v4_cidr_blocks = ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"]
  }

  # Адреса Pod и Service требуются для обмена внутри кластера
  ingress {
    protocol       = "ANY"
    v4_cidr_blocks = [var.network.pod_cidr, var.network.service_cidr]
  }

  egress {
    protocol          = "ANY"
    predefined_target = "self_security_group"
  }

  egress {
    protocol       = "ANY"
    v4_cidr_blocks = [var.network.pod_cidr, var.network.service_cidr]
  }
}

# Исходящий доступ через шлюз нужен только рабочим узлам
resource "yandex_vpc_security_group" "nodes" {
  name       = "${local.prefix}-egress"
  network_id = var.network.network_id
  labels     = local.labels

  egress {
    protocol       = "ANY"
    v4_cidr_blocks = ["0.0.0.0/0"]
  }
}
