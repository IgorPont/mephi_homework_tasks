output "network_id" {
  description = "Идентификатор сети для кластера"
  value       = yandex_vpc_network.scoring.id
}

output "subnet_ids" {
  description = "Идентификаторы подсетей узлов по зонам"
  value       = { for zone, subnet in yandex_vpc_subnet.nodes : zone => subnet.id }
}

output "pod_cidr" {
  description = "Диапазон адресов Pod"
  value       = local.profile.pods
}

output "service_cidr" {
  description = "Диапазон адресов Service"
  value       = local.profile.services
}
