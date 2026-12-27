# Идентификаторы облачных ресурсов могут быть неизвестны до создания
resource "yandex_monitoring_dashboard" "scoring" {
  for_each = toset(["kubernetes", "storage"])

  folder_id = var.folder_id
  name      = "scoring-${var.environment}-${each.key}"
  title     = "Кредитный скоринг | ${var.environment} | ${each.key}"

  dynamic "widgets" {
    for_each = local.charts[each.key]
    iterator = panel

    content {
      position {
        x = (panel.key % 2) * 12
        y = floor(panel.key / 2) * 8
        w = 12
        h = 8
      }

      chart {
        title          = panel.value.title
        chart_id       = "${each.key}-${panel.key}"
        display_legend = true

        queries {
          target {
            query     = panel.value.query
            text_mode = true
          }

          # Линия предупреждения нужна только графикам с заданным порогом
          dynamic "target" {
            for_each = panel.value.limit == null ? [] : [panel.value.limit]

            content {
              query     = "alias(constant_line(${target.value}), \"Порог\")"
              text_mode = true
            }
          }
        }
      }
    }
  }
}

output "dashboard_ids" {
  description = "Идентификаторы дашбордов для последующей настройки доступа"
  value       = { for key, board in yandex_monitoring_dashboard.scoring : key => board.id }
}

output "thresholds" {
  description = "Пороги выбранного окружения для проверки согласованности с кластером"
  value       = local.limits
}
