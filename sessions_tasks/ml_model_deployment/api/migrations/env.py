"""Применение миграций PostgreSQL в отдельном контейнере перед запуском API."""

from alembic import context

from sessions_tasks.ml_model_deployment.api.storage import connect, metadata

# Приложение не изменяет структуру базы при старте рабочих процессов
with connect().connect() as connection:
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()
