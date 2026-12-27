# Изолируем зависимости отчета от API и основного окружения Poetry
FROM python:3.12-slim AS packages
COPY poetry.lock sessions_tasks/ml_model_deployment/deployment/docker/packages.py ./
RUN python packages.py drift > locked.txt && python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir \
    -r locked.txt evidently==0.6.7 numpy==1.26.4 scikit-learn==1.6.1 scipy==1.15.3 \
    && /opt/venv/bin/pip check

FROM python:3.12-slim
ENV PATH="/opt/venv/bin:$PATH" HOME=/tmp DO_NOT_TRACK=1 EVIDENTLY_DO_NOT_TRACK=1 \
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY --from=packages /opt/venv /opt/venv
WORKDIR /app
COPY sessions_tasks/ml_model_deployment/drift/*.py ./drift/
COPY sessions_tasks/ml_model_deployment/api/scoring.py sessions_tasks/ml_model_deployment/api/storage.py ./api/
COPY sessions_tasks/ml_model_deployment/models/dataset.py ./models/
USER 10001:10001
RUN python -c "from evidently import ColumnMapping; from evidently.report import Report; from evidently.metric_preset import DataDriftPreset"
CMD ["uvicorn", "app.drift.service:app", "--app-dir", "/", "--host", "0.0.0.0", "--port", "9102", "--no-access-log"]
