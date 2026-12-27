# Обоим сервисам нужны только их зависимости из общего poetry.lock
FROM python:3.13-slim AS packages
WORKDIR /build
COPY poetry.lock .
COPY sessions_tasks/ml_model_deployment/deployment/docker/packages.py .
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
# Установщик остается в сборщике, а окружение сервисов создаем без pip
RUN python -m venv --without-pip /opt/venv

FROM packages AS backend-packages
RUN python packages.py backend > requirements.txt \
    && python -m pip --python /opt/venv install -r requirements.txt \
    && python -m pip --python /opt/venv check

FROM packages AS frontend-packages
RUN python packages.py frontend > requirements.txt \
    && python -m pip --python /opt/venv install -r requirements.txt \
    && python -m pip --python /opt/venv check

# В рабочих образах нет датасета, кеша сборки и весов PyTorch
FROM python:3.13-slim AS runtime
WORKDIR /app
# Убираем также системный pip и резервную копию установщика из базового образа
RUN python -m pip uninstall -y pip \
    && rm -rf /usr/local/lib/python3.13/ensurepip \
    && python -I -c "from importlib.util import find_spec; assert find_spec('pip') is None"
ENV PATH="/opt/venv/bin:$PATH" HOME=/tmp PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER 10001:10001

FROM runtime AS backend
COPY --from=backend-packages /opt/venv /opt/venv
RUN python -I -c "from importlib.util import find_spec; assert find_spec('pip') is None; import fastapi, onnxruntime, sqlalchemy"
COPY sessions_tasks/ml_model_deployment/api ./sessions_tasks/ml_model_deployment/api
COPY sessions_tasks/ml_model_deployment/artifacts/v3.onnx sessions_tasks/ml_model_deployment/artifacts/validation_onnx.json ./sessions_tasks/ml_model_deployment/artifacts/
EXPOSE 8000
CMD ["uvicorn", "sessions_tasks.ml_model_deployment.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

# DVC остается инструментом сборки и не попадает в рабочий образ
FROM python:3.12-slim AS dvc
ENV DVC_NO_ANALYTICS=1 PYTHONUNBUFFERED=1
# DVC 3.63.0 использует внутренний маркер из ветки pathspec 0.12
RUN python -m pip install --no-cache-dir \
        "dvc[s3]==3.63.0" "boto3>=1.35,<2" "pathspec==0.12.1" \
    && python -m pip check \
    && python -c "import boto3, dvc_s3" \
    && dvc --version

# Проверяем восстановление в новом проекте без доступа к сети и кешу отправителя
RUN --network=none --mount=type=tmpfs,target=/check set -eu; \
    mkdir /check/source /check/remote /check/target; \
    cd /check/source; \
    dvc init --no-scm; \
    dvc remote add -d storage /check/remote; \
    echo scoring > sample.txt; \
    dvc add sample.txt; \
    dvc push sample.txt.dvc; \
    cd /check/target; \
    dvc init --no-scm; \
    dvc remote add -d storage /check/remote; \
    cp /check/source/sample.txt.dvc .; \
    dvc pull sample.txt.dvc; \
    test "$(cat sample.txt)" = scoring

COPY sessions_tasks/ml_model_deployment/deployment/dvc/transfer.py sessions_tasks/ml_model_deployment/deployment/dvc/release.json /opt/

COPY sessions_tasks/ml_model_deployment/deployment/dvc/pointers/ /opt/pointers/

FROM dvc AS restore
COPY sessions_tasks/ml_model_deployment/artifacts/dvc-release/files/md5/ /offline/files/md5/
RUN --network=none python /opt/transfer.py build

FROM runtime AS backend-dvc
COPY --from=backend-packages /opt/venv /opt/venv
RUN python -I -c "from importlib.util import find_spec; assert find_spec('pip') is None; import fastapi, onnxruntime, sqlalchemy"
COPY sessions_tasks/ml_model_deployment/api ./sessions_tasks/ml_model_deployment/api
COPY --from=restore /model/ ./sessions_tasks/ml_model_deployment/artifacts/
EXPOSE 8000
CMD ["uvicorn", "sessions_tasks.ml_model_deployment.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

FROM runtime AS frontend
COPY --from=frontend-packages /opt/venv /opt/venv
RUN python -I -c "from importlib.util import find_spec; assert find_spec('pip') is None; import streamlit, pandas, httpx"
COPY sessions_tasks/ml_model_deployment/frontend ./frontend
EXPOSE 8501
CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false", "--server.maxUploadSize=1"]
