FROM python:3.12.8-slim
WORKDIR /service
COPY requirements-api.txt .
RUN python -m pip install --no-cache-dir -r requirements-api.txt
ARG MODEL=v2
COPY src/__init__.py src/app.py ./src/
COPY models/${MODEL}/ ./model/
ENV MODEL_DIR=/service/model PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=3s --timeout=2s --start-period=10s --retries=20 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=1)"
CMD ["python", "-m", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
