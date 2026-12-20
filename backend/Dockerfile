FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/appuser/.cache/huggingface

WORKDIR /app

# CPU-only PyTorch first (the default wheel bundles ~2 GB of CUDA libraries we don't need).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt requirements-base.txt ./
RUN pip install -r requirements.txt

COPY app ./app

RUN useradd --create-home appuser && mkdir -p /home/appuser/.cache/huggingface && chown -R appuser /app /home/appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=6s --start-period=90s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
