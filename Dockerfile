
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# LightGBM requires the OpenMP runtime library.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch rather than the default PyPI build.
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch

# Install the application and hybrid retrieval dependencies.
COPY pyproject.toml ./
COPY src ./src

RUN pip install --no-cache-dir ".[serving]"

# Copy runtime configuration and required application data.
COPY config.yaml ./
COPY data ./data
COPY artifacts/ranker.txt ./artifacts/ranker.txt

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

