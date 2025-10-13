# Single, optimized Dockerfile for Synapse Workers
# This file replaces ALL other Dockerfiles - no more confusion!
ARG PYTHON_VERSION=3.11-slim-bookworm

# ====================================================================
# STAGE 1: CPU Worker
# ====================================================================
FROM python:${PYTHON_VERSION} AS worker-cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Install system dependencies (this layer rarely changes)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    tesseract-ocr \
    libtesseract-dev \
    libmagic1 \
    git \
    curl \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first (this layer only changes when requirements change)
COPY requirements-optimized.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir --timeout=1000 -r requirements-optimized.txt

# Install PyTorch CPU (this layer only changes when PyTorch version changes)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir --timeout=1000 torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Copy and run NLTK download script (this layer only changes when NLTK data changes)
COPY download_nltk.py .
RUN python download_nltk.py || echo "NLTK download failed, continuing..."

# Create user (this layer rarely changes)
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

ENV PYTHONPATH=/app NLTK_DATA=/app/nltk_data

# NOTE: We DON'T copy source code here because it's mounted as a volume
# This means Docker will only rebuild when requirements change, not when code changes

CMD ["celery", "-A", "src.worker:app", "worker", "-Q", "cpu_light,cpu_heavy", "--loglevel=INFO", "-c", "1"]

# ====================================================================
# STAGE 2: GPU Worker
# ====================================================================
FROM python:3.11-slim-bookworm AS worker-gpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Install system dependencies (this layer rarely changes)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    libtesseract-dev \
    libmagic1 \
    git \
    curl \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install PyTorch GPU first (this layer only changes when PyTorch version changes)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir --timeout=1000 torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Copy requirements (this layer only changes when requirements change)
COPY requirements-optimized.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir --timeout=1000 -r requirements-optimized.txt

# Install GPU-specific requirements (this layer only changes when GPU requirements change)
COPY requirements-gpu-optimized.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir --timeout=1000 -r requirements-gpu-optimized.txt

# Copy and run NLTK download script (this layer only changes when NLTK data changes)
COPY download_nltk.py .
RUN python download_nltk.py || echo "NLTK download failed, continuing..."

# Create user (this layer rarely changes)
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

ENV PYTHONPATH=/app NLTK_DATA=/app/nltk_data

# NOTE: We DON'T copy source code here because it's mounted as a volume
# This means Docker will only rebuild when requirements change, not when code changes

CMD ["celery", "-A", "src.worker:app", "worker", "-Q", "gpu", "--loglevel=INFO", "--pool=solo", "-n", "gpu-worker@%h"]