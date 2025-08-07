# --- Stage 1: Builder ---
FROM python:3.11-slim-bookworm AS builder

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install build dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential libpq-dev && \
    rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt


# --- Stage 2: Final ---
FROM python:3.11-slim-bookworm

# Set working directory
WORKDIR /code

# Create non-root user
RUN useradd --create-home appuser
RUN chown -R appuser:appuser /code

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /usr/local/include /usr/local/include
COPY --from=builder /usr/local/share /usr/local/share

# Copy application source
COPY ./src /code/src

# Switch to non-root user
USER appuser

# Default command: Celery worker
CMD ["celery", "-A", "src.worker:app", "worker", "--loglevel=INFO"]
