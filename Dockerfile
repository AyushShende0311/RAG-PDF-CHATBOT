# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install system dependencies needed to build Python packages
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies into a local directory
# (copying requirements first maximises Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --target=/app/packages -r requirements.txt


# ── Stage 2: Production ───────────────────────────────────────────────────────
FROM python:3.11-slim AS production

WORKDIR /app

# Copy installed packages from builder (no build tools in final image)
COPY --from=builder /app/packages /app/packages

# Copy application source code
COPY . .

# Create a non-root user for security
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

# Add packages to Python path
ENV PYTHONPATH=/app/packages
ENV PYTHONUNBUFFERED=1

# Cloud Run / Docker expects port 8080
EXPOSE 8080

# Health check (Cloud Run uses this to verify the container is ready)
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8080/health').raise_for_status()"

# Run FastAPI with Uvicorn
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
