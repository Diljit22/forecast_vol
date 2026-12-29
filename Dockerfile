# CPU-only container image for the sample demo.
# Build:  docker build -t forecast_vol .
# Run :   docker run --rm forecast_vol
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        git \
        curl \
        ca-certificates \
        gfortran \
        libopenblas-dev \
        liblapack-dev \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY data/sample ./data/sample
COPY Makefile ./

RUN python -m pip install --upgrade pip setuptools wheel \
 && python -m pip install .

CMD ["python", "-m", "forecast_vol.demo"]
