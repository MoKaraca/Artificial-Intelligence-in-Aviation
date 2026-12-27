# Multi-target Dockerfile for Stage 4 Field Compute Node
# Build CPU/bench target: docker build --target cpu -t ara-proje-field-node:cpu .
# Build RTX 5050 CUDA target: docker build --target cuda -t ara-proje-field-node:cuda .

FROM python:3.11-slim AS cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-cpu.txt ./
RUN pip install --no-cache-dir -r requirements-cpu.txt

COPY app ./app
RUN mkdir -p /tmp/field-node-spool /videos /models

CMD ["python", "-m", "app.main"]


FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime AS cuda

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,video,utility

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-cpu.txt requirements-gpu.txt ./
RUN pip install --no-cache-dir --break-system-packages -r requirements-gpu.txt

COPY app ./app
RUN mkdir -p /tmp/field-node-spool /videos /models

CMD ["python", "-m", "app.main"]
