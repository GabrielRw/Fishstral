FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY src/safety /app/src/safety
COPY src/edge /app/src/edge
RUN printf '%s\n' '"""Fishstral runtime package subset."""' > /app/src/__init__.py

RUN mkdir -p /data/logs

CMD ["python", "-m", "src.edge.shadow_gateway", "--simulate", "--smoke-ticks", "60", "--output-dir", "/data/logs"]
