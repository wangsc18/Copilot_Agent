FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /opt/annotator

COPY app ./app

RUN mkdir -p /opt/annotator/data/projects

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=2)"

CMD ["python", "-m", "app.server", "--host", "0.0.0.0", "--data-dir", "/opt/annotator/data"]
