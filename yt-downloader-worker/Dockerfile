FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Deno JS runtime for yt-dlp YouTube signature/n-challenge solving
COPY --from=denoland/deno:bin /deno /usr/local/bin/deno

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY studio studio
COPY start.py .

ENV PEAKCUT_YT_WORKER_HOST=0.0.0.0 \
    PEAKCUT_YT_WORKER_PORT=9100 \
    PYTHONUNBUFFERED=1

EXPOSE 9100
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9100/healthz', timeout=4)"

CMD ["python", "-u", "start.py"]
