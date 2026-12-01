# STW Cut for Hugging Face Spaces (CPU-only, no GPU)
FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg ca-certificates bzip2 fonts-noto-core fonts-noto-cjk \
 && rm -rf /var/lib/apt/lists/*

# yt-dlp needs a JavaScript runtime for YouTube
COPY --from=denoland/deno:bin /deno /usr/local/bin/deno

# Hugging Face Spaces runs containers as non-root user UID 1000
RUN useradd -m -u 1000 user

WORKDIR /home/user/app

COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user studio studio
COPY --chown=user:user web web

RUN mkdir -p /home/user/app/data && chown -R user:user /home/user/app

USER user

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    STWCUT_DATA=/home/user/app/data \
    STWCUT_HOST=0.0.0.0 \
    STWCUT_PORT=7860 \
    STWCUT_TRUST_PROXY=1 \
    STWCUT_ALLOW_ANY_HOST=1 \
    STWCUT_JOB_WORKERS=2 \
    STWCUT_MAX_LIVE=1 \
    STWCUT_BUSY_CPU=85 \
    STWCUT_MIN_FREE_RAM_GB=1.5 \
    PYTHONUNBUFFERED=1

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/healthz', timeout=4)"

# Downloads the compact CPU speech model (~480 MB) into /home/user/app/data/models on first start
CMD ["python", "-m", "studio.server"]
