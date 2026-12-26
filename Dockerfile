# CPU image for the Upscaler web app. GPU wheels are intentionally not used:
# torch and torchvision come from the PyTorch CPU index so the container runs
# on a plain machine.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    PIP_RESUME_RETRIES=10 \
    UPSCALER_HOST=0.0.0.0 \
    UPSCALER_PORT=7860 \
    UPSCALER_DEVICE=cpu \
    UPSCALER_WEIGHTS_DIR=/data/weights \
    UPSCALER_LIBRARY=/data/library \
    UPSCALER_CONFIG=/data/config.json

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# python:3.11-slim-bookworm ships pip 24.0. That release reports a truncated
# wheel download as a hash mismatch and cannot resume the transfer. CPU torch
# and imageio-ffmpeg are large enough for that to fail the image build.
RUN pip install --no-cache-dir --upgrade "pip>=25.1"

WORKDIR /app

COPY pyproject.toml README.md LICENSE app.py ./
COPY upscaler ./upscaler

# torchvision must come from the same CPU index as torch. The PyPI Linux
# build links against CUDA torch, and mixing the two breaks compiled ops.
RUN pip install --no-cache-dir "torch>=2.0" "torchvision" \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir ".[gui,face,video]" \
    && mkdir -p /data/weights /data/library

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4)"

CMD ["python", "app.py"]
