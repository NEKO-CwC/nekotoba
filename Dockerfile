# nekotoba：本地转写服务（Qwen3-ASR + 声纹分人）。模型不进镜像，从 /models 只读挂进来。
FROM python:3.12-slim-bookworm

ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ENV PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    NEKOTOBA_SPEAKERLAB=/opt/3D-Speaker

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*

# 最大、最少变的一层放最前：改代码不会重下 torch。
RUN pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 \
      --extra-index-url ${PIP_INDEX_URL}

RUN pip install qwen-asr==0.0.6 audioread==3.1.0 scipy scikit-learn soundfile pyyaml

# 3D-Speaker 的 speakerlab（CAM++、ERes2NetV2 的官方实现），钉在实验用过的那个提交。
ARG SPEAKER_REF=065629c313eaf1a01c65c640c46d77e61e9607b4
RUN mkdir -p /opt/3D-Speaker \
 && curl -fsSL "https://github.com/modelscope/3D-Speaker/archive/${SPEAKER_REF}.tar.gz" \
    | tar -xz -C /opt/3D-Speaker --strip-components=1 "3D-Speaker-${SPEAKER_REF}/speakerlab" \
 && test -d /opt/3D-Speaker/speakerlab

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[server]"

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=4).status == 200 else 1)"

CMD ["python", "-m", "nekotoba.app"]
