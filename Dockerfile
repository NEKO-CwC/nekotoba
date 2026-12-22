# nekotoba：本地转写服务（Qwen3-ASR + 声纹分人）。模型不进镜像，从 /models 只读挂进来。
FROM python:3.12-slim-bookworm

ARG PIP_INDEX_URL=https://pypi.org/simple/
ENV PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    NEKOTOBA_SPEAKERLAB=/opt/3D-Speaker

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg ca-certificates curl gcc g++ \
 && rm -rf /var/lib/apt/lists/*

# 最大、最少变的一层放最前：改代码不会重下 torch。vLLM 0.14.0 钉着 torch 2.9.1（PyPI 上的就是 cu128），
# 也是 qwen-asr 0.0.6 要的那个版本。vLLM 启动时要现编一点代码，所以上面装了 gcc。
RUN pip install vllm==0.14.0 torchaudio==2.9.1

RUN pip install qwen-asr==0.0.6 audioread==3.1.0 scipy scikit-learn soundfile pyyaml \
 && pip install --no-deps silero-vad==6.3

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

# 显存按需拼接，少碎片。2026-12-22 实测（WSL2 里能用）：不开，三个模型一起转录音时峰值 5.91 GB，正好顶到上限；开了 5.72 GB。
# 放在最后：改它不会重装上面那几层。
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=4).status == 200 else 1)"

CMD ["python", "-m", "nekotoba.app"]
