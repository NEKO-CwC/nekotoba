"""服务的设置，全部来自环境变量（docker compose 从 .env 读进来）。"""

import os

TOKEN = os.environ.get("NEKOTOBA_TOKEN", "")
DATA = os.environ.get("NEKOTOBA_DATA", "/data")
MODELS = os.environ.get("NEKOTOBA_MODELS", "/models")
SPEAKERLAB = os.environ.get("NEKOTOBA_SPEAKERLAB", "/opt/3D-Speaker")  # 里面有 speakerlab/
GPU_MATCH = os.environ.get("NEKOTOBA_GPU_MATCH", "A2000")  # 留空就不检查卡名
VRAM_CAP_MB = int(os.environ.get("NEKOTOBA_VRAM_CAP_MB", "4950"))
HOST = os.environ.get("NEKOTOBA_HOST", "0.0.0.0")
PORT = int(os.environ.get("NEKOTOBA_PORT", "8765"))
TIMEZONE = os.environ.get("NEKOTOBA_TIMEZONE", "Asia/Shanghai")

# WebDAV：原始录音、文字稿、词表都存在这里（和 voicememo 共用 voicememo/ 目录）。没配就只存在本地。
DAV_URL = os.environ.get("NEKOTOBA_DAV_URL", "")
DAV_USER = os.environ.get("NEKOTOBA_DAV_USER", "")
DAV_PASSWORD = os.environ.get("NEKOTOBA_DAV_PASSWORD", "")
DAV_ROOT = os.environ.get("NEKOTOBA_DAV_ROOT", "voicememo")
