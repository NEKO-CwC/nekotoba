"""服务的设置，全部来自环境变量（docker compose 从 .env 读进来）。"""

import os

TOKEN = os.environ.get("NEKOTOBA_TOKEN", "")
DATA = os.environ.get("NEKOTOBA_DATA", "/data")
MODELS = os.environ.get("NEKOTOBA_MODELS", "/models")
SPEAKERLAB = os.environ.get("NEKOTOBA_SPEAKERLAB", "/opt/3D-Speaker")  # 里面有 speakerlab/
GPU_MATCH = os.environ.get("NEKOTOBA_GPU_MATCH", "A2000")  # 留空就不检查卡名
VRAM_CAP_MB = int(os.environ.get("NEKOTOBA_VRAM_CAP_MB", "5500"))
# 写字时一次送几块（每块 30 秒）。一次一块时卡在 CPU 逐字发任务上，显卡只用三成；两块快 1.6 倍，四块超显存
ASR_BATCH = int(os.environ.get("NEKOTOBA_ASR_BATCH", "2"))
HOST = os.environ.get("NEKOTOBA_HOST", "0.0.0.0")
PORT = int(os.environ.get("NEKOTOBA_PORT", "8765"))
TIMEZONE = os.environ.get("NEKOTOBA_TIMEZONE", "Asia/Shanghai")

# WebDAV：原始录音、文字稿、词表、人表都存在 nekotoba/ 下（和 voicememo 客户端共用）。没配就只存在本地。
# 服务最好用一个只能看到 nekotoba/ 的账户：那时它的根就是 nekotoba/，DAV_ROOT 留空；
# 用能看到整个盘的账户时 DAV_ROOT 写 nekotoba。
DAV_URL = os.environ.get("NEKOTOBA_DAV_URL", "")
DAV_USER = os.environ.get("NEKOTOBA_DAV_USER", "")
DAV_PASSWORD = os.environ.get("NEKOTOBA_DAV_PASSWORD", "")
DAV_ROOT = os.environ.get("NEKOTOBA_DAV_ROOT", "")
