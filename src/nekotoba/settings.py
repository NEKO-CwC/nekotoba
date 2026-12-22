"""服务的设置，全部来自环境变量（docker compose 从 .env 读进来）。"""

import os

TOKEN = os.environ.get("NEKOTOBA_TOKEN", "")
DATA = os.environ.get("NEKOTOBA_DATA", "/data")
MODELS = os.environ.get("NEKOTOBA_MODELS", "/models")
SPEAKERLAB = os.environ.get("NEKOTOBA_SPEAKERLAB", "/opt/3D-Speaker")  # 里面有 speakerlab/
GPU_MATCH = os.environ.get("NEKOTOBA_GPU_MATCH", "A2000")  # 留空就不检查卡名
# 显存怎么分（6 GB 的 A2000，物理上能用约 5.87 GB）。平时：写字 3.6 GB + 声纹 0.7 GB；对时间时：对时间 3.4 GB + 声纹
WRITER_GPU_SHARE = float(os.environ.get("NEKOTOBA_WRITER_GPU_SHARE", "0.58"))
VOICE_CAP_MB = int(os.environ.get("NEKOTOBA_VOICE_CAP_MB", "700"))
ALIGNER_CAP_MB = int(os.environ.get("NEKOTOBA_ALIGNER_CAP_MB", "4500"))
CONTEXT_CHARS = 500  # 词表最多带多少字给写字模型，再长就挤掉写字的地方了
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
