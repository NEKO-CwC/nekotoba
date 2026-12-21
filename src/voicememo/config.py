"""配置。

可选的 ~/.voicememo/config.toml 覆盖下面的默认值。
DAV 密码在钥匙串里，不在配置里；browser-sessions 的令牌每次经 SSH 读进内存，不落盘。
WebDAV 地址（dav_url）和 browser-sessions 所在机器（sessions_host）没有默认值，要写进 config.toml。
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from .errors import UserError

HOME = Path(os.environ.get("VOICEMEMO_HOME", Path.home() / ".voicememo"))
CONFIG_PATH = HOME / "config.toml"
STATE_PATH = HOME / "state.json"
CACHE_DIR = HOME / "cache"
CHECKPOINT_DIR = HOME / "oss-checkpoints"
DEFAULT_RECORDINGS = Path.home() / "Library/Group Containers/group.com.apple.VoiceMemos.shared/Recordings"
SPEAKERS = {-1: "不区分", 1: "单人演讲", 2: "两人对话", 0: "多人讨论"}  # 听悟的 roleSplitNum


@dataclass
class Config:
    # 归档路径、显示、解释时间范围都用这个时区。不用设备的时区：它不一定是你当时所在地。
    timezone: str = "Asia/Shanghai"
    recordings_dir: str = str(DEFAULT_RECORDINGS)
    min_seconds: float = 3.0  # 更短的录音跳过
    dav_url: str = ""  # 例如 https://dav.example.com/dav/
    dav_user: str = "dav"
    dav_root: str = "nekotoba"  # 下面有 raw/、content/，以及 nekotoba 服务写的 transcripts/、glossary.yaml、people/
    # 跑 browser-sessions 的机器的地址，SSH 用。写 IP 比写短名字稳：有的代理软件会把短名字解析成 198.18.x.x 的假地址。
    sessions_host: str = ""
    sessions_namespace: str = "browser-sessions"
    sessions_name: str = "tingwu"
    lang: str = "cn"  # cn 中文、en 英文、ja 日文、cant 粤语、cn_en 中英混合
    # 区分说话人，用听悟网页的取值：-1 不区分、1 单人演讲、2 两人对话、0 多人讨论。
    # （2026-12-01 查实；之前误用 4，听悟不认，结果全标成“发言人1”。）
    speakers: int = 0
    # nekotoba 服务（本地转写），例如 http://<Windows 机器>:8765。voicememo send 用。
    nekotoba_url: str = ""


def need(cfg: "Config", key: str) -> str:
    """取一个没有默认值、必须写进 config.toml 的设置；没写就说清楚要写什么。"""
    value = getattr(cfg, key)
    if not value:
        hint = {"dav_url": "WebDAV 地址，例如 https://dav.example.com/dav/",
                "sessions_host": "跑 browser-sessions 的机器的地址（SSH 用）"}.get(key, key)
        raise UserError(f"{CONFIG_PATH} 里没写 {key}（{hint}）")
    return value


def load() -> Config:
    cfg = Config()
    if CONFIG_PATH.exists():
        try:
            data = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise UserError(f"{CONFIG_PATH} 格式不对：{e}") from e
        names = {f.name for f in fields(Config)}
        for key, value in data.items():
            if key not in names:
                raise UserError(f"{CONFIG_PATH} 里有不认识的设置：{key}")
            setattr(cfg, key, value)
    if cfg.speakers not in SPEAKERS:
        raise UserError(f"{CONFIG_PATH} 里的 speakers 只能是 -1（不区分）、1（单人）、2（两人）、0（多人），现在是 {cfg.speakers}")
    return cfg
