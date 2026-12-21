"""raw 里的命名：raw/年/月/年-月-日_时分_标题_短ID.docx（按配置的时区）。

短 ID 是录音 ID 的前 8 位，写在文件名里，靠它判断“这条录音已经进过 raw”。
听悟里的任务名和文件名（不含扩展名）一样，方便对照。

不是 voicememo 传的听悟任务（比如手动上传的）没有录音 ID：短 ID 取听悟任务 ID（transId）的
sha256 前 8 位，时间取听悟收到它的时间，标题取听悟里的任务名。视频任务的画面清单存在 raw 里
和 docx 同名的 .frames.json。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from zoneinfo import ZoneInfo

_BAD = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
_SPACES = re.compile(r"\s+")
_SHORT = re.compile(r"_([0-9a-f]{8})(?:_\d+)?\.docx$")
FRAMES_SUFFIX = ".frames.json"


def clean_title(title: str, limit: int = 40) -> str:
    t = _SPACES.sub(" ", _BAD.sub(" ", title)).strip().strip(".")
    return t[:limit].rstrip() or "录音"


def base_name(start: dt.datetime, title: str, short: str, tz: str) -> str:
    local = start.astimezone(ZoneInfo(tz))
    return f"{local:%Y-%m-%d_%H%M}_{clean_title(title)}_{short}"


def raw_path(start: dt.datetime, title: str, short: str, tz: str) -> str:
    local = start.astimezone(ZoneInfo(tz))
    return f"raw/{local:%Y}/{local:%m}/{base_name(start, title, short, tz)}.docx"


def short_id_of(filename: str) -> str | None:
    m = _SHORT.search(filename)
    return m.group(1) if m else None


def import_short_id(trans_id: str) -> str:
    """不在语音备忘录里的听悟任务：用任务 ID 的哈希当短 ID。同一个任务永远得到同一个短 ID。"""
    return hashlib.sha256(trans_id.encode()).hexdigest()[:8]


def frames_name(docx_name: str) -> str:
    """和 docx 同名的画面清单：把 .docx 换成 .frames.json（带不带目录都行）。"""
    stem = docx_name[:-5] if docx_name.lower().endswith(".docx") else docx_name
    return stem + FRAMES_SUFFIX
