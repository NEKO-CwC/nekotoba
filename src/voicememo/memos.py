"""只读语音备忘录的数据库（CloudRecordings.db）。

时间以数据库里的 ZDATE（UTC）为准，再换算到配置的时区。不用文件名里的时间：
文件名的年份按周计（年底几天会写成下一年），钟点跟着设备的时区设置走，
而设备的时区不一定是你当时所在地。
"""

from __future__ import annotations

import datetime as dt
import sqlite3
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

CORE_DATA_EPOCH = 978307200  # 2001-01-01 00:00 UTC


class MemosError(RuntimeError):
    pass


@dataclass(frozen=True)
class Recording:
    uid: str  # ZUNIQUEID
    title: str
    start: dt.datetime  # UTC
    duration: float  # 秒
    path: Path  # 音频文件
    deleted: bool = False  # 在“最近删除”里

    @property
    def short(self) -> str:
        return self.uid.replace("-", "")[:8].lower()


def load(recordings_dir: str | Path) -> list[Recording]:
    root = Path(recordings_dir)
    db = root / "CloudRecordings.db"
    if not db.exists():
        raise MemosError(f"找不到语音备忘录的数据库：{db}")
    try:
        con = sqlite3.connect(f"file:{urllib.parse.quote(str(db))}?mode=ro", uri=True)
        try:
            rows = con.execute(
                "select ZUNIQUEID, ZENCRYPTEDTITLE, ZDATE, ZDURATION, ZPATH, ZEVICTIONDATE "
                "from ZCLOUDRECORDING where ZPATH is not null and ZUNIQUEID is not null"
            ).fetchall()
        finally:
            con.close()
    except sqlite3.Error as e:
        raise MemosError(
            f"读不到语音备忘录的数据库（{e}）。在自己的终端里运行时，要给这个终端开“完全磁盘访问权限”。"
        ) from e
    recordings = [
        Recording(
            uid=uid,
            title=(title or "").strip() or "录音",
            start=dt.datetime.fromtimestamp((zdate or 0) + CORE_DATA_EPOCH, dt.timezone.utc),
            duration=float(duration or 0),
            path=root / Path(path).name,
            deleted=evicted is not None,
        )
        for uid, title, zdate, duration, path, evicted in rows
    ]
    recordings.sort(key=lambda r: r.start)
    return recordings
