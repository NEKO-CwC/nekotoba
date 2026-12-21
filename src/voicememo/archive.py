"""转写流水线：上传 → 等转写 → 导出原文 docx → 写进 WebDAV 的 raw。

每一步都记进 ledger，断了能接着做：已传完的只等结果，已进 raw 的跳过。
raw 只增不改：已经有同名文件就保留原文件。

视频文件也能传：听悟会按画面变化截图，截图嵌在导出的 docx 里；取回时再把听悟记的每张图的时间
和摘要存成 raw 里同名的 .frames.json（见 frames.py）。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import posixpath
import time
from dataclasses import dataclass
from pathlib import Path

from . import docx_text, frames, naming
from .ledger import now_iso

AUDIO_TYPES = {
    ".m4a": "audio/mp4", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".aac": "audio/aac",
    ".flac": "audio/flac", ".ogg": "audio/ogg", ".aiff": "audio/aiff", ".amr": "audio/amr", ".wma": "audio/x-ms-wma",
}
VIDEO_TYPES = {
    ".mp4": "video/mp4", ".mov": "video/quicktime", ".m4v": "video/x-m4v", ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo", ".wmv": "video/x-ms-wmv", ".flv": "video/x-flv", ".webm": "video/webm",
}
MEDIA_TYPES = {**AUDIO_TYPES, **VIDEO_TYPES}
DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
MAX_BYTES = 500 * 1024 * 1024  # 听悟单个音频上限。视频的大小上限没查到，不在本地拦：超了会在建任务时被听悟拒绝
MAX_SECONDS = 6 * 3600
KNOWN_STATUS = (0, 1, 3, 4)  # 听悟 getTransStatus：1 转写中，0（带 transStartTime）或 3 完成，4 失败


class ArchiveError(RuntimeError):
    pass


@dataclass(frozen=True)
class Item:
    uid: str
    short: str
    title: str
    start: dt.datetime  # UTC
    duration: float
    path: Path
    name: str  # 听悟里的任务名，也是 raw 文件名（不含扩展名）
    raw: str  # WebDAV 上的相对路径

    @property
    def size(self) -> int:
        return self.path.stat().st_size

    @property
    def fmt(self) -> str:
        return self.path.suffix.lower().lstrip(".")

    @property
    def content_type(self) -> str:
        return MEDIA_TYPES.get(self.path.suffix.lower(), "application/octet-stream")

    @property
    def is_video(self) -> bool:
        return self.path.suffix.lower() in VIDEO_TYPES


def item_for(rec, tz: str) -> Item:
    return Item(
        uid=rec.uid, short=rec.short, title=rec.title, start=rec.start, duration=rec.duration, path=rec.path,
        name=naming.base_name(rec.start, rec.title, rec.short, tz),
        raw=naming.raw_path(rec.start, rec.title, rec.short, tz),
    )


def file_item(path: Path, title: str | None, start: dt.datetime | None, duration: float, tz: str) -> Item:
    """不在语音备忘录里的音频或视频文件：ID 取文件内容的哈希，时间默认取文件修改时间。"""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    short = digest[:8]
    start = start or dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc)
    title = title or path.stem
    return Item(
        uid=f"file-{digest[:16]}", short=short, title=title, start=start, duration=duration, path=path,
        name=naming.base_name(start, title, short, tz), raw=naming.raw_path(start, title, short, tz),
    )


def problem(item: Item) -> str | None:
    """不能上传的原因；能上传就返回 None。"""
    if not item.path.exists():
        return "音频文件不在本机（可能还在 iCloud 里没下载下来）"
    if item.path.suffix.lower() not in MEDIA_TYPES:
        return f"不支持的格式：{item.path.suffix}"
    if not item.is_video and item.size > MAX_BYTES:
        return "超过 500 MB"
    if item.duration > MAX_SECONDS:
        return "超过 6 小时"
    return None


class Archiver:
    def __init__(self, *, tingwu, dav, ledger, lang: str, speakers: int, checkpoint_dir: Path,
                 log=print, sleep=time.sleep, clock=time.time, poll_seconds: float = 10.0):
        self.tingwu = tingwu
        self.dav = dav
        self.ledger = ledger
        self.lang = lang
        self.speakers = speakers
        self.checkpoint_dir = checkpoint_dir
        self.log = log
        self.sleep = sleep
        self.clock = clock
        self.poll_seconds = poll_seconds

    def submit(self, item: Item) -> None:
        """建任务、从本机直传 OSS、开始转写。已在转写或已完成的不动。"""
        status = self.ledger.get(item.uid).get("status")
        if status in ("transcribing", "done"):
            return
        if status == "uploading":
            self.log(f"  上次没传完，重新上传：{item.name}")
        self.log(f"上传 {item.name}（{item.size / 1e6:.1f} MB）")
        up = self.tingwu.create_upload(item.size, item.name, self.lang, self.speakers, item.fmt, item.content_type,
                                       is_video=item.is_video)
        self.ledger.update(
            item.uid, status="uploading", name=item.name, raw=item.raw, title=item.title,
            start=item.start.isoformat(), duration=item.duration, transId=up["transId"], taskId=up["taskId"],
            error=None, lastError=None,
        )
        self.tingwu.upload(up["sts"], item.path, self.checkpoint_dir)
        self.tingwu.start(up["transId"], up["getLink"], item.size, item.duration)
        self.ledger.update(item.uid, status="transcribing", submittedAt=now_iso())

    def collect(self, uids: list[str], wait_seconds: float) -> dict[str, str]:
        """等这些任务转写完，一完成就取回原文写进 raw。返回 uid → 最终状态。"""
        deadline = self.clock() + wait_seconds
        while True:
            pending = {u: e for u in uids if (e := self.ledger.get(u)).get("status") == "transcribing"}
            if not pending:
                break
            try:
                states = self.tingwu.statuses([(e["transId"], e["taskId"]) for e in pending.values()])
            except Exception as exc:  # 查询失败不致命，下一轮再查
                self.log(f"  查转写状态失败（{exc}），稍后再试")
                states = {}
            for uid, e in pending.items():
                s = states.get(e["transId"])
                if not s:
                    continue
                if s.get("status") != e.get("tingwuStatus"):  # 记下听悟的原始状态码，卡住时好查
                    self.ledger.update(uid, tingwuStatus=s.get("status"))
                    if s.get("status") not in KNOWN_STATUS:
                        self.log(f"  听悟返回了没见过的状态 {s.get('status')}：{e['name']}，先当作还在转写")
                if s["state"] == "failed":
                    self.ledger.update(uid, status="failed", error=f"听悟转写失败：{s.get('message') or s.get('status')}")
                    self.log(f"转写失败：{e['name']}")
                elif s["state"] == "done":
                    try:
                        self.finish(uid)
                    except Exception as exc:
                        self.ledger.update(uid, lastError=str(exc))
                        self.log(f"  取回 {e['name']} 出错（{exc}），稍后再试")
            still = any(self.ledger.get(u).get("status") == "transcribing" for u in uids)
            if not still or self.clock() >= deadline:
                break
            self.sleep(self.poll_seconds)
        return {u: self.ledger.get(u).get("status") for u in uids}

    def finish(self, uid: str) -> None:
        """导出原文 docx，下载到本机，写进 raw 并核对大小。"""
        e = self.ledger.get(uid)
        existing = self.dav.stat(e["raw"])
        if existing is None:
            if (status := frames.still_loading(self.tingwu, e["transId"])) is not None:
                # 画面比转写晚做完；现在导出的 docx 里可能没有图，而 raw 只增不改，错过就补不回来：等它做完
                raise ArchiveError(f"听悟还在截取视频画面（状态 {status}），等它做完再取回")
            data = self.tingwu.download(self.tingwu.export_docx(e["transId"]))
            if not docx_text.is_docx(data):
                raise ArchiveError("下载到的不是 docx")
            self.dav.makedirs(posixpath.dirname(e["raw"]))
            self.dav.put(e["raw"], data, DOCX_TYPE)
            existing = self.dav.stat(e["raw"])
            if not existing or existing["size"] != len(data):
                raise ArchiveError(f"写进 WebDAV 后大小对不上：{e['raw']}")
            self.log(f"完成 {e['raw']}（{len(data)} 字节）")
            frames.save_sidecar(self.dav, self.tingwu, e["raw"], e["transId"], data, self.log)  # 视频任务才有
        else:
            self.log(f"raw 里已经有这个文件，保留原文件：{e['raw']}")
        self.ledger.update(uid, status="done", rawSize=existing["size"], doneAt=now_iso(), lastError=None)
