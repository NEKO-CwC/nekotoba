"""音视频文件的时长（秒）。

macOS 自带的 afinfo 认音频格式，也认 mp4/mov 里的声音；它认不出来的 mp4/mov/m4v，读文件头里的
mvhd（时间刻度和时长）；其余视频格式（mkv、avi、webm……）要装了 ffprobe 才读得出。
读不出来返回 0。
"""

from __future__ import annotations

import re
import struct
import subprocess
from pathlib import Path

_ATOM_HEAD = struct.Struct(">I4s")


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _atoms(f, start: int, end: int):
    """[start, end) 里的一层 atom：产出 (类型, 内容起点, 内容终点)。"""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        head = f.read(8)
        if len(head) < 8:
            return
        size, kind = _ATOM_HEAD.unpack(head)
        header = 8
        if size == 1:
            ext = f.read(8)
            if len(ext) < 8:
                return
            size, header = struct.unpack(">Q", ext)[0], 16
        elif size == 0:
            size = end - pos
        if size < header:
            return
        yield kind, pos + header, min(pos + size, end)
        pos += size


def mp4_seconds(path: Path) -> float:
    """mp4/mov/m4v：读 moov 里的 mvhd。读不出返回 0。"""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            total = f.tell()
            for kind, lo, hi in _atoms(f, 0, total):
                if kind != b"moov":
                    continue
                for sub, slo, _ in _atoms(f, lo, hi):
                    if sub != b"mvhd":
                        continue
                    f.seek(slo)
                    version = f.read(1)[0]
                    f.read(3)  # flags
                    if version == 1:
                        f.read(16)  # 创建、修改时间（各 8 字节）
                        scale, dur = struct.unpack(">IQ", f.read(12))
                    else:
                        f.read(8)  # 创建、修改时间（各 4 字节）
                        scale, dur = struct.unpack(">II", f.read(8))
                    return dur / scale if scale else 0.0
    except (OSError, IndexError, struct.error):
        pass
    return 0.0


def seconds(path: Path) -> float:
    m = re.search(r"estimated duration: ([\d.]+)", _run(["afinfo", str(path)]))
    if m and float(m[1]) > 0:
        return float(m[1])
    if path.suffix.lower() in (".mp4", ".mov", ".m4v"):
        s = mp4_seconds(path)
        if s > 0:
            return s
    out = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)])
    try:
        return max(float(out.strip()), 0.0)
    except ValueError:
        return 0.0
