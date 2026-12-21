"""音视频时长：mp4 文件头、afinfo、ffprobe 三条路。"""

import shutil
import struct
import subprocess

import pytest

from voicememo import mediainfo


def atom(kind: bytes, body: bytes, wide: bool = False) -> bytes:
    if wide:  # size 字段写 1，真正的大小跟在类型后面（8 字节）
        return struct.pack(">I4sQ", 1, kind, 16 + len(body)) + body
    return struct.pack(">I4s", 8 + len(body), kind) + body


def mvhd(scale: int, duration: int, version: int = 0) -> bytes:
    if version == 1:
        return atom(b"mvhd", bytes([1, 0, 0, 0]) + b"\0" * 16 + struct.pack(">IQ", scale, duration) + b"\0" * 80)
    return atom(b"mvhd", bytes([0, 0, 0, 0]) + b"\0" * 8 + struct.pack(">II", scale, duration) + b"\0" * 80)


def test_mp4_duration_comes_from_the_movie_header(tmp_path):
    f = tmp_path / "a.mp4"
    f.write_bytes(atom(b"ftyp", b"isom0000") + atom(b"mdat", b"\0" * 50) + atom(b"moov", atom(b"trak", b"\0" * 8) + mvhd(1000, 595_000)))
    assert mediainfo.mp4_seconds(f) == pytest.approx(595.0)  # moov 在 mdat 后面也能找到


def test_mp4_64bit_sizes_and_version_1_header(tmp_path):
    f = tmp_path / "b.mov"
    f.write_bytes(atom(b"ftyp", b"qt  0000") + atom(b"moov", mvhd(600, 7200, version=1), wide=True))
    assert mediainfo.mp4_seconds(f) == pytest.approx(12.0)


def test_not_an_mp4_is_zero(tmp_path):
    f = tmp_path / "c.mp4"
    f.write_bytes(b"not a movie at all")
    assert mediainfo.mp4_seconds(f) == 0.0
    assert mediainfo.mp4_seconds(tmp_path / "missing.mp4") == 0.0


def test_seconds_falls_back_from_afinfo_to_the_mp4_header_to_ffprobe(tmp_path, monkeypatch):
    f = tmp_path / "d.mp4"
    f.write_bytes(atom(b"moov", mvhd(1000, 5_000)))
    calls = []

    def run(cmd):
        calls.append(cmd[0])
        return "estimated duration: 9.5 sec\n" if cmd[0] == "afinfo" else "7.25\n"

    monkeypatch.setattr(mediainfo, "_run", run)
    assert mediainfo.seconds(f) == 9.5 and calls == ["afinfo"]  # afinfo 认得就用它

    monkeypatch.setattr(mediainfo, "_run", lambda cmd: "")
    assert mediainfo.seconds(f) == pytest.approx(5.0)  # afinfo 不认：读 mp4 头

    mkv = tmp_path / "e.mkv"
    mkv.write_bytes(b"\0")
    monkeypatch.setattr(mediainfo, "_run", lambda cmd: "7.25\n" if cmd[0] == "ffprobe" else "")
    assert mediainfo.seconds(mkv) == 7.25  # 其他容器：ffprobe

    monkeypatch.setattr(mediainfo, "_run", lambda cmd: "")
    assert mediainfo.seconds(mkv) == 0.0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="没装 ffmpeg")
def test_a_real_video_made_by_ffmpeg(tmp_path):
    f = tmp_path / "real.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=5:duration=2",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-shortest", "-pix_fmt", "yuv420p", str(f)],
        check=True,
    )
    assert 1.8 < mediainfo.mp4_seconds(f) < 2.3  # 不靠 afinfo，只读文件头
    assert 1.8 < mediainfo.seconds(f) < 2.3
