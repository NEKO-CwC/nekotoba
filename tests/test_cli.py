import datetime as dt
import json
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from docx_builder import VIDEO_ITEMS, VIDEO_LAB, make_video_docx
from fakes import FakeDav
from voicememo import cli, frames, ops
from voicememo.errors import UserError
from voicememo.memos import Recording

UTC = dt.timezone.utc
BJ = ZoneInfo("Asia/Shanghai")


def recordings(tmp_path):
    def rec(uid, title, when, seconds, deleted=False):
        p = tmp_path / f"{uid[:8]}.m4a"
        p.write_bytes(b"\0" * 100)
        return Recording(uid=uid, title=title, start=when, duration=seconds, path=p, deleted=deleted)

    return [
        rec("AAAA1111-0000-0000-0000-000000000000", "零点", dt.datetime(2026, 11, 28, 16, 0, tzinfo=UTC), 60),  # 北京 11-29 00:00
        rec("BBBB2222-0000-0000-0000-000000000000", "太短的", dt.datetime(2026, 11, 29, 6, 0, tzinfo=UTC), 1.0),  # 北京 11-29 14:00
        rec("CCCC3333-0000-0000-0000-000000000000", "删掉的", dt.datetime(2026, 11, 29, 15, 59, tzinfo=UTC), 120, deleted=True),
        rec("DDDD4444-0000-0000-0000-000000000000", "第二天", dt.datetime(2026, 11, 29, 16, 0, tzinfo=UTC), 90),  # 北京 11-30 00:00
    ]


def test_parse_time_reads_beijing_time():
    assert ops.parse_time("2026-11-29", BJ) == dt.datetime(2026, 11, 28, 16, 0, tzinfo=UTC)
    assert ops.parse_time("2026/11/29 14:00", BJ) == dt.datetime(2026, 11, 29, 6, 0, tzinfo=UTC)
    with pytest.raises(UserError):
        ops.parse_time("昨天", BJ)


def test_select_one_beijing_day(tmp_path):
    recs = recordings(tmp_path)
    day = ops.Selection(since="2026-11-29", until="2026-11-30")
    assert [r.title for r in ops.select(recs, day, BJ)] == ["零点", "太短的"]
    day.include_deleted = True
    assert [r.title for r in ops.select(recs, day, BJ)] == ["零点", "太短的", "删掉的"]


def test_select_by_id(tmp_path):
    recs = recordings(tmp_path)
    assert [r.title for r in ops.select(recs, ops.Selection(ids=["dddd4444"]), BJ)] == ["第二天"]
    assert [r.title for r in ops.select(recs, ops.Selection(ids=["AAAA1111-0000"]), BJ)] == ["零点"]


@pytest.fixture
def fake_env(monkeypatch, tmp_path):
    dav = FakeDav()
    monkeypatch.setattr(ops.C, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(ops.C, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(ops.C, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(ops.memos, "load", lambda _dir: recordings(tmp_path))
    monkeypatch.setattr(ops, "open_dav", lambda cfg, required=True: dav)
    monkeypatch.setattr(ops, "open_sessions", lambda cfg: pytest.fail("不该连听悟"))
    return SimpleNamespace(dav=dav, state=tmp_path / "state.json")


def test_archive_without_yes_only_shows_the_plan(fake_env, capsys):
    fake_env.dav.files["raw/2026/11/2026-11-29_0000_零点_aaaa1111.docx"] = b"PK"
    assert cli.main(["archive", "--since", "2026-11-29", "--include-deleted"]) == 0
    lines = capsys.readouterr().out.splitlines()
    uploads = [line for line in lines if line.startswith("上传")]
    assert len(uploads) == 2 and "cccc3333" in uploads[0] and "dddd4444" in uploads[1]
    assert any(line.startswith("跳过") and "aaaa1111" in line and "已经在 raw 里" in line for line in lines)
    assert any(line.startswith("跳过") and "bbbb2222" in line and "短于 3 秒" in line for line in lines)
    assert lines[-1].startswith("这只是计划")
    assert not fake_env.state.exists()  # 没上传，也没写处理记录


def test_archive_needs_a_range(fake_env, capsys):
    assert cli.main(["archive"]) == 1
    assert "要指定范围" in capsys.readouterr().err


def test_scan_json(fake_env, capsys):
    fake_env.dav.files["raw/2026/11/2026-11-29_0000_零点_aaaa1111.docx"] = b"PK"
    assert cli.main(["scan", "--all", "--include-deleted", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert {r["title"]: r["status"] for r in data["recordings"]} == {
        "零点": "已进 raw", "太短的": "太短", "删掉的": "最近删除", "第二天": "未转写",
    }
    assert data["recordings"][0]["time"] == "2026-11-29 00:00"
    assert data["recordings"][0]["raw"] == "raw/2026/11/2026-11-29_0000_零点_aaaa1111.docx"


def test_fetch_reads_segments_from_raw(fake_env, capsys, sample_docx):
    fake_env.dav.files["raw/2026/11/2026-11-29_0000_零点_aaaa1111.docx"] = sample_docx
    assert cli.main(["fetch", "aaaa1111", "--json", "--max-chars", "10"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["total"] == 1 and data["date"] == "2026年11月30日 23:51"
    seg = data["segments"][0]
    assert (seg["speaker"], seg["time"]) == ("发言人1", "00:00")
    assert seg["text"] == "大家好，这是一段自动…"  # 前 10 个字


RAW_VIDEO = "raw/2026/12/2026-12-09_1433_meeting_01_a9c07413.docx"


def video_in_raw(dav, with_list=True):
    dav.files[RAW_VIDEO] = make_video_docx(VIDEO_ITEMS)
    if with_list:
        dav.files[frames.sidecar_rel(RAW_VIDEO)] = frames.make_sidecar("T", VIDEO_LAB)


def test_archive_plan_takes_a_video_file(fake_env, capsys, tmp_path, monkeypatch):
    video, text = tmp_path / "会议录屏.mp4", tmp_path / "笔记.txt"
    video.write_bytes(b"\0" * 100)
    text.write_bytes(b"\0")
    monkeypatch.setattr(ops, "media_seconds", lambda p: 595.0)
    assert cli.main(["archive", "--file", str(video), "--time", "2026-12-09 14:20"]) == 0
    out = capsys.readouterr().out
    assert "上传  2026-12-09 14:20      9:55" in out and "会议录屏" in out and "这只是计划" in out
    assert cli.main(["archive", "--file", str(text)]) == 0
    assert "不支持的格式：.txt" in capsys.readouterr().out


def test_fetch_prints_the_frames_after_their_segments(fake_env, capsys):
    video_in_raw(fake_env.dav)
    assert cli.main(["fetch", "a9c07413", "--segments", "2"]) == 0
    out = capsys.readouterr().out
    assert "4 张画面（图在 " in out and out.index("[2] 发言人2  02:19") < out.index("〔画面 2 · 02:20〕") < out.index("〔画面 3 · 03:12〕")
    assert "听悟摘要：构建以朱仁平老师为核心的教育团队。" in out and "f02.png" in out and "〔画面 1" not in out
    assert cli.main(["fetch", "a9c07413", "--segments", "1"]) == 0
    assert capsys.readouterr().out.index("〔画面 1 · 00:01〕") < 10**6  # 第一段发言之前的图也会显示


def test_fetch_without_the_list_still_shows_the_images(fake_env, capsys):
    video_in_raw(fake_env.dav, with_list=False)
    assert cli.main(["fetch", "a9c07413", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["frames"] == 4 and [f["n"] for f in data["frames_before"]] == [1]
    assert all("at" not in f and "summary" not in f for f in data["segments"][1]["frames"])


def test_search_also_finds_frame_summaries(fake_env, capsys):
    video_in_raw(fake_env.dav)
    cfg = ops.C.load()
    hits = ops.search(cfg, "测试日期")["hits"]
    assert [(h["id"], h["frame"], h["at"], h["segment"], h["speaker"]) for h in hits] == [("a9c07413", 4, "03:25", 3, None)]
    spoken = ops.search(cfg, "头像")["hits"]  # 文字稿里的词还是原来的命中
    assert [(h["segment"], h["speaker"]) for h in spoken] == [(2, "发言人2")] and "frame" not in spoken[0]
    assert cli.main(["search", "测试日期"]) == 0
    assert "画面 4 · 03:25（#3 附近）" in capsys.readouterr().out


def test_search_finds_words_with_time_range(fake_env, sample_docx):
    dav = fake_env.dav
    dav.files["raw/2026/11/2026-11-29_0000_零点_aaaa1111.docx"] = sample_docx
    dav.files["raw/2026/11/2026-11-30_0000_第二天_dddd4444.docx"] = sample_docx
    cfg = ops.C.load()
    both = ops.search(cfg, "上传 导出")
    assert [h["id"] for h in both["hits"]] == ["dddd4444", "aaaa1111"]  # 新的在前
    hit = both["hits"][0]
    assert (hit["segment"], hit["speaker"], hit["at"], hit["title"]) == (1, "发言人1", "00:00", "第二天")
    assert "上传" in hit["snippet"]
    one_day = ops.search(cfg, "上传", ops.Selection(since="2026-11-29", until="2026-11-30"))
    assert [h["id"] for h in one_day["hits"]] == ["aaaa1111"] and one_day["searched"] == 1
    assert ops.search(cfg, "没有这个词")["hits"] == []
    limited = ops.search(cfg, "上传", limit=1)
    assert len(limited["hits"]) == 1 and limited["more"]
    assert ops.search(cfg, "第二天")["hits"][0]["segment"] is None  # 标题里有
