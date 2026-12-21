"""MCP 服务：工具齐全、和 CLI 用同一套操作、预料之中的错误把原话交给 agent。"""

import asyncio
import contextlib
import datetime as dt
import json

import pytest

from docx_builder import PNG, VIDEO_ITEMS, VIDEO_LAB, make_video_docx
from fakes import FakeDav, FakeTingwu
from voicememo import frames, mcp_server, ops
from voicememo.memos import Recording

from mcp import Client


def call(name: str, args: dict | None = None):
    async def go():
        async with Client(mcp_server.server) as client:
            return await client.call_tool(name, args or {})

    return asyncio.run(go())


def payload(result) -> dict:
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


@pytest.fixture
def env(monkeypatch, tmp_path):
    dav = FakeDav()
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"\0" * 100)
    rec = Recording(uid="5DE01F1A-0000-0000-0000-000000000000", title="Waijing Building 2",
                    start=dt.datetime(2026, 11, 30, 6, 36, tzinfo=dt.timezone.utc), duration=3778.0, path=audio)
    monkeypatch.setattr(ops.C, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(ops.C, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(ops.C, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(ops.memos, "load", lambda _dir: [rec])
    monkeypatch.setattr(ops, "open_dav", lambda cfg, required=True: dav)
    monkeypatch.setattr(ops, "open_sessions", lambda cfg: pytest.fail("不该连听悟"))
    return dav


def test_tools_have_the_cli_names():
    async def go():
        async with Client(mcp_server.server) as client:
            return await client.list_tools()

    tools = {t.name: t for t in asyncio.run(go()).tools}
    assert set(tools) == {"scan", "status", "archive", "pull", "import", "fetch", "search", "content"}
    assert "confirm" in tools["archive"].input_schema["properties"]
    assert "confirm" in tools["import"].input_schema["properties"]
    assert tools["scan"].annotations.read_only_hint


def test_scan_and_plan(env):
    data = payload(call("scan", {"since": "2026-11-30", "until": "2026-12-01"}))
    assert [(r["id"], r["time"], r["status"]) for r in data["recordings"]] == [("5de01f1a", "2026-11-30 14:36", "未转写")]
    plan = payload(call("archive", {"since": "2026-11-30 12:00", "until": "2026-11-30 18:00"}))
    assert not plan["started"] and [r["id"] for r in plan["upload"]] == ["5de01f1a"]
    assert plan["upload_duration"] == "1:02:58"


def test_expected_errors_reach_the_agent(env):
    result = call("archive", {})
    assert result.is_error and "要指定范围" in result.content[0].text
    result = call("fetch", {"ref": "deadbeef"})
    assert result.is_error and "raw 里没有" in result.content[0].text


def test_import_lists_plans_and_starts_a_background_job(env, monkeypatch):
    tw = FakeTingwu(b"")
    tw.task_list = [{"transId": "g2y8qep2xj7dnbeo", "taskId": "rc-upload-1", "name": "meeting_01", "state": "done", "status": 0,
                     "duration": 595, "size": 1, "time_ms": 1796798030000, "format": "mp4", "video": True, "sample": False}]

    @contextlib.contextmanager
    def session(cfg):
        yield tw

    started = []
    monkeypatch.setattr(ops, "tingwu_session", session)
    monkeypatch.setattr(mcp_server.jobs, "start", lambda args: started.append(args) or {"pid": 1, "command": "voicememo " + " ".join(args), "log": "x"})
    listing = payload(call("import", {}))
    assert [(t["name"], t["in_raw"], t["duration"]) for t in listing["tasks"]] == [("meeting_01", False, "9:55")]
    plan = payload(call("import", {"name": "meeting_01"}))
    assert not plan["started"] and plan["raw"] == "raw/2026/12/2026-12-09_1433_meeting_01_a9c07413.docx" and started == []
    ran = payload(call("import", {"name": "meeting_01", "time": "2026-12-09 14:20", "confirm": True}))
    assert ran["started"] and started == [["import", "--yes", "--trans-id", "g2y8qep2xj7dnbeo", "--time", "2026-12-09 14:20"]]
    result = call("import", {"name": "没这个"})
    assert result.is_error and "默认文件夹里没有" in result.content[0].text


def test_fetch_shows_the_frames_after_their_segments(env, tmp_path):
    raw = "raw/2026/12/2026-12-09_1433_meeting_01_a9c07413.docx"
    env.files[raw] = make_video_docx(VIDEO_ITEMS)
    env.files[frames.sidecar_rel(raw)] = frames.make_sidecar("T", VIDEO_LAB)
    data = payload(call("fetch", {"ref": "a9c07413", "segments": "2-3"}))
    seg2, seg3 = data["segments"]
    assert data["frames"] == 4 and "frames_before" not in data  # 这次读的范围不含第一段之前
    assert [(f["n"], f["at"]) for f in seg2["frames"]] == [(2, "02:20"), (3, "03:12")] and [f["n"] for f in seg3["frames"]] == [4]
    assert seg2["frames"][0]["path"] == str(tmp_path / "cache" / "frames" / "a9c07413" / "f02.png")
    assert open(seg2["frames"][0]["path"], "rb").read() == PNG
    assert seg2["frames"][0]["summary"] == "构建以朱仁平老师为核心的教育团队。"
    first = payload(call("fetch", {"ref": "a9c07413", "segments": "1", "max_chars": 4}))
    assert [f["n"] for f in first["frames_before"]] == [1] and first["frames_before"][0]["summary"] == "系统功能…"
    assert "frames" not in payload(call("fetch", {"ref": "a9c07413", "segments": "1"}))["segments"][0]  # 图挂在第 2、3 段后面


def test_content_write_read_and_conflict(env):
    first = payload(call("content", {"action": "write", "path": "notes/a.md", "text": "第一版"}))
    assert first["created"]
    read = payload(call("content", {"action": "read", "path": "notes/a.md"}))
    assert read["text"] == "第一版" and read["version"] == first["version"]
    again = call("content", {"action": "write", "path": "notes/a.md", "text": "覆盖"})
    assert again.is_error and "已经存在" in again.content[0].text
    ok = payload(call("content", {"action": "write", "path": "notes/a.md", "text": "第二版", "expect": read["version"]}))
    assert not ok["created"] and env.files["content/notes/a.md"] == "第二版".encode()
