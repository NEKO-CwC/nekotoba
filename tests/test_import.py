"""import：取回听悟里已有的任务（比如网页上手动传的）进 raw。"""

import contextlib
import hashlib
import json
from types import SimpleNamespace

import pytest

from docx_builder import VIDEO_ITEMS, VIDEO_LAB, make_video_docx
from fakes import FakeDav, FakeTingwu
from voicememo import cli, ops
from voicememo.errors import UserError
from voicememo.ledger import Ledger

TRANS = "g2y8qep2xj7dnbeo"  # 2026-12-09 手动传的 meeting_01
RAW = "raw/2026/12/2026-12-09_1433_meeting_01_a9c07413.docx"
SIDE = "raw/2026/12/2026-12-09_1433_meeting_01_a9c07413.frames.json"
OWN = "2026-12-08_2009_Example Road 11_4aa87ea5"  # voicememo 自己传的任务：任务名就是 raw 文件名


def task(name, trans_id, *, state="done", ms=1796798030000, duration=595, fmt="mp4", video=True, sample=False):
    return {"transId": trans_id, "taskId": f"rc-upload-{trans_id}", "name": name, "state": state,
            "status": 0 if state == "done" else 1, "duration": duration, "size": 1, "time_ms": ms,
            "format": fmt, "video": video, "sample": sample}


MEETING = task("meeting_01", TRANS)


@pytest.fixture
def env(monkeypatch, tmp_path, sample_docx):
    dav, tw = FakeDav(), FakeTingwu(sample_docx)

    @contextlib.contextmanager
    def session(cfg):
        yield tw

    monkeypatch.setattr(ops.C, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(ops.C, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(ops.C, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(ops, "open_dav", lambda cfg, required=True: dav)
    monkeypatch.setattr(ops, "tingwu_session", session)
    tw.task_list = [MEETING]
    tw.docs[TRANS] = make_video_docx(VIDEO_ITEMS)
    tw.lab[TRANS] = VIDEO_LAB
    return SimpleNamespace(dav=dav, tw=tw, cfg=ops.C.load(), state=tmp_path / "state.json")


def plan(env, **kw):
    return ops.import_plan(env.cfg, env.dav, env.tw, **kw)


def test_the_short_id_is_the_hash_of_the_task_id():
    from voicememo import naming

    assert naming.import_short_id(TRANS) == hashlib.sha256(TRANS.encode()).hexdigest()[:8] == "a9c07413"


def test_name_of_the_raw_file_for_a_hand_uploaded_task(env):
    """这条规则锁住：2026-12-09 给 meeting_01 起的名字，以后再取回会得到同一个，不会再存一份。"""
    p = plan(env, name="meeting_01")
    assert (p["raw"], p["short"], p["time"], p["title"], p["exists"]) == (RAW, "a9c07413", "2026-12-09 14:33", "meeting_01", False)
    assert plan(env, trans_id=TRANS)["raw"] == RAW


def test_title_and_time_can_be_set(env):
    p = plan(env, name="meeting_01", title="和黄院长的通话", time="2026-12-09 14:20")
    assert p["raw"] == "raw/2026/12/2026-12-09_1420_和黄院长的通话_a9c07413.docx" and p["time"] == "2026-12-09 14:20"


def test_a_task_already_in_raw_keeps_its_file_even_under_another_time(env):
    env.dav.files["raw/2026/12/2026-12-09_1420_meeting_01_a9c07413.docx"] = b"PK"
    p = plan(env, name="meeting_01")
    assert p["raw"] == "raw/2026/12/2026-12-09_1420_meeting_01_a9c07413.docx" and p["exists"]


def test_a_task_named_like_a_raw_file_goes_where_its_name_says(env):
    env.tw.task_list = [task(OWN, "T2", ms=1796800000000, fmt="m4a", video=False)]
    p = plan(env, name=OWN)
    assert (p["raw"], p["short"], p["time"], p["title"]) == (f"raw/2026/12/{OWN}.docx", "4aa87ea5", "2026-12-08 20:09", "Example Road 11")


def test_choosing_the_task(env):
    with pytest.raises(UserError, match="二选一"):
        plan(env)
    with pytest.raises(UserError, match="二选一"):
        plan(env, name="meeting_01", trans_id=TRANS)
    with pytest.raises(UserError, match="没有 没这个"):
        plan(env, name="没这个")
    env.tw.task_list = [task("周会", "A", state="running"), task("周会", "B")]  # 同名的有没转完的残留：只看转完的
    assert plan(env, name="周会")["task"]["transId"] == "B"
    env.tw.task_list = [task("周会", "A"), task("周会", "B")]
    with pytest.raises(UserError, match="2 个叫 周会.*A、B"):
        plan(env, name="周会")
    env.tw.task_list = [task("周会", "A", state="running")]
    with pytest.raises(UserError, match="还没转完"):
        plan(env, name="周会")
    env.tw.task_list = [task("无时间", "C", ms=None)]
    with pytest.raises(UserError, match="--time"):
        plan(env, name="无时间")
    assert plan(env, name="无时间", time="2026-12-09 14:20")["raw"] == "raw/2026/12/2026-12-09_1420_无时间_" + hashlib.sha256(b"C").hexdigest()[:8] + ".docx"


def test_listing_hides_tasks_already_in_raw_and_the_samples(env):
    env.tw.task_list = [MEETING, task(OWN, "T2", fmt="m4a", video=False), task("【示例】开会", "S", sample=True), task("无时间", "C", ms=None)]
    env.dav.files[f"raw/2026/12/{OWN}.docx"] = b"PK"
    data = ops.import_listing(env.cfg, env.dav, env.tw)
    assert [(t["name"], t["time"], t["duration"], t["in_raw"]) for t in data["tasks"]] == [
        ("meeting_01", "2026-12-09 14:33", "9:55", False), ("无时间", None, "9:55", False)]
    everything = ops.import_listing(env.cfg, env.dav, env.tw, everything=True)["tasks"]
    assert [(t["name"], t["in_raw"], t["raw"]) for t in everything] == [
        ("meeting_01", False, None), (OWN, True, f"raw/2026/12/{OWN}.docx"), ("无时间", False, None)]
    env.dav.files[RAW] = b"PK"  # 手动传的、已经取回过的也认得出来
    assert [t["name"] for t in ops.import_listing(env.cfg, env.dav, env.tw)["tasks"]] == ["无时间"]


def test_run_import_saves_the_docx_the_frames_list_and_a_record(env):
    lines = []
    result = ops.run_import(env.cfg, plan(env, name="meeting_01"), env.dav, env.tw, lines.append)
    assert result == {"raw": RAW, "created": True, "images": 4, "sidecar": SIDE, "frames": 4}
    assert env.dav.files[RAW] == env.tw.docs[TRANS] and json.loads(env.dav.files[SIDE])["transId"] == TRANS
    entry = Ledger(env.state).get(f"tingwu-{TRANS}")
    assert (entry["status"], entry["source"], entry["raw"], entry["transId"]) == ("done", "import", RAW, TRANS)
    assert env.tw.count("export") == 1 and any("完成 " + RAW in x for x in lines)


def test_running_it_again_changes_nothing(env):
    ops.run_import(env.cfg, plan(env, name="meeting_01"), env.dav, env.tw, lambda *_: None)
    saved = dict(env.dav.files)
    again = ops.run_import(env.cfg, plan(env, name="meeting_01"), env.dav, env.tw, lambda *_: None)
    assert again["created"] is False and again["sidecar"] is None and env.dav.files == saved
    assert env.tw.count("export") == 1 and env.tw.count("frames") == 1


def test_an_existing_docx_is_kept_and_only_the_missing_frames_list_is_added(env):
    env.dav.files[RAW] = env.tw.docs[TRANS]  # 之前手动存进 raw 的
    result = ops.run_import(env.cfg, plan(env, name="meeting_01"), env.dav, env.tw, lambda *_: None)
    assert result["created"] is False and result["sidecar"] == SIDE and env.tw.count("export") == 0
    assert env.dav.files[RAW] == env.tw.docs[TRANS]


def test_an_audio_task_gets_no_frames_list(env, sample_docx):
    env.tw.task_list = [task("录音", "T5", fmt="m4a", video=False)]
    env.tw.docs["T5"] = sample_docx
    result = ops.run_import(env.cfg, plan(env, name="录音"), env.dav, env.tw, lambda *_: None)
    assert result["images"] == 0 and result["sidecar"] is None and env.tw.count("frames") == 0
    assert [p for p in env.dav.files if p.endswith(".json")] == []


def test_import_waits_while_tingwu_is_still_cutting_frames(env):
    env.tw.ppt_status[TRANS] = 1
    with pytest.raises(UserError, match="还在截取视频画面（状态 1）"):
        ops.run_import(env.cfg, plan(env, name="meeting_01"), env.dav, env.tw, lambda *_: None)
    assert env.dav.files == {} and env.tw.count("export") == 0
    env.tw.ppt_status[TRANS] = 0
    assert ops.run_import(env.cfg, plan(env, name="meeting_01"), env.dav, env.tw, lambda *_: None)["created"]


def test_a_download_that_is_not_a_docx_is_refused(env):
    env.tw.docs[TRANS] = b"<html>expired</html>"
    with pytest.raises(UserError, match="不是 docx"):
        ops.run_import(env.cfg, plan(env, name="meeting_01"), env.dav, env.tw, lambda *_: None)
    assert env.dav.files == {}


# ---------- 命令行 ----------

def test_cli_without_arguments_lists_what_is_not_in_raw_yet(env, capsys):
    assert cli.main(["import"]) == 0
    out = capsys.readouterr().out
    assert "还没进 raw 的任务 1 个" in out and "2026-12-09 14:33" in out and TRANS in out and "meeting_01" in out
    assert "voicememo import --name" in out


def test_cli_shows_the_plan_and_only_writes_with_yes(env, capsys):
    assert cli.main(["import", "--name", "meeting_01"]) == 0
    out = capsys.readouterr().out
    assert RAW in out and "这只是计划" in out and env.dav.files == {}
    assert cli.main(["import", "--name", "meeting_01", "--yes"]) == 0
    out = capsys.readouterr().out
    assert RAW in env.dav.files and SIDE in env.dav.files and "画面清单" in out and "4 张" in out


def test_cli_errors_are_plain(env, capsys):
    assert cli.main(["import", "--name", "没这个"]) == 1
    assert "默认文件夹里没有" in capsys.readouterr().err
