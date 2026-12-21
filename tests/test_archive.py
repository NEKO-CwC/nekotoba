import datetime as dt
import hashlib
import os
from types import SimpleNamespace

import pytest

from docx_builder import VIDEO_ITEMS, VIDEO_LAB, make_video_docx
from fakes import Clock, FakeDav, FakeTingwu
from voicememo import docx_text, frames
from voicememo.archive import Archiver, file_item, item_for, problem
from voicememo.ledger import Ledger
from voicememo.memos import Recording

UTC = dt.timezone.utc
TZ = "Asia/Shanghai"


@pytest.fixture
def env(tmp_path, sample_docx):
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"\0" * 1000)
    tw, dav, clock = FakeTingwu(sample_docx), FakeDav(), Clock()
    state = tmp_path / "state.json"

    def archiver():  # 每次都重新读处理记录，相当于一次新的运行
        return Archiver(
            tingwu=tw, dav=dav, ledger=Ledger(state), lang="cn", speakers=0, checkpoint_dir=tmp_path / "ckpt",
            log=lambda *_: None, sleep=clock.sleep, clock=clock.time, poll_seconds=10,
        )

    rec = Recording(
        uid="0B9F3C2A-1111-2222-3333-444455556666", title="Room 1",
        start=dt.datetime(2026, 11, 30, 16, 30, tzinfo=UTC), duration=29.0, path=audio,
    )
    return SimpleNamespace(tw=tw, dav=dav, clock=clock, archiver=archiver, item=item_for(rec, TZ), docx=sample_docx)


def test_item_names(env):
    assert env.item.name == "2026-12-01_0030_Room 1_0b9f3c2a"
    assert env.item.raw == "raw/2026/12/2026-12-01_0030_Room 1_0b9f3c2a.docx"
    assert (env.item.fmt, env.item.content_type) == ("m4a", "audio/mp4")


def test_upload_wait_and_store_docx_in_raw(env):
    arch = env.archiver()
    arch.submit(env.item)
    e = arch.ledger.get(env.item.uid)
    assert (e["status"], e["transId"], e["raw"]) == ("transcribing", "T1", env.item.raw)
    assert env.tw.calls[0] == ("create", env.item.name, "cn", 0, "m4a", "audio/mp4")

    env.clock.events.append((30, lambda: env.tw.state.update(T1="done")))
    assert arch.collect([env.item.uid], 600) == {env.item.uid: "done"}
    assert env.dav.files[env.item.raw] == env.docx
    assert arch.ledger.get(env.item.uid)["rawSize"] == len(env.docx)
    assert env.tw.count("statuses") == 4  # 第 0、10、20、30 秒各查一次，完成就停


def test_rerun_does_not_upload_again(env):
    arch = env.archiver()
    arch.submit(env.item)
    env.tw.state["T1"] = "done"
    arch.collect([env.item.uid], 0)
    arch.submit(env.item)
    env.archiver().submit(env.item)
    assert env.tw.count("create") == 1 and env.tw.count("upload") == 1


def test_no_wait_then_pull_in_a_later_run(env):
    env.archiver().submit(env.item)  # archive --no-wait
    env.tw.state["T1"] = "done"
    later = env.archiver()  # 之后运行 pull
    pending = [u for u, _ in later.ledger.items("transcribing")]
    assert later.collect(pending, 0) == {env.item.uid: "done"}
    assert env.dav.files[env.item.raw] == env.docx


def test_failed_transcription_is_recorded(env):
    arch = env.archiver()
    arch.submit(env.item)
    env.tw.state["T1"] = "failed"
    assert arch.collect([env.item.uid], 600) == {env.item.uid: "failed"}
    assert "音频无法识别" in arch.ledger.get(env.item.uid)["error"]
    assert env.dav.files == {}


def test_existing_raw_file_is_never_overwritten(env):
    env.dav.files[env.item.raw] = b"PK original"
    arch = env.archiver()
    arch.submit(env.item)
    env.tw.state["T1"] = "done"
    arch.collect([env.item.uid], 0)
    assert env.dav.files[env.item.raw] == b"PK original"
    assert env.tw.count("export") == 0
    assert arch.ledger.get(env.item.uid)["status"] == "done"


def test_export_error_is_retried_on_next_poll(env):
    arch = env.archiver()
    arch.submit(env.item)
    env.tw.state["T1"] = "done"
    env.tw.export_errors = 1
    assert arch.collect([env.item.uid], 600) == {env.item.uid: "done"}
    assert arch.ledger.get(env.item.uid)["lastError"] is None


def test_timeout_leaves_task_for_pull(env):
    arch = env.archiver()
    arch.submit(env.item)
    assert arch.collect([env.item.uid], 25) == {env.item.uid: "transcribing"}
    assert env.dav.files == {}


def test_raw_tingwu_status_is_recorded_and_unknown_codes_are_reported(env):
    lines = []
    arch = env.archiver()
    arch.log = lines.append
    arch.submit(env.item)
    env.tw.codes["T1"] = 7  # 没见过的状态码：当作还在转写，但要提示
    assert arch.collect([env.item.uid], 0) == {env.item.uid: "transcribing"}
    assert arch.ledger.get(env.item.uid)["tingwuStatus"] == 7
    assert any("没见过的状态 7" in line for line in lines)
    del env.tw.codes["T1"]
    env.tw.state["T1"] = "done"
    assert arch.collect([env.item.uid], 0) == {env.item.uid: "done"}
    assert arch.ledger.get(env.item.uid)["tingwuStatus"] == 0


def test_interrupted_upload_is_redone(env):
    real_upload = env.tw.upload

    def flaky(*args):
        env.tw.upload = real_upload
        raise ConnectionError("网断了")

    env.tw.upload = flaky
    with pytest.raises(ConnectionError):
        env.archiver().submit(env.item)
    arch = env.archiver()
    assert arch.ledger.get(env.item.uid)["status"] == "uploading"
    arch.submit(env.item)
    e = arch.ledger.get(env.item.uid)
    assert (e["status"], e["transId"]) == ("transcribing", "T2")


def test_problem(tmp_path):
    ok = tmp_path / "ok.m4a"
    ok.write_bytes(b"\0")
    text = tmp_path / "notes.txt"
    text.write_bytes(b"\0")

    def item(path, seconds=10.0):
        return file_item(path, "t", dt.datetime(2026, 1, 1, tzinfo=UTC), seconds, TZ) if path.exists() else \
            item_for(Recording(uid="X", title="t", start=dt.datetime(2026, 1, 1, tzinfo=UTC), duration=seconds, path=path), TZ)

    assert problem(item(ok)) is None
    assert "不在本机" in problem(item(tmp_path / "missing.m4a"))
    assert ".txt" in problem(item(text))
    assert "6 小时" in problem(item(ok, 7 * 3600))


def test_video_files_are_accepted_and_uploaded_as_video(env, tmp_path):
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"\0" * 100)
    it = file_item(video, "屏幕录像", dt.datetime(2026, 12, 9, 6, 20, tzinfo=UTC), 595.0, TZ)
    assert (it.is_video, it.fmt, it.content_type, problem(it)) == (True, "mp4", "video/mp4", None)
    assert it.raw.startswith("raw/2026/12/2026-12-09_1420_屏幕录像_")
    env.archiver().submit(it)
    env.archiver().submit(env.item)  # 音频照旧
    assert env.tw.videos == [True, False]
    assert env.tw.calls[0][-2:] == ("mp4", "video/mp4")
    for name in ("a.mov", "a.mkv", "a.webm", "a.avi"):
        (tmp_path / name).write_bytes(b"\0")
        assert file_item(tmp_path / name, "t", dt.datetime(2026, 1, 1, tzinfo=UTC), 5.0, TZ).is_video


def test_video_size_is_not_capped_locally_but_audio_is(tmp_path, monkeypatch):
    monkeypatch.setattr("voicememo.archive.MAX_BYTES", 10)
    sound, video = tmp_path / "a.m4a", tmp_path / "a.mp4"
    sound.write_bytes(b"\0" * 100)
    video.write_bytes(b"\0" * 100)
    start = dt.datetime(2026, 1, 1, tzinfo=UTC)
    assert problem(file_item(sound, "t", start, 5.0, TZ)) == "超过 500 MB"
    assert problem(file_item(video, "t", start, 5.0, TZ)) is None
    assert "6 小时" in problem(file_item(video, "t", start, 7 * 3600, TZ))  # 时长上限两种一样


def test_a_video_export_gets_its_frames_list_stored_next_to_the_docx(env):
    env.tw.docx = make_video_docx(VIDEO_ITEMS)
    env.tw.lab["T1"] = VIDEO_LAB
    arch = env.archiver()
    arch.submit(env.item)
    env.tw.state["T1"] = "done"
    assert arch.collect([env.item.uid], 0) == {env.item.uid: "done"}
    assert env.dav.files[env.item.raw] == env.tw.docx
    side = frames.parse_sidecar(env.dav.files[frames.sidecar_rel(env.item.raw)])
    assert side["transId"] == "T1" and len(side["frames"]) == 4


def test_an_audio_export_asks_nothing_about_frames(env):
    arch = env.archiver()
    arch.submit(env.item)
    env.tw.state["T1"] = "done"
    arch.collect([env.item.uid], 0)
    assert env.tw.count("frames") == 0 and list(env.dav.files) == [env.item.raw]


def test_a_video_is_not_exported_while_tingwu_is_still_cutting_frames(env):
    """画面比转写晚做完时，现在导出的 docx 里可能没有图；raw 只增不改，所以要等画面做完再取回。"""
    env.tw.docx = make_video_docx(VIDEO_ITEMS)
    env.tw.lab["T1"] = VIDEO_LAB
    arch = env.archiver()
    arch.submit(env.item)
    env.tw.state["T1"] = "done"
    env.tw.ppt_status["T1"] = 5  # 转写完了，画面还在做
    assert arch.collect([env.item.uid], 25) == {env.item.uid: "transcribing"}
    assert env.tw.count("export") == 0 and env.dav.files == {}
    assert "还在截取视频画面（状态 5）" in arch.ledger.get(env.item.uid)["lastError"]
    env.tw.ppt_status["T1"] = 0  # 做完了：下一次取回就导出
    assert arch.collect([env.item.uid], 0) == {env.item.uid: "done"}
    assert env.tw.count("export") == 1 and len(docx_text.images(env.dav.files[env.item.raw])) == 4
    assert frames.sidecar_rel(env.item.raw) in env.dav.files


def test_a_failing_frames_status_check_does_not_block_the_archive(env):
    env.tw.info_error = RuntimeError("听悟 500")
    arch = env.archiver()
    arch.submit(env.item)
    env.tw.state["T1"] = "done"
    assert arch.collect([env.item.uid], 0) == {env.item.uid: "done"}
    assert env.dav.files[env.item.raw] == env.docx


def test_failing_to_get_the_frames_list_does_not_fail_the_archive(env):
    env.tw.docx = make_video_docx(VIDEO_ITEMS)
    env.tw.frames_error = RuntimeError("听悟 500")
    lines = []
    arch = env.archiver()
    arch.log = lines.append
    arch.submit(env.item)
    env.tw.state["T1"] = "done"
    assert arch.collect([env.item.uid], 0) == {env.item.uid: "done"}
    assert list(env.dav.files) == [env.item.raw] and any("voicememo import --trans-id T1" in x for x in lines)


def test_file_item_uses_content_hash_and_mtime(tmp_path):
    f = tmp_path / "talk.m4a"
    f.write_bytes(b"hello")
    ts = dt.datetime(2026, 11, 30, 15, 18, tzinfo=UTC).timestamp()
    os.utime(f, (ts, ts))
    it = file_item(f, None, None, 12.0, TZ)
    digest = hashlib.sha256(b"hello").hexdigest()
    assert (it.uid, it.short, it.title) == (f"file-{digest[:16]}", digest[:8], "talk")
    assert it.raw == f"raw/2026/11/2026-11-30_2318_talk_{digest[:8]}.docx"
