"""写 WebDAV 不挡显卡线程：转完就交给 WebDAV 线程；服务半路停了，重启后照 dav_pending 补写。
WebDAV 线程先写新转完的；没写成的按自己的等待时间补，一次补一条，补完回头看有没有新的。"""

import datetime as dt
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from fakes import FakeDav  # noqa: E402
from nekotoba import diarize as D  # noqa: E402
from nekotoba import models as M  # noqa: E402
from nekotoba import store  # noqa: E402
from nekotoba import worker as W  # noqa: E402


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path)
    monkeypatch.setattr(store, "AUDIO", tmp_path / "audio")
    monkeypatch.setattr(store, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(store, "GLOSSARY_LOCAL", tmp_path / "glossary.yaml")
    dav = FakeDav()
    calls = []

    def fake_dav():
        calls.append("dav")
        return dav

    monkeypatch.setattr(store, "dav", fake_dav)
    monkeypatch.setattr(store, "load_glossary", lambda: ([], "test"))
    monkeypatch.setattr(M, "load_audio", lambda p: np.zeros(M.SR * 4, dtype=np.float32))
    chunks = [dict(index=0, start=0.0, end=4.0, text="你好。世界。")]
    words = [[0.0, 1.0, "你好"], [2.0, 3.0, "世界"]]
    monkeypatch.setattr(M, "transcribe", lambda wav, ctx, log, spell: (chunks, words, {}))
    monkeypatch.setattr(M, "embed", lambda wav, ivs: np.tile(np.eye(1, 384), (len(ivs), 1)).astype(np.float32))
    monkeypatch.setattr(D, "fit", lambda us, E, **k: ([0] * len(us), np.eye(1, 384)))
    monkeypatch.setattr(D, "assemble", lambda *a: dict(segments=[]))
    monkeypatch.setattr(W.GPU, "peak_mb", lambda: 0)
    while not W._DAV_Q.empty():
        W._DAV_Q.get_nowait()
    return dav, calls


def _job(name="2026-12-21_1200_测试_abcd1234"):
    j = store.add_job(name, ".m4a", b"audio", {"title": "测试"})
    return store.claim_next() or j


def _done(name: str) -> str:
    """转完一条（交给了 WebDAV 线程，还没写）。"""
    job = _job(name)
    W.run_one(job)
    return job["id"]


def _set_meta(jid: str, **kw) -> None:
    meta = store.get_job(jid)["meta"]
    meta.update(kw)
    store.update(jid, meta=json.dumps(meta, ensure_ascii=False))


def _fail_once(jid: str, monkeypatch, dav) -> None:
    """让这一条写一次失败，然后把等待时间拨到已经过了。"""
    with monkeypatch.context() as m:
        m.setattr(dav, "put", _boom)
        W.push_dav(store.get_job(jid))
    _set_meta(jid, dav_retry_at=_ago(1))


def _ago(minutes: float) -> str:
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=minutes)).isoformat(timespec="seconds")


def _boom(*a, **k):
    raise TimeoutError("写超时")


def _drain() -> list[str]:
    """WebDAV 线程一条一条往下写，直到没活；记下写的顺序。"""
    order = []
    while (job := W.next_dav_job(wait=0)) is not None:
        order.append(job["name"])
        W.write_dav(job)
    return order


def test_gpu_thread_hands_off_without_touching_dav(env):
    dav, calls = env
    job = _job()
    W.run_one(job)
    j = store.get_job(job["id"])
    assert j["status"] == "done"
    assert j["meta"].get("dav_pending")
    assert calls == []  # 显卡线程一次都没碰 WebDAV
    assert W._DAV_Q.get_nowait() == job["id"]
    assert not dav.files

    note = W.push_dav(store.get_job(job["id"]))
    j = store.get_job(job["id"])
    assert note == "已写进 WebDAV"
    assert "dav_pending" not in j["meta"] and "dav_error" not in j["meta"]
    assert any(f.startswith("raw/2026/12/") for f in dav.files)
    assert any(f.startswith("transcripts/2026/12/") for f in dav.files)


def test_restart_picks_up_half_written(env):
    dav, _ = env
    job = _job()
    W.run_one(job)
    W._DAV_Q.get_nowait()  # 模拟服务在写 WebDAV 之前停了：队列随进程没了，库里还留着 dav_pending
    assert _drain() == [job["name"]]
    j = store.get_job(job["id"])
    assert "dav_pending" not in j["meta"]
    assert j["meta"].get("dav_transcript")
    assert j["progress"].endswith("已写进 WebDAV")


def test_failed_write_is_kept_for_retry(env, monkeypatch):
    dav, _ = env
    job = _job()
    W.run_one(job)

    monkeypatch.setattr(dav, "put", _boom)
    W.push_dav(store.get_job(job["id"]))
    j = store.get_job(job["id"])
    assert "dav_pending" not in j["meta"]
    assert "写超时" in j["meta"]["dav_error"]
    assert j["meta"]["dav_tries"] == 1


def test_failed_write_waits_before_retry_and_backs_off(env, monkeypatch):
    """没写成的至少隔 30 分钟再试，之后每次翻倍，最多 4 小时：写不进去的不会每隔几分钟就占住线程。"""
    dav, _ = env
    jid = _done("2026-12-21_1200_大文件_abcd1234")
    W._DAV_Q.get_nowait()
    waits = []
    with monkeypatch.context() as m:
        m.setattr(dav, "put", _boom)
        for _ in range(5):
            before = dt.datetime.now(dt.timezone.utc)
            note = W.push_dav(store.get_job(jid))
            meta = store.get_job(jid)["meta"]
            waits.append(round((dt.datetime.fromisoformat(meta["dav_retry_at"]) - before).total_seconds() / 60))
            assert "再试" in note
            assert W.next_retry() is None  # 等待时间没到，不补
            assert _drain() == []
    assert waits == [30, 60, 120, 240, 240]

    _set_meta(jid, dav_retry_at=_ago(1))
    assert _drain() == ["2026-12-21_1200_大文件_abcd1234"]
    meta = store.get_job(jid)["meta"]
    assert meta.get("dav_raw") and meta.get("dav_transcript")
    assert not {"dav_error", "dav_tries", "dav_retry_at", "dav_pending"} & set(meta)


def test_new_ones_go_before_retries(env, monkeypatch):
    """补写一次只补一条，补完回头看：新转完的排在所有补写前面。"""
    dav, _ = env
    old = [_done(f"2026-12-15_0{i}00_旧{i}_0000000{i}") for i in (1, 2)]
    while not W._DAV_Q.empty():
        W._DAV_Q.get_nowait()
    for jid in old:
        _fail_once(jid, monkeypatch, dav)

    _done("2026-12-21_1300_新一_11111111")
    first = W.next_dav_job(wait=0)
    assert first["name"] == "2026-12-21_1300_新一_11111111"  # 有新的，先写新的
    W.write_dav(first)

    retry = W.next_dav_job(wait=0)
    assert retry["name"] == "2026-12-15_0100_旧1_00000001"  # 没新的了，补最早的一条
    _done("2026-12-21_1400_新二_22222222")  # 补写的时候又转完一条
    W.write_dav(retry)
    assert _drain() == ["2026-12-21_1400_新二_22222222", "2026-12-15_0200_旧2_00000002"]


def test_restart_leftovers_go_before_failures(env, monkeypatch):
    dav, _ = env
    failed = _done("2026-12-15_0100_失败过_00000001")
    W._DAV_Q.get_nowait()
    _fail_once(failed, monkeypatch, dav)
    _done("2026-12-21_1200_停在半路_abcd1234")
    W._DAV_Q.get_nowait()  # 服务重启：队列没了，库里留着 dav_pending
    assert _drain() == ["2026-12-21_1200_停在半路_abcd1234", "2026-12-15_0100_失败过_00000001"]


def test_queued_job_already_written_is_skipped(env):
    """补写时顺手写了队列里的那条（转完和进队列之间的一瞬），队列里再拿到它就跳过。"""
    dav, _ = env
    jid = _done("2026-12-21_1200_测试_abcd1234")
    W.write_dav(W.next_retry())
    n = dav.n
    assert W.next_dav_job(wait=0) is None
    assert dav.n == n
    assert store.get_job(jid)["meta"].get("dav_transcript")


def test_old_failed_jobs_are_adopted(env):
    """旧版本把写 WebDAV 失败记成了任务失败：改回完成，交给补写。"""
    jid = _done("2026-12-21_1200_测试_abcd1234")
    W._DAV_Q.get_nowait()
    meta = store.get_job(jid)["meta"]
    meta.pop("dav_pending")
    store.update(jid, status="failed", error="上传失败：连不上 WebDAV", meta=json.dumps(meta, ensure_ascii=False))
    W.adopt_old_failures()
    j = store.get_job(jid)
    assert j["status"] == "done" and j["error"] is None
    assert _drain() == ["2026-12-21_1200_测试_abcd1234"]
    assert store.get_job(jid)["meta"].get("dav_transcript")


def test_long_error_keeps_its_cause():
    """requests 的报错又长又把原因放在最后（Caused by …），截断时要留住尾巴。"""
    msg = "连不上 WebDAV（IPv6、IPv4 两条线路都试过）：HTTPSConnectionPool(host='x', port=8443): Max retries exceeded with url: /dav/raw/" + "a" * 300 + " (Caused by SSLError('EOF'))"
    short = W._short(msg)
    assert len(short) <= 303
    assert short.startswith("连不上 WebDAV") and short.endswith("(Caused by SSLError('EOF'))")


def test_without_webdav_old_failures_do_not_spin(env, monkeypatch):
    """没配 WebDAV、又有以前没写成的：不能一刻不停地拿出来试。"""
    dav, _ = env
    failed = _done("2026-12-21_1200_没写成_aaaa0001")
    _fail_once(failed, monkeypatch, dav)
    pending = _done("2026-12-21_1300_没来得及写_aaaa0002")
    while not W._DAV_Q.empty():
        W._DAV_Q.get_nowait()
    monkeypatch.setattr(store, "dav", lambda: None)
    assert _drain() == ["2026-12-21_1300_没来得及写_aaaa0002"]  # 做完一次就没活了
    assert "dav_pending" not in store.get_job(pending)["meta"]
    assert store.get_job(failed)["meta"]["dav_error"]  # 以后配上了还能补
