"""写 WebDAV 不挡显卡线程：转完就交给 WebDAV 线程；服务半路停了，重启后照 dav_pending 补写。"""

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
    monkeypatch.setattr(M, "transcribe", lambda wav, ctx, log: (chunks, words, {}))
    monkeypatch.setattr(M, "embed", lambda wav, ivs, name: np.tile(np.eye(1, 192), (len(ivs), 1)).astype(np.float32))
    monkeypatch.setattr(D, "fit", lambda us, E, **k: ([0] * len(us), np.eye(1, 384)))
    monkeypatch.setattr(D, "assemble", lambda *a: dict(segments=[]))
    while not W._DAV_Q.empty():
        W._DAV_Q.get_nowait()
    return dav, calls


def _job():
    j = store.add_job("2026-12-21_1200_测试_abcd1234", ".m4a", b"audio", {"title": "测试"})
    return store.claim_next() or j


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
    W.retry_dav()
    j = store.get_job(job["id"])
    assert "dav_pending" not in j["meta"]
    assert j["meta"].get("dav_transcript")
    assert j["progress"].endswith("已写进 WebDAV")


def test_failed_write_is_kept_for_retry(env, monkeypatch):
    dav, _ = env
    job = _job()
    W.run_one(job)

    def boom(*a, **k):
        raise TimeoutError("写超时")

    monkeypatch.setattr(dav, "put", boom)
    W.push_dav(store.get_job(job["id"]))
    j = store.get_job(job["id"])
    assert "dav_pending" not in j["meta"]
    assert "写超时" in j["meta"]["dav_error"]
