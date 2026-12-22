"""开会的开始、散会、断线、让路、记名字：显卡换成假的。"""

import json
import shutil
import threading
import time

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from nekotoba import live as L  # noqa: E402
from nekotoba import people as P  # noqa: E402
from nekotoba import store  # noqa: E402
from nekotoba.gpu import Gpu, Interrupted  # noqa: E402
from nekotoba.meeting import SR  # noqa: E402
from test_meeting import V, embed, talk, transcribe, vad  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="没有 ffmpeg")


class FakeGpu:
    def __init__(self):
        self.meeting, self.ready, self.state, self.broken = threading.Event(), threading.Event(), "好了", False
        self.speech, self.voiceprints = vad, embed

    def start_writer(self):
        self.ready.set()

    def write(self, clips, context=""):
        if self.broken:
            raise RuntimeError("写字进程断了")
        return transcribe(clips)


@pytest.fixture
def live(tmp_path, monkeypatch):
    for k, v in dict(DATA=tmp_path, AUDIO=tmp_path / "audio", RESULTS=tmp_path / "results", GLOSSARY_LOCAL=tmp_path / "g.yaml").items():
        monkeypatch.setattr(store, k, v)
    monkeypatch.setattr(P, "LOCAL", tmp_path / "people.json")
    monkeypatch.setattr(store, "dav", lambda: None)
    monkeypatch.setattr(P, "voices", lambda: [dict(id="P1", name="张三", vec=V["P1"]), dict(id="P2", name="李四", vec=V["P2"]), dict(id="P9", name=None, vec=V["生人"])])
    return L.Live(FakeGpu())


def until(f, sec=5):
    t = time.time()
    while not f():
        assert time.time() - t < sec, "等太久"
        time.sleep(0.02)


def test_roster_from_names_told_in_advance(live):
    s = live.start("周会", ["张三", "王五", "张三"])
    assert [p["name"] for p in s["people"]] == ["张三"] and s["no_voice_yet"] == ["王五"]
    with pytest.raises(ValueError, match="还在开"):
        live.start("另一场")
    assert live.gpu.meeting.is_set()  # 旧录音让路


def test_without_names_everyone_named_is_considered(live):
    assert {p["name"] for p in live.start("周会")["people"]} == {"张三", "李四"}


@needs_ffmpeg
def test_whole_meeting_then_becomes_a_normal_recording(live):
    mid = live.start("周会", ["张三", "李四"])["id"]
    x = talk([(1, 8), (0, 0.5), (2, 9), (0, 0.5), (1, 5)])
    for i in range(0, len(x), SR):
        live.push(mid, x[i: i + SR].tobytes(), i)
    until(lambda: live.now.done >= 20)
    r = live.end(mid)
    assert [l["name"] for l in r["lines"]] == ["张三", "李四", "张三"]
    assert not live.gpu.meeting.is_set()
    j = store.get_job(r["job"])
    assert j["status"] == "queued" and j["meta"]["meeting"] == mid and j["name"] == r["recording"]
    assert live.recover() == []  # 已经交出去的不会再救一遍
    assert live.end(mid)["ended"]  # 再按一次散会也没事


def test_writer_trouble_loses_nothing(live):
    mid = live.start("周会", ["张三", "李四"])["id"]
    live.gpu.broken = True
    x = talk([(1, 6), (0, 0.5), (2, 6)])
    live.push(mid, x.tobytes(), 0)
    until(lambda: any(e["type"] == "problem" for e in live.now.events()))
    live.gpu.broken = False
    until(lambda: live.now.done >= 10)
    live.now.step(final=True)
    got = [int(c) for l in live.now.lines + live.now.drafts for c in l["text"].split()]
    assert list(dict.fromkeys(got)) == [int(v) for v in dict.fromkeys(x[x != 0].tolist())]
    live.now.ended = True


@needs_ffmpeg
def test_service_died_mid_meeting(live):
    mid = live.start("周会", ["张三"])["id"]
    live.push(mid, talk([(1, 7)]).tobytes(), 0)
    live.now.ended = True  # 进程没了：没有散会，也没有 job
    again = L.Live(FakeGpu())
    assert again.recover() == [mid]
    assert [j["meta"]["meeting"] for j in store.list_jobs()] == [mid] and again.recover() == []


def test_names_told_in_the_meeting_reach_the_people_table(live, monkeypatch):
    d = store.DATA / "live" / "m1"
    d.mkdir(parents=True)
    (d / "live.json").write_text(json.dumps(dict(
        people=[dict(speaker="P1", name="张三", named=True), dict(speaker="N1", name="王五", named=True), dict(speaker="N2", name="新人2", named=False)],
        lines=[dict(speaker="P1", start=0, end=20), dict(speaker="N1", start=20, end=45), dict(speaker="N2", start=45, end=70)])))
    result = dict(name="rec", speakers=[dict(id=f"S{i}", seconds=25) for i in (1, 2, 3)],
                  voiceprints=dict(S1=V["P2"].tolist(), S2=V["P1"].tolist(), S3=V["生人"].tolist()),
                  segments=[dict(speaker="S2", start=0, end=20), dict(speaker="S1", start=20, end=45), dict(speaker="S3", start=45, end=70)])
    job = store.add_job("rec", ".m4a", b"x", {"meeting": "m1"})
    store.update(job["id"], status="done", result=str(store.save_result(job["id"], result)))
    L.learn_names(store.get_job("rec"), result)
    by = {m["speaker"]: p["name"] for p in P._load() for m in p["members"]}
    assert by == {"S2": "张三", "S1": "王五", "S3": None}  # 没人说过是谁的，不猜


def test_meeting_interrupts_alignment():
    g = Gpu()
    g.meeting.set()
    with pytest.raises(Interrupted):
        g.align(np.zeros(SR, np.float32), [(0, SR)], ["你好"])
    done = []
    threading.Thread(target=lambda: (g.wait_turn(), done.append(1)), daemon=True).start()
    time.sleep(0.1)
    assert not done  # 在开会，等着
    g.meeting.clear()
    until(lambda: done, 2)
