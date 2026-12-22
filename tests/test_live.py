"""开会的开始、散会、断线、让路、记名字：显卡换成假的。"""

import json
import os
import shutil
import signal
import sys
import threading
import time

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from nekotoba import live as L  # noqa: E402
from nekotoba import people as P  # noqa: E402
from nekotoba import store  # noqa: E402
from nekotoba.gpu import Gpu  # noqa: E402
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


class FakeAligner:
    """每段声音给一个词；第 3 段对不上。"""

    def __init__(self, seen, gate):
        self.seen, self.gate = seen, gate

    def __call__(self, clip, text):
        self.seen.append(text)
        self.gate(len(self.seen))
        if text == "坏":
            raise ValueError("对不上")
        return [(0.5, 1.0, text)]


def test_meeting_pauses_alignment_in_place():
    """会一开，对时间停在原地；散会接着做，做过的不重做，写字的一直不用让位。"""
    g, seen = Gpu(), []
    g._al = FakeAligner(seen, lambda n: g.meeting.set() if n == 2 else None)  # 对到第 2 段时会开了
    g.ready.set()
    spans, out = [(i * SR, (i + 1) * SR) for i in range(5)], []
    threading.Thread(target=lambda: out.append(g.align(np.zeros(5 * SR, np.float32), spans, ["甲", "乙", "坏", " ", "丁"])), daemon=True).start()
    until(lambda: len(seen) == 2)
    time.sleep(0.2)
    assert seen == ["甲", "乙"] and not out and g.ready.is_set()
    g.meeting.clear()
    until(lambda: out)
    assert seen == ["甲", "乙", "坏", "丁"]  # 空的跳过
    assert out[0]["words"] == [[0.5, 1.0, "甲"], [1.5, 2.0, "乙"], [4.5, 5.0, "丁"]]
    assert len(out[0]["bad"]) == 1 and "第 2 块" in out[0]["bad"][0]  # 一段对不上，别的照样有


ENGINE = '''
import multiprocessing, os, time, types
class Qwen3ASRModel:
    """假的模型，真的进程：引擎是另开的一个进程，它死了，这边和 vLLM 一样一直等下去。"""
    @classmethod
    def LLM(cls, **kw):
        me = cls()
        me.engine = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(600,))
        me.engine.start()
        open(os.environ["ENGINES"], "a").write(f"{me.engine.pid}\\n")
        return me
    def transcribe(self, audio, language, context):
        if context[0] == "坏":
            raise ValueError("这段算不出来")
        if context[0] == "写到一半" and len(open(os.environ["ENGINES"]).readlines()) == 1:
            open(os.environ["ENGINES"] + ".busy", "w").close()
            time.sleep(600)
        return [types.SimpleNamespace(text="好") for _ in audio]
'''


def test_a_dead_engine_brings_a_new_writer(tmp_path, monkeypatch):
    """算字的是 vLLM 自己再开的一个进程。它死了要重开一个再试，写到一半时死的也一样；别的错只报回去。"""
    pids, clip = tmp_path / "engines", [np.zeros(SR, np.float32)]
    (tmp_path / "qwen_asr").mkdir()
    (tmp_path / "qwen_asr" / "__init__.py").write_text(ENGINE, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), *sys.path]))
    monkeypatch.setenv("ENGINES", str(pids))
    kill = lambda: os.kill(int(pids.read_text().split()[-1]), signal.SIGKILL)  # noqa: E731

    def until(ok, s=20):
        end = time.time() + s
        while not ok():
            assert time.time() < end, "等不到"
            time.sleep(0.02)

    g = Gpu()
    try:
        threading.Thread(target=lambda: (until((tmp_path / "engines.busy").exists), kill()), daemon=True).start()
        assert g._write(clip, "写到一半") == ["好"] and len(pids.read_text().split()) == 2
        with pytest.raises(RuntimeError, match="算不出来"):
            g._write(clip, "坏")
        assert g._write(clip, "") == ["好"] and len(pids.read_text().split()) == 2  # 这种错不用重开
        kill()  # 闲着的时候死了：马上重开，不等下一次用到
        until(lambda: len(pids.read_text().split()) == 3 and g.ready.is_set())
        assert g._write(clip, "") == ["好"]
    finally:
        g.ready.clear()  # 不然它又会重开
        g._kill(g._proc)


@needs_ffmpeg
def test_who_was_there_survives_a_crash(live):
    mid = live.start("周会", ["张三"], 4)["id"]
    live.push(mid, talk([(1, 7)]).tobytes(), 0)
    live.now.ended = True
    assert L.Live(FakeGpu()).recover() == [mid]
    meta = store.list_jobs()[0]["meta"]
    assert (meta["people"], meta["count"]) == (["张三"], 4)


def test_live_words_follow_the_word_list(live):
    pytest.importorskip("pypinyin")
    store.save_glossary([dict(term="李治聪")])
    live.gpu.write = lambda clips, context="": [f"李志聪在，{context}" for _ in clips]
    live.start("周会", ["王小茗"])
    assert live._write([0]) == ["李治聪在，李治聪"]
    live.gpu.write = lambda clips, context="": ["王晓明说" for _ in clips]
    assert live._write([0]) == ["王小茗说"]  # 这场参会的人，名字也照着写
