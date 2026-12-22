"""重转一条录音：人还是那几个人，旧的那版让位；声纹按批算。都是编的声音和假的显卡。"""

import json

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from nekotoba import diarize as D  # noqa: E402
from nekotoba import gpu as G  # noqa: E402
from nekotoba import models as M  # noqa: E402
from nekotoba import people as P  # noqa: E402
from nekotoba import store  # noqa: E402
from nekotoba import worker as W  # noqa: E402


def voice(seed):
    v = np.random.default_rng(seed).normal(size=384)
    return v / np.linalg.norm(v)


A, B = voice(1), voice(2)


def talk(*turns, seed=0):
    """turns: (声音, 几句)。每句 1.8 秒，隔 0.6 秒；声音是 None 就是这几句没写出来。→ 字、词、按时间查声纹的函数。"""
    rng, words, who = np.random.default_rng(seed), [], []
    for v, n in turns:
        for _ in range(n):
            if v is not None:
                words.append([round(len(who) * 2.4, 3), round(len(who) * 2.4 + 1.8, 3), "你好世界今天"])
            who.append(v)
    text = "".join(w[2] + "。" for w in words)
    embed = lambda wav, ivs: D.l2(np.array([who[int((s + e) / 2 / 2.4)] + rng.normal(scale=0.02, size=384) for s, e in ivs]))  # noqa: E731
    return [dict(index=0, start=0.0, end=len(who) * 2.4, text=text)], words, embed


def units(*turns):
    chunks, words, embed = talk(*turns)
    us = D.units(D.tokenize(chunks, words)[0])
    return us, embed(None, D.intervals(us))


def test_redo_does_not_count_people_again():
    """两个声音像到说不准是一个人还是两个人：从头分是两个，重转听上一版的。"""
    b = 0.72 * A + (1 - 0.72**2) ** 0.5 * D.l2(B - (B @ A) * A)  # 和 A 的相似度 0.72
    us, E = units((A, 15), (b, 15), (A, 15), (b, 15))
    assert len(set(D.fit(us, E, **D.PARAMS)[0])) == 2
    path, C, ids = D.refit(us, E, {"S1": D.l2(A + b)}, [])
    assert set(path) == {0} and ids == ["S1"] and np.allclose(C[0], D.l2(A + b))
    assert list(D.refit(us, E, {"S1": A, "S2": b}, [])[0][[0, 20, 40, 50]]) == [0, 1, 0, 1]
    assert len(D.refit([], np.zeros((0, 384)), {"S1": A}, [])[0]) == 0


@pytest.fixture
def service(tmp_path, monkeypatch):
    for k, v in dict(DATA=tmp_path, AUDIO=tmp_path / "audio", RESULTS=tmp_path / "results", GLOSSARY_LOCAL=tmp_path / "g.yaml").items():
        monkeypatch.setattr(store, k, v)
    monkeypatch.setattr(P, "LOCAL", tmp_path / "people.json")
    monkeypatch.setattr(store, "dav", lambda: None)
    monkeypatch.setattr(M, "load_audio", lambda p: np.zeros(M.SR * 4, dtype=np.float32))
    monkeypatch.setattr(W.GPU, "peak_mb", lambda: 0)

    def run(*turns):
        """转一遍录音 r，里面依次是这些人在说话。"""
        chunks, words, embed = talk(*turns)
        monkeypatch.setattr(M, "transcribe", lambda wav, ctx, log: (chunks, words, {}))
        monkeypatch.setattr(M, "embed", embed)
        store.add_job("r", ".m4a", b"x", {})
        job = store.claim_next()
        W.run_one(job)
        return job["id"]

    return run


def result(jid):
    return store.load_result(store.get_job(jid))


def test_redo_keeps_names_and_hides_the_old_version(service):
    first = service((A, 12), (B, 10), (A, 12), (B, 10))
    P.LOCAL.write_text(json.dumps([
        dict(id="P1", name="甲", members=[dict(recording="r", speaker="S1", seconds=43)]),
        dict(id="P2", name="乙", members=[dict(recording="r", speaker="S2", seconds=36)])]))
    before = {v["name"]: v["vec"] for v in P.voices()}
    again = service((A, 9), (B, 12), (A, 9), (B, 12))  # 这次乙的字更多：按时长编号，两个人就对调了
    assert store.get_job(first)["status"] == "replaced" and store.get_job("r")["id"] == again
    assert [r["name"] for r in P._results()] == ["r"]
    r = result(again)
    assert [P.labels_for("r")[s["speaker"]] for s in r["segments"]] == ["甲", "乙", "甲", "乙"]
    assert {s["id"]: round(s["seconds"]) for s in r["speakers"]} == {"S1": 32, "S2": 43}
    assert r["voiceprints"] == result(first)["voiceprints"]  # 声纹原样留着，人表不会因为重转而变
    assert all(float(before[v["name"]] @ v["vec"]) > 0.999 for v in P.voices())
    P.rebuild()
    assert P.labels_for("r") == {"S1": "甲", "S2": "乙"}


def test_someone_left_out_keeps_the_number(service):
    service((A, 12), (B, 9), (voice(3), 7))
    r = result(service((A, 12), (voice(3), 7)))  # S2 的那几句这次没写出来
    assert [s["speaker"] for s in r["segments"]] == ["S1", "S3"] and set(r["voiceprints"]) == {"S1", "S2", "S3"}
    r = result(service((A, 12), (B, 9), (voice(3), 7)))  # 又写出来了：还是 S2
    assert [s["speaker"] for s in r["segments"]] == ["S1", "S2", "S3"]


def test_a_voice_the_last_version_missed_gets_its_own_number(service):
    service((A, 12), (None, 11), (B, 9))
    r = result(service((A, 12), (None, 8), (voice(4), 3), (B, 9)))  # 只有几句（5 秒）：不另立
    assert {s["speaker"] for s in r["segments"]} == {"S1", "S2"}
    r = result(service((A, 12), (voice(3), 8), (None, 3), (B, 9)))  # 上一版漏了话，漏的是另一个人的
    assert [s["speaker"] for s in r["segments"]] == ["S1", "S3", "S2"]


def test_walking_away_from_the_mic_is_not_a_new_person(service):
    """上一版有字、知道是谁的，声音这次听着和谁都不像，也还是那几个人里的。"""
    service((A, 12), (B, 9), (A, 4))
    r = result(service((A, 2), (voice(5), 8), (A, 2), (B, 9), (A, 4)))
    assert [s["speaker"] for s in r["segments"]] == ["S1", "S2", "S1"] and set(r["voiceprints"]) == {"S1", "S2"}


def test_new_voiceprint_models_mean_starting_over(service, monkeypatch):
    first = service((A, 12), (B, 10))
    P.LOCAL.write_text(json.dumps([dict(id="P1", name="甲", members=[dict(recording="r", speaker="S1", seconds=43)])]))
    P.voices()
    monkeypatch.setattr(W, "VOICEPRINT", ["另一个模型"])
    again = service((voice(7), 12), (voice(8), 10))  # 换了模型，声纹全变了：旧的不能拿来比
    assert float(np.array(result(again)["voiceprints"]["S1"]) @ voice(7)) > 0.9 and result(first)
    assert float(P.voices()[0]["vec"] @ voice(7)) > 0.9  # 开会认人用的那份也跟着重算


def test_old_version_stays_readable_while_redoing(service):
    done = service((A, 12))
    j = store.add_job("r", ".m4a", b"x", {})
    assert store.get_job("r")["id"] == done and store.get_job(j["id"])["status"] == "queued"
    store.update(j["id"], status="failed")
    assert store.get_job("r")["id"] == done


class FakeGpu:
    """声纹 = [这段的平均值, 长度]；记下每批几个、多长。"""

    def __init__(self, bad=()):
        self.batches, self.waits, self.bad = [], 0, bad

    def wait_turn(self, log=None):
        self.waits += 1

    def voiceprints(self, clips):
        assert len({len(c) for c in clips}) == 1, "一批里长短不一"
        self.batches.append((len(clips), len(clips[0])))
        if any(c[0] in self.bad for c in clips):
            raise RuntimeError("算不出来")
        out = np.zeros((len(clips), 384), np.float32)
        out[:, 0], out[:, 1] = [c.mean() for c in clips], len(clips[0])
        return out


def test_equal_windows_are_batched_and_put_back_in_order(monkeypatch):
    g = FakeGpu()
    monkeypatch.setattr(G, "GPU", g)
    wav = np.arange(60 * M.SR, dtype=np.float32) / M.SR
    ivs = [(i * 0.5, i * 0.5 + (1.5 if i % 3 else 0.9)) for i in range(100)] + [(5.0, 5.1), (59.5, 61.0)]
    E = M.embed(wav, ivs)
    for (s, e), v in zip(ivs[:100], E):
        assert v[0] == pytest.approx((s + e) / 2, abs=0.01) and v[1] == pytest.approx((e - s) * M.SR, abs=M.SR // 100)
    assert not E[100].any()  # 太短的给全零
    assert E[101][1] == pytest.approx(0.5 * M.SR, abs=M.SR // 100)  # 到录音结尾为止
    assert max(n for n, _ in g.batches) > 10 and all(n * k <= 24 * M.SR for n, k in g.batches)
    assert g.waits == len(g.batches)  # 每批之前都看一眼有没有会


def test_one_bad_window_does_not_take_the_batch_down(monkeypatch):
    monkeypatch.setattr(G, "GPU", FakeGpu(bad=(2.0,)))
    wav = np.repeat(np.arange(10, dtype=np.float32), M.SR)
    E = M.embed(wav, [(i, i + 1) for i in range(10)])
    assert [bool(v.any()) for v in E] == [i != 2 for i in range(10)]


def test_packed_weights_are_close(monkeypatch):
    """压成 8 位以后算出来的和原来几乎一样，占的地方少一半。要 torch，没有显卡也能跑（uv run --with torch …）。"""
    torch = pytest.importorskip("torch")
    from nekotoba import aligner as A

    monkeypatch.setattr(A, "DEV", "cpu")
    torch.manual_seed(0)
    like = lambda a, b: torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1).min()  # noqa: E731
    size = lambda m: sum(t.nbytes for t in [*m.parameters(), *m.buffers()])  # noqa: E731
    net = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.LayerNorm(256), torch.nn.Linear(256, 70, bias=False), torch.nn.Linear(70, 5)).to(torch.bfloat16)
    words = torch.nn.ModuleDict(dict(e=torch.nn.Embedding(20000, 128))).to(torch.bfloat16)
    x, i = torch.randn(8, 128).to(torch.bfloat16), torch.tensor([[0, 5, 16384, 19999]])
    y, z, was = net(x), words["e"](i), size(net) + size(words)
    A.shrink(net)
    A.shrink(words)
    assert [type(m).__name__ for m in net] == ["Linear8", "LayerNorm", "Linear8", "Linear"]  # 70 不是 64 的整数倍，不压
    assert like(net(x), y) > 0.995 and like(words["e"](i), z) > 0.999
    assert (size(net) + size(words)) / was < 0.55
