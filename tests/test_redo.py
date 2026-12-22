"""重转一条录音：编号跟着声音走，旧的那版让位；声纹按批算和一个一个算对得上。都是编的人和假的显卡。"""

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


def version(*turns):
    """turns: (号, 起, 止)。每个号的声纹是 [号]，看得出跟没跟着走。"""
    ids = sorted({t[0] for t in turns})
    return dict(
        name="r",
        speakers=[dict(id=i, seconds=sum(b - a for s, a, b in turns if s == i)) for i in ids],
        segments=[dict(speaker=s, start=a, end=b, text="x") for s, a, b in turns],
        words=[[a, b, "x", s] for s, a, b in turns],
        voiceprints={i: [i] for i in ids},
    )


OLD = version(("S1", 0, 60), ("S2", 60, 115), ("S3", 115, 130))


def test_swapped_numbers_go_back():
    new = D.keep_numbers(version(("S2", 0, 57), ("S1", 57, 115), ("S3", 115, 130)), OLD)
    assert [s["speaker"] for s in new["segments"]] == ["S1", "S2", "S3"]
    assert [w[3] for w in new["words"]] == ["S1", "S2", "S3"]
    assert new["voiceprints"] == {"S1": ["S2"], "S2": ["S1"], "S3": ["S3"]}  # 声纹跟着人走
    assert {s["id"]: s["seconds"] for s in new["speakers"]} == {"S1": 57, "S2": 58, "S3": 15}


def test_new_voice_never_takes_a_known_number():
    # S2 这次没认出来，多了一个以前没有的人：不能把 S2 这个号给他
    new = D.keep_numbers(version(("S1", 0, 115), ("S2", 140, 170)), OLD)
    assert [s["speaker"] for s in new["segments"]] == ["S1", "S4"]


def test_same_numbers_stay():
    assert D.keep_numbers(OLD, OLD) == OLD
    empty = dict(OLD, speakers=[], segments=[], words=[], voiceprints={})
    assert D.keep_numbers(OLD, empty) == OLD and D.keep_numbers(empty, OLD) == empty


@pytest.fixture
def service(tmp_path, monkeypatch):
    for k, v in dict(DATA=tmp_path, AUDIO=tmp_path / "audio", RESULTS=tmp_path / "results", GLOSSARY_LOCAL=tmp_path / "g.yaml").items():
        monkeypatch.setattr(store, k, v)
    monkeypatch.setattr(P, "LOCAL", tmp_path / "people.json")
    monkeypatch.setattr(store, "dav", lambda: None)
    monkeypatch.setattr(M, "load_audio", lambda p: np.zeros(M.SR * 4, dtype=np.float32))
    monkeypatch.setattr(M, "transcribe", lambda wav, ctx, log: ([dict(index=0, start=0.0, end=4.0, text="x")], [[0.0, 1.0, "x"]], {}))
    monkeypatch.setattr(M, "embed", lambda wav, ivs: np.tile(np.eye(1, 384), (len(ivs), 1)).astype(np.float32))
    monkeypatch.setattr(D, "fit", lambda us, E, **k: ([0] * len(us), np.eye(1, 384)))
    monkeypatch.setattr(W.GPU, "peak_mb", lambda: 0)

    def run(result):
        monkeypatch.setattr(D, "assemble", lambda *a: {k: result[k] for k in ("speakers", "segments", "words", "voiceprints")})
        store.add_job("r", ".m4a", b"x", {})
        job = store.claim_next()
        W.run_one(job)
        return job["id"]

    return run


def voice(seed):
    v = np.random.default_rng(seed).normal(size=384)
    return (v / np.linalg.norm(v)).tolist()


def test_redo_keeps_names_and_hides_the_old_version(service):
    a, b = voice(1), voice(2)
    first = service(dict(version(("S1", 0, 60), ("S2", 60, 115)), voiceprints={"S1": a, "S2": b}))
    P.LOCAL.write_text(json.dumps([
        dict(id="P1", name="甲", members=[dict(recording="r", speaker="S1", seconds=60)]),
        dict(id="P2", name="乙", members=[dict(recording="r", speaker="S2", seconds=55)])]))
    before = {v["name"]: v["vec"] for v in P.voices()}
    again = service(dict(version(("S2", 0, 57), ("S1", 57, 115)), voiceprints={"S2": a, "S1": b}))  # 时长差一点，号对调了
    assert store.get_job(first)["status"] == "replaced" and store.get_job("r")["id"] == again
    assert [r["name"] for r in P._results()] == ["r"]
    r = store.load_result(store.get_job(again))
    assert [P.labels_for("r")[s["speaker"]] for s in r["segments"]] == ["甲", "乙"]
    after = {v["name"]: v["vec"] for v in P.voices()}
    assert all(float(before[n] @ after[n]) > 0.99 for n in ("甲", "乙"))
    P.rebuild()
    assert P.labels_for("r") == {"S1": "甲", "S2": "乙"}


def test_people_voices_follow_a_redo(service):
    """只有一个人、号没变，声纹变了：存着的那份要重算。"""
    service(dict(version(("S1", 0, 60)), voiceprints={"S1": voice(1)}))
    P.LOCAL.write_text(json.dumps([dict(id="P1", name="甲", members=[dict(recording="r", speaker="S1", seconds=60)])]))
    P.voices()
    service(dict(version(("S1", 0, 60)), voiceprints={"S1": voice(5)}))
    assert float(P.voices()[0]["vec"] @ np.array(voice(5))) > 0.99


def test_old_version_stays_readable_while_redoing(service):
    done = service(version(("S1", 0, 60)))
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
