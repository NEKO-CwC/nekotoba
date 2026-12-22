"""开会的逻辑：不需要显卡。声音是编出来的：每个采样点的大小同时记着"谁"和"第几个半秒"，
写字就是把这些半秒读出来，这样一段声音丢没丢、重没重、记在谁名下，一查就知道。"""

import json
import time

import numpy as np
import pytest

from nekotoba.meeting import SR, Meeting
from nekotoba.voices import Voices

HALF = SR // 2
V = {k: np.eye(384, dtype=np.float32)[i] for i, k in enumerate(("P1", "P2", "生人"))}
WHO = {1: "P1", 2: "P2", 3: "生人"}


def talk(plan):
    """plan: [(谁 1/2/3 或 0=安静, 几秒)] → 16 位声音。数值 = 谁*10000 + 第几个半秒。"""
    out, k = [], 0
    for who, sec in plan:
        for _ in range(int(sec * 2)):
            out.append(np.full(HALF, who * 10000 + k if who else 0, dtype="<i2"))
            k += 1
    return np.concatenate(out)


def codes(x):
    v = np.rint(x * 32768).astype(int)
    return [int(c) for c in dict.fromkeys(v[v != 0].tolist())]


def vad(w):
    on = np.concatenate([[0], (w != 0).astype(int), [0]])
    e = np.flatnonzero(np.diff(on))
    return [(a / SR, b / SR) for a, b in zip(e[::2], e[1::2])]


def embed(clips):
    out = []
    for c in clips:
        v = np.rint(c * 32768).astype(int)
        v = v[v != 0] // 10000
        out.append(V[WHO[int(np.bincount(v).argmax())]] if len(v) else np.full(384, 1e-3))
    return np.stack(out)


def transcribe(clips):
    return [" ".join(map(str, codes(c))) for c in clips]


@pytest.fixture
def make(tmp_path):
    def f(roster=("P1", "P2"), names=None, absent=()):
        return Meeting("m1", tmp_path / "m1", "例会", {k: V[k] for k in roster}, names or {"P1": "张三", "P2": "李四"}, list(absent),
                       vad, embed, transcribe, "2026-12-22T10:00:00+08:00")
    return f


def feed(m, x, chunk=1.0):
    n = int(chunk * SR)
    for i in range(0, len(x), n):
        m.push(x[i: i + n].tobytes(), at=i)
        while m.due():
            m.step()


PLAN = [(1, 4), (0, 0.5), (2, 6), (0, 0.5), (1, 3), (2, 5), (0, 1), (1, 9), (0, 0.5), (2, 12), (0, 2), (1, 7)]


def test_nothing_lost_nothing_repeated_right_person(make):
    m, x = make(), talk(PLAN)
    feed(m, x)
    snap = m.end()
    got = [int(c) for l in snap["lines"] for c in l["text"].split()]
    want = codes(x / 32768)
    assert len(got) >= len(want)  # 切在半秒中间时，同一个半秒会落在两段里
    assert list(dict.fromkeys(got)) == want  # 一个不丢，顺序不乱
    assert len(got) - len(want) <= 3
    for l in snap["lines"]:
        whose = [int(c) // 10000 for c in l["text"].split()]
        assert l["name"] == {1: "张三", 2: "李四"}[max(set(whose), key=whose.count)]


def test_final_lines_never_change_and_drafts_cover_the_rest(make):
    m, x, seen = make(), talk(PLAN), {}
    for i in range(0, len(x), SR):
        m.push(x[i: i + SR].tobytes(), at=i)
        while m.due():
            m.step()
            s = m.snapshot()
            for l in s["lines"]:
                assert seen.setdefault(l["id"], l["text"]) == l["text"]
            shown = [int(c) for l in s["lines"] + s["drafts"] for c in l["text"].split()]
            assert set(codes(x[: int(m.done * SR)] / 32768)) == set(shown)  # 走到哪，就完整到哪
    assert m.drafts


def test_stranger_becomes_newcomer_and_can_be_named(make):
    m = make(absent=["王五"])
    feed(m, talk([(1, 6), (0, 0.5), (3, 9), (0, 0.5), (2, 5), (0, 0.5), (3, 8), (0, 0.5), (1, 8)]))
    s = m.snapshot()
    assert "新人1" in [p["name"] for p in s["people"]]
    m.rename("新人1", "王五")
    s = m.end()
    mine = [l for l in s["lines"] if any(int(c) // 10000 == 3 for c in l["text"].split())]
    assert mine and all(l["name"] == "王五" for l in mine)
    assert s["no_voice_yet"] == []
    with pytest.raises(ValueError):
        m.rename("没这个人", "x")


def test_resend_and_gap(make):
    m, x = make(), talk([(1, 6)])
    m.push(x[: 2 * SR].tobytes(), at=0)
    assert m.push(x[SR: 3 * SR].tobytes(), at=SR) == 3 * SR  # 重发的一秒没有重复记
    with pytest.raises(ValueError):
        m.push(x[4 * SR:].tobytes(), at=4 * SR)


def test_falls_behind_then_catches_up_in_one_go(make):
    m, x = make(), talk(PLAN)
    m.push(x.tobytes(), at=0)  # 一下子来了 50 秒
    m.step()
    assert m.seconds - m.done < 5 and len(m.lag) == 1
    got = [int(c) for l in m.end()["lines"] for c in l["text"].split()]
    assert list(dict.fromkeys(got)) == codes(x / 32768)


def test_events_can_be_followed_from_any_point(make):
    m = make()
    feed(m, talk([(1, 8), (0, 0.5), (2, 14), (0, 0.5), (1, 8)]))
    m.end()
    ev = m.events()
    assert [e["seq"] for e in ev] == list(range(1, len(ev) + 1))
    assert ev[0]["type"] == "start" and ev[-1]["type"] == "end"
    k = len(ev) // 2
    assert m.events(after=k) == ev[k:]
    lines = {e["id"]: e["text"] for e in ev if e["type"] == "line"}
    saved = json.loads((m.folder / "live.json").read_text())
    assert lines == {l["id"]: l["text"] for l in saved["lines"]}


def test_quiet_speech_the_detector_misses_is_still_written(make):
    m, x = make(), talk([(1, 25)])
    m.vad = lambda w: []  # 完全没听出人声
    feed(m, x)
    got = [int(c) for l in m.end()["lines"] for c in l["text"].split()]
    assert list(dict.fromkeys(got)) == codes(x / 32768)


def test_no_roster_everyone_is_a_newcomer():
    v = Voices({})
    v.feed(np.stack([V["P1"]] * 12), np.ones(12, bool), 0)
    v.feed(np.stack([V["P2"]] * 12), np.ones(12, bool), 0)
    assert v.keys == ["N1", "N2"] and v.at(2) == "N1" and v.at(10) == "N2"


def test_words_in_the_gaps_are_written_too(make):
    """找停顿的工具漏听了几处（开头、句子之间、结尾），那几处的字也要在。"""
    m, x = make(), talk([(1, 30), (2, 20)])

    def deaf(w):
        on = [(a, b) for a, b in vad(w)]
        out = []
        for a, b in on:
            while b - a > 3:
                out.append((a + 1, a + 2.5))
                a += 3
        return out

    m.vad = deaf
    feed(m, x)
    got = [int(c) for l in m.end()["lines"] for c in l["text"].split()]
    assert list(dict.fromkeys(got)) == codes(x / 32768)


def test_newcomer_first_taken_for_someone_else_is_corrected_in_settled_lines(make):
    """生人和张三有点像，每次只说一秒半，先记在张三名下；等认出来时那些话早定稿了：名字改过来，字不动。
    （不到一秒的插话会并进旁边那个人的段落里，开会时拆不开，靠会后整场重算。）"""
    m = make()
    like = 0.38 * V["P1"] + np.sqrt(1 - 0.38**2) * V["生人"]
    m.embed = lambda clips: np.stack([like if e @ V["生人"] > 0.9 else e for e in embed(clips)])
    b, q = (3, 1.5), (0, 0.5)
    feed(m, talk([(2, 12), q, b, q, (2, 24), q, b, q, (2, 14), q, b, q, (2, 14)]))
    s = m.end()
    ev = m.events()
    fixed = [e for e in ev if e["type"] == "speaker"]
    first = {e["id"]: e for e in ev if e["type"] == "line"}
    assert fixed and all(first[e["id"]]["name"] == "张三" and e["name"] == "新人1" for e in fixed)
    mine = [l for l in s["lines"] if all(int(c) // 10000 == 3 for c in l["text"].split())]
    assert len(mine) == 3 and all(l["name"] == "新人1" for l in mine)
    assert all(first[l["id"]]["text"] == l["text"] for l in s["lines"])


def test_catching_up_still_labels_every_second(make):
    """落后以后一次追上好几轮：中间那几秒也要知道是谁说的。"""
    m, x = make(), talk([(1, 9), (0, 0.5), (2, 9), (0, 0.5), (1, 6)])
    m.push(x[: 5 * SR].tobytes(), at=0)
    m.step()
    m.push(x[5 * SR:].tobytes(), at=5 * SR)
    m.step()
    assert [l["name"] for l in m.end()["lines"]] == ["张三", "李四", "张三"]


def test_far_behind_still_labels_every_second(make):
    """开会时写字模型还在装，一分多钟以后才开始：前面那一分多钟也要知道是谁说的。"""
    m, x = make(), talk([(1, 40), (0, 0.5), (2, 50), (0, 0.5), (1, 9)])
    m.push(x[: 5 * SR].tobytes(), at=0)
    m.step()
    m.push(x[5 * SR:].tobytes(), at=5 * SR)
    m.step()
    who = [l["name"] for l in m.end()["lines"]]
    assert "？" not in who and [a for a, b in zip(who, [None] + who) if a != b] == ["张三", "李四", "张三"]


def test_delay_counts_from_when_the_audio_was_complete(make):
    """正在处理这一轮时，下一轮的声音陆续到：延迟从"下一轮收齐"算起，不能从"这一轮还没完"算起。"""
    m, x, k = make(), talk([(1, 20)]), [5 * SR]
    m.push(x[: 5 * SR].tobytes(), at=0)

    def slow(clips):
        if k[0] == 5 * SR:  # 写第一轮的时候又来了 3 秒
            m.push(x[k[0]: k[0] + 3 * SR].tobytes(), at=k[0])
            k[0] += 3 * SR
            time.sleep(0.3)
        return transcribe(clips)

    m.transcribe = slow
    m.step()
    assert m._due_at is None and not m.due()
    time.sleep(0.3)
    m.push(x[k[0]: 10 * SR].tobytes(), at=k[0])
    m.step()
    assert m.lag[1] < 0.2
