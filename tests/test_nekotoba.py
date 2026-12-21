"""nekotoba 的分人和认人：用合成的声纹，不需要显卡和模型。"""

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from nekotoba import diarize as D  # noqa: E402
from nekotoba import people as P  # noqa: E402


def _voice(seed):
    v = np.random.default_rng(seed).normal(size=384)
    return v / np.linalg.norm(v)


def _fake(turns, rng):
    """turns: [(说话人, 句数)] → chunks、words、每个小段该有的声纹。"""
    voices = {s: _voice(s) for s, _ in turns}
    words, t, text = [], 0.0, ""
    for spk, n in turns:
        for _ in range(n):
            w = "你好世界今天"
            words.append([round(t, 3), round(t + 1.8, 3), w, spk])
            text += w + "。"
            t += 2.4  # 句间停顿 0.6 秒
    chunks = [dict(index=0, start=0, end=t, text=text)]
    return chunks, [w[:3] for w in words], [w[3] for w in words], voices


def test_two_speakers_are_separated():
    rng = np.random.default_rng(0)
    chunks, words, truth, voices = _fake([(1, 12), (2, 12), (1, 10), (2, 10)], rng)
    toks, text, starts = D.tokenize(chunks, words)
    us = D.units(toks)
    assert len(us) == len(words)  # 每句一个小段（句号和停顿都会切开）
    E = np.stack([voices[truth[toks[u["a"]].word]] + rng.normal(scale=0.03, size=384) for u in us])
    E = D.l2(E)
    path, C = D.fit(us, E, **D.PARAMS)
    res = D.assemble(chunks, words, toks, text, starts, us, path, C)
    assert len(res["speakers"]) == 2
    got = [w[3] for w in res["words"]]
    # 同一个真人永远拿同一个号
    assert len({(t, g) for t, g in zip(truth, got)}) == 2
    assert all(s["text"].endswith("。") for s in res["segments"])
    assert set(res["voiceprints"]) == {"S1", "S2"}


def test_people_link_across_recordings_but_not_within_one():
    a, b = _voice(10), _voice(11)
    noise = lambda: np.random.default_rng(1).normal(scale=0.02, size=384)  # noqa: E731
    entries = [
        dict(recording="r1", speaker="S1", seconds=300, vec=a),
        dict(recording="r1", speaker="S2", seconds=200, vec=a + noise()),  # 同一条录音里的两个号不并
        dict(recording="r2", speaker="S1", seconds=100, vec=a + noise()),
        dict(recording="r2", speaker="S2", seconds=90, vec=b),
    ]
    people = P.cluster(entries)
    sizes = sorted(len(p["members"]) for p in people)
    assert sizes == [1, 1, 2]


def test_names_survive_rebuild():
    old = [dict(id="P1", name="甲", members=[dict(recording="r1", speaker="S1")])]
    new = [dict(members=[dict(recording="r1", speaker="S1"), dict(recording="r2", speaker="S3")]),
           dict(members=[dict(recording="r2", speaker="S1")])]
    out = P.assign_ids(new, old)
    assert (out[0]["id"], out[0]["name"]) == ("P1", "甲")
    assert (out[1]["id"], out[1]["name"]) == ("P2", None)
