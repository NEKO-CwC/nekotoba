"""这场有谁、几个人：用户说了算。声音都是编的，名字也是。"""

import json
import re

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from nekotoba import diarize as D  # noqa: E402
from nekotoba import models as M  # noqa: E402
from nekotoba import people as P  # noqa: E402
from nekotoba import roster as R  # noqa: E402
from nekotoba import store  # noqa: E402
from nekotoba import worker as W  # noqa: E402
from test_redo import A, B, talk, voice  # noqa: E402

NAV = voice(9)  # 车里的导航


def like(v, sim, seed):
    """和 v 的相似度正好是 sim 的另一个声音。"""
    o = voice(seed)
    return sim * v + (1 - sim**2) ** 0.5 * D.l2(o - (o @ v) * v)


@pytest.fixture
def service(tmp_path, monkeypatch):
    for k, v in dict(DATA=tmp_path, AUDIO=tmp_path / "audio", RESULTS=tmp_path / "results", GLOSSARY_LOCAL=tmp_path / "g.yaml").items():
        monkeypatch.setattr(store, k, v)
    monkeypatch.setattr(P, "LOCAL", tmp_path / "people.json")
    monkeypatch.setattr(store, "dav", lambda: None)
    monkeypatch.setattr(M, "load_audio", lambda p: np.zeros(M.SR * 4, dtype=np.float32))
    monkeypatch.setattr(W.GPU, "peak_mb", lambda: 0)

    def run(name, *turns, **meta):
        """转一条录音，里面依次是这些人在说话；meta 是用户说的参会人。"""
        chunks, words, embed = talk(*turns)
        seen = []
        monkeypatch.setattr(M, "transcribe", lambda wav, ctx, log, spell: (seen.append(ctx), chunks, words, {})[1:])
        monkeypatch.setattr(M, "embed", embed)
        store.add_job(name, ".m4a", b"x", meta)
        job = store.claim_next()
        W.run_one(job)
        W.know_people(store.get_job(job["id"]))
        run.context = seen[0]
        return store.load_result(store.get_job(job["id"]))

    run("以前的", (A, 12))
    P.set_name("P1", "甲")
    return run


def test_how_the_list_may_be_written():
    assert R.given("甲、乙, 丙") == {"people": ["甲", "乙", "丙"]} == R.given("甲 乙  丙 甲")
    assert R.given(["甲"], "3") == {"people": ["甲"], "count": 3}
    assert R.given(None, None) == R.given("", "") == {}
    with pytest.raises(ValueError, match="说了有 1 个人，名单里却有 2 个"):
        R.given("甲 乙", 1)


def test_sounds_beyond_the_count_are_not_people(service):
    r = service("会", (A, 12), (B, 10), (NAV, 3), (A, 6), (NAV, 3), people=["甲", "乙"], count=2)
    assert service.context == "甲、乙"  # 参会人的名字，这一条里也当词表用
    assert [s["speaker"] for s in r["segments"]] == ["S1", "S2", "S0", "S1", "S0"] and set(r["voiceprints"]) == {"S1", "S2"} == {s["id"] for s in r["speakers"]}
    assert "".join(s["text"] for s in r["segments"]) == r["chunks"][0]["text"]  # 字一个不少
    x = R.roll(r)
    assert x["heard"] == {"S1": "甲"} and x["not_heard"] == ["乙"] and (x["count"], x["voices"]) == (2, 2)
    assert [(q["speaker"], q["person"], q["maybe"], q["at"]) for q in x["ask"]] == [("S2", "P2", "乙", 28.8)]  # 就剩一个声音、一个名字
    assert [round(q["seconds"]) for q in x["others"]] == [11] and x["others"][0]["at"] == pytest.approx(52.8) and x["others"][0]["text"].startswith("你好世界今天")
    said = R.tell(x, lambda t: f"{t:.0f}秒")
    assert re.search(r"他说有 2 个人（甲、乙），听出 2 个人的声音\n认出：S1=甲\n要问：S2（P2）说了 18秒，29秒“你好世界今天.*”，名单里只剩乙没对上，要他点头\n没对上声音的名字：乙（等他点头）\n没算人的声音：11 秒，53秒“", said)


def test_the_count_can_come_later_and_be_corrected(service):
    r = service("会", (A, 12), (B, 10), (NAV, 3), (A, 6), (NAV, 3))
    job, whole = store.get_job("会"), json.loads(json.dumps(r))
    assert len(r["speakers"]) == 3 and [p["id"] for p in P._load()] == ["P1", "P2", "P3"]
    W.attend(job, {"count": 2})
    r = store.load_result(job)
    assert {w[3] for w in r["words"]} == {"S1", "S2", "S0"} and r["other_seconds"] == pytest.approx(10.8)
    assert [p["id"] for p in P._load()] == ["P1", "P2"]  # 不算人的，人表里也去掉
    assert store.get_job(job["id"])["meta"]["count"] == 2  # 以后重转还照这个
    W.attend(job, {"count": 3})  # 说错了，其实是三个
    r = store.load_result(job)
    assert {k: r[k] for k in ("words", "segments", "speakers", "voiceprints")} == {k: whole[k] for k in ("words", "segments", "speakers", "voiceprints")}
    assert "aside" not in r and "other_seconds" not in r
    with pytest.raises(ValueError):
        W.attend(job, {"people": ["甲", "乙", "丙", "丁"]})


def test_undo_is_exact_even_when_words_overlap_or_get_merged(service):
    pytest.importorskip("pypinyin")
    from nekotoba.spelling import Speller, respell

    ids = ["S1", "S1", "S3", "S3", "S3", "S1", "S2", "S3"]
    words = [[0.0, 1.0, "甲", "S1"], [1.0, 3.0, "说", "S1"], [2.0, 2.0, "八", "S3"], [1.5, 2.5, "O", "S3"], [2.5, 2.6, "S", "S3"], [2.0, 9.0, "好", "S1"], [3.0, 8.0, "乙", "S2"], [4.0, 4.0, "嗯", "S3"]]
    r = dict(name="x", chunks=[dict(index=0, start=0, end=9, text="甲说八 O S好，乙嗯。")], words=words, voiceprints=dict(S1=list(A), S2=list(B), S3=list(NAV)))
    R._rebuild(r)
    R.seat(r, 2)
    assert [w[3] for w in r["words"]] == [{"S3": "S0"}.get(s, s) for s in ids]
    respell(r, Speller([dict(term="BobOS", heard=["八OS"])]))
    assert [w[2] for w in r["words"]] == ["甲", "说", "BobOS", "好", "乙", "嗯"]
    R.seat(r, None)
    assert [w[3] for w in r["words"]] == ["S1", "S1", "S3", "S1", "S2", "S3"] and set(r["voiceprints"]) == {"S1", "S2", "S3"}


def test_one_person_split_in_two_is_put_together(service):
    r = service("会", (A, 12), (B, 10), (like(A, 0.7, 4), 8), (B, 1), count=2)
    assert [s["speaker"] for s in r["segments"]] == ["S1", "S2", "S1", "S2"] and r["aside"][0]["into"] == "S1"
    assert R.roll(r)["others"] == []


def test_someone_known_is_kept_before_a_louder_stranger(service):
    r = service("会", (B, 14), (A, 3), (NAV, 9), count=2)
    assert R.roll(r)["heard"] == {"S3": "甲"} and [s["speaker"] for s in r["segments"]] == ["S1", "S3", "S0"]
    P.rebuild()
    assert P.labels_for("会") == {"S1": "P2", "S3": "甲"}  # 只说了 5 秒，重聚一遍也还认得


def test_everyone_counted_can_be_named(service):
    few = service("会", (A, 12), (B, 4))  # 说了 7 秒，没说几个人：不记
    assert P.labels_for("会") == {"S1": "甲"} and R.roll(few)["ask"] == []
    x = W.attend(store.get_job("会"), {"count": 2})
    assert [(q["speaker"], q["person"]) for q in x["ask"]] == [("S2", "P2")]


def test_a_redo_keeps_sounds_apart(service):
    service("会", (A, 12), (B, 10), (NAV, 5), (A, 6), count=2)
    r = service("会", (A, 10), (B, 12), (NAV, 5), (A, 6), **store.get_job("会")["meta"])
    assert [s["speaker"] for s in r["segments"]] == ["S1", "S2", "S0", "S1"] and len(r["aside"]) == 1


def test_new_recordings_find_the_people_by_themselves(service):
    service("二", (B, 12), (A, 8))
    service("三", (A, 9), (B, 9), (NAV, 9))
    by = {(m["recording"], p["id"]) for p in P._load() for m in p["members"]}
    assert by == {("以前的", "P1"), ("二", "P1"), ("二", "P2"), ("三", "P1"), ("三", "P2"), ("三", "P3")}
    assert not P.place(store.load_result(store.get_job("三")))  # 再来一遍，没有变
    assert P.labels_for("二") == {"S1": "P2", "S2": "甲"}


def test_a_name_told_makes_a_weaker_likeness_worth_asking(service):
    far = like(A, 0.7, 5)  # 换了地方，声音偏了：平常不敢认
    r = service("远", (far, 12), (B, 8), people=["甲", "乙", "丙"], count=3)
    x = R.roll(r)
    assert x["heard"] == {} and [q.get("maybe") for q in x["ask"]] == ["甲", None] and x["not_heard"] == ["甲", "乙", "丙"]
    assert P.labels_for("远")["S1"] == "P2"  # 他没点头之前，人表里不写
    assert R.roll(service("远二", (far, 12), (B, 8)))["ask"][0].get("maybe") is None  # 没说在场，不提


def test_people_table_trouble_does_not_stop_the_transcript(service, monkeypatch):
    monkeypatch.setattr(P, "voices", lambda: 1 / 0)
    r = service("会", (A, 12), (B, 10), (NAV, 3), count=2)
    assert [s["speaker"] for s in r["segments"]] == ["S1", "S2", "S0"]


def test_old_transcripts_follow_the_word_list(service):
    pytest.importorskip("pypinyin")
    service("会", (A, 12))
    j = store.get_job("会")
    r = store.load_result(j)
    r["chunks"][0]["text"] = r["chunks"][0]["text"].replace("你好世界", "李志聪好", 2)
    for w in r["words"][:2]:
        w[2] = "李志聪好今天"
    r["segments"][0]["text"] = r["chunks"][0]["text"]
    store.save_result(j["id"], r)
    items = [{"term": "别的"}]
    store.glossary_add(items, "李治聪", heard=["李字充"])
    store.glossary_add(items, "李治聪", note="同事", keep=["李智匆", "李字充"])
    assert items[1] == {"term": "李治聪", "heard": [], "note": "同事", "keep": ["李智匆", "李字充"]} or items[1] == {"term": "李治聪", "note": "同事", "keep": ["李智匆", "李字充"]}
    store.save_glossary(items)
    assert store.load_glossary()[0][1]["keep"] == ["李智匆", "李字充"]
    look = W.respell_all(preview=True)
    assert (look["recordings"], look["changes"], look["done"]) == (1, {"李志聪→李治聪": 2}, False) and "李志聪" in store.load_result(j)["chunks"][0]["text"]
    W.respell_all()
    r = store.load_result(j)
    assert all("李志聪" not in json.dumps(r[k], ensure_ascii=False) for k in ("chunks", "words", "segments")) and r["words"][0][2] == "李治聪好今天"
    assert "李志聪" in (store.RESULTS / f"{j['id']}.before.json").read_text() and store.get_job("会")["meta"]["dav_pending"]
    assert W.respell_all()["recordings"] == 0


C = like(B, 0.6, 7)  # 丙


@pytest.fixture
def swallowed(service, monkeypatch):
    """甲、乙、丙都认识；丙说得少，从头分的时候没给丙单独一个号，话都算在乙头上。"""
    service("乙丙以前的", (B, 12), (C, 12))
    P.set_name("P2", "乙")
    P.set_name("P3", "丙")
    fit = D.fit

    def without_c(us, E, **kw):
        path, V = fit(us, E, **kw)
        b, c = int((V @ B).argmax()), int((V @ C).argmax())
        if b == c:
            return path, V
        rest = [i for i in range(len(V)) if i != c]
        return np.searchsorted(rest, np.where(path == c, b, path)), V[rest]

    monkeypatch.setattr(D, "fit", without_c)
    return service


def flat(r):
    return {k: json.loads(json.dumps(r[k])) for k in ("words", "segments", "speakers", "voiceprints")}


def who(r):
    return [s["speaker"] for s in r["segments"]]


def test_someone_on_the_list_is_found_inside_another_voice(swallowed):
    turns = (B, 14), (C, 6), (A, 8), (C, 2), (B, 6)
    r = swallowed("没说有谁", *turns)
    assert who(r) == ["S1", "S2", "S1"] and "found" not in r  # 丙混在乙里
    r = swallowed("会", *turns, people=["甲", "乙", "丙"])
    assert who(r) == ["S1", "S3", "S2", "S3", "S1"] and "sought" in r and r["sought"] == []
    x = r["found"][0]
    assert (x["id"], x["name"], x["seconds"], len(r["found"])) == ("S3", "丙", pytest.approx(14.4), 1) and x["alike"] > 0.95
    assert R.roll(r)["heard"] == {"S1": "乙", "S2": "甲", "S3": "丙"} and "".join(s["text"] for s in r["segments"]) == r["chunks"][0]["text"]
    assert float(np.dot(r["voiceprints"]["S3"], C)) > 0.95  # 存的是在这场里的声音


def test_someone_who_did_not_speak_is_not_made_up(swallowed):
    r = swallowed("会", (B, 14), (A, 8), (B, 6), people=["甲", "乙", "丙", "丁"], count=4)
    assert who(r) == ["S1", "S2", "S1"] and r["sought"] == ["丙"] and "found" not in r
    x = R.roll(r)
    assert (x["not_heard"], x["sought"], x["no_voice_yet"]) == (["丙", "丁"], ["丙"], ["丁"])
    assert R.tell(x, str).endswith("没对上声音的名字：丙（拿声纹找过，没听到）、丁（人表里还没有这个声音）")


def test_a_few_words_are_not_enough(swallowed):
    r = swallowed("会", (B, 14), (C, 3), (B, 6), people=["乙", "丙"])  # 只说了 5 秒
    assert who(r) == ["S1"] and r["sought"] == ["丙"]


def test_the_list_can_come_later_and_be_taken_back(swallowed):
    pytest.importorskip("pypinyin")
    from nekotoba.spelling import Speller, respell

    turns = (B, 14), (C, 6), (A, 8), (NAV, 5), (C, 2), (B, 6)
    whole, job = flat(swallowed("会", *turns)), store.get_job("会")
    x = W.attend(job, {"people": ["甲", "乙", "丙"], "count": 3})
    r = store.load_result(job)
    assert x["heard"] == {"S1": "乙", "S2": "甲", "S4": "丙"} and who(r) == ["S1", "S4", "S2", "S0", "S4", "S1"]
    first = swallowed("一开始就说", *turns, people=["甲", "乙", "丙"], count=3)
    assert all(first[k] == r[k] for k in ("words", "segments", "speakers")) and set(first["voiceprints"]) == set(r["voiceprints"])
    assert all(np.allclose(v, r["voiceprints"][s], atol=1e-3) for s, v in first["voiceprints"].items())  # 存盘省了一半空间，末位会差一点
    W.attend(job, {"people": ["甲", "乙", "丙"]})  # 再说一遍，不会越分越碎
    assert flat(store.load_result(job)) == flat(r)
    for w in r["words"][15:18] + r["words"][30:32]:  # 中间照词表改过字，词的个数变了，也退得回去
        w[2] = "八OS好世界今天"
    r["chunks"][0]["text"] = "".join(w[2] + "。" for w in r["words"])
    r["words"] = [y for i, w in enumerate(r["words"]) for y in ([w[:2] + ["八O", w[3]], w[:2] + ["S好世界今天", w[3]]] if i in (15, 16, 17, 30, 31) else [w])]
    for x in r["found"] + r["aside"]:
        x["words"] = [[a + sum(i < a for i in (15, 16, 17, 30, 31)), b + sum(i <= b for i in (15, 16, 17, 30, 31)), *was] for a, b, *was in x["words"]]
    before = [w[3] for w in r["words"]]
    respell(r, Speller([dict(term="BobOS", heard=["八OS"])]))
    assert len(r["words"]) == len(before) - 5 == len(whole["words"])
    r["given"] = {}
    R.arrange(r)
    assert [w[3] for w in r["words"]] == [w[3] for w in whole["words"]] and not {"found", "aside", "sought"} & set(r)
    W.attend(job, {"people": ["甲", "乙"], "count": 3})  # 丙其实没来
    r = store.load_result(job)
    assert flat(r) == whole and r.get("sought", []) == []


def test_a_number_is_not_handed_to_someone_else(swallowed):
    """人表是照"哪条录音的几号"记的：换了名单，新找到的人用回旧号，就会被当成前一个人。"""
    swallowed("丁以前的", (like(C, 0.7, 8), 12))
    P.set_name("P4", "丁")
    r, job = swallowed("会", (B, 14), (C, 6), (B, 6), people=["乙", "丙"]), store.get_job("会")
    assert [(x["name"], x["id"]) for x in r["found"]] == [("丙", "S2")] and P.labels_for("会")["S2"] == "丙"
    W.attend(job, {"people": ["乙", "丁"]})
    assert [(x["name"], x["id"]) for x in store.load_result(job)["found"]] == [("丁", "S3")] and "S2" not in P.labels_for("会")
    W.attend(job, {"people": ["乙", "丁"]})
    assert store.load_result(job)["found"][0]["id"] == "S3"


def test_transcripts_made_before_this_are_left_alone(swallowed):
    r, job = swallowed("会", (B, 14), (C, 6), (B, 6)), store.get_job("会")
    (store.RESULTS / f"{job['id']}.pieces.npz").unlink()
    x = W.attend(job, {"people": ["乙", "丙"]})
    assert flat(store.load_result(job)) == flat(r) and x["sought"] == [] and R.tell(x, str).endswith("没对上声音的名字：丙（还没找过）")


def test_a_redo_keeps_whoever_was_found(swallowed):
    swallowed("会", (B, 14), (C, 6), (B, 6), people=["乙", "丙"])
    r = swallowed("会", (B, 14), (C, 6), (B, 6), **store.get_job("会")["meta"])
    assert who(r) == ["S1", "S2", "S1"] and P.labels_for("会") == {"S1": "乙", "S2": "丙"}


def test_a_redo_that_hears_nothing_still_finishes(swallowed):
    swallowed("会", (B, 14))
    r = swallowed("会", (None, 14), people=["乙", "丙"])
    assert r["segments"] == [] and list(r["voiceprints"]) == ["S1"] and "sought" not in r


def test_pieces_are_kept_as_they_were(service):
    us, E = [dict(t0=0.1, t1=1.25, pun="。"), dict(t0=1.3, t1=2.0, pun="")], np.stack([A, B])
    store.save_pieces("x", us, E)
    v, F = store.load_pieces("x")
    assert v == us and np.allclose(E, F, atol=1e-3) and store.load_pieces("没有") is None
    store.save_pieces("空", [], np.zeros((0, 384)))
    assert store.load_pieces("空")[0] == []
