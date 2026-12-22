"""这场有谁、几个人：用户说了算，这里只管把每句话对到人。

名单里有、却没听出来的，拿人表里的声纹在这场里再找一遍（find）：说得少的人常被并进说得多的人里。
找过也没有的就写"没听到"，不硬安：把别人的话算到没来的人头上，比没认出来更糟。

用户给人数和名单（可以只给一样）。多出来的号不算人：和留下的某个人很像，多半是一个人被拆成了两个，并给他；
不然标成 S0（其他声音：车载导航、外放的视频、路过的人、电话那头），字都留着，另附时间和一句原话，拿不准的好去问。
2026-12-22 看过 21 个说话很少的号：导航、视频、杂音占一多半，也有真人只说了十几秒，所以不悄悄扔，也不硬塞给最像的人。

都在转好的结果上做，不用显卡：人数后来才知道、说错了，重新排一遍就行，放到一边的号会先恢复。
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np

from . import people as P
from .diarize import _who_was, seek, segments, tokenize

OTHER = "S0"
OTHER_NAME = "其他声音"
SAME = 0.65  # 多出来的号和留下的某人像到这个程度，就是同一个人；同一条录音里两个不同的人，95% 不到 0.61


def given(people=None, count=None) -> dict:
    """他说的名单和人数，理成 {"people": [...], "count": n}；没说的不写。people 可以是一串名字，用顿号、逗号或空格隔开。"""
    if isinstance(people, str):
        people = re.split(r"[、,，;；\n]+" if re.search(r"[、,，;；\n]", people) else r"\s+", people)
    names = list(dict.fromkeys(n for n in (str(x).strip() for x in people or []) if n))
    n = int(count) if str(count or "").strip() else 0
    if n < 0 or (n and n < len(names)):
        raise ValueError(f"说了有 {n} 个人，名单里却有 {len(names)} 个")
    return {**({"people": names} if names else {}), **({"count": n} if n else {})}


def known(r: dict) -> set[str]:
    """哪些号的声音是人表里有名字的人；他说了在场的，放宽一点。排人的时候先留。"""
    want = (r.get("given") or {}).get("people", [])
    try:
        return set(P.match(r["voiceprints"], [p for p in P.voices() if p["name"]], want))
    except Exception as e:  # 人表一时读不到：只按说话多少排
        print(f"排人的时候没读到人表：{e}", flush=True)
        return set()


def missing(voice: dict[str, list[float]], names: list[str]) -> dict[str, np.ndarray]:
    """他说了在场、这几个声音里却没有的人：名字 → 人表里的声纹（一行一份）。人表里还没有声音的，没法找，不在内。"""
    try:
        have = [p for p in P.voices() if p["name"] in names]
    except Exception as e:
        print(f"找人的时候没读到人表：{e}", flush=True)
        return {}
    here = {p["name"] for p, _ in P.match(voice, have, names).values()}
    return {n: np.stack([p["vec"] for p in have if p["name"] == n]) for n in names if n not in here and any(p["name"] == n for p in have)}


def find(r: dict, pieces: tuple[list[dict], np.ndarray] | None) -> None:
    """名单里有、却没听出来的人，拿人表里的声纹在这场里再找一遍（就地改）。找到的另给一个号，原先在谁名下记在 found 里，
    名单改了就原样退回去；找过、没听到的记在 sought 里。pieces：每小段的起止和声纹；旧录音没存，就不找。"""
    words, voice, was = r["words"], r["voiceprints"], r.pop("found", [])
    r.pop("sought", None)
    for x in was:
        del voice[x["id"]]
        for a, b, s in x["words"]:
            for w in words[a: b + 1]:
                w[3] = s
    lost = missing(voice, (r.get("given") or {}).get("people", []))
    ids, got = list(voice), {}
    us, E = pieces or ([], None)
    if lost and ids and us:
        path, got = seek(us, E, _who_was(us, words, ids), np.asarray(list(voice.values()), dtype=np.float64), lost)
        at = np.array([u["t0"] for u in us])
        of = path[np.maximum(np.searchsorted(at, [(w[0] + w[1]) / 2 for w in words], side="right") - 1, 0)]  # 每个词落在哪一小段
        used = {x["name"]: x["id"] for x in was}  # 同一个人还用上回的号；换了人就不许用回去，人表是照号记的
        nxt = 1 + max(int(s[1:]) for s in [*ids, *used.values()])
        for name, x in got.items():
            runs: list[list] = []
            for i in np.where(of == x["i"])[0].tolist():
                if runs and runs[-1][1] == i - 1 and runs[-1][2] == words[i][3]:
                    runs[-1][1] = i
                else:
                    runs.append([i, i, words[i][3]])
            x.update(id=used.get(name) or f"S{nxt}", words=runs)
            nxt += name not in used
            voice[x["id"]] = [round(float(v), 4) for v in x["voice"]]
        for x in got.values():
            for a, b, _ in x["words"]:
                for w in words[a: b + 1]:
                    w[3] = x["id"]
        r["sought"] = [n for n in lost if n not in got]
    if got:
        r["found"] = [dict(id=x["id"], name=n, seconds=round(x["seconds"], 1), alike=round(x["alike"], 2), words=x["words"]) for n, x in got.items()]
    if was or got:
        _rebuild(r)


def arrange(r: dict, pieces: tuple[list[dict], np.ndarray] | None = None) -> None:
    """照他说的名单和人数（r 的 given）排一遍，就地改。先把上回改的都退回去，再找名单里没听出来的，最后按人数收。"""
    count = (r.get("given") or {}).get("count")
    seat(r, None)
    find(r, pieces)
    if count:
        seat(r, count, known(r))


def _seconds(words: list[list]) -> dict[str, float]:
    out: dict[str, float] = {}
    for a, b, _, s in words:
        out[s] = out.get(s, 0.0) + max(0.0, b - a)
    return out


def _runs(words: list[list], who: str) -> list[list[int]]:
    """这个号的词是第几个到第几个。不按时间记：词的时间会重叠，改回来就对不准了。"""
    out: list[list[int]] = []
    for i, w in enumerate(words):
        if w[3] == who:
            if out and out[-1][1] == i - 1:
                out[-1][1] = i
            else:
                out.append([i, i])
    return out


def quote(r: dict, who: str, n: int = 60) -> dict:
    """这个人说得最长的一句：什么时候、说的什么。给用户认人用。"""
    segs = [s for s in r["segments"] if s["speaker"] == who]
    s = max(segs, key=lambda s: len(s["text"]), default=None)
    return dict(at=s["start"], text=s["text"][:n]) if s else dict(at=0.0, text="")


def seat(r: dict, count: int | None, first: Iterable[str] = ()) -> None:
    """照人数排一遍（就地改）。first：已经对上名字的号，先留；其余留说得多的。没给人数就都留。"""
    words, voice, was = r["words"], r["voiceprints"], r.pop("aside", [])
    for x in was:  # 上回放到一边的，先恢复
        voice[x["id"]] = x["voice"]
        for a, b in x["words"]:
            for w in words[a: b + 1]:
                w[3] = x["id"]
    secs = _seconds(words)
    first = set(first)
    here = sorted((s for s in voice if secs.get(s)), key=lambda s: (s not in first, -secs[s]))
    keep, extra = (here[:count], here[count:]) if count else (here, [])
    if not was and not extra:
        return
    if was:
        _rebuild(r)  # 原话要按恢复以后的样子取
    aside, to = [], {}
    for s in extra:
        sim = {k: float(np.dot(voice[s], voice[k]) / max(np.linalg.norm(voice[s]) * np.linalg.norm(voice[k]), 1e-9)) for k in keep}
        best = max(sim, key=sim.get)
        to[s] = best if sim[best] >= SAME else OTHER
        aside.append(dict(id=s, into=to[s], seconds=round(secs[s], 1), **quote(r, s), words=_runs(words, s), voice=voice[s]))
    for w in words:
        w[3] = to.get(w[3], w[3])
    for s in extra:
        del voice[s]
    if aside:
        r["aside"] = aside
    _rebuild(r)


def _rebuild(r: dict) -> None:
    """逐词的归属改了：每个人的话、各说了多久，照着重排。"""
    _, text, starts = tokenize(r["chunks"], [w[:3] for w in r["words"]])
    r["segments"] = segments(text, r["words"], starts)
    secs = _seconds(r["words"])
    r["speakers"] = [dict(id=s, seconds=round(secs[s], 1)) for s in sorted(secs, key=lambda s: -secs[s]) if s != OTHER]
    r.pop("other_seconds", None)
    if OTHER in secs:
        r["other_seconds"] = round(secs[OTHER], 1)


def roll(r: dict) -> dict:
    """点名：他说几个人、都有谁；认出了谁；要问谁（附时间和一句原话，像谁就写像谁）；谁的名字没对上；哪些声音没算人。"""
    told, table = r.get("given") or {}, P._load()
    mine = {m["speaker"]: p for p in table for m in p.get("members", []) if m["recording"] == r["name"]}
    names = {s["id"]: mine[s["id"]].get("name") for s in r["speakers"] if s["id"] in mine}
    heard = {s: n for s, n in names.items() if n}
    left = [n for n in told.get("people", []) if n not in heard.values()]
    unknown = [s for s in r["speakers"] if s["id"] not in heard and (s["id"] in mine or s["seconds"] >= P.MIN_SECONDS)]
    like = P.match({s["id"]: r["voiceprints"][s["id"]] for s in unknown if s["id"] in r["voiceprints"]},
                   [p for p in P.voices() if p["name"] in left], left) if left and unknown else {}
    ask = [dict(speaker=s["id"], person=mine[s["id"]]["id"] if s["id"] in mine else None, seconds=s["seconds"], **quote(r, s["id"]),
                **({"maybe": like[s["id"]][0]["name"]} if s["id"] in like else {})) for s in unknown]
    if len(ask) == 1 and len(left) == 1 and "maybe" not in ask[0]:  # 就剩一个声音、一个名字：排除出来的，不是声音像
        ask[0].update(maybe=left[0], by="only one left")
    others = [{k: x[k] for k in ("seconds", "at", "text")} for x in r.get("aside", []) if x["into"] == OTHER]
    return dict(count=told.get("count"), told=told.get("people", []), voices=len(r["speakers"]), heard=heard, ask=ask, not_heard=left,
                sought=[n for n in left if n in r.get("sought", [])],  # 有声纹，在这场里找过，没有
                no_voice_yet=[n for n in left if not any(p.get("name") == n and p.get("members") for p in table)], others=others)


def tell(x: dict, clock) -> str:
    """点名的结果写成几行字，放在文字稿开头。clock：把秒数写成 mm:ss。"""
    said = lambda q: f"{clock(q['at'])}“{q['text']}”"  # noqa: E731
    out = ["这场" + (f"他说有 {x['count']} 个人" if x["count"] else "没说几个人") + (f"（{'、'.join(x['told'])}）" if x["told"] else "") + f"，听出 {x['voices']} 个人的声音"]
    if x["heard"]:
        out.append("认出：" + "、".join(f"{s}={n}" for s, n in x["heard"].items()))
    for q in x["ask"]:
        out.append(f"要问：{q['speaker']}" + (f"（{q['person']}）" if q["person"] else "") + f"说了 {clock(q['seconds'])}，{said(q)}"
                   + ("" if not q.get("maybe") else f"，名单里只剩{q['maybe']}没对上，要他点头" if q.get("by") else f"，声音像{q['maybe']}，要他点头"))
    if x["not_heard"]:
        why = {**{n: "还没找过" for n in x["not_heard"]}, **{n: "拿声纹找过，没听到" for n in x["sought"]}, **{n: "人表里还没有这个声音" for n in x["no_voice_yet"]},
               **{q["maybe"]: "等他点头" for q in x["ask"] if q.get("maybe")}}
        out.append("没对上声音的名字：" + "、".join(f"{n}（{why[n]}）" for n in x["not_heard"]))
    for q in x["others"]:
        out.append(f"没算人的声音：{q['seconds']:.0f} 秒，{said(q)}")
    return "\n".join(out)
