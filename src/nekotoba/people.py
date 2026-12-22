"""跨录音认人。

每条文字稿里存着每个说话人的平均声纹（两个模型拼起来的 384 维）。把所有录音里说够 8 秒的
说话人放在一起：和某个人的平均声纹相似度 ≥ 0.76、且这个人在同一条录音里还没出现过，就算同一个人；
否则另起一个人。实验里录音主人两两 0.79–0.90，不同人之间最高 0.73–0.74，门槛放在中间。

人表存在 WebDAV 的 people/people.yaml（本地 /data/people.json 是缓存）：
  - id: P3
    name: 某某            # 只有用户亲口确认的才写；agent 不许猜
    members: [{recording: <名字>, speaker: S2, seconds: 312.5, sim: 0.88}, ...]
重建时按成员重合把旧的 id 和名字接过去，所以填过的名字不会丢。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from . import store

THRESHOLD = 0.76
LIKELY = 0.65  # 他说了这个人在场：像到这个程度就算"像是他"，记成要问的，不当真
MIN_SECONDS = 8.0
LOCAL = Path(store.DATA) / "people.json"


def _l2(x):
    return x / max(float(np.linalg.norm(x)), 1e-9)


def cluster(entries: list[dict], threshold: float = THRESHOLD) -> list[dict]:
    """entries: [{recording, speaker, seconds, vec}] → [{members:[...], centroid}]，按总时长从多到少。"""
    people: list[dict] = []
    for e in sorted(entries, key=lambda x: -x["seconds"]):
        v = _l2(np.asarray(e["vec"], dtype=np.float32))
        best, best_s = None, -1.0
        for p in people:
            if e["recording"] in p["recs"]:
                continue  # 同一条录音里的两个号不会是同一个人
            s = float(p["centroid"] @ v)
            if s > best_s:
                best, best_s = p, s
        m = {k: e[k] for k in ("recording", "speaker", "seconds")}
        if best is not None and best_s >= threshold:
            m["sim"] = round(best_s, 3)
            best["members"].append(m)
            best["recs"].add(e["recording"])
            best["sum"] += v * e["seconds"]
            best["centroid"] = _l2(best["sum"])
        else:
            m["sim"] = 1.0
            people.append(dict(members=[m], recs={e["recording"]}, sum=v * e["seconds"], centroid=v))
    for p in people:
        p.pop("recs")
        p.pop("sum")
        p["seconds"] = round(sum(m["seconds"] for m in p["members"]), 1)
    people.sort(key=lambda p: (-len(p["members"]), -p["seconds"]))
    return people


def entries_from(results: list[dict], least: float = MIN_SECONDS) -> list[dict]:
    out = []
    for r in results:
        secs = {s["id"]: s["seconds"] for s in r.get("speakers", [])}
        for spk, vec in (r.get("voiceprints") or {}).items():
            if secs.get(spk, 0) >= max(least, 0.01) and np.linalg.norm(vec) > 0.5:
                out.append(dict(recording=r["name"], speaker=spk, seconds=secs[spk], vec=vec))
    return out


def assign_ids(new: list[dict], old: list[dict]) -> list[dict]:
    """按成员（录音, 号）重合把旧 id、名字接过来；其余的给新 id。"""
    key = lambda m: (m["recording"], m["speaker"])  # noqa: E731
    used, nxt = set(), 1 + max([int(p["id"][1:]) for p in old if p.get("id", "P0")[1:].isdigit()] + [0])
    for p in new:
        mine = {key(m) for m in p["members"]}
        best, ov = None, 0
        for o in old:
            k = len(mine & {key(m) for m in o.get("members", [])})
            if k > ov and o["id"] not in used:
                best, ov = o, k
        if best:
            p["id"], p["name"] = best["id"], best.get("name")
            used.add(best["id"])
        else:
            p["id"], p["name"] = f"P{nxt}", None
            nxt += 1
    return new


def _load() -> list[dict]:
    d = store.dav()
    if d is not None:
        try:
            if d.stat("people/people.yaml") is not None:
                return yaml.safe_load(d.get("people/people.yaml").decode()) or []
        except Exception:
            pass
    return json.loads(LOCAL.read_text(encoding="utf-8")) if LOCAL.exists() else []


def _save(people: list[dict]) -> str:
    clean = [{k: p[k] for k in ("id", "name", "seconds", "members") if k in p} for p in people]
    LOCAL.parent.mkdir(parents=True, exist_ok=True)
    LOCAL.write_text(json.dumps(clean, ensure_ascii=False), encoding="utf-8")
    d = store.dav()
    if d is None:
        return "只存在本地（没配 WebDAV）"
    d.makedirs("people")
    d.put("people/people.yaml", yaml.safe_dump(clean, allow_unicode=True, sort_keys=False).encode(), "application/yaml")
    return "已写进 WebDAV"


def _results() -> list[dict]:
    out = []
    for j in store.list_jobs(100000):
        r = store.load_result(j) if j["status"] == "done" else None
        if r and r["name"] not in {x["name"] for x in out}:
            out.append(r)
    return out


def _voiced():
    """每条录音只留认人要用的几样，一条一条给：全部文字稿一起放在内存里要一个多 GB，那台机器只有 8 GB。"""
    seen = set()
    for j in store.list_jobs(100000):
        r = store.load_result(j) if j["status"] == "done" and j["name"] not in seen else None
        if r:
            seen.add(j["name"])
            yield {k: r.get(k) for k in ("name", "speakers", "voiceprints")}


def match(voiceprints: dict[str, list[float]], people: list[dict], want=()) -> dict[str, tuple[dict, float]]:
    """一条录音里的几个声音各是谁：号 → (人, 多像)。people 是 voices() 给的；一个人只对一个号，先对最像的。
    平常要像到 0.76；want 里的（他说了在场的）0.65 就先对上，由用的人决定要不要问。"""
    pairs = sorted(((float(_l2(np.asarray(v, dtype=np.float32)) @ p["vec"]), s, k) for s, v in voiceprints.items() for k, p in enumerate(people)), reverse=True)
    out: dict[str, tuple[dict, float]] = {}
    used = set()
    for sim, s, k in pairs:
        who = people[k]["name"] or people[k]["id"]
        if s not in out and who not in used and sim >= (LIKELY if people[k]["name"] in want else THRESHOLD):
            out[s] = (people[k], round(sim, 3))
            used.add(who)
    return out


def place(result: dict) -> bool:
    """一条录音转好了：每个声音记到人表里对得上的人名下，对不上的另起一个，还没名字。别的录音、已经记过的号都不动。
    说不够 8 秒又对不上的不记；用户说了这场几个人的，留下的都是人，几秒也记，好填名字。
    这次不算人的号（人数改了）从表里去掉。返回表变了没有。"""
    rec, voice, table = result["name"], result.get("voiceprints") or {}, _load()
    least = 0 if (result.get("given") or {}).get("count") else MIN_SECONDS
    was = json.dumps(table, sort_keys=True)
    for p in table:
        p["members"] = [m for m in p.get("members", []) if m["recording"] != rec or m["speaker"] in voice]
    here = {m["speaker"]: p["id"] for p in table for m in p["members"] if m["recording"] == rec}
    new = {e["speaker"]: e for e in entries_from([result], 0) if e["speaker"] not in here}
    if new:
        found = match({s: e["vec"] for s, e in new.items()}, [p for p in voices() if p["id"] not in here.values()])
        by_id = {p["id"]: p for p in table}
        for s, e in new.items():
            p, sim = found.get(s, (None, 1.0))
            p = by_id.get(p["id"]) if p else None
            if p is None and e["seconds"] < least:
                continue
            if p is None:
                p = dict(id=f"P{1 + max([int(q['id'][1:]) for q in table if q['id'][1:].isdigit()] + [0])}", name=None, members=[])
                table.append(p)
            p["members"].append(dict(recording=rec, speaker=s, seconds=e["seconds"], sim=sim))
    table = [p for p in table if p["members"] or p.get("name")]
    if json.dumps(table, sort_keys=True) == was:
        return False
    for p in table:
        p["seconds"] = round(sum(m["seconds"] for m in p["members"]), 1)
    _save(table)
    return True


def rebuild() -> dict:
    old = _load()
    people = assign_ids(cluster(entries_from(_voiced())), old)
    by_id = {p["id"]: p for p in people}
    for p in old:  # 说不够 8 秒、当时就对上了的，照旧
        q = by_id.get(p["id"])
        for m in p.get("members", []) if q else []:
            if m["seconds"] < MIN_SECONDS and m["recording"] not in {x["recording"] for x in q["members"]}:
                q["members"].append(m)
    saved = _save(people)
    return dict(saved=saved, people=len(people), recurring=sum(len(p["members"]) > 1 for p in people))


def voices() -> list[dict]:
    """每个人的平均声纹：[{id, name, vec}]，开会认人用。算一次要读所有文字稿，所以存一份；人表变了、哪条录音重转过，就重算。"""
    people = [p for p in _load() if p.get("members")]
    ver = {j["name"]: j["id"] for j in reversed(store.list_jobs(100000)) if j["status"] == "done"}
    want = hashlib.sha256(json.dumps([[p["id"], [[m["recording"], m["speaker"], ver.get(m["recording"])] for m in p["members"]]] for p in people]).encode()).hexdigest()
    cache = Path(store.DATA) / "people_voices.json"
    vec: dict[str, list[float]] = {}
    if cache.exists():
        c = json.loads(cache.read_text(encoding="utf-8"))
        vec = c["vec"] if c.get("of") == want else {}
    if not vec:
        by = {(e["recording"], e["speaker"]): e for e in entries_from(_voiced())}
        for p in people:
            es = [by[k] for k in ((m["recording"], m["speaker"]) for m in p["members"]) if k in by]
            if es:  # 一条录音最多按 5 分钟算，免得一条很长的把别的都盖住
                vec[p["id"]] = [round(float(x), 5) for x in _l2(sum(_l2(np.asarray(e["vec"])) * min(e["seconds"], 300) for e in es))]
        cache.write_text(json.dumps(dict(of=want, vec=vec)), encoding="utf-8")
    return [dict(id=p["id"], name=p.get("name"), vec=np.asarray(vec[p["id"]], dtype=np.float32)) for p in people if p["id"] in vec]


def learn(recording: str, names: dict[str, str]) -> dict[str, str]:
    """开会时他说过哪个声音是谁（S 号 → 名字），会后整场转完，记进人表。已经有名字的不改，只报出来。"""
    rebuild()
    people, out = _load(), {}
    for p in people:
        for m in p.get("members", []):
            n = names.get(m["speaker"]) if m["recording"] == recording else None
            if n and not p.get("name"):
                p["name"], out[p["id"]] = n, n
            elif n and p["name"] != n:
                out[p["id"]] = f"人表里是 {p['name']}，这场会里说是 {n}，没有改"
    if out:
        _save(people)
    return out


def set_name(pid: str, name: str) -> dict:
    people = _load()
    for p in people:
        if p["id"] == pid:
            p["name"] = name
            return dict(saved=_save(people), person=pid, name=name)
    return dict(error=f"没有 {pid}")


def labels_for(recording: str) -> dict[str, str]:
    """某条录音里 S1、S2… 对应的人：有名字写名字，没名字写 P 号。"""
    out = {}
    for p in _load():
        for m in p.get("members", []):
            if m["recording"] == recording:
                out[m["speaker"]] = p.get("name") or p["id"]
    return out


def samples(result: dict, speaker: str, n: int = 3, min_len: int = 12) -> list[str]:
    """一个人在一条录音里说得最长的几句，给用户认人用。"""
    segs = sorted((s for s in result["segments"] if s["speaker"] == speaker and len(s["text"]) >= min_len),
                  key=lambda s: -len(s["text"]))
    return [s["text"][:80] for s in segs[:n]]


def summary() -> dict:
    people = _load()
    res = {r["name"]: r for r in _results()}
    out = []
    for p in people:
        lines = []
        for m in p.get("members", [])[:3]:
            if m["recording"] in res:
                lines += [f"{m['recording'][:16]} {m['speaker']}：{t}" for t in samples(res[m["recording"]], m["speaker"], 1)]
        out.append(dict(id=p["id"], name=p.get("name"), recordings=len(p.get("members", [])),
                        seconds=p.get("seconds"), samples=lines))
    return dict(people=out, unnamed_recurring=[p["id"] for p in people if not p.get("name") and len(p.get("members", [])) > 1])
