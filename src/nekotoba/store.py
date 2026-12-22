"""任务库（SQLite）、本地结果、WebDAV 上的原始录音 / 文字稿 / 词表。

WebDAV 的 <root>/ 下（和 voicememo 共用）：
  raw/年/月/<名字>.<扩展名>          原始录音，只增不改
  transcripts/年/月/<名字>.json      本地文字稿；用新词表重转会覆盖
  glossary.yaml                     词表
本地 /data 只是缓存和任务记录，丢了能从 WebDAV 重建。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sqlite3
import threading
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from . import settings as S

DATA = Path(S.DATA)
AUDIO = DATA / "audio"
RESULTS = DATA / "results"
_lock = threading.Lock()
_NAME_DATE = re.compile(r"^(\d{4})-(\d{2})-\d{2}_")
_BAD = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def _db() -> sqlite3.Connection:
    DATA.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DATA / "jobs.sqlite", timeout=30)
    c.row_factory = sqlite3.Row
    c.execute(
        """create table if not exists jobs(
        id text primary key, name text, status text, created text, started text, finished text,
        audio text, result text, error text, progress text, meta text)"""
    )
    return c


def now() -> str:
    return dt.datetime.now(ZoneInfo(S.TIMEZONE)).isoformat(timespec="seconds")


def make_name(title: str, data: bytes, recorded_at: str | None) -> str:
    """和 voicememo 的 raw 命名一致：年-月-日_时分_标题_短ID。短 ID 没给就取音频 sha256 的前 8 位。"""
    t = dt.datetime.fromisoformat(recorded_at) if recorded_at else dt.datetime.now(ZoneInfo(S.TIMEZONE))
    if t.tzinfo is None:
        t = t.replace(tzinfo=ZoneInfo(S.TIMEZONE))
    t = t.astimezone(ZoneInfo(S.TIMEZONE))
    title = re.sub(r"\s+", " ", _BAD.sub(" ", title)).strip().strip(".")[:40] or "录音"
    return f"{t:%Y-%m-%d_%H%M}_{title}_{hashlib.sha256(data).hexdigest()[:8]}"


def safe_name(name: str) -> str:
    n = _BAD.sub(" ", name).strip().strip(".")
    if not n:
        raise ValueError("名字是空的")
    return n


def add_job(name: str, ext: str, data: bytes, meta: dict) -> dict:
    jid = uuid.uuid4().hex[:10]
    AUDIO.mkdir(parents=True, exist_ok=True)
    path = AUDIO / f"{jid}{ext}"
    path.write_bytes(data)
    with _lock, _db() as c:
        c.execute(
            "insert into jobs(id,name,status,created,audio,meta,progress) values(?,?,?,?,?,?,?)",
            (jid, name, "queued", now(), str(path), json.dumps(meta, ensure_ascii=False), ""),
        )
    return get_job(jid)


def get_job(jid: str) -> dict | None:
    """按任务号或录音名找。按录音名找时先给转好的那版：正在重转、重转没成的，不挡着看原来的。"""
    with _db() as c:
        r = c.execute("select * from jobs where id=? or name=? order by id=? desc, status='done' desc, created desc limit 1", (jid, jid, jid)).fetchone()
    return _row(r) if r else None


def list_jobs(limit: int = 50) -> list[dict]:
    with _db() as c:
        return [_row(r) for r in c.execute("select * from jobs order by created desc limit ?", (limit,))]


def counts() -> dict:
    with _db() as c:
        return {r[0]: r[1] for r in c.execute("select status, count(*) from jobs group by status")}


def _row(r) -> dict:
    d = dict(r)
    d["meta"] = json.loads(d["meta"] or "{}")
    return d


def update(jid: str, **kw) -> None:
    keys = ", ".join(f"{k}=?" for k in kw)
    with _lock, _db() as c:
        c.execute(f"update jobs set {keys} where id=?", (*kw.values(), jid))


def claim_next() -> dict | None:
    with _lock, _db() as c:
        r = c.execute("select id from jobs where status='queued' order by created limit 1").fetchone()
        if not r:
            return None
        c.execute("update jobs set status='running', started=? where id=?", (now(), r[0]))
    return get_job(r[0])


def requeue_running() -> None:
    """服务重启时，上次跑到一半的任务重新排队。"""
    with _lock, _db() as c:
        c.execute("update jobs set status='queued', started=null where status='running'")


def save_result(jid: str, result: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / f"{jid}.json"
    p.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return p


def load_result(job: dict) -> dict | None:
    if not job or not job.get("result") or not os.path.exists(job["result"]):
        return None
    return json.loads(Path(job["result"]).read_text(encoding="utf-8"))


def save_pieces(jid: str, us: list[dict], E) -> None:
    """每小段的起止和声纹，只留在服务本地：转完才知道有谁在场时，不用重转也能在这场里找人（roster.find）。一小时约 2 MB。"""
    import numpy as np

    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez(RESULTS / f"{jid}.pieces.npz", t=np.array([(u["t0"], u["t1"]) for u in us]).reshape(-1, 2), pun=np.array([u["pun"] for u in us], dtype=str), E=np.asarray(E, dtype=np.float16))


def load_pieces(jid: str):
    """→ (小段, 声纹)；2026-12-23 以前转的没有存，给 None。"""
    import numpy as np

    p = RESULTS / f"{jid}.pieces.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return [dict(t0=a, t1=b, pun=c) for (a, b), c in zip(z["t"].tolist(), z["pun"].tolist())], z["E"].astype(np.float64)


# ---- WebDAV ----

def dav():
    if not (S.DAV_URL and S.DAV_USER and S.DAV_PASSWORD):
        return None
    os.environ.setdefault("VOICEMEMO_HOME", str(DATA / "voicememo-home"))
    from voicememo.dav import Dav

    return Dav(S.DAV_URL, S.DAV_USER, S.DAV_PASSWORD, S.DAV_ROOT)


def _ym(name: str) -> str:
    m = _NAME_DATE.match(name)
    return f"{m[1]}/{m[2]}" if m else dt.datetime.now(ZoneInfo(S.TIMEZONE)).strftime("%Y/%m")


def push_raw(d, name: str, audio_path: str) -> str:
    """原始录音只增不改：同名已在就不动。"""
    rel = f"raw/{_ym(name)}/{name}{Path(audio_path).suffix}"
    if d.stat(rel) is None:
        d.makedirs(os.path.dirname(rel))
        d.put(rel, Path(audio_path).read_bytes())
    return rel


def push_transcript(d, name: str, result: dict) -> str:
    rel = f"transcripts/{_ym(name)}/{name}.json"
    d.makedirs(os.path.dirname(rel))
    d.put(rel, json.dumps(result, ensure_ascii=False, indent=1).encode(), "application/json")
    return rel


# ---- 词表 ----

GLOSSARY_LOCAL = DATA / "glossary.yaml"


def load_glossary() -> tuple[list[dict], str]:
    """先读 WebDAV 上的，读不到用本地缓存。返回 词条、来源。"""
    d = dav()
    if d is not None:
        try:
            if d.stat("glossary.yaml") is not None:
                raw = d.get("glossary.yaml")
                GLOSSARY_LOCAL.parent.mkdir(parents=True, exist_ok=True)
                GLOSSARY_LOCAL.write_bytes(raw)
                return _parse_glossary(raw), "dav"
            return [], "dav（还没有词表）"
        except Exception as e:  # WebDAV 一时连不上，不拦着转写
            src = f"本地缓存（WebDAV 读失败：{str(e)[:80]}）"
        else:
            src = "本地缓存"
    else:
        src = "本地（没配 WebDAV）"
    if GLOSSARY_LOCAL.exists():
        return _parse_glossary(GLOSSARY_LOCAL.read_bytes()), src
    return [], src


def _parse_glossary(raw: bytes) -> list[dict]:
    data = yaml.safe_load(raw.decode("utf-8")) or []
    out = []
    for x in data:
        if isinstance(x, str):
            x = {"term": x}
        if isinstance(x, dict) and str(x.get("term", "")).strip():
            out.append({k: [str(i) for i in v] if isinstance(v, list) else str(v) for k, v in x.items() if v is not None})
    return out


def save_glossary(items: list[dict]) -> str:
    raw = yaml.safe_dump(items, allow_unicode=True, sort_keys=False).encode()
    GLOSSARY_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    GLOSSARY_LOCAL.write_bytes(raw)
    d = dav()
    if d is None:
        return "只存在本地（没配 WebDAV）"
    d.makedirs("")
    d.put("glossary.yaml", raw, "application/yaml")
    return "已写进 WebDAV"


def glossary_add(items: list[dict], term: str, note: str | None = None, heard: list[str] | None = None, keep: list[str] | None = None) -> None:
    """加一个词，或给已有的词补说明（就地改）。heard：总被听成的写法；keep：听着一样、不许动的写法。同一个写法只能在一边，后说的算。"""
    x = next((x for x in items if x["term"] == term), None)
    if x is None:
        items.append(x := {"term": term})
    if note:
        x["note"] = note
    for k, other, v in (("heard", "keep", heard), ("keep", "heard", keep)):
        v = [s.strip() for s in v or [] if s.strip() and s.strip() != term]
        if v:
            x[k] = list(dict.fromkeys([*x.get(k, []), *v]))
            x[other] = [s for s in x.get(other, []) if s not in v]
    for k in ("heard", "keep"):
        if not x.get(k):
            x.pop(k, None)


def glossary_context(items: list[dict]) -> tuple[str, str]:
    """喂给 Qwen 的 context：词条用顿号连起来。返回 context 和它的短哈希（记进结果，方便对比加词前后）。"""
    ctx = "、".join(x["term"].strip() for x in items)
    return ctx, hashlib.sha256(ctx.encode()).hexdigest()[:8]
