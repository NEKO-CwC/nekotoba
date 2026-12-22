"""开会：一次一场。开始 → 收声音 → 每 5 秒出一次"谁说了什么" → 散会 → 整场交给转录音的那条线重算一遍。

会一开，旧录音就让路（gpu.py 的 meeting）。声音一到就写进硬盘，服务中途断了，重启后会把没开完的那场
当成一条录音转掉，不丢。
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import threading
import time
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

from . import people as P
from . import roster as R
from . import settings as S
from . import store
from .gpu import GPU
from .meeting import SR, Meeting
from .spelling import Speller

IDLE_END = 20 * 60  # 这么久没有声音进来，就当散会了


def _root() -> Path:
    return Path(store.DATA) / "live"


class Live:
    def __init__(self, gpu=GPU):
        self.gpu = gpu
        self.now: Meeting | None = None
        self._last_audio = 0.0
        self._lock = threading.RLock()  # 开始、结束
        self._walk = threading.Lock()  # 走一遍和收尾不能同时

    def start(self, title: str, people: list[str] | None = None, count: int | None = None) -> dict:
        """people：他提前告诉的参会人名字，不给就拿人表里所有有名字的人来比；count：一共几个人，会后整场重算时照它排。
        两样都给了，会上听到的生人也不会超过剩下的人数，再多的算其他声音。"""
        told = R.given(people, count)
        with self._lock:
            if self.now and not self.now.ended:
                raise ValueError(f"「{self.now.title}」还在开；先结束它")
            self.gpu.meeting.set()  # 先占住，写字模型要是不在卡上，现在就开始装
            try:
                self.gpu.start_writer()
                roster, names, absent = self._roster(told.get("people"))
                strangers = told["count"] - len(roster) if len(told) == 2 else None
                t = dt.datetime.now(ZoneInfo(S.TIMEZONE))
                mid = f"{t:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
                self.now = Meeting(mid, _root() / mid, title, roster, names, absent, self.gpu.speech, self.gpu.voiceprints,
                                   self._write, t.isoformat(timespec="seconds"), told=told, strangers=strangers)
            except BaseException:
                self.gpu.meeting.clear()
                raise
            self._context = None
            self._spell = Speller([])
            self._last_audio = time.time()
            threading.Thread(target=self._run, args=(self.now,), name="nekotoba-live", daemon=True).start()
            return dict(self.now.snapshot(), ready=self.gpu.ready.is_set(), gpu=self.gpu.state)

    def _write(self, clips) -> list[str]:
        """写字，再照词表改；词表只在这场的第一句时读一次。"""
        if self._context is None:
            items = store.load_glossary()[0]
            self._spell = Speller(items, self.now.told.get("people", []) if self.now else [])
            self._context = store.glossary_context(items)[0]
        return [self._spell(t)[0] for t in self.gpu.write(clips, self._context)]

    def _roster(self, people: list[str] | None):
        known: dict[str, list[dict]] = {}
        for p in P.voices():
            if p["name"]:
                known.setdefault(p["name"], []).append(p)
        want = [n.strip() for n in people if n.strip()] if people else list(known)
        roster, names, absent = {}, {}, []
        for n in dict.fromkeys(want):
            if n in known:  # 同一个人在人表里分成了几个号：合起来用
                k = known[n][0]["id"]
                roster[k], names[k] = sum(p["vec"] for p in known[n]), n
            else:
                absent.append(n)
        return roster, names, absent

    def get(self, mid: str) -> Meeting:
        if not self.now or mid not in (self.now.id, "now"):
            raise KeyError(mid)
        return self.now

    def push(self, mid: str, data: bytes, at: int | None) -> int:
        n = self.get(mid).push(data, at)
        self._last_audio = time.time()
        return n

    def _run(self, m: Meeting) -> None:
        wrong = ""
        while not m.ended:
            if time.time() - self._last_audio > IDLE_END:
                m.problem("20 分钟没有声音，自动散会")
                self.end(m.id)
                return
            if not m.due():
                time.sleep(0.05)
                continue
            try:
                with self._walk:
                    if m.due():
                        m.step()
                wrong = ""
            except Exception as e:
                if str(e) != wrong:  # 同一个错只报一次；声音都在，下一轮从断的地方接着来
                    wrong = str(e)
                    m.problem(f"这一轮没处理成，正在重试：{wrong[:200]}")
                time.sleep(1)

    def end(self, mid: str) -> dict:
        with self._lock:
            m = self.get(mid)
            if m.ended:
                return m.snapshot()
            with self._walk:
                try:
                    snap = m.end()
                except Exception as e:  # 收尾没写成也不能拦着散会：整场的声音会重算
                    m.problem(f"最后几秒没写成：{str(e)[:200]}")
                    m.ended = True
                    snap = m.snapshot()
                    (m.folder / "live.json").write_text(json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
            self.gpu.meeting.clear()
            job = self.to_job(m.folder, m.title, m.started, m.told)
            return dict(snap, job=job and job["id"], recording=job and job["name"])

    @staticmethod
    def to_job(folder: Path, title: str, started: str, told: dict | None = None) -> dict | None:
        """整场的声音压成 m4a，当成一条普通录音排队转。"""
        pcm = folder / "audio.pcm"
        if not pcm.exists() or pcm.stat().st_size < 2 * SR:  # 不到一秒
            return None
        out = folder / "audio.m4a"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", str(pcm), "-c:a", "aac", "-b:a", "64k", str(out)], check=True)
        data = out.read_bytes()
        job = store.add_job(store.make_name(title, data, started), ".m4a", data,
                            {"title": title, "recorded_at": started, "meeting": folder.name, "filename": out.name, "bytes": len(data), **(told or {})})
        (folder / "job").write_text(job["id"])
        out.unlink()
        pcm.unlink()  # m4a 已经存进录音里了
        return job

    def recover(self) -> list[str]:
        """服务上次断在会中间：把那场的声音当成录音转掉。"""
        out = []
        for d in sorted(_root().glob("*")) if _root().exists() else []:
            if (d / "job").exists() or not (d / "audio.pcm").exists():
                continue
            try:
                first = json.loads((d / "events.jsonl").read_text(encoding="utf-8").splitlines()[0])
                if self.to_job(d, first["title"], first["started"], first.get("told")):
                    out.append(d.name)
            except Exception as e:
                print(f"没开完的会 {d.name} 没救回来，声音还在 {d / 'audio.pcm'}：{e}", flush=True)
        return out


def learn_names(job: dict, result: dict) -> dict[str, str]:
    """会后整场转完：开会时有名字的声音，对到整场结果的 S 号上，记进人表。"""
    f = _root() / str(job["meta"].get("meeting")) / "live.json"
    if not job["meta"].get("meeting") or not f.exists():
        return {}
    live = json.loads(f.read_text(encoding="utf-8"))
    named = {p["speaker"]: p["name"] for p in live["people"] if p["named"]}
    share: dict[str, dict[str, float]] = {}
    for s in result["segments"]:
        for x in live["lines"]:
            o = min(s["end"], x["end"]) - max(s["start"], x["start"])
            if o > 0:
                d = share.setdefault(s["speaker"], {})
                d[x["speaker"]] = d.get(x["speaker"], 0) + o
    out = {}
    for spk, d in share.items():
        k = max(d, key=d.get)
        if k in named and d[k] >= 0.6 * sum(d.values()) and d[k] >= P.MIN_SECONDS:
            out[spk] = named[k]
    return P.learn(result["name"], out) if out else {}


LIVE = Live()
