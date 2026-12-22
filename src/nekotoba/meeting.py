"""一场正在开的会：声音进来，"谁、什么时候、说了什么"一句句出去。

每 5 秒走一遍：
  1. 从上次定稿的地方起，把后面的声音重看一遍，找停顿；
  2. 算新来的那几秒的声纹，和名单比（voices.py）；
  3. 在停顿和换人的地方切开，同一个人连着说的并成一段，一起写字；
  4. 最近 10 秒里的都是草稿，下次连着新声音整体重写；更早的定稿，字不再变。

几条是测出来的，别改回去（2026-12-22，66 处考题，整段转写对 37 处）：
  - 死切 5 秒只对 19 处；接着上次停顿写对 29 处；再加上重写最近 10 秒对 38 处。
  - 停顿只决定在哪切，不拿来丢声音：丢了会少一成的字。
  - 句子太短模型没有上下文，字就差，所以同一个人的话要连成一段送。

这里只有逻辑，不碰显卡：找停顿、算声纹、写字三样由外面传进来，测试时换成假的。
往外给的每一条记录都有 seq，后来的功能只要记住读到哪个 seq，接着读就行。
"""

from __future__ import annotations

import datetime as dt
import json
import threading
import time
from pathlib import Path

import numpy as np

from .voices import STEP, WIN, Voices

SR = 16000
TICK = 5.0  # 多久走一遍
HOLD = 10.0  # 最近多少秒算草稿
MAX_TURN = 25.0  # 一段最长多少秒；写字模型一次吃 30 秒以内
QUIET = 0.2  # 离人声多远还算在说话


class Meeting:
    def __init__(self, mid: str, folder: Path, title: str, roster: dict[str, np.ndarray], names: dict[str, str],
                 absent_voice: list[str], vad, embed, transcribe, started: str, tick: float = TICK, told: dict | None = None,
                 strangers: int | None = None):
        """roster：人表 id → 声纹；names：id → 名字；absent_voice：名单里有、但还没有声纹的人；
        told：他说的名单和人数，会后整场重算时用；strangers：最多还有几个生人，None 就是没说。"""
        self.id, self.folder, self.title, self.started = mid, Path(folder), title, started
        self.vad, self.embed, self.transcribe, self.tick = vad, embed, transcribe, tick
        self.voices, self.told = Voices(roster, strangers=strangers), dict(told or {})
        self.names = dict(names)
        self.absent_voice = list(absent_voice)
        self.lines: list[dict] = []  # 定稿
        self.drafts: list[dict] = []
        self.commit = 0.0  # 这之前的都定稿了
        self.done = 0.0  # 已经走到哪
        self._aim = 0.0  # 正在走的这一轮走到哪（没在走就等于 done）
        self.received = 0  # 收到多少个采样点
        self.ended = False
        self.seq = 0
        self.lag: list[float] = []  # 每次从声音收齐到出结果用了多久
        self.lock = threading.RLock()
        self._tail = np.zeros(0, np.float32)  # 内存里只留 commit 之后的声音
        self._tail_at = 0
        self._due_at: float | None = None  # 这一轮的声音什么时候收齐的
        self.folder.mkdir(parents=True, exist_ok=True)
        self._pcm = open(self.folder / "audio.pcm", "ab")
        self._events: list[dict] = []
        self._heard = len(self.voices.keys)  # 已经报过几个人（名单里的 + 新人）
        self._log = open(self.folder / "events.jsonl", "a", encoding="utf-8")
        self._emit("start", title=title, started=started, people=[self.names[k] for k in roster], no_voice_yet=self.absent_voice, told=self.told)

    # ---- 收声音

    def push(self, pcm16: bytes, at: int | None = None) -> int:
        """收一段 16 kHz 单声道 16 位的声音。at 是这段从第几个采样点开始，重发的部分会去掉；返回收到哪了。"""
        with self.lock:
            if self.ended:
                raise ValueError("这场会已经结束了")
            x = np.frombuffer(pcm16[: len(pcm16) // 2 * 2], dtype="<i2")
            if at is not None:
                if at > self.received:
                    raise ValueError(f"中间缺了一段：收到 {self.received}，送来的从 {at} 开始")
                x = x[self.received - at:]
            if len(x):
                self._pcm.write(x.tobytes())
                self._pcm.flush()
                self._tail = np.concatenate([self._tail, x.astype(np.float32) / 32768])
                self.received += len(x)
                if self._due_at is None and self.seconds - self._aim >= self.tick:
                    self._due_at = time.perf_counter()
            return self.received

    @property
    def seconds(self) -> float:
        return self.received / SR

    def due(self) -> bool:
        return not self.ended and self.seconds - self.done >= self.tick

    def _cut(self, a: float, b: float) -> np.ndarray:
        i, j = int(round(a * SR)) - self._tail_at, int(round(b * SR)) - self._tail_at
        return self._tail[max(0, i): max(0, j)]

    # ---- 走一遍

    def step(self, final: bool = False) -> None:
        """处理到目前收到的地方。落后了就一次追上，不会越积越多。"""
        with self.lock:
            t0, self._due_at = self._due_at or time.perf_counter(), None
            T = self.seconds if final else self.done + int((self.seconds - self.done) / self.tick) * self.tick
            self._aim = T
            a0 = self.commit
            win = self._cut(a0, T)
            starts = self.voices.next_windows(T)
            clips = [self._cut(s, s + WIN) for s in starts]
        if T <= a0:
            return
        t1 = time.perf_counter()
        segs = [(a0 + s, a0 + e) for s, e in self.vad(win)] if len(win) else []
        t2 = time.perf_counter()
        if starts:
            said = np.array([any(s - QUIET <= t + WIN / 2 <= e + QUIET for s, e in segs) for t in starts])
            self.voices.feed(self.embed(clips), said, T - self.tick - HOLD)
            self.voices.refine()
        turns = self._turns(segs, a0, T, final)
        t3 = time.perf_counter()
        texts = self.transcribe([self._cut(x["start"], x["end"]) for x in turns]) if turns else []
        for x, t in zip(turns, texts):
            x["text"] = t.strip()
        with self.lock:
            fresh, self.drafts = [], []
            for x in turns:
                (self.drafts if x.pop("draft") else fresh).append(x)
            fresh, self.drafts = ([x for x in g if x["text"]] for g in (fresh, self.drafts))
            for x in fresh:
                x["id"] = len(self.lines) + 1
                self.lines.append(x)
                self._emit("line", **self._view(x))
            if len(self.voices.keys) > self._heard:
                new = [self.name(k) for k in self.voices.keys[self._heard:] if not k.startswith("X")]
                if new:
                    self._emit("newcomer", people=new)
                self._heard = len(self.voices.keys)
                self._respeak()
            self.commit, self.done = self._next_commit, T
            keep = int(min(self.commit, self.voices.n * STEP) * SR)
            if keep > self._tail_at:
                self._tail, self._tail_at = self._tail[keep - self._tail_at:], keep
            self.lag.append(time.perf_counter() - t0)
            t4 = time.perf_counter()
            self._emit("draft", lines=[self._view(x) for x in self.drafts], upto=round(T, 2), took=round(self.lag[-1], 2),
                       parts=dict(wait=round(t1 - t0, 2), pauses=round(t2 - t1, 2), voices=round(t3 - t2, 2), write=round(t4 - t3, 2)))

    def _turns(self, segs, a0: float, T: float, final: bool) -> list[dict]:
        self._next_commit = a0
        turns: list[dict] = []
        for s, e in segs:
            for x, y, who in self._by_voice(s, e):
                p = turns[-1] if turns else None
                if p and p["speaker"] == who and y - p["start"] < MAX_TURN:
                    p["end"] = y
                else:
                    turns.append(dict(start=x, end=y, speaker=who))
        if not turns:  # 没听出人声：先攒着和后面的一起送，攒久了照样送去写，声音不丢
            if not final and T - a0 < HOLD:
                return []
            turns = [dict(start=a0, end=T, speaker=self.voices.of(a0, T))]
        for p, q in zip(turns, turns[1:]):  # 边界放在停顿正中，前后接严
            p["end"] = q["start"] = (p["end"] + q["start"]) / 2
        turns[0]["start"], turns[-1]["end"] = a0, T
        open_ = False
        for x in turns:
            open_ = open_ or (not final and x["end"] > T - HOLD and T - x["start"] < MAX_TURN)
            x["draft"] = open_
        self._next_commit = next((x["start"] for x in turns if x["draft"]), T)
        long = [x for x in turns if x["end"] - x["start"] > MAX_TURN + 3]
        if long:  # 一口气说了很久没停：按 25 秒切开写
            out = []
            for x in turns:
                n = max(1, int(np.ceil((x["end"] - x["start"]) / MAX_TURN)))
                w = (x["end"] - x["start"]) / n
                out += [dict(x, start=x["start"] + i * w, end=x["start"] + (i + 1) * w) for i in range(n)]
            turns = out
        return turns

    def _by_voice(self, s: float, e: float) -> list[tuple[float, float, str | None]]:
        """一口气里换了人：在声纹变的地方附近，找最安静的一点切开。"""
        out, x, who, t = [], s, self.voices.at(s + 0.25), s + 0.5
        while t < e - 0.4:
            w = self.voices.at(t)
            if w != who and t - x >= 0.6:
                z = self._cut(t - 0.3, t + 0.3)
                cut = t - 0.3 + int(np.convolve(z**2, np.ones(480) / 480, "same").argmin()) / SR if len(z) > 480 else t
                out.append((x, cut, who))
                x, who = cut, w
            t += 0.25
        return out + [(x, e, who)]

    # ---- 人和名字

    def _respeak(self) -> None:
        """认出了生人：他最近说的话先前记在别人名下，改过来。字不变。"""
        for x in self.lines:
            if x["end"] >= self.done - 60:
                w = self.voices.of(x["start"], x["end"])
                if w and w != x["speaker"]:
                    x["speaker"] = w
                    self._emit("speaker", id=x["id"], speaker=w, name=self.name(w))

    def name(self, key: str | None) -> str:
        if key is None:
            return "？"
        return self.names.get(key) or (f"新人{key[1:]}" if key.startswith("N") else "其他声音" if key.startswith("X") else key)

    def rename(self, who: str, name: str) -> dict:
        """他说"新人1 是张三"：整场里这个声音的名字都改过来。who 可以是编号、现在显示的名字。"""
        with self.lock:
            key = next((k for k in self.voices.keys if who in (k, self.name(k))), None)
            if key is None:
                raise ValueError(f"这场会里没有 {who}；现在有：{'、'.join(self.name(k) for k in self.voices.keys)}")
            self.names[key] = name
            if name in self.absent_voice:
                self.absent_voice.remove(name)
            self._emit("name", speaker=key, name=name)
            return dict(speaker=key, name=name)

    # ---- 往外给

    def _view(self, x: dict) -> dict:
        v = {k: x[k] for k in ("id", "speaker", "text") if k in x}
        return dict(v, name=self.name(x["speaker"]), start=round(x["start"], 2), end=round(x["end"], 2))

    def _emit(self, kind: str, **kw) -> None:
        self.seq += 1
        e = dict(seq=self.seq, type=kind, at=dt.datetime.now().astimezone().isoformat(timespec="milliseconds"), **kw)
        self._events.append(e)
        self._log.write(json.dumps(e, ensure_ascii=False) + "\n")
        self._log.flush()

    def events(self, after: int = 0) -> list[dict]:
        return self._events[max(0, after):]

    def problem(self, text: str) -> None:
        """出了错也记一条，看的人才知道为什么停了；声音照收，不丢。"""
        with self.lock:
            self._emit("problem", text=text)

    def snapshot(self, last: float | None = None) -> dict:
        with self.lock:
            since = self.seconds - last if last else 0
            lag = np.array(self.lag or [0.0])
            return dict(
                id=self.id, title=self.title, started=self.started, ended=self.ended, seconds=round(self.seconds, 1), seq=self.seq,
                people=[dict(speaker=k, name=self.name(k), named=k in self.names) for k in self.voices.keys if k in self.names or not k.startswith("X")],
                no_voice_yet=self.absent_voice,
                lines=[self._view(x) for x in self.lines if x["end"] >= since],
                drafts=[self._view(x) for x in self.drafts],
                delay=dict(median=round(float(np.median(lag)), 2), max=round(float(lag.max()), 2), behind=round(self.seconds - self.done, 1)),
            )

    def end(self) -> dict:
        self.step(final=True)
        with self.lock:
            self.ended, self.drafts = True, []
            self._emit("end", seconds=round(self.seconds, 1), lines=len(self.lines))
            self._pcm.close()
            self._log.close()
            snap = self.snapshot()
            (self.folder / "live.json").write_text(json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
            return snap
