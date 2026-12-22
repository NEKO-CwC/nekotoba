"""显卡归谁用。

一直在卡上的：写字（单独的进程，约 3.6 GB）、声纹（主进程，上限 700 MB）。
只在转整条录音时上卡的：对时间（单独的进程，约 3.4 GB）。它上来之前写字要先关掉，用完再开。
开会优先：会一开，旧录音就停在原地等；正在对时间的话，立刻打断，把写字的装回来。
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
from multiprocessing.connection import Listener

import numpy as np

from . import settings as S

SR = 16000


class Interrupted(Exception):
    """要开会了，手上的先放下。"""


def echoes(text: str, context: str, run: int = 3) -> bool:
    """写出来的是不是词表本身。模型偶尔不写听到的，把 context 照着念一遍（2026-12-22：437 段里 3 段，真话全丢了）。
    照词表的顺序连着念出 run 个词就算；词表不到 run 个词的，整个念出来才算。"""
    terms = [t for t in context.split("、") if t]
    if len(terms) < 2:
        return False
    run = min(run, len(terms))
    flat = "".join(text.split())
    return any("".join("、".join(terms[i: i + run]).split()) in flat for i in range(len(terms) - run + 1))


class Gpu:
    def __init__(self):
        self.meeting = threading.Event()  # 有会在开（或正要开）
        self.ready = threading.Event()  # 写字的装好了
        self.state = "没启动"
        self._proc: subprocess.Popen | None = None
        self._conn = None
        self._talk = threading.Lock()  # 一次只有一个人和写字进程说话
        self._change = threading.RLock()  # 开关写字进程
        self._vp = None
        self._vp_lock = threading.Lock()
        self._vad = None

    # ---- 写字

    def start_writer(self) -> None:
        with self._change:
            if self._proc and self._proc.poll() is None:
                return
            self.ready.clear()
            self.state = "写字模型正在装（约一分钟）"
            sock = os.path.join(tempfile.mkdtemp(prefix="nekotoba-"), "w.sock")
            key = secrets.token_bytes(16)
            lis = Listener(sock, family="AF_UNIX", authkey=key)
            env = dict(os.environ, NEKOTOBA_WRITER_SOCK=sock, NEKOTOBA_WRITER_KEY=key.hex())
            proc = subprocess.Popen([sys.executable, "-m", "nekotoba.writer"], env=env, start_new_session=True)
            self._proc = proc
        threading.Thread(target=self._await_writer, args=(proc, lis), daemon=True).start()

    def _await_writer(self, proc, lis) -> None:
        """等它装好。中途被关掉（要对时间、或者又重开了一个）就算了。"""
        threading.Thread(target=lambda: (proc.wait(), lis.close()), daemon=True).start()
        try:
            conn = lis.accept()
            msg = conn.recv()
        except Exception:
            msg, conn = {"error": "写字进程没起来就退出了"}, None
        with self._change:
            if proc is not self._proc:
                return
            if msg.get("ready"):
                self._conn = conn
                self.state = f"写字模型在卡上（装了 {msg['load_s']} 秒）"
                self.ready.set()
            else:
                self.state = msg.get("error", "写字模型没装上")
                self._kill(proc)
                self._proc = None

    @staticmethod
    def _kill(proc) -> None:
        """连同 vLLM 自己开的子进程一起关，等它们真的没了，显存才算还了。"""
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

    def stop_writer(self) -> None:
        with self._talk, self._change:
            self.ready.clear()
            if self._proc:
                self._kill(self._proc)
            self._proc = self._conn = None
            self.state = "写字模型让出了显卡"

    def write(self, clips: list[np.ndarray], context: str = "") -> list[str]:
        """一次写几段。把词表念了出来的那几段，不带词表重写。"""
        context = context[: S.CONTEXT_CHARS]
        texts = self._write(clips, context)
        bad = [i for i, t in enumerate(texts) if echoes(t, context)]
        if bad:
            print(f"有 {len(bad)} 段把词表念了出来，不带词表重写", flush=True)
            for i, t in zip(bad, self._write([clips[i] for i in bad], "")):
                texts[i] = t
        return texts

    def _write(self, clips: list[np.ndarray], context: str) -> list[str]:
        """写字进程死了就重开一个再试一次。"""
        if not clips:
            return []
        for attempt in (1, 2):
            if not self.ready.is_set():
                self.start_writer()
            if not self.ready.wait(240):
                raise RuntimeError(self.state)
            with self._talk:
                conn = self._conn
                if conn is None:
                    continue
                try:
                    conn.send(([np.asarray(c, dtype=np.float32) for c in clips], context))
                    msg = conn.recv()
                except (EOFError, OSError):
                    msg = None
            if msg is None:
                with self._change:
                    self.ready.clear()
                    if self._proc:
                        self._kill(self._proc)
                    self._proc = self._conn = None
                if attempt == 2:
                    raise RuntimeError("写字进程连着断了两次")
                continue
            if "error" in msg:
                raise RuntimeError(msg["error"])
            return msg["texts"]
        raise RuntimeError(self.state)

    # ---- 声纹和停顿

    def load_voiceprints(self) -> None:
        import torch

        from . import models as M

        with self._vp_lock:
            if self._vp is None:
                torch.cuda.set_per_process_memory_fraction(S.VOICE_CAP_MB * 2**20 / torch.cuda.get_device_properties(0).total_memory, 0)
                self._vp = {n: M.load_embedder(n) for n in M.EMBEDDERS}

    def voiceprints(self, clips: list[np.ndarray]) -> np.ndarray:
        """一批等长的片段一起算，两个模型拼成 384 维。单独算一个要 80 毫秒，一批 16 个平均 7 毫秒。"""
        import torch

        from . import diarize as D
        from . import models as M

        self.load_voiceprints()
        out = []
        with self._vp_lock, torch.inference_mode():
            for i in range(0, len(clips), 16):
                f = torch.stack([M.fbank(c) for c in clips[i: i + 16]])
                out.append(D.combine(*[torch.nn.functional.normalize(m(f).float(), dim=1).cpu().numpy() for m in self._vp.values()]))
        E = np.concatenate(out)
        E[~np.isfinite(E).all(1)] = 0
        return E

    def embedder(self, name: str):
        self.load_voiceprints()
        return self._vp[name], self._vp_lock

    def speech(self, wav: np.ndarray) -> list[tuple[float, float]]:
        """哪几段有人在说话（秒）。停顿不到 0.3 秒的算连着。"""
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad

        if self._vad is None:
            torch.set_num_threads(2)  # 活很小，16 个线程一起上反而互相等
            self._vad = load_silero_vad()
        r = get_speech_timestamps(torch.from_numpy(np.ascontiguousarray(wav)), self._vad, sampling_rate=SR, min_silence_duration_ms=300, speech_pad_ms=60)
        return [(x["start"] / SR, x["end"] / SR) for x in r]

    # ---- 对时间

    def wait_turn(self, log=None) -> None:
        """转旧录音的在每一小步之前问一声：有会就等到散会。"""
        if self.meeting.is_set():
            if log:
                log("在开会，等散会再接着转")
            while self.meeting.is_set():
                time.sleep(0.5)

    def align(self, wav: np.ndarray, spans: list[tuple[int, int]], texts: list[str]) -> dict:
        if self.meeting.is_set():
            raise Interrupted
        with tempfile.TemporaryDirectory(prefix="nekotoba-") as d:
            src, dst = os.path.join(d, "in.npz"), os.path.join(d, "out.json")
            np.savez(src, wav=wav, spans=np.array(spans, dtype=np.int64).reshape(-1, 2), texts=json.dumps(texts, ensure_ascii=False))
            self.stop_writer()
            try:
                p = subprocess.Popen([sys.executable, "-m", "nekotoba.aligner", src, dst], start_new_session=True)
                while p.poll() is None:
                    if self.meeting.wait(0.2):
                        self._kill(p)
                        raise Interrupted
                if p.returncode != 0:
                    raise RuntimeError(f"对时间的进程出错退出（{p.returncode}），详情在容器日志里")
                with open(dst, encoding="utf-8") as f:
                    return json.load(f)
            finally:
                self.start_writer()


GPU = Gpu()
