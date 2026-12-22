"""显卡归谁用。

三个模型一直都在卡上，谁也不用让谁：写字（单独的进程，约 3.6 GB）；声纹和对时间（主进程，合起来有上限）。
开会优先：会一开，旧录音做完手上这一小步（最多几秒）就停在原地等，散会接着做。
"""

from __future__ import annotations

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


def echoes(text: str, context: str, run: int = 3) -> bool:
    """写出来的是不是词表本身。模型偶尔不写听到的，把 context 照着念一遍（2026-12-22：437 段里 3 段，真话全丢了）。
    照词表的顺序连着念出 run 个词就算；词表不到 run 个词的，整个念出来才算。"""
    terms = [t for t in context.split("、") if t]
    if len(terms) < 2:
        return False
    run = min(run, len(terms))
    flat = "".join(text.split())
    return any("".join("、".join(terms[i: i + run]).split()) in flat for i in range(len(terms) - run + 1))


def stopped(text: str) -> bool:
    """写到一半就停了：有字，结尾却没有句号、问号。模型写完一段总会收尾；声音太糊的地方，它会写着写着就不写了
    （丢得最多的那段，带不带词表都停在同一处；切成两半就写全了。2026-12-22：5285 段里 9 段没收住，3 段丢了一大截，最多的丢了 150 个字；其余是录音正好切在半句上，没少字）。"""
    return bool(text.strip()) and text.rstrip()[-1] not in "。？！…?!."


def halves(clip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """从中间（三成到七成之间）最安静的 0.1 秒处切成两半。"""
    a, b, w = int(len(clip) * 0.3), int(len(clip) * 0.7), SR // 10
    k = a + int(np.argmin(np.convolve(np.abs(clip[a:b]), np.ones(w, np.float32), "valid"))) + w // 2
    return clip[:k], clip[k:]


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
        self._al = None
        self._al_lock = threading.Lock()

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
        """等它装好。中途又重开了一个的话，这个就算了。"""
        threading.Thread(target=lambda: (proc.wait(), lis.close(), self._reopen(proc)), daemon=True).start()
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

    def _reopen(self, proc) -> None:
        """这个写字进程装好以后又没了：收掉它剩下的，马上重开一个，不等下一次用到。已经换过的、本来就没装上的不管。"""
        with self._change:
            if proc is not self._proc or not self.ready.is_set():
                return
            print("写字进程没了，重开一个", flush=True)
            self.ready.clear()
            self._kill(proc)
            self._proc = self._conn = None
            self.start_writer()

    @staticmethod
    def _kill(proc) -> None:
        """连同 vLLM 自己开的子进程一起关，等它们真的没了，显存才算还了。"""
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

    def write(self, clips: list[np.ndarray], context: str = "", whole: bool = False) -> list[str]:
        """一次写几段。把词表念了出来的那几段，不带词表重写。
        whole：每段都切在停顿处（整条录音），写到一半就停了的切成两半重写，长出两成以上才换（只多几个字的，是录音正好切在半句上，
        原来那版更准）。重写也不带词表：半段又短又糊，带着就容易念词表。开会时一段话本来就会切在半句上，不看这个。"""
        context = context[: S.CONTEXT_CHARS]
        texts = self._write(clips, context)
        echo = [i for i, t in enumerate(texts) if echoes(t, context)]
        if echo:
            print(f"有 {len(echo)} 段把词表念了出来，不带词表重写", flush=True)
            for i, t in zip(echo, self._write([clips[i] for i in echo], "")):
                texts[i] = t
        half = [i for i, t in enumerate(texts) if whole and stopped(t) and len(clips[i]) > 4 * SR]
        if half:
            print(f"有 {len(half)} 段写到一半就停了，切成两半重写", flush=True)
            t = self._write([p for i in half for p in halves(clips[i])], "")
            for i, a, b in zip(half, t[::2], t[1::2]):
                if len(a + b) > 1.2 * len(texts[i]):
                    texts[i] = a + b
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
                conn, proc = self._conn, self._proc
                if conn is None:
                    continue
                try:
                    conn.send(([np.asarray(c, dtype=np.float32) for c in clips], context))
                    msg = conn.recv()
                except (EOFError, OSError):
                    msg = None
            if msg is None:
                self._reopen(proc)
                if attempt == 2:
                    raise RuntimeError("写字进程连着断了两次")
                continue
            if "error" in msg:
                raise RuntimeError(msg["error"])
            return msg["texts"]
        raise RuntimeError(self.state)

    # ---- 主进程里的：声纹、停顿、对时间

    @staticmethod
    def _cap() -> None:
        """主进程最多用多少。不设的话，片段长短不一会越攒越多，挤到写字的那边去。"""
        import torch

        from . import models as M

        M._cap(torch, S.MAIN_CAP_MB)

    def load_voiceprints(self) -> None:
        from . import models as M

        with self._vp_lock:
            if self._vp is None:
                self._cap()
                self._vp = {n: M.load_embedder(n) for n in M.EMBEDDERS}

    def voiceprints(self, clips: list[np.ndarray]) -> np.ndarray:
        """一批等长的片段一起算，两个模型拼成 384 维。算一个和算一批用的时间差不多，所以要凑成批。"""
        import torch

        from . import diarize as D
        from . import models as M

        self.load_voiceprints()
        out, n = [], M.batch_of(len(clips[0]))
        with self._vp_lock, torch.inference_mode():
            for i in range(0, len(clips), n):
                part = clips[i: i + n]
                full = min(n, 1 << (len(part) - 1).bit_length())  # 不满一批的凑到 2、4、8……个：每种大小第一次算要多花 70 毫秒准备，种类越少越省
                f = M.fbanks(part + part[:1] * (full - len(part)))
                out.append(D.combine(*[torch.nn.functional.normalize(m(f).float(), dim=1)[: len(part)].cpu().numpy() for m in self._vp.values()]))
        E = np.concatenate(out)
        E[~np.isfinite(E).all(1)] = 0
        return E

    def speech(self, wav: np.ndarray) -> list[tuple[float, float]]:
        """哪几段有人在说话（秒）。停顿不到 0.3 秒的算连着。"""
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad

        if self._vad is None:
            torch.set_num_threads(2)  # 活很小，16 个线程一起上反而互相等
            self._vad = load_silero_vad()
        r = get_speech_timestamps(torch.from_numpy(np.ascontiguousarray(wav)), self._vad, sampling_rate=SR, min_silence_duration_ms=300, speech_pad_ms=60)
        return [(x["start"] / SR, x["end"] / SR) for x in r]

    def wait_turn(self, log=None) -> None:
        """转旧录音的在每一小步之前问一声：有会就等到散会。"""
        if self.meeting.is_set():
            if log:
                log("在开会，等散会再接着转")
            while self.meeting.is_set():
                time.sleep(0.5)

    def load_aligner(self) -> None:
        with self._al_lock:
            if self._al is None:
                from .aligner import Aligner

                self._cap()
                self._al = Aligner()

    def align(self, wav: np.ndarray, spans: list[tuple[int, int]], texts: list[str], log=None) -> dict:
        """每个词的起止时间。一段一段来，每段之前看一眼有没有会，有就停在原地等。"""
        self.load_aligner()
        words, bad = [], []
        for k, ((a, b), text) in enumerate(zip(spans, texts)):
            if not text.strip():
                continue
            self.wait_turn(log)
            if log and k % 20 == 0:
                log(f"对时间 {k}/{len(spans)}")
            try:
                words += [[round(a / SR + s, 3), round(a / SR + e, 3), w] for s, e, w in self._al(wav[a:b], text)]
            except Exception as e:  # 一块对不上不拖垮整条
                bad.append(f"第 {k} 块：{e!r}"[:200])
        return dict(words=words, bad=bad)

    @staticmethod
    def peak_mb() -> int:
        """主进程从上次问到现在，显存最多占到多少。"""
        import torch

        mb = round(torch.cuda.max_memory_reserved() / 2**20)
        torch.cuda.reset_peak_memory_stats()
        return mb


GPU = Gpu()
