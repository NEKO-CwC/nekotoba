"""转整条录音的两个线程（开会见 live.py）。显卡线程：从队列里一条一条取，写字 → 对时间 → 声纹 → 分人 → 存本地。
WebDAV 线程：显卡线程转完一条就交过来，这边写原始录音和文字稿。

写 WebDAV 不放在显卡线程里：网络一慢，显卡就跟着空等。2026-12-22 以前容器只能走 IPv4 中转（每秒几十 KB），
6 条共 97 分钟的录音要写 824 秒，30 分钟以上的写不完就断。

WebDAV 线程先写新转完的；没有新的，才补写以前没写成的，一次一条，补完回头看有没有新的。
没写成的那条按自己的等待时间再试（30 分钟起，每次翻倍，最多 4 小时），写不进去的不会一遍遍挡在新的前面。"""

from __future__ import annotations

import datetime as dt
import json
import queue
import threading
import time
import traceback

from . import diarize as D
from . import models as M
from . import store
from .gpu import GPU

STATE = {"gpu": None, "gpu_error": None, "current": None}
_DAV_Q: queue.Queue[str] = queue.Queue()
RETRY_FIRST = 30 * 60  # 没写成的，至少隔 30 分钟再试
RETRY_MAX = 4 * 3600  # 之后每次翻倍，最多隔 4 小时
IDLE_WAIT = 30  # 没有新的时，隔多久看一次有没有该补写的
VOICEPRINT = ["campplus", "eres2netv2"]  # 声纹是哪几个模型拼的；换了模型，旧的声纹就不能沿用了


def run_one(job: dict) -> None:
    jid = job["id"]

    def log(msg: str) -> None:
        store.update(jid, progress=msg)

    t_all = time.time()
    terms, gsrc = store.load_glossary()
    ctx, gsha = store.glossary_context(terms)
    log("读音频")
    wav = M.load_audio(job["audio"])
    dur = len(wav) / M.SR
    log("写字")
    chunks, words, st = M.transcribe(wav, ctx, log)
    log("声纹")
    toks, text, starts = D.tokenize(chunks, words)
    us = D.units(toks)
    ivs = D.intervals(us)
    t0 = time.time()
    E = M.embed(wav, ivs)
    st.update(embed_s=round(time.time() - t0, 1), main_peak_mb=GPU.peak_mb())
    log("分人")
    before = [j for j in store.list_jobs(100000) if j["name"] == job["name"] and j["id"] != jid and j["status"] == "done"]
    old = store.load_result(before[0]) if before else None
    voices = old["voiceprints"] if old and (old.get("models") or {}).get("voiceprint") == VOICEPRINT else {}
    path, C = D.refit(us, E, voices, old["words"]) if voices else D.fit(us, E, **D.PARAMS)
    res = D.assemble(chunks, words, toks, text, starts, us, path, C, list(voices) or None)
    st["total_s"] = round(time.time() - t_all, 1)
    result = dict(
        format="nekotoba.transcript/1",
        name=job["name"],
        meta=job["meta"],
        duration_s=round(dur, 2),
        transcribed_at=store.now(),
        models=dict(asr="Qwen3-ASR-1.7B（vLLM，FP8）", aligner="Qwen3-ForcedAligner-0.6B（8 位）", voiceprint=VOICEPRINT),
        params=D.PARAMS,
        glossary=dict(terms=len(terms), sha=gsha, source=gsrc),
        chunks=chunks,
        **res,
        stats=st,
    )
    p = store.save_result(jid, result)
    meta = dict(job["meta"])
    meta["dav_pending"] = store.now()  # 写完才去掉；服务中途停了，重启后照这个补写
    store.update(
        jid,
        result=str(p),
        status="done",
        finished=store.now(),
        progress=f"完成，用时 {st['total_s']:.0f} 秒；等着写 WebDAV",
        meta=json.dumps(meta, ensure_ascii=False),
    )
    for j in before:  # 重转的：旧的那版让位，搜索和认人只看最新的；文件都还在
        store.update(j["id"], status="replaced")
    _DAV_Q.put(jid)
    if job["meta"].get("meeting"):
        from .live import learn_names

        try:
            learned = learn_names(job, result)
            if learned:
                print(f"从这场会里记住的名字：{learned}", flush=True)
        except Exception as e:  # 字已经转好了，名字没记上不算失败
            print(f"这场会里的名字没记进人表：{e}", flush=True)


def _backoff(tries: int) -> int:
    return min(RETRY_FIRST * 2 ** (tries - 1), RETRY_MAX)


def _short(msg: str, n: int = 300) -> str:
    """错误太长时留头和尾：requests 的报错，原因（Caused by …）在最后。"""
    return msg if len(msg) <= n else f"{msg[:100]} … {msg[-(n - 100):]}"


def push_dav(job: dict, result: dict | None = None) -> str:
    """原始录音和文字稿写进 WebDAV。失败不算任务失败：字已经转好了，记下来，等一阵再试。"""
    d = store.dav()
    meta = dict(job["meta"])
    if d is None:
        if meta.pop("dav_pending", None):
            store.update(job["id"], meta=json.dumps(meta, ensure_ascii=False))
        return ""
    try:
        result = result or store.load_result(job)
        meta["dav_raw"] = store.push_raw(d, job["name"], job["audio"])
        meta["dav_transcript"] = store.push_transcript(d, job["name"], result)
        for k in ("dav_error", "dav_tries", "dav_retry_at"):
            meta.pop(k, None)
        note = "已写进 WebDAV"
    except Exception as e:
        tries = int(meta.get("dav_tries") or 0) + 1
        at = dt.datetime.fromisoformat(store.now()) + dt.timedelta(seconds=_backoff(tries))
        meta.update(dav_error=f"{store.now()} {_short(str(e))}", dav_tries=tries,
                    dav_retry_at=at.isoformat(timespec="seconds"))
        note = f"WebDAV 没写成（第 {tries} 次），{at:%H:%M} 再试"
    meta.pop("dav_pending", None)
    store.update(job["id"], meta=json.dumps(meta, ensure_ascii=False))
    return note


def _unwritten(meta: dict) -> bool:
    return bool(meta.get("dav_pending") or meta.get("dav_error"))


def _due(meta: dict, now: dt.datetime) -> bool:
    if meta.get("dav_pending"):
        return True  # 服务半路停了、没来得及写的：不是失败，马上补
    if not meta.get("dav_error"):
        return False
    try:
        return dt.datetime.fromisoformat(meta["dav_retry_at"]) <= now
    except (KeyError, TypeError, ValueError):
        return True  # 旧版本记下的失败没有等待时间：补一次，失败了再按次数等


def adopt_old_failures() -> None:
    """旧版本把写 WebDAV 失败算成了任务失败；字其实转好了，改回完成，记成没写成，交给补写。"""
    for j in store.list_jobs(100000):
        if j["status"] == "failed" and "WebDAV" in (j["error"] or "") and store.load_result(j):
            meta = dict(j["meta"], dav_error="旧版本记成失败")
            store.update(j["id"], status="done", error=None, meta=json.dumps(meta, ensure_ascii=False))


def next_retry() -> dict | None:
    """该补写的一条：服务半路停了没写的先补，其次是没写成、等待时间已到的；同一类里先转完的先补。"""
    now = dt.datetime.now(dt.timezone.utc)
    due = [j for j in store.list_jobs(100000) if j["status"] == "done" and _due(j["meta"], now)]
    if store.dav() is None:  # 没配 WebDAV：没写成的也没处写，留着；不然会一刻不停地试，占满一个核（2026-12-22 试验容器里碰到过）
        due = [j for j in due if j["meta"].get("dav_pending")]
    due.sort(key=lambda j: (not j["meta"].get("dav_pending"), j["finished"] or ""))
    return due[0] if due else None


def _queued(jid: str) -> dict | None:
    job = store.get_job(jid)
    return job if job and _unwritten(job["meta"]) else None  # 补写时已经顺手写了的，跳过


def next_dav_job(wait: float = IDLE_WAIT) -> dict | None:
    """新转完的先写；没有新的，补一条；也没有该补的，等新的最多 wait 秒。"""
    try:
        return _queued(_DAV_Q.get_nowait())
    except queue.Empty:
        pass
    job = next_retry()
    if job:
        return job
    try:
        return _queued(_DAV_Q.get(timeout=wait))
    except queue.Empty:
        return None


def write_dav(job: dict) -> str:
    note = push_dav(job)
    if note:
        store.update(job["id"], progress=f"{(job['progress'] or '完成').split('；')[0]}；{note}")
    return note


def loop() -> None:
    try:
        STATE["gpu"] = M.gpu_check()
    except Exception as e:
        STATE["gpu_error"] = str(e)
        return  # 卡不对就不干活；/health 会报出来
    GPU.start_writer()
    GPU.load_voiceprints()
    try:
        GPU.load_aligner()
    except Exception as e:  # 用到时会再装一次；还不行，那条录音会报出来
        print(f"对时间的模型没装上：{e!r}", flush=True)
    store.requeue_running()
    from . import people
    from .live import LIVE

    for name in LIVE.recover():
        print(f"上次没开完的会 {name}，已经当成录音排队转", flush=True)
    try:
        import qwen_asr.inference.utils  # noqa: F401  先装进来：第一次要二十来秒，别等到转第一条时才装

        people.voices()  # 先算好放着，开会时不用等
    except Exception as e:
        print(f"没有预先准备好（用到时再说）：{e}", flush=True)
    while True:
        job = store.claim_next()
        if not job:
            time.sleep(2)
            continue
        STATE["current"] = job["id"]
        try:
            run_one(job)
        except Exception as e:
            store.update(job["id"], status="failed", finished=store.now(), error=f"{e}\n{traceback.format_exc()[-1500:]}")
        finally:
            STATE["current"] = None


def dav_loop() -> None:
    """一条一条写 WebDAV，挑哪条见 next_dav_job。"""
    try:
        adopt_old_failures()
    except Exception:
        pass
    while True:
        job = None
        try:
            job = next_dav_job()
            if job:
                write_dav(job)
        except Exception as e:  # push_dav 自己兜住了 WebDAV 的错；这里只防线程整个死掉，和同一条出错时空转
            if job:
                try:
                    store.update(job["id"], progress=f"完成；WebDAV 线程出错：{str(e)[:120]}")
                except Exception:
                    pass
            time.sleep(IDLE_WAIT)


def start() -> threading.Thread:
    threading.Thread(target=dav_loop, name="nekotoba-dav", daemon=True).start()
    t = threading.Thread(target=loop, name="nekotoba-worker", daemon=True)
    t.start()
    return t
