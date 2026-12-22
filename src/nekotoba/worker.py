"""转整条录音的两个线程（开会见 live.py）。显卡线程：从队列里一条一条取，写字 → 对时间 → 声纹 → 分人 → 存本地。
WebDAV 线程：显卡线程转完一条就交过来，这边写原始录音和文字稿。

写 WebDAV 不放在显卡线程里：一条 20 到 36 分钟的录音要写三四分钟，放在一起时显卡这段时间一直空着，
实测占了整批用时的三分之一。"""

from __future__ import annotations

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
    E = D.combine(*(M.embed(wav, ivs, name) for name in ("campplus", "eres2netv2")))
    st["embed_s"] = round(time.time() - t0, 1)
    log("分人")
    path, C = D.fit(us, E, **D.PARAMS)
    res = D.assemble(chunks, words, toks, text, starts, us, path, C)
    st["total_s"] = round(time.time() - t_all, 1)
    result = dict(
        format="nekotoba.transcript/1",
        name=job["name"],
        meta=job["meta"],
        duration_s=round(dur, 2),
        transcribed_at=store.now(),
        models=dict(asr="Qwen3-ASR-1.7B（vLLM，FP8）", aligner="Qwen3-ForcedAligner-0.6B", voiceprint=["campplus", "eres2netv2"]),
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
    _DAV_Q.put(jid)
    if job["meta"].get("meeting"):
        from .live import learn_names

        try:
            learned = learn_names(job, result)
            if learned:
                print(f"从这场会里记住的名字：{learned}", flush=True)
        except Exception as e:  # 字已经转好了，名字没记上不算失败
            print(f"这场会里的名字没记进人表：{e}", flush=True)


def push_dav(job: dict, result: dict | None = None) -> str:
    """原始录音和文字稿写进 WebDAV。失败不算任务失败：字已经转好了，记下来，空闲时再试。"""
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
        meta.pop("dav_error", None)
        note = "已写进 WebDAV"
    except Exception as e:
        meta["dav_error"] = f"{store.now()} {str(e)[:300]}"
        note = "WebDAV 没写成，过一会儿自动重试"
    meta.pop("dav_pending", None)
    store.update(job["id"], meta=json.dumps(meta, ensure_ascii=False))
    return note


def retry_dav() -> None:
    for j in store.list_jobs(100000):
        if j["status"] == "failed" and store.load_result(j) and "WebDAV" in (j["error"] or ""):
            store.update(j["id"], status="done", error=None)  # 旧版本把写 WebDAV 失败算成了任务失败；字其实转好了
            j = store.get_job(j["id"])
            j["meta"]["dav_error"] = "旧版本记成失败"
        if j["status"] == "done" and (j["meta"].get("dav_error") or j["meta"].get("dav_pending")):
            note = push_dav(j)
            store.update(j["id"], progress=f"完成；{note}")


def loop() -> None:
    try:
        STATE["gpu"] = M.gpu_check()
    except Exception as e:
        STATE["gpu_error"] = str(e)
        return  # 卡不对就不干活；/health 会报出来
    GPU.start_writer()
    GPU.load_voiceprints()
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
    """一条一条写 WebDAV。队列空了 30 秒、离上次补写过了 5 分钟，就补写一次以前没写成的和上次停在半路的。"""
    last_retry = 0.0
    while True:
        try:
            jid = _DAV_Q.get(timeout=30)
        except queue.Empty:
            if time.time() - last_retry > 300:
                last_retry = time.time()
                try:
                    retry_dav()
                except Exception:
                    pass
            continue
        job = store.get_job(jid)
        if not job:
            continue
        try:
            note = push_dav(job)
        except Exception as e:  # push_dav 自己兜住了 WebDAV 的错；这里只防线程整个死掉
            note = f"WebDAV 线程出错：{str(e)[:120]}"
        if note:
            store.update(jid, progress=f"{(job['progress'] or '完成').split('；')[0]}；{note}")


def start() -> threading.Thread:
    threading.Thread(target=dav_loop, name="nekotoba-dav", daemon=True).start()
    t = threading.Thread(target=loop, name="nekotoba-worker", daemon=True)
    t.start()
    return t
