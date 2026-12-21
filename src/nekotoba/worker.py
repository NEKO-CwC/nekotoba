"""唯一碰显卡的线程：从队列里一条一条取，写字 → 对时间 → 声纹 → 分人 → 存本地 → 写 WebDAV。"""

from __future__ import annotations

import json
import threading
import time
import traceback

from . import diarize as D
from . import models as M
from . import store

STATE = {"gpu": None, "gpu_error": None, "current": None}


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
        models=dict(asr="Qwen3-ASR-1.7B", aligner="Qwen3-ForcedAligner-0.6B", voiceprint=["campplus", "eres2netv2"]),
        params=D.PARAMS,
        glossary=dict(terms=len(terms), sha=gsha, source=gsrc),
        chunks=chunks,
        **res,
        stats=st,
    )
    p = store.save_result(jid, result)
    store.update(jid, result=str(p))
    store.update(jid, status="done", finished=store.now(), progress=f"完成，用时 {st['total_s']:.0f} 秒")
    log_dav = push_dav(store.get_job(jid), result)
    if log_dav:
        store.update(jid, progress=f"完成，用时 {st['total_s']:.0f} 秒；{log_dav}")


def push_dav(job: dict, result: dict | None = None) -> str:
    """原始录音和文字稿写进 WebDAV。失败不算任务失败：字已经转好了，记下来，空闲时再试。"""
    d = store.dav()
    if d is None:
        return ""
    meta = dict(job["meta"])
    try:
        result = result or store.load_result(job)
        meta["dav_raw"] = store.push_raw(d, job["name"], job["audio"])
        meta["dav_transcript"] = store.push_transcript(d, job["name"], result)
        meta.pop("dav_error", None)
        note = "已写进 WebDAV"
    except Exception as e:
        meta["dav_error"] = f"{store.now()} {str(e)[:300]}"
        note = "WebDAV 没写成，空闲时会自动重试"
    store.update(job["id"], meta=json.dumps(meta, ensure_ascii=False))
    return note


def retry_dav() -> None:
    for j in store.list_jobs(100000):
        if j["status"] == "failed" and store.load_result(j) and "WebDAV" in (j["error"] or ""):
            store.update(j["id"], status="done", error=None)  # 旧版本把写 WebDAV 失败算成了任务失败；字其实转好了
            j = store.get_job(j["id"])
            j["meta"]["dav_error"] = "旧版本记成失败"
        if j["status"] == "done" and j["meta"].get("dav_error"):
            note = push_dav(j)
            store.update(j["id"], progress=f"完成；{note}")


def loop() -> None:
    try:
        STATE["gpu"] = M.gpu_check()
    except Exception as e:
        STATE["gpu_error"] = str(e)
        return  # 卡不对就不干活；/health 会报出来
    store.requeue_running()
    last_retry = 0.0
    while True:
        job = store.claim_next()
        if not job:
            if time.time() - last_retry > 300:  # 空闲时每 5 分钟补写一次没写进 WebDAV 的
                last_retry = time.time()
                try:
                    retry_dav()
                except Exception:
                    pass
            time.sleep(2)
            continue
        STATE["current"] = job["id"]
        try:
            run_one(job)
        except Exception as e:
            store.update(job["id"], status="failed", finished=store.now(), error=f"{e}\n{traceback.format_exc()[-1500:]}")
        finally:
            STATE["current"] = None


def start() -> threading.Thread:
    t = threading.Thread(target=loop, name="nekotoba-worker", daemon=True)
    t.start()
    return t
