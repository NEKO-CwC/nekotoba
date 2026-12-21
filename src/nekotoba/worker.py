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
    d = store.dav()
    if d is not None:
        log("写 WebDAV")
        raw = store.push_raw(d, job["name"], job["audio"])
        tr = store.push_transcript(d, job["name"], result)
        meta = {**job["meta"], "dav_raw": raw, "dav_transcript": tr}
        store.update(jid, meta=json.dumps(meta, ensure_ascii=False))
    store.update(jid, status="done", finished=store.now(), progress=f"完成，用时 {st['total_s']:.0f} 秒")


def loop() -> None:
    try:
        STATE["gpu"] = M.gpu_check()
    except Exception as e:
        STATE["gpu_error"] = str(e)
        return  # 卡不对就不干活；/health 会报出来
    store.requeue_running()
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


def start() -> threading.Thread:
    t = threading.Thread(target=loop, name="nekotoba-worker", daemon=True)
    t.start()
    return t
