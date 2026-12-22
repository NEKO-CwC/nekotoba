"""写字的进程：Qwen3-ASR（vLLM，权重压到 8 位）一直装在显卡上，主进程把声音送过来，字送回去。

单独一个进程：vLLM 死了只用重开它，不拖累主进程里的声纹、对时间和正在开的会。重开要一分半左右。

显存：gpu_memory_utilization 0.53 是整张卡的占比，管权重、缓存和它自己估的中途计算；真写起来还会多占约 0.6 GB。
WSL 里最高只能到 0.83。
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import threading
import time
from multiprocessing.connection import Client, wait

SR = 16000


def leave_with(engines: list) -> None:
    """算字的是 vLLM 自己再开的一个进程。它死了（2026-12-22：内存不够，被系统杀掉），这边不会跟着死：
    闲着时死的，之后每次都报错；正写着时死的，会一直等下去。所以盯着它，它一没就退，主进程才知道要重开一个再试。"""
    wait([p.sentinel for p in engines])
    print("vLLM 的引擎没了，写字进程也退出，等主进程重开", flush=True)
    os._exit(1)


def main() -> int:
    conn = Client(os.environ["NEKOTOBA_WRITER_SOCK"], authkey=bytes.fromhex(os.environ["NEKOTOBA_WRITER_KEY"]))
    t0 = time.time()
    try:
        import numpy as np
        from qwen_asr import Qwen3ASRModel

        from . import settings as S

        m = Qwen3ASRModel.LLM(
            model=os.path.join(S.MODELS, "Qwen", "Qwen3-ASR-1.7B"),
            quantization="fp8",
            gpu_memory_utilization=S.WRITER_GPU_SHARE,
            max_inference_batch_size=64,
            max_new_tokens=400,
            max_model_len=1536,
            max_num_seqs=4,
            max_num_batched_tokens=768,  # 和 1024 一样快；vLLM 给中途计算预留的少 0.2 GB，占比才能从 0.58 降到 0.53
            limit_mm_per_prompt={"audio": 1},
        )

        def write(clips, context):
            n = len(clips)
            return [r.text for r in m.transcribe(audio=[(c, SR) for c in clips], language=["Chinese"] * n, context=[context] * n)]

        write([np.random.default_rng(0).normal(scale=0.02, size=SR * 3).astype(np.float32)], "")
    except Exception as e:
        conn.send({"error": f"写字模型装不上：{e!r}"[:600]})
        return 1
    threading.Thread(target=leave_with, args=(multiprocessing.active_children(),), daemon=True).start()
    conn.send({"ready": True, "load_s": round(time.time() - t0, 1)})
    while True:
        try:
            clips, context = conn.recv()
        except (EOFError, OSError):
            return 0
        try:
            conn.send({"texts": write(clips, context)})
        except Exception as e:
            if type(e).__name__ == "EngineDeadError":  # 引擎没了，不是这一段的错：同样退，不报回去
                os._exit(1)
            conn.send({"error": repr(e)[:600]})


if __name__ == "__main__":
    sys.exit(main())
