"""写字的进程：Qwen3-ASR（vLLM，权重压到 8 位）一直装在显卡上，主进程把声音送过来，字送回去。

单独一个进程，是为了让显存能真正还回去：对时间的模型要 3.4 GB，和它放不进同一张 6 GB 的卡，
轮到对时间时整个关掉，用完再开（约 60 秒）。vLLM 的睡眠模式试过：睡着了还占 3.1 GB，不够让（2026-12-22）。

显存：gpu_memory_utilization 0.58 → 装好 3.6 GB。它写的是整张卡的占比，WSL 里最高只能到 0.83。
"""

from __future__ import annotations

import os
import sys
import time
from multiprocessing.connection import Client

SR = 16000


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
            max_num_batched_tokens=1024,
            limit_mm_per_prompt={"audio": 1},
        )

        def write(clips, context):
            n = len(clips)
            return [r.text for r in m.transcribe(audio=[(c, SR) for c in clips], language=["Chinese"] * n, context=[context] * n)]

        write([np.random.default_rng(0).normal(scale=0.02, size=SR * 3).astype(np.float32)], "")
    except Exception as e:
        conn.send({"error": f"写字模型装不上：{e!r}"[:600]})
        return 1
    conn.send({"ready": True, "load_s": round(time.time() - t0, 1)})
    while True:
        try:
            clips, context = conn.recv()
        except (EOFError, OSError):
            return 0
        try:
            conn.send({"texts": write(clips, context)})
        except Exception as e:
            conn.send({"error": repr(e)[:600]})


if __name__ == "__main__":
    sys.exit(main())
