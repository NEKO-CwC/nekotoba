"""对时间的进程：量出每个词的起止时间，跑完就退出，显存跟着还回去。
（原来在主进程里跑，队列空了以后 3.4 GB 一直不还。）

用法：python -m nekotoba.aligner <进.npz> <出.json>
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

SR = 16000


def main(src: str, dst: str) -> int:
    import torch
    from qwen_asr import Qwen3ForcedAligner

    from . import models as M
    from . import settings as S

    M._patch_sdpa()
    M._cap(torch, S.ALIGNER_CAP_MB)
    d = np.load(src)
    wav, spans, texts = d["wav"], d["spans"], json.loads(str(d["texts"]))
    al = Qwen3ForcedAligner.from_pretrained(
        os.path.join(S.MODELS, "Qwen", "Qwen3-ForcedAligner-0.6B"), dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
    )
    words, bad = [], []
    for k, ((a, b), text) in enumerate(zip(spans, texts)):
        if not text.strip():
            continue
        off = a / SR
        try:
            for x in al.align(audio=(wav[a:b], SR), text=text, language="Chinese")[0]:
                words.append([round(off + x.start_time, 3), round(off + x.end_time, 3), x.text])
        except Exception as e:  # 一块对不上不拖垮整条
            bad.append(f"第 {k} 块：{e!r}"[:200])
    peak = round(torch.cuda.max_memory_reserved() / 2**20)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(dict(words=words, bad=bad, peak_mb=peak), f, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
