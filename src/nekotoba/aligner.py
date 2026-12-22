"""对时间：每个词从哪一秒说到哪一秒（Qwen3-ForcedAligner-0.6B，transformers）。装在主进程里，一直留在卡上。

权重压成 8 位：每 64 个权重合用一个比例，存成 int8，算的时候还原成 16 位再乘（A2000 上直接用 int8 乘反而慢）。
不压占 1.75 GB，和写字的放不进同一张 6 GB 的卡，2026-12-22 以前每转一条录音都要把写字的关掉、算完再装回来，
一次一分多钟。压完占 0.92 GB，三个模型就都能留在卡上了。
和不压的逐词比（两条录音，7 万个词）：98% 的起止时间一模一样，99.7% 差不超过 0.08 秒（模型自己的最小刻度）。
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F

from . import settings as S

SR = 16000
GROUP = 64
DEV = "cuda:0"


def pack(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(行, 列) → int8 (行, 组, 64) 和每组的比例 (行, 组, 1)。一次压一万多行，免得中途占太多显存。"""
    qs, ks = [], []
    for part in w.split(16384):
        part = part.to(DEV).float().view(len(part), -1, GROUP)
        k = part.abs().amax(-1, keepdim=True).clamp(min=1e-9) / 127
        qs.append((part / k).round().to(torch.int8))
        ks.append(k.to(torch.bfloat16))
    return torch.cat(qs), torch.cat(ks)


class Linear8(torch.nn.Module):
    def __init__(self, m: torch.nn.Linear):
        super().__init__()
        q, k = pack(m.weight.data)
        self.register_buffer("q", q)
        self.register_buffer("k", k)
        self.bias = None if m.bias is None else torch.nn.Parameter(m.bias.data.to(DEV), requires_grad=False)

    def forward(self, x):
        return F.linear(x, (self.q.to(x.dtype) * self.k).flatten(1), self.bias)


class Embedding8(torch.nn.Module):
    def __init__(self, m: torch.nn.Embedding):
        super().__init__()
        q, k = pack(m.weight.data)
        self.register_buffer("q", q)
        self.register_buffer("k", k)

    def forward(self, i):
        return (self.q[i].to(self.k.dtype) * self.k[i]).flatten(-2)


def shrink(model: torch.nn.Module) -> None:
    """把大的权重换成 8 位的；卷积和归一化层很小，不动。"""
    for name, m in list(model.named_children()):
        if isinstance(m, torch.nn.Linear) and m.in_features % GROUP == 0:
            setattr(model, name, Linear8(m))
        elif isinstance(m, torch.nn.Embedding) and m.embedding_dim % GROUP == 0 and m.num_embeddings > 10000:
            setattr(model, name, Embedding8(m))
        else:
            shrink(m)


class Aligner:
    def __init__(self):
        from qwen_asr import Qwen3ForcedAligner

        from . import models as M

        M._patch_sdpa()
        self.m = Qwen3ForcedAligner.from_pretrained(
            os.path.join(S.MODELS, "Qwen", "Qwen3-ForcedAligner-0.6B"), dtype=torch.bfloat16, device_map="cpu", attn_implementation="sdpa"
        )
        shrink(self.m.model)
        self.m.model.to(DEV)
        self.m.device = torch.device(DEV)
        torch.cuda.empty_cache()

    def __call__(self, clip: np.ndarray, text: str) -> list[tuple[float, float, str]]:
        """一段声音和它的字 → [(起, 止, 词)]，秒，从这段的开头算。"""
        for again in (True, False):
            try:
                return [(x.start_time, x.end_time, x.text) for x in self.m.align(audio=(clip, SR), text=text, language="Chinese")[0]]
            except torch.OutOfMemoryError:  # 到了主进程的上限：把攒着没用的还回去再试一次
                torch.cuda.empty_cache()
                if not again:
                    raise
        raise AssertionError
