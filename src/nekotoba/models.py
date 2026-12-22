"""读声音，转整条录音（写字、对时间），算声纹。显卡怎么分见 gpu.py。

显存要在代码里设上限：Windows 驱动在显存不够时不报错，而是悄悄借内存、慢五十倍左右；
WSL2 里的 CUDA 走的是同一个驱动，所以容器里一样。
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np

from . import settings as S

SR = 16000


def load_audio(path: str) -> np.ndarray:
    """任意格式 → 16 kHz 单声道 float32。"""
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError("ffmpeg 读不了这个文件：" + out.stderr.decode(errors="replace")[-300:])
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def gpu_check() -> dict:
    """只许看到一张卡，名字里要有 NEKOTOBA_GPU_MATCH（默认 A2000）。不对就拒绝干活。"""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("容器里看不到显卡")
    n = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0)
    if n != 1:
        raise RuntimeError(f"看到了 {n} 张卡，只应看到一张；检查 CUDA_VISIBLE_DEVICES 和 compose 里的 device_ids")
    if S.GPU_MATCH and S.GPU_MATCH not in name:
        raise RuntimeError(f"看到的卡是 {name}，不是 {S.GPU_MATCH}")
    total = torch.cuda.get_device_properties(0).total_memory
    return dict(name=name, total_mb=round(total / 2**20))


def _cap(torch, mb: int) -> None:
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.98, mb * 2**20 / total), 0)


def _patch_sdpa() -> None:
    """GQA 走 SDPA 时在部分平台上会退到吃显存的实现；把 K/V 展开走省显存的内核。只改运行时。"""
    try:
        from transformers.integrations import sdpa_attention

        sdpa_attention.use_gqa_in_sdpa = lambda *a, **k: False
    except Exception:
        pass


def transcribe(wav: np.ndarray, context: str, log=print, spell=None) -> tuple[list[dict], list[list], dict]:
    """转整条录音：写字（30 秒一块，一次送 8 块），照词表改（spell），再量每个词的时间。开会时停在原地等。"""
    from qwen_asr.inference.utils import split_audio_into_chunks

    from .gpu import GPU

    st: dict = {}
    parts = split_audio_into_chunks(wav=wav, sr=SR, max_chunk_sec=30)
    t0 = time.time()
    chunks: list[dict] = []
    for i in range(0, len(parts), 8):
        GPU.wait_turn(log)
        group = parts[i: i + 8]
        for (w, off), text in zip(group, GPU.write([w for w, _ in group], context, whole=True)):
            chunks.append(dict(index=len(chunks), start=round(off, 3), end=round(off + len(w) / SR, 3), text=text))
        log(f"写字 {len(chunks)}/{len(parts)}")
    st["asr_s"] = round(time.time() - t0, 1)
    if spell:
        n: Counter = Counter()
        for c in chunks:
            c["text"], k = spell(c["text"])
            n += k
        st["respelled"] = dict(n)

    t0 = time.time()
    spans = [(int(round(off * SR)), int(round(off * SR)) + len(w)) for w, off in parts]
    r = GPU.align(wav, spans, [c["text"] for c in chunks], log)
    for x in r["bad"]:
        log(f"对时间失败 {x}")
    st.update(align_s=round(time.time() - t0, 1), align_failed_chunks=len(r["bad"]))
    return chunks, r["words"], st


EMBEDDERS = {
    "campplus": dict(
        dir="iic/speech_campplus_sv_zh-cn_16k-common",
        ckpt="campplus_cn_common.bin",
        obj="speakerlab.models.campplus.DTDNN.CAMPPlus",
        args={"feat_dim": 80, "embedding_size": 192},
    ),
    "eres2netv2": dict(
        dir="iic/speech_eres2netv2_sv_zh-cn_16k-common",
        ckpt="pretrained_eres2netv2.ckpt",
        obj="speakerlab.models.eres2net.ERes2NetV2.ERes2NetV2",
        args={"feat_dim": 80, "embedding_size": 192, "baseWidth": 26, "scale": 2, "expansion": 2},
    ),
}


def load_embedder(name: str):
    """3D-Speaker 官方的声纹模型，装上卡就一直留着。"""
    import torch

    if S.SPEAKERLAB not in sys.path:
        sys.path.insert(0, S.SPEAKERLAB)
    from speakerlab.utils.builder import dynamic_import

    cfg = EMBEDDERS[name]
    model = dynamic_import(cfg["obj"])(**cfg["args"])
    model.load_state_dict(torch.load(os.path.join(S.MODELS, cfg["dir"], cfg["ckpt"]), map_location="cpu", weights_only=True))
    return model.to("cuda:0").eval()


def batch_of(samples: int) -> int:
    """这么长的片段一批算几个：一批加起来不超过 24 秒的声音，显存才稳。"""
    return max(1, 24 * SR // max(samples, 1))


def fbanks(clips: list[np.ndarray]):
    """一批等长的片段 → (几个, 帧, 80)，和一个一个算的一样。

    接成一长条一次算完，再按片段取帧：每一帧只看自己那 25 毫秒，前后接着谁都不影响；跨在两个片段上的帧不要。"""
    import torch
    import torchaudio.compliance.kaldi as kaldi

    n, hop, win = len(clips[0]), SR // 100, SR // 40
    pad = -(-n // hop) * hop
    x = np.zeros((len(clips), pad), dtype=np.float32)
    x[:, :n] = np.stack(clips)
    f = kaldi.fbank(torch.from_numpy(x).to("cuda:0").view(1, -1), num_mel_bins=80, sample_frequency=SR, dither=0)
    m = 1 + (n - win) // hop
    f = torch.stack([f[k * pad // hop: k * pad // hop + m] for k in range(len(clips))])
    return f - f.mean(1, keepdim=True)


def embed(wav: np.ndarray, ivs: list[tuple[float, float]], min_dur: float = 0.30) -> np.ndarray:
    """整条录音分人用：每个时间窗一个 384 维的声纹；太短或算不出来的给全零。开会时停在原地等。

    一样长的窗凑成批算。一个一个算时显卡大半在等 CPU 发任务，占了转一条录音六成的时间
    （2026-12-22：21 分钟的录音 91 秒 → 14 秒，向量和分出来的人都和原来一样）。
    长短不同的不补零凑批：补了向量会变。"""
    from .gpu import GPU

    out = np.zeros((len(ivs), 384), dtype=np.float32)
    same: dict[int, list[tuple[int, int]]] = {}
    for k, (s, e) in enumerate(ivs):
        a, b = max(0, int(round(s * SR))), min(len(wav), int(round(e * SR)))
        if b - a >= min_dur * SR:  # 声纹按 10 毫秒一帧看，不满一帧的零头本来就不用；去掉零头，能凑到一起的更多
            same.setdefault((b - a - SR // 40) // (SR // 100) * (SR // 100) + SR // 40, []).append((k, a))
    for n, group in same.items():
        for i in range(0, len(group), batch_of(n)):
            GPU.wait_turn()
            part = group[i: i + batch_of(n)]
            try:
                out[[k for k, _ in part]] = GPU.voiceprints([wav[a: a + n] for _, a in part])
            except Exception:  # 这一批里有算不出来的：一个一个来，只丢坏的那个
                for k, a in part:
                    try:
                        out[k] = GPU.voiceprints([wav[a: a + n]])[0]
                    except Exception:
                        continue
    return out
