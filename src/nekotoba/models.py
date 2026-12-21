"""装模型、跑模型。全部在 worker 线程里用，同一时间只装一个大模型。

显存要在代码里设上限：Windows 驱动在显存不够时不报错，而是悄悄借内存、慢五十倍左右；
WSL2 里的 CUDA 走的是同一个驱动，所以容器里一样。
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import time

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


def _free(torch) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _patch_sdpa() -> None:
    """GQA 走 SDPA 时在部分平台上会退到吃显存的实现；把 K/V 展开走省显存的内核。只改运行时。"""
    try:
        from transformers.integrations import sdpa_attention

        sdpa_attention.use_gqa_in_sdpa = lambda *a, **k: False
    except Exception:
        pass


def transcribe(wav: np.ndarray, context: str, log=print) -> tuple[list[dict], list[list], dict]:
    """Qwen3-ASR 写字（30 秒一块），再用 Qwen3-ForcedAligner 量每个词的时间。两个模型分两趟装。"""
    import torch
    from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner
    from qwen_asr.inference.utils import split_audio_into_chunks

    _patch_sdpa()
    _cap(torch, S.VRAM_CAP_MB)
    st: dict = {}
    parts = split_audio_into_chunks(wav=wav, sr=SR, max_chunk_sec=30)
    t0 = time.time()
    m = Qwen3ASRModel.from_pretrained(
        os.path.join(S.MODELS, "Qwen", "Qwen3-ASR-1.7B"),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        max_inference_batch_size=S.ASR_BATCH,
        max_new_tokens=768,
    )
    m.processor.tokenizer.padding_side = "left"  # 几块一起生成时短的那块要在左边补齐
    st["asr_load_s"] = round(time.time() - t0, 1)
    st["asr_batch"] = S.ASR_BATCH
    t0 = time.time()
    chunks = []
    B = max(1, S.ASR_BATCH)
    for i in range(0, len(parts), B):
        group = parts[i : i + B]
        rs = m.transcribe(audio=[(w, SR) for w, _ in group], language=["Chinese"] * len(group), context=[context] * len(group))
        for k, ((w, off), r) in enumerate(zip(group, rs), start=i):
            chunks.append(dict(index=k, start=round(off, 3), end=round(off + len(w) / SR, 3), text=r.text))
        if (i // B) % max(1, 10 // B) == 0:
            log(f"写字 {min(i + B, len(parts))}/{len(parts)}")
    st["asr_s"] = round(time.time() - t0, 1)
    st["asr_peak_mb"] = round(torch.cuda.max_memory_reserved() / 2**20)
    del m
    _free(torch)

    t0 = time.time()
    al = Qwen3ForcedAligner.from_pretrained(
        os.path.join(S.MODELS, "Qwen", "Qwen3-ForcedAligner-0.6B"),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    words, bad = [], 0
    for (w, off), c in zip(parts, chunks):
        if not c["text"].strip():
            continue
        try:
            for x in al.align(audio=(w, SR), text=c["text"], language="Chinese")[0]:
                words.append([round(off + x.start_time, 3), round(off + x.end_time, 3), x.text])
        except Exception as e:  # 一块对不上不拖垮整条
            bad += 1
            log(f"对时间失败 第 {c['index']} 块：{repr(e)[:160]}")
    st["align_s"] = round(time.time() - t0, 1)
    st["align_peak_mb"] = round(torch.cuda.max_memory_reserved() / 2**20)
    st["align_failed_chunks"] = bad
    del al
    _free(torch)
    return chunks, words, st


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


def embed(wav: np.ndarray, ivs: list[tuple[float, float]], name: str, min_dur: float = 0.30) -> np.ndarray:
    """3D-Speaker 官方的声纹模型，每个时间窗出一个 192 维单位向量；太短或算不出来的给全零。"""
    import torch

    if S.SPEAKERLAB not in sys.path:
        sys.path.insert(0, S.SPEAKERLAB)
    from speakerlab.process.processor import FBank
    from speakerlab.utils.builder import dynamic_import

    cfg = EMBEDDERS[name]
    _cap(torch, S.VRAM_CAP_MB)
    model = dynamic_import(cfg["obj"])(**cfg["args"])
    state = torch.load(os.path.join(S.MODELS, cfg["dir"], cfg["ckpt"]), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to("cuda:0").eval()
    fbank = FBank(80, sample_rate=SR, mean_nor=True)
    out = np.zeros((len(ivs), 192), dtype=np.float32)
    with torch.inference_mode():
        for k, (s, e) in enumerate(ivs):
            seg = wav[max(0, int(round(s * SR))) : min(len(wav), int(round(e * SR)))]
            if len(seg) < min_dur * SR:
                continue
            try:
                x = torch.from_numpy(np.ascontiguousarray(seg)).to("cuda:0").unsqueeze(0)
                v = model(fbank(x).unsqueeze(0)).squeeze(0).float().cpu().numpy()
            except Exception:
                continue
            if np.all(np.isfinite(v)):
                out[k] = v / max(float(np.linalg.norm(v)), 1e-12)
    del model
    _free(torch)
    return out
