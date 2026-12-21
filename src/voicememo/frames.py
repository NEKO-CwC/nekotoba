"""视频任务的“画面”：听悟按画面变化自动截的整屏图，加上它记的每张图在视频里的时间和摘要。

存放：
- 图本身嵌在 raw 的 docx 里（原样保存，不重复存）。读的时候从 docx 里抽出来放进本机缓存
  ~/.voicememo/cache/frames/<短ID>/f01.png …，格式按内容判断。
- 听悟另外记的画面清单（每张图的序号、视频里的时间点、摘要）存在 raw 里和 docx 同名的
  <名字>.frames.json，取回时存一次，只增不改。听悟的任务被删了，这份也还在。

读：把 docx 里的图和画面清单按顺序对上。两边数量不一样就只给图，不猜哪张对哪张。

注意：听悟的“摘要”是那段时间里说了什么的摘要，不是对画面内容的描述；图里有什么（页面、文字、
屏幕上的时钟）要自己看图。
"""

from __future__ import annotations

import json
import posixpath
from pathlib import Path

from . import docx_text, naming
from .ledger import now_iso

VERSION = 1
EXT = {"png": "png", "jpeg": "jpg", "gif": "gif", "webp": "webp"}
LOADING = (1, 5)  # 听悟的画面状态码：还在做。这时候导出的 docx 里可能还没有图，要等它做完再取回


def sidecar_rel(raw_rel: str) -> str:
    """raw 里 docx 的画面清单的路径：同目录、同名，.docx 换成 .frames.json。"""
    return posixpath.join(posixpath.dirname(raw_rel), naming.frames_name(posixpath.basename(raw_rel)))


def fmt_ms(ms: int | float) -> str:
    """毫秒 → 和听悟的段时间一样的写法：不到 1 小时 mm:ss，否则 hh:mm:ss。"""
    s = int(ms) // 1000
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _seconds(label: str) -> int:
    parts = [int(x) for x in label.split(":")]
    return parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0] * 3600 + parts[1] * 60 + parts[2]


def segment_at(segments: list[dict], ms: int | float) -> int:
    """视频里 ms 毫秒的时候，正在说的是第几段（最后一个开头不晚于它的段）；比第一段还早返回 0。"""
    found = 0
    for s in segments:
        if _seconds(s["time"]) * 1000 <= ms:
            found = s["i"]
        else:
            break
    return found


def make_sidecar(trans_id: str, lab: list[dict]) -> bytes:
    doc = {
        "version": VERSION,
        "source": "tingwu getAllLabInfo labPptInfo",
        "transId": trans_id,
        "fetchedAt": now_iso(),
        "frames": [
            {"index": f.get("index"), "id": f.get("id"), "time": f["time"], "summary": f.get("summary") or ""}
            for f in lab
        ],
    }
    return (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def parse_sidecar(data: bytes) -> dict | None:
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return doc if isinstance(doc, dict) and isinstance(doc.get("frames"), list) else None


def join(images: list[dict], sidecar: dict | None) -> list[dict]:
    """docx 里的图 + 画面清单 → 每张图一条：n、after_segment、type、size、image（docx 里的路径），
    对得上清单时再加 at（视频里的时间）、time_ms、summary。"""
    lab = (sidecar or {}).get("frames") or []
    paired = bool(lab) and len(lab) == len(images)
    out = []
    for k, img in enumerate(images):
        f = {"n": img["n"], "after_segment": img["after_segment"], "type": img["type"], "size": img["size"],
             "image": img["name"]}
        if paired:
            f.update(at=fmt_ms(lab[k]["time"]), time_ms=lab[k]["time"], summary=lab[k].get("summary") or "")
        out.append(f)
    return out


def extract(docx: bytes, frames: list[dict], dest: Path) -> list[dict]:
    """把这些图从 docx 里抽到 dest（已经有、大小也对的不重写），给每条加上 path。"""
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for f in frames:
        path = dest / f"f{f['n']:02d}.{EXT.get(f['type'], 'bin')}"
        if not path.exists() or path.stat().st_size != f["size"]:
            path.write_bytes(docx_text.image_bytes(docx, f["image"]))
        out.append({**f, "path": str(path)})
    return out


def still_loading(tingwu, trans_id: str) -> int | None:
    """听悟还在截画面就返回它的状态码，否则 None。查不到当作没在做：音频任务不需要这一步，不能因为它卡住。"""
    try:
        status = tingwu.frames_info(trans_id)["status"]
    except Exception:
        return None
    return status if status in LOADING else None


def save_sidecar(dav, tingwu, raw_rel: str, trans_id: str, docx: bytes, log=print) -> dict | None:
    """docx 里有画面、raw 里还没有画面清单时，向听悟要一份存进去。返回 {"rel", "frames"}，没存返回 None。

    取不到画面清单不算错：原文和图都已经在 raw 里了，日志里写明怎么补。
    """
    images = docx_text.images(docx)
    if not images:
        return None
    rel = sidecar_rel(raw_rel)
    if dav.stat(rel) is not None:
        return None
    try:
        lab = tingwu.frames(trans_id)
        if not lab:
            log(f"  听悟没有给画面清单（docx 里有 {len(images)} 张图）")
            return None
        data = make_sidecar(trans_id, lab)
        dav.put(rel, data, "application/json")
        after = dav.stat(rel)
        if after is None or after["size"] != len(data):
            raise RuntimeError(f"写进 WebDAV 后大小对不上：{rel}")
    except Exception as exc:
        log(f"  画面清单没存成（{exc}）。docx 里的图还在；之后运行 voicememo import --trans-id {trans_id} 补上")
        return None
    note = "" if len(lab) == len(images) else f"（docx 里 {len(images)} 张图，清单 {len(lab)} 张，读的时候对不上就只给图）"
    log(f"完成 {rel}（{len(lab)} 张画面）{note}")
    return {"rel": rel, "frames": len(lab)}
