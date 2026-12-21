"""读听悟导出的原文 docx。

结构：第一段是标题（“任务名_原文”），第二段是日期时间，之后每段发言是一行
“发言人1   00:00”，下面跟正文。

视频任务的导出稿里，听悟按画面变化截的图嵌在对应发言之后（整屏截图，一张一个段落）。
`images()` 按文档顺序列出这些图和它们挂在第几段之后；图的格式按内容判断：导出稿里叫 .jpeg 的
文件实际是 PNG。
"""

from __future__ import annotations

import io
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_HEADER = re.compile(r"^(?P<speaker>\S[^\n]{0,20}?)\s+(?P<time>\d{1,2}:\d{2}(?::\d{2})?)$")
_DATE = re.compile(r"^\d{4}\s*[年/.-]\s*\d{1,2}\s*[月/.-]\s*\d{1,2}\s*日?$")  # “2026年11月30日 23:36”是日期行，不是发言
_MAGIC = ((b"\x89PNG\r\n\x1a\n", "png"), (b"\xff\xd8\xff", "jpeg"), (b"GIF8", "gif"))
_BY_SUFFIX = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".gif": "gif", ".webp": "webp"}


def is_docx(data: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return "word/document.xml" in z.namelist()
    except zipfile.BadZipFile:
        return False


def _text(p) -> str:
    parts = []
    for el in p.iter():
        if el.tag == f"{W}t":
            parts.append(el.text or "")
        elif el.tag == f"{W}tab":
            parts.append("\t")
        elif el.tag in (f"{W}br", f"{W}cr"):
            parts.append("\n")
    return "".join(parts).strip()


def _document(data: bytes):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return ET.fromstring(z.read("word/document.xml"))


def _header(text: str, started: bool):
    """这一行是不是“发言人  时间”：第一段之前出现的日期行不算。"""
    m = _HEADER.match(text)
    return m if m and not (not started and _DATE.match(m["speaker"])) else None


def paragraphs(data: bytes) -> list[str]:
    return [t for p in _document(data).iter(f"{W}p") if (t := _text(p))]


def segments(data: bytes) -> dict:
    head: list[str] = []
    segs: list[dict] = []
    current = None
    for text in paragraphs(data):
        m = _header(text, current is not None)
        if m:
            current = {"i": len(segs) + 1, "speaker": m["speaker"].strip(), "time": m["time"], "text": ""}
            segs.append(current)
        elif current is None:
            head.append(text)
        else:
            current["text"] = f"{current['text']}\n{text}" if current["text"] else text
    return {"title": head[0] if head else None, "date": head[1] if len(head) > 1 else None, "segments": segs}


def image_type(head: bytes, name: str = "") -> str:
    """按文件开头判断图片格式（png、jpeg、gif、webp）；认不出再看扩展名，都不行就是 bin。"""
    for magic, kind in _MAGIC:
        if head.startswith(magic):
            return kind
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return _BY_SUFFIX.get(posixpath.splitext(name)[1].lower(), "bin")


def images(data: bytes) -> list[dict]:
    """docx 里嵌的图，按文档顺序：n（从 1 起）、name（在 docx 里的路径）、type、size、after_segment。

    after_segment 是它前面最近一段发言的段号（和 segments() 的 i 一致）；0 表示在第一段发言之前。
    没有图（音频任务的导出稿）返回空列表。
    """
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ET.fromstring(z.read("word/document.xml"))
        try:
            rels = {
                r.get("Id"): r.get("Target")
                for r in ET.fromstring(z.read("word/_rels/document.xml.rels")).iter(f"{PKG}Relationship")
                if r.get("TargetMode") != "External"
            }
        except KeyError:
            return []
        out: list[dict] = []
        seg = 0
        for p in root.iter(f"{W}p"):
            if _header(_text(p), seg > 0):
                seg += 1
            for blip in p.iter(f"{A}blip"):
                target = rels.get(blip.get(f"{R}embed"))
                if not target:
                    continue
                name = target[1:] if target.startswith("/") else posixpath.normpath(posixpath.join("word", target))
                try:
                    info = z.getinfo(name)
                except KeyError:
                    continue
                with z.open(info) as f:
                    kind = image_type(f.read(12), name)
                out.append({"n": len(out) + 1, "name": name, "type": kind, "size": info.file_size, "after_segment": seg})
        return out


def image_bytes(data: bytes, name: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return z.read(name)
