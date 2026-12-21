"""测试用：拼一份带图的听悟原文 docx（结构和 2026-12-09 实测导出的视频任务一样：图是整段落里的 DrawingML）。"""

import io
import zipfile

PNG = b"\x89PNG\r\n\x1a\n" + b"png-body-" * 4
JPEG = b"\xff\xd8\xff\xe0" + b"jpeg-body-" * 4

_NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
)
_IMAGE_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"


def make_video_docx(items: list, media: dict[str, bytes] | None = None) -> bytes:
    """items：字符串是一个文字段落；("img", "image1.jpeg") 是一个嵌图的段落（图的内容取 media 里同名的）。
    media 没给的图默认是 PNG 内容（和真的导出稿一样：名字叫 .jpeg，内容是 PNG）。"""
    media = dict(media or {})
    body, rels = [], []
    for item in items:
        if isinstance(item, str):
            body.append(f'<w:p><w:r><w:t xml:space="preserve">{item}</w:t></w:r></w:p>')
            continue
        _, name = item
        media.setdefault(name, PNG)
        rid = f"rId{len(rels) + 1}"
        rels.append(f'<Relationship Id="{rid}" Type="{_IMAGE_REL}" Target="media/{name}"/>')
        body.append(
            '<w:p><w:r><w:drawing><wp:inline><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic><pic:blipFill><a:blip r:embed="{rid}"/></pic:blipFill></pic:pic></a:graphicData></a:graphic></wp:inline>'
            "</w:drawing></w:r></w:p>"
        )
    document = f'<?xml version="1.0" encoding="UTF-8"?><w:document {_NS}><w:body>{"".join(body)}</w:body></w:document>'
    rel_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{"".join(rels)}</Relationships>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", document)
        z.writestr("word/_rels/document.xml.rels", rel_xml)
        for name, data in media.items():
            z.writestr(f"word/media/{name}", data)
    return buf.getvalue()


# 像 meeting_01 的结构：标题、日期、开头一张图，两段发言，第二段发言里换了两次画面，最后一段发言后又一张
VIDEO_ITEMS = [
    "meeting_01_原文", "2026年12月09日 14:33", ("img", "image1.jpeg"),
    "发言人1   00:12", "张志成。",
    "发言人2   02:19", "对，在这儿，就这个地方头像。", ("img", "image2.jpeg"), ("img", "image3.jpeg"),
    "发言人1   03:20", "好的。", ("img", "image4.jpeg"),
]
# 听悟的画面清单（tingwu.frames 的返回）：和上面四张图一一对应，time 是毫秒
VIDEO_LAB = [
    {"index": 1, "id": 11, "time": 1129, "summary": "系统功能精简与角色统一。"},
    {"index": 2, "id": 12, "time": 140455, "summary": "构建以朱仁平老师为核心的教育团队。"},
    {"index": 3, "id": 13, "time": 192000, "summary": ""},
    {"index": 4, "id": 14, "time": 205000, "summary": "确认测试日期。"},
]
