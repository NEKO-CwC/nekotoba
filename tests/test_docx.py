import io
import zipfile

from docx_builder import JPEG, PNG, VIDEO_ITEMS, make_video_docx
from voicememo import docx_text


def make_docx(paragraphs: list[str]) -> bytes:
    body = "".join(f'<w:p><w:r><w:t xml:space="preserve">{p}</w:t></w:r></w:p>' for p in paragraphs)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", xml)
    return buf.getvalue()


def test_real_tingwu_export(sample_docx):
    doc = docx_text.segments(sample_docx)
    assert doc["title"] == "测试-browser-sessions-20261130-075119_原文"
    assert doc["date"] == "2026年11月30日 23:51"  # 日期行不能当成发言
    assert len(doc["segments"]) == 1
    s = doc["segments"][0]
    assert (s["i"], s["speaker"], s["time"]) == (1, "发言人1", "00:00")
    assert s["text"].startswith("大家好") and s["text"].endswith("谢谢大家。")


def test_several_speakers_and_paragraphs():
    data = make_docx(["会议_原文", "2026年12月01日 09:30", "发言人1   00:00", "第一句。", "第二句。", "张三   01:02:03", "好的。"])
    doc = docx_text.segments(data)
    assert doc["date"] == "2026年12月01日 09:30"
    assert [(s["i"], s["speaker"], s["time"], s["text"]) for s in doc["segments"]] == [
        (1, "发言人1", "00:00", "第一句。\n第二句。"),
        (2, "张三", "01:02:03", "好的。"),
    ]


def test_is_docx(sample_docx):
    assert docx_text.is_docx(sample_docx)
    assert not docx_text.is_docx(b"<html>link expired</html>")


def test_images_come_with_position_type_and_size():
    data = make_video_docx(VIDEO_ITEMS)
    imgs = docx_text.images(data)
    assert [(i["n"], i["after_segment"], i["type"], i["name"]) for i in imgs] == [
        (1, 0, "png", "word/media/image1.jpeg"),  # 第一段发言之前（日期行不算发言）
        (2, 2, "png", "word/media/image2.jpeg"),
        (3, 2, "png", "word/media/image3.jpeg"),  # 同一段发言里换了两次画面
        (4, 3, "png", "word/media/image4.jpeg"),
    ]
    assert all(i["size"] == len(PNG) for i in imgs)
    doc = docx_text.segments(data)  # 图不影响读文字
    assert doc["date"] == "2026年12月09日 14:33"
    assert [(s["i"], s["time"], s["text"]) for s in doc["segments"]] == [
        (1, "00:12", "张志成。"), (2, "02:19", "对，在这儿，就这个地方头像。"), (3, "03:20", "好的。"),
    ]


def test_image_type_comes_from_the_content_not_the_name():
    data = make_video_docx(["发言人1   00:00", "好。", ("img", "a.png"), ("img", "b.jpeg")], media={"a.png": JPEG, "b.jpeg": PNG})
    assert [(i["name"], i["type"]) for i in docx_text.images(data)] == [("word/media/a.png", "jpeg"), ("word/media/b.jpeg", "png")]
    assert docx_text.image_type(b"RIFF\0\0\0\0WEBPVP8 ") == "webp"
    assert docx_text.image_type(b"????", "x.gif") == "gif"  # 认不出内容才看扩展名
    assert docx_text.image_type(b"????", "x.dat") == "bin"


def test_no_images_in_an_audio_export(sample_docx):
    assert docx_text.images(sample_docx) == []
    assert docx_text.images(make_docx(["标题", "发言人1   00:00", "好。"])) == []  # 连关系文件都没有


def test_image_bytes_round_trip():
    data = make_video_docx(VIDEO_ITEMS, media={"image2.jpeg": JPEG})
    img = docx_text.images(data)[1]
    assert img["type"] == "jpeg" and docx_text.image_bytes(data, img["name"]) == JPEG
