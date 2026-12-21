"""视频任务的画面：清单的存取、和 docx 里的图对上、抽图到本机缓存。"""

from docx_builder import JPEG, PNG, VIDEO_ITEMS, VIDEO_LAB, make_video_docx
from fakes import FakeDav, FakeTingwu
from voicememo import docx_text, frames

RAW = "raw/2026/12/2026-12-09_1433_meeting_01_a9c07413.docx"
SIDE = "raw/2026/12/2026-12-09_1433_meeting_01_a9c07413.frames.json"


def test_sidecar_is_named_after_the_docx():
    assert frames.sidecar_rel(RAW) == SIDE
    assert frames.sidecar_rel("raw/2026/12/x_a9c07413_2.docx") == "raw/2026/12/x_a9c07413_2.frames.json"


def test_fmt_ms_matches_tingwu_segment_times():
    assert [frames.fmt_ms(x) for x in (1129, 140455, 3_599_999, 3_725_000)] == ["00:01", "02:20", "59:59", "01:02:05"]


def test_segment_at_is_the_last_segment_that_started():
    segs = [{"i": 1, "time": "00:12"}, {"i": 2, "time": "02:19"}, {"i": 3, "time": "01:00:00"}]
    assert [frames.segment_at(segs, ms) for ms in (1000, 12_000, 140_455, 3_599_000, 3_600_000, 9_000_000)] == [0, 1, 2, 2, 3, 3]
    assert frames.segment_at([], 5000) == 0


def test_sidecar_round_trip_and_garbage():
    side = frames.parse_sidecar(frames.make_sidecar("T9", VIDEO_LAB))
    assert side["transId"] == "T9" and side["version"] == 1 and side["fetchedAt"]
    assert [(f["index"], f["time"], f["summary"]) for f in side["frames"]] == [(f["index"], f["time"], f["summary"]) for f in VIDEO_LAB]
    assert frames.parse_sidecar(b"not json") is None
    assert frames.parse_sidecar(b'{"version": 1}') is None


def test_join_pairs_images_with_the_list_by_order():
    imgs = docx_text.images(make_video_docx(VIDEO_ITEMS))
    joined = frames.join(imgs, frames.parse_sidecar(frames.make_sidecar("T9", VIDEO_LAB)))
    assert [(f["n"], f["after_segment"], f["at"], f["time_ms"]) for f in joined] == [
        (1, 0, "00:01", 1129), (2, 2, "02:20", 140455), (3, 2, "03:12", 192000), (4, 3, "03:25", 205000),
    ]
    assert joined[1]["summary"] == "构建以朱仁平老师为核心的教育团队。" and joined[2]["summary"] == ""


def test_join_does_not_guess_when_the_counts_differ_or_there_is_no_list():
    imgs = docx_text.images(make_video_docx(VIDEO_ITEMS))
    short = frames.parse_sidecar(frames.make_sidecar("T9", VIDEO_LAB[:2]))
    for side in (short, None):
        joined = frames.join(imgs, side)
        assert [f["n"] for f in joined] == [1, 2, 3, 4] and all("at" not in f and "summary" not in f for f in joined)


def test_extract_writes_each_image_once_with_the_right_extension(tmp_path):
    data = make_video_docx(["发言人1   00:00", "好。", ("img", "a.jpeg"), ("img", "b.jpeg")], media={"a.jpeg": PNG, "b.jpeg": JPEG})
    joined = frames.join(docx_text.images(data), None)
    out = frames.extract(data, joined, tmp_path / "frames")
    assert [p["path"].rsplit("/", 1)[-1] for p in out] == ["f01.png", "f02.jpg"]  # 名字叫 .jpeg 的第一张实际是 PNG
    assert (tmp_path / "frames" / "f01.png").read_bytes() == PNG and (tmp_path / "frames" / "f02.jpg").read_bytes() == JPEG
    before = (tmp_path / "frames" / "f01.png").stat().st_mtime_ns
    frames.extract(data, joined, tmp_path / "frames")  # 已经有、大小也对：不重写
    assert (tmp_path / "frames" / "f01.png").stat().st_mtime_ns == before


def test_save_sidecar_for_a_video_once():
    dav, tw, lines = FakeDav(), FakeTingwu(b""), []
    tw.lab["T9"] = VIDEO_LAB
    data = make_video_docx(VIDEO_ITEMS)
    got = frames.save_sidecar(dav, tw, RAW, "T9", data, lines.append)
    assert got == {"rel": SIDE, "frames": 4}
    assert frames.parse_sidecar(dav.files[SIDE])["transId"] == "T9" and any("4 张画面" in x for x in lines)
    stored = dav.files[SIDE]
    tw.lab["T9"] = VIDEO_LAB[:2]  # 只增不改：已经有了就不动，也不再问听悟
    assert frames.save_sidecar(dav, tw, RAW, "T9", data, lines.append) is None
    assert dav.files[SIDE] == stored and tw.count("frames") == 1


def test_save_sidecar_is_for_video_exports_only(sample_docx):
    dav, tw = FakeDav(), FakeTingwu(b"")
    assert frames.save_sidecar(dav, tw, RAW, "T9", sample_docx, lambda *_: None) is None
    assert dav.files == {} and tw.count("frames") == 0


def test_a_missing_list_is_logged_not_raised():
    data, lines = make_video_docx(VIDEO_ITEMS), []
    dav, tw = FakeDav(), FakeTingwu(b"")
    tw.frames_error = RuntimeError("听悟 500")
    assert frames.save_sidecar(dav, tw, RAW, "T9", data, lines.append) is None
    assert dav.files == {} and "听悟 500" in lines[-1] and "voicememo import --trans-id T9" in lines[-1]
    tw.frames_error = None  # 听悟没给清单
    assert frames.save_sidecar(dav, tw, RAW, "T9", data, lines.append) is None
    assert dav.files == {} and "没有给画面清单" in lines[-1]


def test_a_list_that_does_not_match_the_images_is_still_kept_with_a_note():
    data, lines = make_video_docx(VIDEO_ITEMS), []
    dav, tw = FakeDav(), FakeTingwu(b"")
    tw.lab["T9"] = VIDEO_LAB[:2]
    assert frames.save_sidecar(dav, tw, RAW, "T9", data, lines.append)["frames"] == 2
    assert "4 张图，清单 2 张" in lines[-1]
