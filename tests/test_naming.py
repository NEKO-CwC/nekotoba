import datetime as dt

from voicememo import naming

UTC = dt.timezone.utc
BJ = "Asia/Shanghai"


def test_year_end_recordings_use_calendar_year_in_beijing_time():
    # 这两条在语音备忘录的文件名里写成了 2026 年（按周计的年份），实际是 2025 年 12 月底
    a = dt.datetime(2025, 12, 30, 23, 54, tzinfo=UTC)
    b = dt.datetime(2025, 12, 29, 14, 15, tzinfo=UTC)
    assert naming.base_name(a, "Home", "abcd1234", BJ) == "2025-12-31_0754_Home_abcd1234"
    assert naming.raw_path(b, "Home", "abcd1234", BJ) == "raw/2025/12/2025-12-29_2215_Home_abcd1234.docx"


def test_month_follows_beijing_date_not_utc():
    t = dt.datetime(2026, 11, 30, 16, 30, tzinfo=UTC)  # 北京时间 12 月 1 日 00:30
    assert naming.raw_path(t, "x", "0b9f3c2a", BJ) == "raw/2026/12/2026-12-01_0030_x_0b9f3c2a.docx"


def test_clean_title():
    assert naming.clean_title('a/b:c*d?"e<f>g|h') == "a b c d e f g h"
    assert naming.clean_title("  多个   空格\t和\n换行  ") == "多个 空格 和 换行"
    assert naming.clean_title("...") == "录音"
    assert naming.clean_title("") == "录音"
    long = "Shanghai Pudong International Airport Terminal 2 Departure Hall"
    assert len(naming.clean_title(long)) <= 40 and not naming.clean_title(long).endswith(" ")


def test_short_id_of():
    assert naming.short_id_of("2026-11-30_2318_标题_abcd1234.docx") == "abcd1234"
    assert naming.short_id_of("2026-11-30_2318_标题_abcd1234_2.docx") == "abcd1234"  # 手动改名留的副本
    assert naming.short_id_of("整理笔记.docx") is None
    assert naming.short_id_of("2026-11-30_2318_标题_ABCD1234.docx") is None
