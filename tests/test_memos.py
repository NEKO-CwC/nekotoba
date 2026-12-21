import datetime as dt
import sqlite3

import pytest

from voicememo import memos

UTC = dt.timezone.utc


def make_db(root, rows):
    con = sqlite3.connect(root / "CloudRecordings.db")
    con.execute(
        "create table ZCLOUDRECORDING (Z_PK integer primary key, ZUNIQUEID varchar, ZENCRYPTEDTITLE varchar, "
        "ZDATE timestamp, ZDURATION float, ZPATH varchar, ZEVICTIONDATE timestamp)"
    )
    con.executemany(
        "insert into ZCLOUDRECORDING (ZUNIQUEID, ZENCRYPTEDTITLE, ZDATE, ZDURATION, ZPATH, ZEVICTIONDATE) values (?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.commit()
    con.close()


def core(t: dt.datetime) -> float:
    return t.timestamp() - memos.CORE_DATA_EPOCH


def test_load_reads_time_title_path_and_deleted(tmp_path):
    late = dt.datetime(2025, 12, 30, 23, 54, tzinfo=UTC)
    early = dt.datetime(2025, 12, 29, 14, 15, tzinfo=UTC)
    make_db(tmp_path, [
        ("B-UID", "  ", core(late), 61.5, "20260101 075400-ABCD.m4a", None),
        ("A-UID", "Home", core(early), 12.0, "/old/abs/path/20251229 221500-1234.m4a", 790000000.0),
        ("C-UID", "没有文件", core(early), 1.0, None, None),
    ])
    recs = memos.load(tmp_path)
    assert [r.uid for r in recs] == ["A-UID", "B-UID"]  # 按时间排；没有音频文件的不算
    a, b = recs
    assert a.start == early and a.deleted and a.path == tmp_path / "20251229 221500-1234.m4a"
    assert b.start == late and b.title == "录音" and b.duration == 61.5 and not b.deleted


def test_missing_db_is_a_clear_error(tmp_path):
    with pytest.raises(memos.MemosError, match="找不到"):
        memos.load(tmp_path)


def test_short_id_is_first_8_hex_lowercase():
    r = memos.Recording(uid="0B9F3C2A-1111-2222-3333-444455556666", title="", start=dt.datetime.now(UTC), duration=1, path=None)
    assert r.short == "0b9f3c2a"
