"""模型把词表念出来、写到一半就停的时候：那一段重写，别的段不动。"""

import numpy as np
import pytest

pytest.importorskip("starlette")

from nekotoba.gpu import SR, Gpu, echoes, halves, stopped  # noqa: E402

WORDS = "张三、李四、王五、某某 平台、甲网、乙云"


class Conn:
    """假的写字进程：带词表时，第 bad 段念词表；不带词表时照实写。"""

    def __init__(self, bad):
        self.bad, self.calls = bad, []

    def send(self, msg):
        clips, ctx = msg
        self.calls.append((len(clips), ctx))
        self.reply = [f"{ctx}。" if ctx and int(c[0]) in self.bad else f"第{int(c[0])}段说的话" for c in clips]

    def recv(self):
        return {"texts": self.reply}


def gpu(bad):
    g = Gpu()
    g._conn = Conn(bad)
    g.ready.set()
    return g


def test_echoed_clips_are_rewritten_without_the_words():
    g = gpu({1, 3})
    out = g.write([np.full(4, i, dtype=np.float32) for i in range(5)], WORDS)
    assert out == [f"第{i}段说的话" for i in range(5)]
    assert g._conn.calls == [(5, WORDS), (2, "")]


def test_nothing_is_written_twice_when_there_is_no_echo():
    g = gpu(set())
    g.write([np.zeros(4, dtype=np.float32)], WORDS)
    assert g._conn.calls == [(1, WORDS)]
    assert g.write([], WORDS) == []


def test_a_clip_that_stops_halfway_is_written_again_in_two():
    # 每段 10 秒，4.2 到 4.4 秒没声音，前后音量不同，好认出是哪一半：整段写成什么、前半写成什么、后半写成什么
    said = [("都说完了。", "用", "不上"), ("他说那个，你", "他说那个，你先别急。", "明天再去。"), ("好的，我", "好的，", "我"), ("", "嗯。", "嗯。"),
            ("一个是后台录入，一个是李四上传，就这两个。如果", "一个是后台录入，", "一个是里四上传，就这两个。如果。")]
    clips = [np.full(10 * SR, i + 1.0, dtype=np.float32) for i in range(len(said))]
    for c in clips:
        c[int(4.3 * SR):] += 0.5
        c[int(4.2 * SR): int(4.4 * SR)] = 0
    a, b = halves(clips[0])
    assert 4.2 <= len(a) / SR <= 4.4 and len(a) + len(b) == len(clips[0])

    def send(msg):
        g._conn.calls.append((len(msg[0]), msg[1]))
        g._conn.reply = [said[int(c.max()) - 1][0 if len(c) == 10 * SR else 1 if c.max() % 1 == 0 else 2] for c in msg[0]]

    g = gpu(set())
    g._conn.send = send
    want = ["都说完了。", "他说那个，你先别急。明天再去。", "好的，我", "", said[4][0]]  # 明显更全的才换
    assert g.write(clips, WORDS, whole=True) == want and g._conn.calls == [(5, WORDS), (6, "")]
    assert g.write(clips, "", whole=True) == want  # 没有词表也会停在半路
    g._conn.calls.clear()
    assert g.write(clips, WORDS)[1] == "他说那个，你" and len(g._conn.calls) == 1  # 开会：不看，不多花时间
    assert not stopped("真的吗？") and not stopped("好。 ") and stopped("或者是说，或者是")


def test_long_word_list_is_cut_before_the_check(monkeypatch):
    from nekotoba import settings

    monkeypatch.setattr(settings, "CONTEXT_CHARS", 9)
    g = gpu({0})
    assert g.write([np.zeros(4, dtype=np.float32)], WORDS) == ["第0段说的话"]
    assert g._conn.calls == [(1, WORDS[:9]), (1, "")]


@pytest.mark.parametrize("text,want", [
    (WORDS + "。", True),
    ("嗯，李四、王五、某某平台、", True),  # 只念了一截，空格也可能不一样
    ("张三和李四都来了，王五没来，甲网也没人管。", False),
    ("张三、王五、李四三个人。", False),  # 真有人这样数，顺序不是词表的
    ("", False),
])
def test_what_counts_as_an_echo(text, want):
    assert echoes(text, WORDS) is want


def test_short_lists():
    assert not echoes("张三", "张三")
    assert echoes("张三、李四。", "张三、李四")
    assert not echoes("随便说点什么", "")
