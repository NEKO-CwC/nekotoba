"""写完的字照词表再改一道。人名都是编的。"""

from collections import Counter

import pytest

pytest.importorskip("pypinyin")

from nekotoba.spelling import Speller, respell  # noqa: E402

ITEMS = [
    dict(term="李治聪"), dict(term="孙佳豪", keep=["孙家豪"]), dict(term="灾备"), dict(term="圆梦阁", heard=["原木格"], keep=["原木格外"]),
    dict(term="BobOS", heard=["八波OS", "鲍勃 OS"]), dict(term="PIKX"), dict(term="Claude"), dict(term="Claude Code", heard=["Cloud Code"]),
]


@pytest.mark.parametrize("text,want", [
    ("我跟李志聪说过，李治聪也知道。", "我跟李治聪说过，李治聪也知道。"),  # 同音；本来对的不动
    ("他在北京，消息在被人传。", "他在北京，消息在被人传。"),  # 两个字的不按读音改
    ("孙家豪是另一个人，孙嘉豪才是。", "孙家豪是另一个人，孙佳豪才是。"),  # keep 的不动
    ("缘梦格和原木格都是它，原木格外好看", "圆梦阁和圆梦阁都是它，原木格外好看"),  # 同音的；读音不一样、记过的；只是碰巧含着的不动
    ("装在八波 O S 上，还有鲍勃OS、八波OSX", "装在BobOS 上，还有BobOS、八波OSX"),  # 空格不管；字母是更长的词的一截，不动
    ("一个 P I K X，两个pikx", "一个 PIKX，两个PIKX"),
    ("打开 test.bobos.io，看 bobos.", "打开 test.bobos.io，看 BobOS."),  # 网址里的不动
    ("用 cloud code 写，claude  code 也行，Claude 也行", "用 Claude Code 写，Claude Code 也行，Claude 也行"),  # 先认长的
    ("", ""),
])
def test_text(text, want):
    assert Speller(ITEMS)(text)[0] == want


def test_a_rare_reading_in_the_word_list_counts():
    assert Speller([dict(term="陈佛祥")])("陈福祥、陈富祥")[0] == "陈佛祥、陈佛祥"  # 佛也读 fú
    assert Speller([dict(term="教指委")])("学校只有一个")[0] == "学校只有一个"  # 稿子里的字只按平常的读音算


def test_two_people_who_sound_the_same_are_both_left_alone():
    s = Speller([dict(term="孙佳豪"), dict(term="孙家豪")])
    assert s("孙佳豪和孙家豪")[0] == "孙佳豪和孙家豪"


def test_names_told_for_one_recording():
    text, n = Speller(ITEMS, ["王小茗", "李治聪"])("王晓明来了")
    assert (text, n) == ("王小茗来了", {"王晓明→王小茗": 1})
    assert Speller(ITEMS)("王晓明来了")[0] == "王晓明来了"


def test_a_whole_transcript():
    words = [[0.0, 0.2, "李", "S1"], [0.2, 0.4, "志", "S1"], [0.4, 0.6, "聪", "S1"], [0.6, 0.8, "用", "S1"], [1.0, 1.1, "八", "S2"], [1.1, 1.2, "波", "S2"],
             [1.2, 1.3, "O", "S2"], [1.3, 1.5, "S", "S2"], [1.5, 1.7, "吗", "S2"]]
    r = dict(chunks=[dict(index=0, start=0.0, end=2.0, text="李志聪用，八波 O S 吗？")], words=words,
             segments=[dict(i=1, speaker="S1", start=0.0, end=0.8, text="李志聪用，"), dict(i=2, speaker="S2", start=1.0, end=1.7, text="八波 O S 吗？")])
    s = Speller(ITEMS)
    assert respell(r, s) == Counter({"李志聪→李治聪": 1, "八波OS→BobOS": 1})
    assert r["chunks"][0]["text"] == "李治聪用，BobOS 吗？"
    assert [x["text"] for x in r["segments"]] == ["李治聪用，", "BobOS 吗？"]
    assert r["words"] == [[0.0, 0.2, "李", "S1"], [0.2, 0.4, "治", "S1"], [0.4, 0.6, "聪", "S1"], [0.6, 0.8, "用", "S1"], [1.0, 1.5, "BobOS", "S2"], [1.5, 1.7, "吗", "S2"]]
    assert r["respelled"] == {"李志聪→李治聪": 1, "八波OS→BobOS": 1}
    assert not respell(r, s) and r["respelled"]["李志聪→李治聪"] == 1  # 再改一遍，没有可改的


def test_words_that_hold_more_than_the_name():
    r = dict(chunks=[dict(index=0, start=0.0, end=2.0, text="找李志聪吧，在八波 O S上看")], segments=[],
             words=[[0.0, 0.5, "找李志"], [0.5, 0.9, "聪吧"], [1.0, 1.4, "在八波"], [1.4, 1.5, "O"], [1.5, 1.8, "S上看"]])
    respell(r, Speller(ITEMS))
    assert r["words"] == [[0.0, 0.5, "找李治"], [0.5, 0.9, "聪吧"], [1.0, 1.8, "在BobOS上看"]]


def test_two_wrong_words_close_together_stay_two_words():
    """改完变长的，不能把紧跟着的下一处也吞进来。"""
    sp = Speller([dict(term="BobOS", heard=["八OS"]), dict(term="李治聪")])
    words = [[0, 1, "八O", "S1"], [1, 2, "S好", "S1"], [2, 3, "八OS", "S2"], [3, 4, "和八OS，李志聪和八OS呢", "S1"], [4, 5, "嗯", "S2"]]
    r = dict(chunks=[dict(text="八OS好八OS和八OS，李志聪和八OS呢嗯。")], words=words, segments=[])
    n = respell(r, sp)
    assert [w[1:] for w in r["words"]] == [[2, "BobOS好", "S1"], [3, "BobOS", "S2"], [4, "和BobOS，李治聪和BobOS呢", "S1"], [5, "嗯", "S2"]]
    assert "".join(w[2] for w in r["words"]) + "。" == r["chunks"][0]["text"] and sum(n.values()) == 5
