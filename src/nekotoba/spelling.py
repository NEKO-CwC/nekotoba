"""写完的字，照词表再改一道。

词表喂给写字模型只是提示：读音一模一样的名字，声音帮不上忙，它还是会写成常见的那种（2026-12-22 实测：一个名字在词表里一直是对的，
58 条录音里写对 18 次、写成同音的另一个 20 次；另一个名字 6 次全错）。这里按规矩改，只认词表这一张：

- 读音一样、字不一样的，改成词表里的写法。只管三个字以上的：两个字的撞音太多（"在北""在被"都和"灾备"同音）。
- 带字母的词，字母一样、只是多了空格或大小写不同的，也改。
- 读音不一样、但总被听成那样的，记在词条的 heard 里，见到就改。
- 词条的 keep 是不许动的写法：另有其人、还没问清，或者只是碰巧含着错的那几个字（"原木格外好"）。词表里自己就有的词也不动。
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from functools import lru_cache

MIN_SOUND = 3  # 几个字以上才按读音改
_HAN = re.compile(r"[\u4e00-\u9fff]")
_ABC = "A-Za-z0-9"


@lru_cache(None)
def _sound(c: str) -> str:
    """一个字平常的读音，不带声调；不是汉字给空。"""
    from pypinyin import lazy_pinyin

    return lazy_pinyin(c)[0] if _HAN.match(c) else ""


@lru_cache(None)
def _sounds(c: str) -> frozenset[str]:
    """一个字的所有读音：词表里的名字用的可能是少见的那个。"""
    from pypinyin import Style, pinyin

    return frozenset(pinyin(c, style=Style.NORMAL, heteronym=True)[0])


def _loose(s: str) -> re.Pattern:
    """同样的字：中间有没有空格、大小写怎样都算。字母不能是一个更长的词或网址的一截。"""
    s = "".join(s.split())
    head = f"(?<![{_ABC}.])" if re.match(f"[{_ABC}]", s) else ""
    tail = f"(?![{_ABC}]|\\.[A-Za-z])" if re.search(f"[{_ABC}]$", s) else ""
    return re.compile(head + r"\s*".join(map(re.escape, s)) + tail, re.I)


class Speller:
    def __init__(self, items: list[dict], names: Iterable[str] = ()):
        """items：词表的词条；names：只在这一条录音里算数的名字（他说的参会人）。"""
        terms = list(dict.fromkeys(t for t in [x["term"].strip() for x in items] + [n.strip() for n in names] if t))
        self.terms = set(terms)
        self.keep = [_loose(k) for x in items for k in x.get("keep") or [] if k.strip()]
        self.loose = [(_loose(h), x["term"].strip()) for x in items for h in x.get("heard") or [] if h.strip()]
        self.loose += [(_loose(t), t) for t in terms if re.search("[A-Za-z]", t)]
        self.by_sound: dict[str, list[tuple[list[frozenset[str]], str]]] = {}
        for t in terms:
            if len(t) >= MIN_SOUND and all(_HAN.match(c) for c in t):
                sets = [_sounds(c) for c in t]
                for first in sets[0]:
                    self.by_sound.setdefault(first, []).append((sets, t))

    def find(self, text: str) -> list[tuple[int, int, str]]:
        """要改的地方：[起, 止, 改成什么]，按先后排，互不重叠；同一处先认长的。"""
        hits = [(m.start(), m.end(), t) for p, t in self.loose for m in p.finditer(text)]
        snd = [_sound(c) for c in text] if self.by_sound else []
        for i, s in enumerate(snd):
            for sets, t in self.by_sound.get(s, ()) if s else ():
                if i + len(t) <= len(snd) and all(snd[i + k] in sets[k] for k in range(1, len(t))):
                    hits.append((i, i + len(t), t))
        hits = [h for h in hits if text[h[0]: h[1]] not in self.terms]
        if not hits:
            return []
        keep = [m.span() for p in self.keep for m in p.finditer(text)]
        hits = [h for h in hits if not any(x < h[1] and y > h[0] for x, y in keep)]
        right = [(m.start(), m.end()) for t in self.terms for m in re.finditer(re.escape(t), text)]  # 已经写对的，不许拆开
        out: list[tuple[int, int, str]] = []
        for a, b, t in sorted(hits, key=lambda h: (h[0], h[0] - h[1])):
            if out and a < out[-1][1]:
                continue
            if any(x < b and y > a and not (a <= x and y <= b) for x, y in right):
                continue
            out.append((a, b, t))
        return out

    def __call__(self, text: str) -> tuple[str, Counter]:
        """改好的字，和改了什么：{"错的→对的": 几处}。"""
        out, last, n = [], 0, Counter()
        for a, b, t in self.find(text):
            n[f"{''.join(text[a:b].split())}→{t}"] += 1
            out += [text[last:a], t]
            last = b
        return "".join(out) + text[last:], n


def respell(result: dict, speller: Speller) -> Counter:
    """一份转好的文字稿照词表改一遍（就地改）：整段的字、逐个的词、每个人的话一起改；时间和谁说的不动。返回改了什么。"""
    from .diarize import tokenize

    chunks, words, n = result["chunks"], result["words"], Counter()
    spans, at = [], 0
    for c in chunks:
        spans += [(at + a, at + b, t) for a, b, t in speller.find(c["text"])]
        at += len(c["text"]) + 1
    starts = tokenize(chunks, [w[:3] for w in words])[2] if spans else []
    ends = [None if q is None else q + len(w[2]) for q, w in zip(starts, words)]
    gone: set[int] = set()
    for a, b, t in reversed(spans):  # 从后往前改：前面的词在原文里的位置还没动，字数变了也不会错位
        on = [i for i, (q, e) in enumerate(zip(starts, ends)) if q is not None and q < b and e > a]
        if not on:
            continue
        i0, i1 = on[0], on[-1]
        rest = words[i1][2][b - starts[i1]:] if ends[i1] > b else ""
        if b - a == len(t) == sum(min(ends[i], b) - max(starts[i], a) for i in on):  # 字数一样、中间没有空格：一个字换一个字，各自的时间照旧
            for i in on:
                q, e = starts[i], ends[i]
                words[i][2] = words[i][2][: max(0, a - q)] + t[max(q, a) - a: min(e, b) - a] + (rest if i == i1 else "")
        else:  # 字数变了：碰到的几个词并成一个，从头一个的起点到最后一个的终点；同一个词里别的字留着
            words[i0] = [words[i0][0], words[i1][1], words[i0][2][: max(0, a - starts[i0])] + t + rest, *words[i0][3:]]
            gone.update(on[1:])
    if gone:
        result["words"] = [w for i, w in enumerate(words) if i not in gone]
        less = [0]  # 第 i 个词前面少了几个
        for i in range(len(words)):
            less.append(less[-1] + (i in gone))
        for x in [*result.get("aside", []), *result.get("found", [])]:  # 没算人的、后来找到的声音，记着自己是第几个到第几个词（roster.py）
            x["words"] = [[a - less[a], b - less[b + 1], *was] for a, b, *was in x["words"] if a - less[a] <= b - less[b + 1]]
    for c in chunks:
        c["text"], k = speller(c["text"])
        n += k
    for s in result["segments"]:
        s["text"] = speller(s["text"])[0]
    if n:
        result["respelled"] = dict(Counter(result.get("respelled") or {}) + n)
    return n
