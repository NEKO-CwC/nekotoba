"""按声纹给逐字时间分说话人。

移植自 2026-12-20 的实验（"全本地"那条路线）：
1. 把对好时间的词拆成字，在停顿（≥0.25 秒）、标点或满 3 秒处切成小段；
2. 每小段算两个声纹模型的向量，拼起来；
3. 用长段（≥1.2 秒）做谱聚类得到起点，再按时间顺序走 Viterbi（没停顿就换人要付代价），
   反复"太像的并掉、一个号里其实有两个人就拆开、太少的去掉"，直到不再变。
参数在四条短录音上调定后锁死，两条没碰过的长录音上成绩相同；改参数要重新考。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

PARAMS = {"merge": 0.80, "split": 0.62, "split_min": 12.0, "min_spk": 4.0, "beta": 18.0, "c_run": 8.0, "c_gap": 1.0}
SEEK = {"alike": 0.5, "clear": 0.08, "seed": 6.0, "least": 8.0, "same": 0.65, "lean": 0.1}
PUN = re.compile(r'[\s，。？！、；：…—·~,.?!;:“”"\'‘’()（）《》〈〉\[\]【】<>/\\|*#@_+=`-]')
END = re.compile(r"[。？！?!]")
MID = re.compile(r"[，、；：,;:]")


@dataclass
class Tok:
    c: str
    t0: float
    t1: float
    word: int
    pun: str = ""


def tokenize(chunks: list[dict], words: list[list]) -> tuple[list[Tok], str, list[int | None]]:
    """words: [[起, 止, 词], ...]（对时间模型的输出）。返回 字、整段原文、每个词在原文里的起点。"""
    text = "".join(c["text"] + "\n" for c in chunks)
    p, toks, starts = 0, [], []
    for wi, (a, b, w) in enumerate(words):
        q = text.find(w, p)
        if q < 0 or q - p > 40:
            starts.append(None)
        else:
            if toks:
                for c in text[p:q]:
                    if END.match(c) or MID.match(c):
                        toks[-1].pun = c
            starts.append(q)
            p = q + len(w)
        cs = [c for c in w if not PUN.match(c)]
        n = max(1, len(cs))
        b = max(b, a + 0.04)
        for k, c in enumerate(cs):
            toks.append(Tok(c, a + (b - a) * k / n, a + (b - a) * (k + 1) / n, wi))
    last = 0.0
    for t in toks:  # 时间不许倒走
        t.t0 = max(t.t0, last)
        t.t1 = max(t.t1, t.t0 + 0.01)
        last = t.t0
    for a, b in zip(toks, toks[1:]):
        a.t1 = min(a.t1, max(b.t0, a.t0 + 0.01))
    return toks, text, starts


def units(toks: list[Tok], gap: float = 0.25, maxlen: float = 3.0) -> list[dict]:
    if not toks:
        return []
    out, cur = [], [0]
    for i in range(1, len(toks)):
        a, b = toks[i - 1], toks[i]
        if b.t0 - a.t1 >= gap or a.pun or b.t1 - toks[cur[0]].t0 > maxlen:
            out.append(cur)
            cur = [i]
        else:
            cur.append(i)
    out.append(cur)
    return [
        dict(id=k, a=u[0], b=u[-1], t0=toks[u[0]].t0, t1=max(toks[u[-1]].t1, toks[u[0]].t0 + 0.05), pun=toks[u[-1]].pun)
        for k, u in enumerate(out)
    ]


def intervals(us: list[dict]) -> list[tuple[float, float]]:
    """每小段算声纹用的时间窗：两头各放宽 0.05 秒。"""
    return [(max(0.0, u["t0"] - 0.05), u["t1"] + 0.05) for u in us]


def l2(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-9)


def combine(*embs: np.ndarray) -> np.ndarray:
    """几个模型的向量拼起来再归一；算不出来的小段（全零）保持全零。"""
    cat = np.concatenate(embs, 1)
    E = l2(cat / np.sqrt(len(embs)))
    E[np.linalg.norm(cat, axis=1) < 0.5] = 0
    return E


def _spectral(E, kmax=12, p=0.02, pmin=10):
    from scipy.linalg import eigh
    from sklearn.cluster import KMeans

    S = E @ E.T
    n = len(S)
    keep = max(pmin, int(p * n))
    A = S.copy()
    for i in range(n):
        A[i, np.argsort(A[i])[: max(0, n - keep)]] = 0
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0)
    L = np.diag(A.sum(1)) - A
    w, v = eigh(L, subset_by_index=[0, min(kmax, n - 1)])
    k = int(np.argmax(np.diff(w[: kmax + 1]))) + 1
    return KMeans(k, n_init=10, random_state=0).fit_predict(v[:, :k])


def _trimmed(E, d, it=3, drop=0.2):
    c = l2((E * d[:, None]).sum(0))
    for _ in range(it):
        s = E @ c
        m = s >= np.quantile(s, drop)
        c = l2((E[m] * d[m][:, None]).sum(0))
    return c


def _two_means(E, d):
    from sklearn.cluster import KMeans

    lab = KMeans(2, n_init=10, random_state=0).fit_predict(E, sample_weight=d)
    return lab, [l2((E[lab == k] * d[lab == k][:, None]).sum(0)) for k in (0, 1)]


def _viterbi(us, E, C, beta, c_run, c_gap, dref=1.5, lean=0.0):
    """lean：每小段偏向谁、偏多少，加在相似度上（重转用）。"""
    n, K = len(us), len(C)
    d = np.array([u["t1"] - u["t0"] for u in us])
    ok = np.linalg.norm(E, axis=1) > 0.5
    em = beta * ((E @ C.T) * ok[:, None] + lean) * np.minimum(1.0, d / dref)[:, None]
    sc = em[0].copy()
    bp = np.zeros((n, K), int)
    for t in range(1, n):
        g = us[t]["t0"] - us[t - 1]["t1"]
        pun = us[t - 1]["pun"]
        cost = c_gap + (c_run - c_gap) * math.exp(-max(0, g) / 0.25)
        if pun and pun in "？?":
            cost *= 0.6
        elif pun and pun in "。！!":
            cost *= 0.8
        best = sc.max() - cost
        bp[t] = np.where(sc >= best, np.arange(K), sc.argmax())
        sc = np.maximum(sc, best) + em[t]
    path = [int(sc.argmax())]
    for t in range(n - 1, 0, -1):
        path.append(int(bp[t][path[-1]]))
    return np.array(path[::-1])


def fit(us: list[dict], E: np.ndarray, merge, split, split_min, min_spk, beta, c_run, c_gap):
    """返回 每小段的人号、各人的平均声纹。"""
    n = len(us)
    if n == 0:
        return np.zeros(0, int), np.zeros((0, E.shape[1] if E.ndim == 2 else 0))
    d = np.array([u["t1"] - u["t0"] for u in us])
    okE = np.linalg.norm(E, axis=1) > 0.5
    good = okE & (d >= 0.8)
    if good.sum() < 3:
        c = l2((E[okE] * d[okE][:, None]).sum(0)) if okE.any() else np.zeros(E.shape[1])
        return np.zeros(n, int), c[None]
    big = np.where(okE & (d >= 1.2))[0]
    try:
        lab = _spectral(E[big]) if len(big) >= 4 else np.zeros(len(big), int)
        C = [l2((E[big][lab == k] * d[big][lab == k][:, None]).sum(0)) for k in sorted(set(lab))]
    except Exception:
        C = [_trimmed(E[good], d[good])]
    for rnd in range(8):
        C = np.stack(C)
        while len(C) > 1:  # 太像的并掉
            S = C @ C.T
            np.fill_diagonal(S, -1)
            i, j = np.unravel_index(S.argmax(), S.shape)
            if S[i, j] < merge:
                break
            a = l2(C[i] + C[j])
            C = np.stack([c for k, c in enumerate(C) if k not in (i, j)] + [a])
        path = _viterbi(us, E, C, beta, c_run, c_gap)
        new = []
        for k in range(len(C)):
            m = (path == k) & good
            if d[m].sum() < min_spk or m.sum() < 3:
                continue  # 太少的去掉
            if rnd < 4 and d[m].sum() > 2 * split_min:  # 一个号里其实有两个人：拆
                lab, (c0, c1) = _two_means(E[m], d[m])
                a, b = d[m][lab == 0].sum(), d[m][lab == 1].sum()
                others = [c for q, c in enumerate(C) if q != k]
                if (
                    c0 @ c1 < split
                    and min(a, b) >= split_min
                    and max([c0 @ c for c in others] + [-1]) < merge
                    and max([c1 @ c for c in others] + [-1]) < merge
                ):
                    new += [c0, c1]
                    continue
            new.append(_trimmed(E[m], d[m], 2, 0.1))
        if not new:
            new = [_trimmed(E[good], d[good])]
        new = np.stack(new)
        same = new.shape == C.shape and np.abs(new - C).max() < 1e-4
        C = new
        if same:
            break
    return _viterbi(us, E, C, beta, c_run, c_gap), C


def _who_was(us: list[dict], words: list[list], ids: list[str]) -> np.ndarray:
    """上一版在每小段的时间里写的是谁的话（ids 里的第几个）；多半时间没有字的给 -1。"""
    cell = lambda t: int(t * 20)  # 0.05 秒一格  # noqa: E731
    who = np.full(cell(max([us[-1]["t1"]] + [w[1] for w in words])) + 2, -1)
    for a, b, _, s in words:
        who[cell(a) : cell(b) + 1] = ids.index(s) if s in ids else -1
    out = []
    for u in us:
        w = who[cell(u["t0"]) : cell(u["t1"]) + 1]
        out.append(np.bincount(w[w >= 0]).argmax() if (w >= 0).mean() >= 0.5 else -1)
    return np.array(out)


def refit(us: list[dict], E: np.ndarray, voices: dict[str, list[float]], words: list[list]):
    """重转用的：有哪几个人、各人的声纹、谁说的，都照上一版（voices：号 → 平均声纹；words：[起, 止, 词, 号]）。返回 每小段的人号、声纹。

    重转变的只是字。交给 fit 从头分，它每次都会重新判断"这个号里是不是有两个人"，刚好卡在线上的就会翻
    （2026-12-22：36 分钟那条重转后，一个人被拆成了两个号，一分多钟的话没了名字）。声纹原样留着，人表也就不会因为重转而变。

    谁说的也偏向上一版（相似度加 0.1），声音明显是另一个人的才改。不偏的话，5 条共 83 分钟里有 125 秒换了人，
    声音支持的和反对的差不多一半一半；人走远了、声音小了，听着和谁都不像，更是随手判给别人。

    不加人。试过"和谁都不像、说够 12 秒的另给一个号"：加了 3 次，2 次是走远的人和杂音，还把别人的话吸了过去。"""
    C = l2(np.asarray(list(voices.values()), dtype=np.float64))
    if not us:
        return np.zeros(0, int), C
    lean = 0.1 * (_who_was(us, words, list(voices))[:, None] == np.arange(len(C)))
    return _viterbi(us, E, C, *(PARAMS[k] for k in ("beta", "c_run", "c_gap")), lean=lean), C


def _look(us: list[dict], E: np.ndarray, C: np.ndarray, lost: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, dict]]:
    """lost 里每个人（名字 → 在别的录音里的声纹，一行一个）在这场里有没有。
    先挑出明显更像这个人、不像已有几个声音的小段，再按这场里的声音修几遍（换了房间、离得远，声音会偏）。
    返回 已有的和这几个人修过的声纹、各人的凭据：一共几秒、这些小段合起来和本人有多像。"""
    d = np.array([u["t1"] - u["t0"] for u in us])
    big = (np.linalg.norm(E, axis=1) > 0.5) & (d >= 0.8)
    near = (E @ C.T).max(1)
    lead = lambda v: d[big & (E @ v >= SEEK["alike"]) & (E @ v >= near + SEEK["clear"])].sum()  # noqa: E731
    base = np.stack([*C, *(max(l2(np.atleast_2d(v)), key=lead) for v in lost.values())])  # 一个人有几份声纹的，用这场里最对得上的那份
    now, k0 = base.copy(), len(C)
    for _ in range(8):
        S = E @ now.T
        top, two = S.argmax(1), np.sort(S, 1)[:, -2:]
        sure = big & (two[:, 1] >= SEEK["alike"]) & (two[:, 1] - two[:, 0] >= SEEK["clear"])
        mine = [sure & (top == i) for i in range(len(now))]
        for i, m in enumerate(mine):
            if d[m].sum() >= SEEK["seed"]:
                now[i] = l2(l2((E[m] * d[m][:, None]).sum(0)) + 0.5 * base[i])
    out = {}
    for i, name in enumerate(lost, k0):
        m = mine[i]
        own = l2((E[m] * d[m][:, None]).sum(0))
        out[name] = dict(i=i, seconds=float(d[m].sum()), alike=float(own @ base[i]), voice=own)
    return now, out


def seek(us: list[dict], E: np.ndarray, path: np.ndarray, C: np.ndarray, lost: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, dict]]:
    """名单里有、却没分出来的人，拿声纹在这场里再找一遍：说得少的人常被并进说得多的人里
    （2026-09-21 一场 3 小时 37 分的会，七个人只分出三个）。
    攒够几秒、合起来又确实像本人的才算找到；找到的从别人那里分出来，别人之间的话不动。
    返回 每小段的人号（找到的接在 C 后面排）、找到了谁：名字 → 人号、几秒、多像、在这场里的声纹。"""
    if not us or not lost:
        return path, {}
    now, seen = _look(us, E, C, lost)
    seen = {n: x for n, x in seen.items() if x["seconds"] >= SEEK["least"] and x["alike"] >= SEEK["same"]}
    if not seen:
        return path, {}
    V, k0 = now[[*range(len(C)), *(x["i"] for x in seen.values())]], len(C)
    lean = SEEK["lean"] * (path[:, None] == np.arange(len(V)))
    new = _viterbi(us, E, V, *(PARAMS[k] for k in ("beta", "c_run", "c_gap")), lean=lean)
    new = np.where(new >= k0, new, path)
    d = np.array([u["t1"] - u["t0"] for u in us])
    big = (np.linalg.norm(E, axis=1) > 0.5) & (d >= 0.8)
    out = {}
    for k, (n, x) in enumerate(seen.items(), k0):
        m = new == k
        out[n] = dict(i=k, seconds=float(d[m].sum()), alike=x["alike"], voice=l2((E[m & big] * d[m & big][:, None]).sum(0)))
    return new, out


def segments(text: str, words: list[list], starts: list[int | None]) -> list[dict]:
    """同一个人连着说的并成一段。words：[起, 止, 词, 号]；文字取原文（保留标点和英文空格），starts 是每个词在原文里的起点。"""
    pos, last = [], 0
    for q in starts:
        last = q if q is not None else last
        pos.append(last)
    segs = []
    for wi, (a, b, _, s) in enumerate(words):
        if segs and segs[-1]["speaker"] == s:
            segs[-1]["end"] = max(segs[-1]["end"], b)
        else:
            segs.append(dict(speaker=s, start=a, end=b, w0=wi))
    out = []
    for k, sg in enumerate(segs):
        lo = pos[sg["w0"]] if k else 0
        hi = pos[segs[k + 1]["w0"]] if k + 1 < len(segs) else len(text)
        out.append(dict(i=k + 1, speaker=sg["speaker"], start=round(sg["start"], 2), end=round(sg["end"], 2), text=text[lo:hi].replace("\n", "").strip()))
    return out


def assemble(chunks, words, toks, text, starts, us, path, C, ids: list[str] | None = None) -> dict:
    """拼成结果：说话人按说话总时长编号 S1、S2…（重转的给 ids，沿用原来的号，
    这次没说话的人也留着他的声纹，下次再转还认得）；段落文字取原文（保留标点和英文空格）。"""
    spk_of_tok = np.zeros(len(toks), int)
    for u, p in zip(us, path):
        spk_of_tok[u["a"] : u["b"] + 1] = p
    first_tok: dict[int, int] = {}
    for i, t in enumerate(toks):
        first_tok.setdefault(t.word, i)
    raw_spk = []
    prev = 0
    for wi in range(len(words)):
        prev = int(spk_of_tok[first_tok[wi]]) if wi in first_tok else prev
        raw_spk.append(prev)
    secs: dict[int, float] = {}
    for (a, b, _), s in zip(words, raw_spk):
        secs[s] = secs.get(s, 0.0) + max(0.0, b - a)
    order = sorted(secs, key=lambda s: -secs[s])
    name = {s: ids[s] if ids else f"S{k + 1}" for k, s in enumerate(order)}
    named = [[a, b, w, name[s]] for (a, b, w), s in zip(words, raw_spk)]
    segs = segments(text, named, starts)
    if ids:
        name = dict(enumerate(ids))
    voice = {name[s]: [round(float(x), 4) for x in C[s]] for s in (name if ids else order) if s < len(C)}
    return dict(
        speakers=[dict(id=name[s], seconds=round(secs[s], 1)) for s in order],
        segments=segs,
        words=[[round(a, 3), round(b, 3), w, s] for a, b, w, s in named],
        voiceprints=voice,
    )
