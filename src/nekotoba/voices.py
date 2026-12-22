"""开会时边听边认人。

每 0.5 秒取一个 1.5 秒的窗算声纹，和名单里的人比；按时间顺序走一遍 Viterbi（换人要付一点代价），
最近一小段允许被后来的声音改。和名单里谁都不像的，攒够几秒就另立一个"新人"。

2026-12-22 用 8 场换人最多的 10 分钟定的参数：和整场结果一致 90%；一句一判只有 80%，不许回改 82%。
不到 1 秒的插话认不准，整场算也一样。
"""

from __future__ import annotations

import numpy as np

STEP, WIN = 0.5, 1.5
BETA = 0.3  # 换人的代价
UNKNOWN = 0.2  # 和谁的相似度都低于它，就先不写是谁
NEW_BELOW = 0.42  # 和谁都不到这么像的窗，拿去看是不是生人
NEW_ALIKE = 0.55  # 这些窗彼此要这么像，才算同一个生人的声音
NEW_WINDOWS = 6  # 而且攒够这么多
SAME_AS = 0.6  # 攒出来的声音和某个认识的人像到这个程度，就是他，不算生人
LOOKBACK = 120  # 每次重看最近多少个窗（60 秒）


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def viterbi(S: np.ndarray, beta: float) -> np.ndarray:
    n, K = S.shape
    C, back = S[0].copy(), np.zeros((n, K), int)
    for i in range(1, n):
        j = int(C.argmax())
        sw = C[j] - beta
        back[i] = np.where(C >= sw, np.arange(K), j)
        C = np.maximum(C, sw) + S[i]
    out = [int(C.argmax())]
    for i in range(n - 1, 0, -1):
        out.append(int(back[i][out[-1]]))
    return np.array(out[::-1])


class Voices:
    def __init__(self, roster: dict[str, np.ndarray], beta: float = BETA, new_below: float = NEW_BELOW, new_alike: float = NEW_ALIKE, same_as: float = SAME_AS,
                 strangers: int | None = None):
        """strangers：名单之外最多还有几个人；再多的声音记成 X1、X2……（其他声音，不算人），免得混进谁的话里。"""
        self.strangers = strangers
        self.keys = list(roster)
        self.known = len(self.keys)
        self.C = unit(np.stack([np.asarray(roster[k], dtype=np.float32) for k in self.keys])) if roster else np.zeros((0, 384), np.float32)
        self.beta, self.new_below, self.new_alike, self.same_as = beta, new_below, new_alike, same_as
        self.base = self.C.copy()  # 名单里的人原来的声纹（来自别的录音）
        self.E = np.zeros((0, 384), np.float32)
        self.speech = np.zeros(0, bool)
        self.lab = np.zeros(0, int)  # 对应 keys 的下标；-1 = 还不认识

    @property
    def n(self) -> int:
        return len(self.E)

    def next_windows(self, upto: float) -> list[float]:
        """到 upto 秒为止，还没算过声纹的窗的起点。"""
        out, k = [], self.n
        while k * STEP + WIN <= upto + 1e-6:
            out.append(k * STEP)
            k += 1
        return out

    def feed(self, E: np.ndarray, speech: np.ndarray, keep_before: float) -> bool:
        """加进新窗。keep_before 秒之前的标签不再动（新人除外）。返回有没有立新人。"""
        before = self.n
        if len(E):
            self.E = np.vstack([self.E, unit(np.asarray(E, dtype=np.float32))])
            self.speech = np.concatenate([self.speech, np.asarray(speech, bool)])
            self.lab = np.concatenate([self.lab, np.full(len(E), -1)])
        if not self.n:
            return False
        self._relabel(min(before, max(0, int(np.ceil((keep_before - WIN / 2) / STEP)))))  # 新来的窗一定要标
        if self._new_voice():
            self._relabel(max(0, self.n - LOOKBACK))  # 他前面说的话先前都记在别人名下，一起改过来
            return True
        return False

    def _relabel(self, frm: int) -> None:
        k0 = min(frm, max(0, self.n - LOOKBACK))  # 落后很多、一次来了不止 60 秒时，也要从头标起
        S = np.hstack([self.E[k0:] @ self.C.T, np.full((self.n - k0, 1), UNKNOWN, np.float32)])
        S[~self.speech[k0:]] = 0
        v = viterbi(S, self.beta)
        v[v == len(self.keys)] = -1
        a = max(frm, k0)
        self.lab[a:] = v[a - k0:]

    def _new_voice(self) -> bool:
        k0 = max(0, self.n - LOOKBACK)
        far = (self.E[k0:] @ self.C.T).max(1) < self.new_below if len(self.C) else np.ones(self.n - k0, bool)
        idx = k0 + np.where(far & self.speech[k0:])[0]
        if len(idx) < NEW_WINDOWS:
            return False
        X = self.E[idx]
        seed = int((X @ X.T).sum(1).argmax())  # 和其他不认识的窗最像的那个
        c, ok = X[seed], np.zeros(len(X), bool)
        for _ in range(4):
            ok = X @ c >= self.new_alike
            if ok.sum() < NEW_WINDOWS:
                return False
            c = unit(X[ok].sum(0))
        if len(self.C) and float((self.C @ c).max()) >= self.same_as:
            return False  # 其实是认识的人，只是这几秒不像
        self.C = np.vstack([self.C, c[None]])
        people = sum(k.startswith("N") for k in self.keys[self.known:])
        extra = self.strangers is not None and people >= self.strangers
        self.keys.append(f"X{len(self.keys) - self.known - people + 1}" if extra else f"N{people + 1}")
        return True

    def refine(self) -> None:
        """声纹随着这场会慢慢定准：新人开头只有几秒的样本；名单里的人换了房间、换了麦克风，声音也会偏一点。"""
        for k in range(len(self.keys)):
            X = self.E[(self.lab == k) & self.speech]
            if len(X):
                X = X[X @ self.C[k] >= 0.5]
            if k < self.known and len(X) >= 10:
                self.C[k] = unit(self.base[k] + unit(X.sum(0)))
            elif k >= self.known and len(X) >= NEW_WINDOWS:
                self.C[k] = unit(X.sum(0))

    def at(self, t: float) -> str | None:
        """t 秒那一刻是谁；还不认识就是 None。"""
        if not self.n:
            return None
        i = int(self.lab[min(max(int(round((t - WIN / 2) / STEP)), 0), self.n - 1)])
        return None if i < 0 else self.keys[i]

    def of(self, a: float, b: float) -> str | None:
        """[a, b] 这段主要是谁说的。"""
        i0 = max(0, int(np.ceil((a - WIN / 2) / STEP)))
        i1 = min(self.n, int(np.floor((b - WIN / 2) / STEP)) + 1)
        L = [int(x) for x, s in zip(self.lab[i0:i1], self.speech[i0:i1]) if s and x >= 0]
        return self.keys[max(set(L), key=L.count)] if L else self.at((a + b) / 2)
