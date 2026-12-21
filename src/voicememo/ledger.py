"""本机的处理记录 ~/.voicememo/state.json：每条录音做到了哪一步。

状态：uploading（已在听悟建任务，正在传）→ transcribing（已传完，在转写）→ done（原文已进 raw）；
出错是 failed。记录丢了也不要紧：已经进 raw 的，从 raw 的文件名（带短 ID）就能认出来。
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class Ledger:
    def __init__(self, path: Path):
        self.path = path
        try:
            self.data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self.data = {"version": 1, "recordings": {}}

    def get(self, uid: str) -> dict:
        return dict(self.data["recordings"].get(uid, {}))

    def update(self, uid: str, **fields) -> dict:
        entry = self.data["recordings"].setdefault(uid, {})
        entry.update(fields)
        entry["updatedAt"] = now_iso()
        self._save()
        return dict(entry)

    def items(self, status: str | None = None) -> list[tuple[str, dict]]:
        return [(u, dict(e)) for u, e in self.data["recordings"].items() if status is None or e.get("status") == status]

    def find(self, ref: str) -> tuple[str, dict] | None:
        """按完整录音 ID 或 8 位短 ID 找。"""
        key = ref.replace("-", "").lower()
        hits = [(u, e) for u, e in self.data["recordings"].items() if u.replace("-", "").lower().startswith(key)]
        return (hits[0][0], dict(hits[0][1])) if len(hits) == 1 else None

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
