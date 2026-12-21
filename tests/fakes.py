"""测试用的假听悟、假 WebDAV 和假时钟。接口和真的一样。"""

from __future__ import annotations

from voicememo.dav import DavError
from voicememo.naming import frames_name, short_id_of


class FakeTingwu:
    def __init__(self, docx: bytes):
        self.docx = docx
        self.docs: dict[str, bytes] = {}  # transId → 这个任务导出的 docx（没有的用 self.docx）
        self.calls: list[tuple] = []
        self.state: dict[str, str] = {}  # transId → running | done | failed
        self.codes: dict[str, int] = {}  # 想让某个任务返回特别的状态码时设这里
        self.export_errors = 0
        self.n = 0
        self.videos: list[bool] = []  # 每次建任务时是不是按视频传的
        self.lab: dict[str, list[dict]] = {}  # transId → 画面清单（tingwu.frames 的返回）
        self.frames_error: Exception | None = None
        self.ppt_status: dict[str, int] = {}  # transId → 听悟的画面状态码
        self.info_error: Exception | None = None  # 查画面状态时出错
        self.task_list: list[dict] = []  # tingwu.tasks 的返回

    def create_upload(self, size, name, lang, speakers, fmt, content_type, is_video=False):
        self.n += 1
        tid = f"T{self.n}"
        self.calls.append(("create", name, lang, speakers, fmt, content_type))
        self.videos.append(is_video)
        self.state[tid] = "running"
        return {"transId": tid, "taskId": f"local-{self.n}", "getLink": f"https://oss.example/{tid}", "sts": {}}

    def tasks(self, name=""):
        self.calls.append(("tasks",))
        return [dict(t) for t in self.task_list]

    def frames(self, trans_id):
        self.calls.append(("frames", trans_id))
        if self.frames_error:
            raise self.frames_error
        return [dict(f) for f in self.lab.get(trans_id, [])]

    def frames_info(self, trans_id):
        """听悟的画面状态：默认有画面清单的是 0（做好了），没有的是 4（没有画面）；ppt_status 里能改。"""
        self.calls.append(("frames_info", trans_id))
        if self.info_error:
            raise self.info_error
        status = self.ppt_status.get(trans_id, 0 if self.lab.get(trans_id) else 4)
        return {"status": status, "frames": [dict(f) for f in self.lab.get(trans_id, [])]}

    def upload(self, sts, path, checkpoint_dir):
        self.calls.append(("upload", path.name))

    def start(self, trans_id, get_link, size, duration):
        self.calls.append(("start", trans_id, duration))

    def statuses(self, jobs):
        self.calls.append(("statuses",))
        default = {"running": 1, "done": 0, "failed": 4}
        return {
            t: {"state": self.state[t], "status": self.codes.get(t, default[self.state[t]]),
                "message": "音频无法识别" if self.state[t] == "failed" else None}
            for t, _ in jobs if t in self.state
        }

    def export_docx(self, trans_id):
        if self.export_errors:
            self.export_errors -= 1
            raise RuntimeError("导出等了 180 秒还没好")
        self.calls.append(("export", trans_id))
        return f"https://export.example/{trans_id}"

    def download(self, url):
        return self.docs.get(url.rsplit("/", 1)[-1], self.docx)

    def count(self, kind: str) -> int:
        return sum(1 for c in self.calls if c[0] == kind)


class FakeDav:
    """文件放在内存里；每写一次换一个 etag，和 OpenList 一样拿它当版本。"""

    url = "https://dav.example/dav/voicememo/"

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.dirs: set[str] = set()
        self.etags: dict[str, str] = {}
        self.n = 0

    def _is_dir(self, rel: str) -> bool:
        return rel == "" or rel in self.dirs or any(f.startswith(rel + "/") for f in self.files)

    def _entry(self, rel: str) -> dict:
        name = rel.rsplit("/", 1)[-1]
        if rel in self.files:
            return {"path": rel, "name": name, "dir": False, "size": len(self.files[rel]),
                    "modified": None, "etag": self.etags.get(rel, "e0")}
        return {"path": rel, "name": name, "dir": True, "size": 0, "modified": None, "etag": None}

    def stat(self, rel=""):
        rel = rel.strip("/")
        return self._entry(rel) if rel in self.files or self._is_dir(rel) else None

    def list(self, rel=""):
        rel = rel.strip("/")
        prefix = f"{rel}/" if rel else ""
        names = {p[len(prefix):].split("/", 1)[0] for p in [*self.files, *self.dirs] if p.startswith(prefix) and p != rel}
        return [self._entry(prefix + n) for n in sorted(names)]

    def walk(self, rel=""):
        rel = rel.strip("/")
        prefix = f"{rel}/" if rel else ""
        return [{**self._entry(p), "rel": p} for p in sorted(self.files) if p.startswith(prefix)]

    def makedirs(self, rel_dir=""):
        parts = [p for p in rel_dir.split("/") if p]
        for i in range(1, len(parts) + 1):
            self.dirs.add("/".join(parts[:i]))

    def put(self, rel, data, content_type="application/octet-stream"):
        self.n += 1
        self.files[rel] = data
        self.etags[rel] = f"e{self.n}"

    def get(self, rel):
        if rel not in self.files:
            raise DavError(f"下载 {rel} 失败：HTTP 404")
        return self.files[rel]

    def delete(self, rel):
        for p in [p for p in self.files if p == rel or p.startswith(rel + "/")]:
            del self.files[p]
            self.etags.pop(p, None)

    def raw_files(self):
        out = []
        for rel in sorted(self.files):
            sid = short_id_of(rel.rsplit("/", 1)[-1])
            if rel.startswith("raw/") and sid:
                item = {**self._entry(rel), "rel": rel, "short": sid}
                side = frames_name(rel)
                if side in self.files:
                    item.update(frames=side, frames_size=len(self.files[side]))
                out.append(item)
        return out

    def raw_index(self):
        out: dict[str, str] = {}
        for f in self.raw_files():
            out.setdefault(f["short"], f["rel"])
        return out


class Clock:
    """sleep 只推进时间，到点触发事件（比如“转写在第 30 秒完成”）。"""

    def __init__(self):
        self.t = 0.0
        self.events: list[tuple[float, object]] = []

    def time(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds
        for at, fn in list(self.events):
            if self.t >= at:
                fn()
                self.events.remove((at, fn))
