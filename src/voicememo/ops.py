"""CLI 和 MCP 共用的操作。都返回能直接转成 JSON 的数据，不往标准输出打印（过程日志走 log 参数），
出错抛 UserError，并写明接下来该怎么办。
"""

from __future__ import annotations

import collections
import contextlib
import datetime as dt
import posixpath
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from zoneinfo import ZoneInfo

from . import config as C
from . import docx_text, frames, jobs, keychain, mediainfo, memos, naming
from .archive import DOCX_TYPE, Archiver, Item, file_item, item_for, problem
from .dav import Dav, DavError
from .errors import UserError
from .ledger import Ledger, now_iso
from .sessions import BrowserSessions, SessionsError
from .tingwu import Tingwu, TingwuError

STATUS_LABEL = {"done": "已进 raw", "transcribing": "转写中", "uploading": "上传中断", "failed": "失败"}
RELOGIN = "听悟登录已失效：请用户在自己的终端里运行 voicememo session open，在打开的页面里重新登录"
NO_PASSWORD = "还没有设置 WebDAV 密码：请用户在自己的终端里运行 voicememo storage login"
CONTENT_README = """# content

这里放整理出来的东西：摘要、专题、备份……怎么组织随你。

- 原文在 ../raw/年/月/，文件名带录音的 8 位短 ID。引用转写时写上 raw 的文件名和段落的时间戳，方便回查。
- 改了这里的组织方式，就顺手更新这份说明。
"""
_STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})_")
_TAIL = re.compile(r"_[0-9a-f]{8}(?:_\d+)?$")


# ---------- 时间和选择 ----------

def zone_label(tz: str) -> str:
    return "北京时间" if tz == "Asia/Shanghai" else tz


def fmt_duration(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def parse_time(text: str, zone: ZoneInfo) -> dt.datetime:
    try:
        t = dt.datetime.fromisoformat(text.strip().replace("/", "-"))
    except ValueError as e:
        raise UserError(f"看不懂的时间：{text}（写成 2026-11-29 或 2026-11-29 14:00）") from e
    return (t.replace(tzinfo=zone) if t.tzinfo is None else t).astimezone(dt.timezone.utc)


def local_time(start: dt.datetime, tz: str) -> str:
    return start.astimezone(ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M")


def short_key(ref: str) -> str:
    return ref.strip().lower().removeprefix("file-").replace("-", "")[:8]


def time_of(name: str, zone: ZoneInfo) -> dt.datetime | None:
    """raw 文件名开头的时间（按配置的时区写的）。"""
    m = _STAMP.match(name)
    if not m:
        return None
    return dt.datetime.fromisoformat(f"{m[1]}T{m[2]}:{m[3]}").replace(tzinfo=zone).astimezone(dt.timezone.utc)


def title_of(name: str) -> str:
    stem = name[:-5] if name.endswith(".docx") else name
    return _TAIL.sub("", _STAMP.sub("", stem))


@dataclass
class Selection:
    since: str | None = None
    until: str | None = None
    last: str | None = None
    ids: list[str] = field(default_factory=list)
    include_deleted: bool = False

    def empty(self) -> bool:
        return not (self.since or self.until or self.last or self.ids)

    def bounds(self, zone: ZoneInfo) -> tuple[dt.datetime | None, dt.datetime | None]:
        since = parse_time(self.since, zone) if self.since else None
        until = parse_time(self.until, zone) if self.until else None
        if self.last:
            m = re.fullmatch(r"(\d+)\s*([hd])", self.last.strip().lower())
            if not m:
                raise UserError("最近多久要写成 6h、2d 这样")
            unit = "hours" if m[2] == "h" else "days"
            since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(**{unit: int(m[1])})
        return since, until


def select(recs: list[memos.Recording], sel: Selection, zone: ZoneInfo) -> list[memos.Recording]:
    since, until = sel.bounds(zone)
    ids = [i.replace("-", "").lower() for i in sel.ids]
    out = []
    for r in recs:
        if r.deleted and not sel.include_deleted:
            continue
        if ids and not any(r.uid.replace("-", "").lower().startswith(i) for i in ids):
            continue
        if since and r.start < since:
            continue
        if until and r.start >= until:
            continue
        out.append(r)
    return out


# ---------- 连接和缓存 ----------

def open_dav(cfg: C.Config, required: bool = True) -> Dav | None:
    password = keychain.get(cfg.dav_user)
    if not password:
        if required:
            raise UserError(NO_PASSWORD)
        return None
    return Dav(C.need(cfg, "dav_url"), cfg.dav_user, password, cfg.dav_root)


def open_sessions(cfg: C.Config) -> BrowserSessions:
    return BrowserSessions(C.need(cfg, "sessions_host"), cfg.sessions_namespace, cfg.sessions_name)


@contextlib.contextmanager
def tingwu_session(cfg: C.Config):
    """连上听悟（经 browser-sessions），用完关掉隧道。"""
    with open_sessions(cfg) as bs:
        yield Tingwu(bs)


def cached_raw(dav, rel: str, size: int | None = None) -> bytes:
    """raw 里的原文：本机缓存有（大小也对）就读缓存，没有就下载。raw 只增不改，缓存不会过期。"""
    path = C.CACHE_DIR / rel
    if path.exists() and (size is None or path.stat().st_size == size):
        return path.read_bytes()
    data = dav.get(rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


# ---------- scan / status ----------

def scan(cfg: C.Config, sel: Selection, everything: bool = False) -> dict:
    zone = ZoneInfo(cfg.timezone)
    if sel.empty() and not everything:
        sel = replace(sel, last="7d")
    recs = select(memos.load(cfg.recordings_dir), sel, zone)
    ledger = Ledger(C.STATE_PATH)
    raw: dict[str, str] = {}
    checked, note = False, None
    dav = open_dav(cfg, required=False)
    if dav is None:
        note = NO_PASSWORD + "（所以没查 raw）"
    else:
        try:
            raw, checked = dav.raw_index(), True
        except DavError as e:
            note = f"没查到 raw：{e}"
    rows = []
    for r in recs:
        e = ledger.get(r.uid)
        if r.short in raw:
            status = "已进 raw"
        elif e.get("status") == "done" and checked:
            status = "raw 里没有了"
        elif e.get("status") in STATUS_LABEL:
            status = STATUS_LABEL[e["status"]]
        elif r.duration < cfg.min_seconds:
            status = "太短"
        elif r.deleted:
            status = "最近删除"
        else:
            status = "未转写"
        rows.append({
            "id": r.short, "uid": r.uid, "time": local_time(r.start, cfg.timezone), "duration": fmt_duration(r.duration),
            "seconds": round(r.duration, 1), "status": status, "title": r.title,
            "raw": raw.get(r.short) or (e.get("raw") if e.get("status") == "done" and not checked else None),
        })
    return {"timezone": cfg.timezone, "recordings": rows, "note": note}


def status(cfg: C.Config) -> dict:
    ledger = Ledger(C.STATE_PATH)
    out: dict = {
        "ledger": dict(collections.Counter(STATUS_LABEL.get(e.get("status"), e.get("status")) for _, e in ledger.items())),
        "unfinished": [
            {"id": short_key(u), "name": e.get("name"), "status": STATUS_LABEL.get(e.get("status")),
             "tingwuStatus": e.get("tingwuStatus"), "error": e.get("error") or e.get("lastError")}
            for u, e in ledger.items() if e.get("status") in ("uploading", "transcribing", "failed")
        ],
        "job": jobs.current(),
    }
    dav = open_dav(cfg, required=False)
    if dav is None:
        out["webdav"] = {"ok": False, "error": NO_PASSWORD}
    else:
        try:
            out["webdav"] = {"ok": True, "folder": dav.url, "exists": dav.stat("") is not None}
        except DavError as e:
            out["webdav"] = {"ok": False, "error": str(e)}
    try:
        with open_sessions(cfg) as bs:
            tw = Tingwu(bs)
            info: dict = {"loggedIn": bool(tw.health().get("loggedIn"))}  # 不带账号名：可能是手机号
            if info["loggedIn"]:
                info.update(tw.quota())
            else:
                info["fix"] = RELOGIN
            out["tingwu"] = info
    except (SessionsError, TingwuError) as e:
        out["tingwu"] = {"loggedIn": None, "error": str(e)}
    return out


# ---------- archive / pull ----------

@dataclass
class Plan:
    new: list[Item] = field(default_factory=list)
    resume: list[Item] = field(default_factory=list)
    skipped: list[tuple[Item, str]] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)  # resume 的原因

    @property
    def seconds(self) -> float:
        return sum(i.duration for i in self.new)

    @property
    def empty(self) -> bool:
        return not (self.new or self.resume)


def media_seconds(path: Path) -> float:
    return mediainfo.seconds(path)


def plan_archive(cfg: C.Config, dav, ledger: Ledger, *, sel: Selection | None = None,
                 file: str | Path | None = None, title: str | None = None, time: str | None = None) -> Plan:
    zone = ZoneInfo(cfg.timezone)
    if file:
        path = Path(file).expanduser().resolve()
        if not path.is_file():
            raise UserError(f"没有这个文件：{path}")
        seconds = media_seconds(path)
        if seconds <= 0:
            raise UserError(f"读不出时长（afinfo、mp4 文件头和 ffprobe 都读不出来）：{path}")
        start = parse_time(time, zone) if time else None
        items = [file_item(path, title, start, seconds, cfg.timezone)]
    else:
        if sel is None or sel.empty():
            raise UserError("要指定范围：since/until、last 或 id")
        items = [item_for(r, cfg.timezone) for r in select(memos.load(cfg.recordings_dir), sel, zone)]
    raw = dav.raw_index()
    plan = Plan()
    for it in items:
        e = ledger.get(it.uid)
        if it.short in raw:
            plan.skipped.append((it, "已经在 raw 里"))
        elif e.get("status") in ("transcribing", "done") and e.get("transId"):
            # 转写中的接着等；记录是完成、raw 里却没有了的，从听悟重新导出，不重新上传
            plan.resume.append(it)
            plan.reasons[it.uid] = "已在转写" if e["status"] == "transcribing" else "raw 里没有了，从听悟重新导出"
        elif not file and it.duration < cfg.min_seconds:
            plan.skipped.append((it, f"短于 {cfg.min_seconds:g} 秒"))
        elif why := problem(it):
            plan.skipped.append((it, why))
        else:
            plan.new.append(it)
    return plan


def plan_dict(plan: Plan, cfg: C.Config) -> dict:
    def row(it: Item, reason: str | None = None) -> dict:
        d = {"id": it.short, "uid": it.uid, "time": local_time(it.start, cfg.timezone), "duration": fmt_duration(it.duration),
             "seconds": round(it.duration, 1), "title": it.title, "raw": it.raw}
        if reason:
            d["reason"] = reason
        return d

    return {
        "timezone": cfg.timezone,
        "upload": [row(i) for i in plan.new],
        "resume": [row(i, plan.reasons.get(i.uid)) for i in plan.resume],
        "skip": [row(i, why) for i, why in plan.skipped],
        "upload_duration": fmt_duration(plan.seconds),
        "upload_hours": round(plan.seconds / 3600, 2),
    }


def check_tingwu(tw: Tingwu, plan: Plan) -> dict:
    """上传前：听悟登录着吗、剩余时长够吗。"""
    if not tw.health().get("loggedIn"):
        raise UserError(RELOGIN)
    quota = tw.quota()
    if plan.new and plan.seconds / 3600 > quota["remaining_hours"]:
        raise UserError(f"听悟剩余时长不够：这批要 {plan.seconds / 3600:.1f} 小时，只剩 {quota['remaining_hours']} 小时")
    return quota


def outcome(ledger: Ledger, uids: list[str]) -> dict:
    out: dict = {"done": [], "transcribing": [], "failed": []}
    for u in uids:
        e = ledger.get(u)
        s = e.get("status")
        if s == "done":
            out["done"].append({"id": short_key(u), "name": e.get("name"), "raw": e.get("raw")})
        elif s == "transcribing":
            out["transcribing"].append({"id": short_key(u), "name": e.get("name"), "tingwuStatus": e.get("tingwuStatus")})
        else:
            out["failed"].append({"id": short_key(u), "name": e.get("name"), "status": STATUS_LABEL.get(s, s),
                                  "error": e.get("error") or e.get("lastError")})
    return out


def run_archive(cfg: C.Config, plan: Plan, dav, *, wait: bool = True, speakers: int | None = None,
                lang: str | None = None, log=print) -> dict:
    uids = [it.uid for it in plan.new + plan.resume]
    with jobs.exclusive("archive"):
        ledger = Ledger(C.STATE_PATH)  # 拿到锁以后重新读：别的任务可能刚改过
        with open_sessions(cfg) as bs:
            tw = Tingwu(bs)
            quota = check_tingwu(tw, plan)
            log(f"听悟剩余 {quota['remaining_hours']} / {quota['max_hours']} 小时")
            arch = Archiver(tingwu=tw, dav=dav, ledger=ledger, lang=lang or cfg.lang,
                            speakers=cfg.speakers if speakers is None else speakers,
                            checkpoint_dir=C.CHECKPOINT_DIR, log=log)
            for it in plan.new:
                try:
                    arch.submit(it)
                except Exception as e:  # 一条失败不影响其他
                    ledger.update(it.uid, status="failed", error=str(e), name=it.name, raw=it.raw)
                    log(f"上传失败：{it.name}：{e}")
            for it in plan.resume:
                if ledger.get(it.uid).get("status") == "done":
                    ledger.update(it.uid, status="transcribing")
            pending = [u for u in uids if ledger.get(u).get("status") == "transcribing"]
            if wait and pending:
                limit = 20 * 60 + 0.5 * max(i.duration for i in plan.new + plan.resume)
                log(f"等转写完成，一完成就取回（最多等 {limit / 60:.0f} 分钟）…")
                arch.collect(pending, limit)
        return outcome(ledger, uids)


def run_pull(cfg: C.Config, wait_seconds: float, log=print) -> dict:
    with jobs.exclusive("pull"):
        ledger = Ledger(C.STATE_PATH)
        uids = [u for u, _ in ledger.items("transcribing")]
        if not uids:
            return {"done": [], "transcribing": [], "failed": [], "note": "没有转写中的录音"}
        dav = open_dav(cfg)
        with open_sessions(cfg) as bs:
            arch = Archiver(tingwu=Tingwu(bs), dav=dav, ledger=ledger, lang=cfg.lang, speakers=cfg.speakers,
                            checkpoint_dir=C.CHECKPOINT_DIR, log=log)
            log(f"取回 {len(uids)} 条（最多等 {wait_seconds / 60:.0f} 分钟）…")
            arch.collect(uids, wait_seconds)
        return outcome(ledger, uids)


# ---------- import：取回听悟里已有的任务（比如在网页上手动传的） ----------

def _import_names(task: dict, zone: ZoneInfo, tz: str, raw: dict[str, str], title: str | None, time: str | None):
    """这个任务存进 raw 用的 (短 ID, 路径, 开始时间, 标题)。

    任务名本来就是 raw 的命名（voicememo 自己传的）：照名字来。其他的（手动传的）：时间取听悟收到它的时间，
    标题取任务名，短 ID 取任务 ID 的哈希；--title、--time 可以改前两个。raw 里已经有这个短 ID 的就用那个文件。
    """
    name = task["name"]
    stamp, own = _STAMP.match(name), naming.short_id_of(name + ".docx")
    if stamp and own and title is None and time is None:
        rel = raw.get(own) or f"raw/{stamp[1][:4]}/{stamp[1][5:7]}/{name}.docx"
        return own, rel, time_of(name, zone), title_of(name)
    if time:
        start = parse_time(time, zone)
    elif task.get("time_ms"):
        start = dt.datetime.fromtimestamp(task["time_ms"] / 1000, dt.timezone.utc)
    else:
        raise UserError("听悟没给这个任务的时间：用 --time 说一下是什么时候的（比如 '2026-12-09 14:20'）")
    short = naming.import_short_id(task["transId"])
    t = title or name
    return short, raw.get(short) or naming.raw_path(start, t, short, tz), start, t


def import_listing(cfg: C.Config, dav, tw, everything: bool = False) -> dict:
    """听悟默认文件夹里的任务（不含听悟送的示例）。默认只列还没进 raw 的。"""
    zone = ZoneInfo(cfg.timezone)
    raw = dav.raw_index()
    rows = []
    for t in tw.tasks():
        if t["sample"]:
            continue
        try:
            short, _, start, _ = _import_names(t, zone, cfg.timezone, raw, None, None)
        except UserError:
            short, start = None, None  # 没有时间的任务：照样列出来，导入时要 --time
        in_raw = bool(short) and short in raw
        if in_raw and not everything:
            continue
        rows.append({
            "transId": t["transId"], "name": t["name"], "state": t["state"], "format": t["format"], "video": t["video"],
            "time": local_time(start, cfg.timezone) if start else None, "duration": fmt_duration(t["duration"] or 0),
            "in_raw": in_raw, "raw": raw.get(short) if in_raw else None,
        })
    return {"timezone": cfg.timezone, "tasks": rows}


def import_plan(cfg: C.Config, dav, tw, *, name: str | None = None, trans_id: str | None = None,
                title: str | None = None, time: str | None = None) -> dict:
    """要取回哪个任务、存到 raw 的哪里、是不是已经在了。名字或任务 ID 二选一。"""
    if bool(name) == bool(trans_id):
        raise UserError("要给出任务名（--name）或任务 ID（--trans-id），二选一")
    tasks = [t for t in tw.tasks() if not t["sample"]]
    found = [t for t in tasks if (t["transId"] == trans_id if trans_id else t["name"] == name)]
    if len(found) > 1:  # 同名的有失败或没传完的残留：只看转完的
        found = [t for t in found if t["state"] == "done"] or found
    if not found:
        raise UserError(f"听悟默认文件夹里没有 {trans_id or name}：运行 voicememo import 看有哪些（别的文件夹里的任务看不到）")
    if len(found) > 1:
        raise UserError(f"听悟里有 {len(found)} 个叫 {name} 的任务：用 --trans-id 指定一个（" + "、".join(t["transId"] for t in found) + "）")
    task = found[0]
    if task["state"] != "done":
        raise UserError(f"{task['name']} 在听悟里还没转完或转写失败（状态 {task['status']}）：转完再取回")
    zone = ZoneInfo(cfg.timezone)
    short, rel, start, t = _import_names(task, zone, cfg.timezone, dav.raw_index(), title, time)
    return {
        "timezone": cfg.timezone, "short": short, "raw": rel, "title": t, "time": local_time(start, cfg.timezone),
        "exists": dav.stat(rel) is not None,
        "task": {"transId": task["transId"], "taskId": task["taskId"], "name": task["name"],
                 "duration": fmt_duration(task["duration"] or 0), "seconds": task["duration"] or 0,
                 "format": task["format"], "video": task["video"]},
    }


def run_import(cfg: C.Config, plan: dict, dav, tw, log=print) -> dict:
    """把计划里的任务存进 raw：docx 已经在就保留原文件（只增不改）；有画面的再补一份画面清单。"""
    rel, task = plan["raw"], plan["task"]
    with jobs.exclusive("import"):
        ledger = Ledger(C.STATE_PATH)
        if dav.stat(rel) is None:
            if (status := frames.still_loading(tw, task["transId"])) is not None:
                raise UserError(f"听悟还在截取视频画面（状态 {status}）：过几分钟再取回，不然 docx 里会缺图（raw 只增不改，补不回来）")
            data = tw.download(tw.export_docx(task["transId"]))
            if not docx_text.is_docx(data):
                raise UserError("下载到的不是 docx")
            dav.makedirs(posixpath.dirname(rel))
            dav.put(rel, data, DOCX_TYPE)
            after = dav.stat(rel)
            if not after or after["size"] != len(data):
                raise UserError(f"写进 WebDAV 后大小对不上：{rel}")
            created = True
            log(f"完成 {rel}（{len(data)} 字节）")
        else:
            data, created = cached_raw(dav, rel), False
            log(f"raw 里已经有这个文件，保留原文件：{rel}")
        side = frames.save_sidecar(dav, tw, rel, task["transId"], data, log)
        ledger.update(
            f"tingwu-{task['transId']}", status="done", name=posixpath.basename(rel)[:-5], raw=rel, title=plan["title"],
            transId=task["transId"], taskId=task["taskId"], source="import", doneAt=now_iso(), duration=task["seconds"],
        )
    return {"raw": rel, "created": created, "images": len(docx_text.images(data)),
            "sidecar": side["rel"] if side else None, "frames": side["frames"] if side else None}


# ---------- fetch / search ----------

def read_sidecar(dav, raw_rel: str, size: int | None = None) -> dict | None:
    """raw 里和 docx 同名的画面清单；没有返回 None。"""
    rel = frames.sidecar_rel(raw_rel)
    if size is None and not (C.CACHE_DIR / rel).exists():
        st = dav.stat(rel)
        if st is None:
            return None
        size = st["size"]
    return frames.parse_sidecar(cached_raw(dav, rel, size))


def _frame_view(f: dict, max_chars: int | None) -> dict:
    out = {"n": f["n"], "path": f["path"]}
    if "at" in f:
        summary = f["summary"]
        out.update(at=f["at"], summary=summary if not max_chars or len(summary) <= max_chars else summary[:max_chars] + "…")
    return out


def fetch(cfg: C.Config, ref: str, segments: str | None = None, max_chars: int | None = None) -> dict:
    ledger = Ledger(C.STATE_PATH)
    dav = open_dav(cfg)
    hit = ledger.find(ref)
    rel = hit[1].get("raw") if hit and hit[1].get("status") == "done" else None
    if rel and not (C.CACHE_DIR / rel).exists() and dav.stat(rel) is None:
        rel = None  # 记录里的位置不对了（文件被挪过），按短 ID 在 raw 里找
    if not rel:
        rel = dav.raw_index().get(short_key(ref))
    if not rel:
        raise UserError(f"raw 里没有 {ref} 的转写")
    data = cached_raw(dav, rel)
    doc = docx_text.segments(data)
    segs, lo, hi = doc["segments"], None, None
    if segments:
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", segments)
        if not m:
            raise UserError("段号写成 3 或 2-5")
        lo, hi = int(m[1]), int(m[2] or m[1])
        segs = [s for s in segs if lo <= s["i"] <= hi]
    if max_chars:
        segs = [{**s, "text": s["text"] if len(s["text"]) <= max_chars else s["text"][:max_chars] + "…"} for s in segs]
    out = {"raw": rel, "title": doc["title"], "date": doc["date"], "total": len(doc["segments"]),
           "chars": sum(len(s["text"]) for s in doc["segments"]), "segments": segs}
    images = docx_text.images(data)
    if images:  # 视频任务：图挂在它前面最近一段发言之后；只抽这次读到的段落里的图
        joined = frames.join(images, read_sidecar(dav, rel))
        shown = [f for f in joined if lo is None or lo <= f["after_segment"] <= hi or (lo == 1 and f["after_segment"] == 0)]
        folder = C.CACHE_DIR / "frames" / (naming.short_id_of(posixpath.basename(rel)) or "raw")
        by_segment: dict[int, list[dict]] = {}
        for f in frames.extract(data, shown, folder):
            by_segment.setdefault(f["after_segment"], []).append(_frame_view(f, max_chars))
        for s in segs:
            if s["i"] in by_segment:
                s["frames"] = by_segment[s["i"]]
        out.update(frames=len(joined), frames_dir=str(folder))
        if 0 in by_segment:
            out["frames_before"] = by_segment[0]
    return out


def _snippet(text: str, term: str, before: int = 40, after: int = 80) -> str:
    pos = max(text.lower().find(term), 0)
    lo, hi = max(0, pos - before), min(len(text), pos + len(term) + after)
    return ("…" if lo else "") + text[lo:hi].replace("\n", " ") + ("…" if hi < len(text) else "")


def search(cfg: C.Config, query: str, sel: Selection | None = None, limit: int = 20) -> dict:
    """在 raw 的原文里找词：一段话里要包含所有的词（不分大小写）。新的录音在前。"""
    terms = [t.lower() for t in query.split()]
    if not terms:
        raise UserError("要给出要找的词")
    zone = ZoneInfo(cfg.timezone)
    since, until = (sel or Selection()).bounds(zone)
    dav = open_dav(cfg)
    hits: list[dict] = []
    searched, more = 0, False
    for f in sorted(dav.raw_files(), key=lambda f: f["name"], reverse=True):  # 文件名以时间开头
        start = time_of(f["name"], zone)
        if start and ((since and start < since) or (until and start >= until)):
            continue
        if len(hits) >= limit:
            more = True
            break
        searched += 1
        title = title_of(f["name"])
        base = {"id": f["short"], "raw": f["rel"], "time": local_time(start, cfg.timezone) if start else None, "title": title}
        if all(t in title.lower() for t in terms):
            hits.append({**base, "segment": None, "speaker": None, "at": None, "snippet": title})
        doc_segments = docx_text.segments(cached_raw(dav, f["rel"], f["size"]))["segments"]
        for s in doc_segments:
            low = s["text"].lower()
            if all(t in low for t in terms):
                hits.append({**base, "segment": s["i"], "speaker": s["speaker"], "at": s["time"], "snippet": _snippet(s["text"], terms[0])})
        if f.get("frames"):  # 视频任务：听悟给每张图写的摘要也找一遍（摘要是那段时间说了什么，不是图里有什么）
            side = frames.parse_sidecar(cached_raw(dav, f["frames"], f.get("frames_size")))
            for k, fr in enumerate((side or {}).get("frames") or [], start=1):
                low = (fr.get("summary") or "").lower()
                if low and all(t in low for t in terms):
                    hits.append({**base, "segment": frames.segment_at(doc_segments, fr["time"]) or None, "speaker": None,
                                 "at": frames.fmt_ms(fr["time"]), "snippet": _snippet(fr["summary"], terms[0]), "frame": k})
    if len(hits) > limit:
        hits, more = hits[:limit], True
    return {"query": query, "searched": searched, "hits": hits, "more": more}
