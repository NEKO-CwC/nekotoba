"""voicememo 的 MCP 服务（stdio），给 Claude Code、Codex 用。工具和 CLI 命令同名。

工具调用有时限（Codex 默认 60 秒），所以 archive、pull 只做检查，把活交给后台进程（和终端里
`voicememo archive --yes` 是同一个命令）就返回；进度用 status 看。
"""

import functools
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import config as C
from . import jobs, ops
from .content import Content
from .dav import DavError
from .errors import UserError
from .ledger import Ledger
from .memos import MemosError
from .sessions import SessionsError
from .tingwu import Tingwu, TingwuError

server = MCPServer(
    "voicememo",
    instructions=(
        "Voice Memos on this Mac → Tingwu transcripts, kept byte-exact in the user's WebDAV (voicememo/raw), "
        "with notes organised in voicememo/content. Read the voicememo skill before uploading or organising. "
        "Times are Beijing time."
    ),
)

READ_ONLY = ToolAnnotations(readOnlyHint=True)
EXPECTED = (UserError, MemosError, DavError, SessionsError, TingwuError)

Since = Annotated[str | None, Field(description="start, inclusive: 2026-11-30 or 2026-11-30 14:00 (Beijing time)")]
Until = Annotated[str | None, Field(description="end, exclusive")]
Last = Annotated[str | None, Field(description="instead of since/until: the last 6h, 2d …")]
Ids = Annotated[list[str] | None, Field(description="recording IDs or their 8-character short IDs")]


def tool(**kw):
    """注册工具。预料之中的错误（登录失效、密码没设、文件被别人改过……）把原话交给 agent。"""

    def wrap(fn):
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except EXPECTED as e:
                raise ToolError(str(e)) from e

        return server.tool(**kw)(inner)

    return wrap


def _sel(since, until, last, ids, include_deleted=False) -> ops.Selection:
    return ops.Selection(since=since, until=until, last=last, ids=list(ids or []), include_deleted=include_deleted)


@tool(annotations=READ_ONLY)
def scan(since: Since = None, until: Until = None, last: Last = None, ids: Ids = None,
         include_deleted: bool = False, all: bool = False) -> dict[str, Any]:
    """Voice Memos recordings and where each one is: 未转写, 转写中, 已进 raw, 失败, 太短, 最近删除. Default: the last 7 days."""
    return ops.scan(C.load(), _sel(since, until, last, ids, include_deleted), all)


@tool(annotations=READ_ONLY)
def status() -> dict[str, Any]:
    """Tingwu login and remaining hours, WebDAV, unfinished recordings, and the background job with the end of its log."""
    return ops.status(C.load())


@tool()
def archive(
    since: Since = None, until: Until = None, last: Last = None, ids: Ids = None, include_deleted: bool = False,
    file: Annotated[str | None, Field(description="absolute path of an audio or video file that is not in Voice Memos")] = None,
    title: Annotated[str | None, Field(description="with file: its title")] = None,
    time: Annotated[str | None, Field(description="with file: when it was recorded (Beijing time)")] = None,
    confirm: Annotated[bool, Field(description="false: only return the plan; true: start the background job")] = False,
) -> dict[str, Any]:
    """Transcribe recordings (or an audio/video file) with Tingwu and keep the original docx in raw. A video also gets the screenshots Tingwu takes when the picture changes: they are inside the docx, and fetch shows them after the segment they belong to. Without confirm, returns what would be uploaded, resumed or skipped. With confirm, checks the login and remaining hours, starts a background job (upload, wait for Tingwu, save the docx) and returns at once: follow it with status, then read the results with fetch."""
    cfg = C.load()
    sel = _sel(since, until, last, ids, include_deleted)
    if file and not Path(file).expanduser().is_absolute():
        raise UserError("file 要写绝对路径")
    if not file and sel.empty():
        raise UserError("要指定范围：since/until、last 或 ids；或者 file")
    dav = ops.open_dav(cfg)
    plan = ops.plan_archive(cfg, dav, Ledger(C.STATE_PATH), sel=None if file else sel, file=file, title=title, time=time)
    out = {**ops.plan_dict(plan, cfg), "started": False}
    if not confirm or plan.empty:
        return out
    with ops.open_sessions(cfg) as bs:
        out["quota"] = ops.check_tingwu(Tingwu(bs), plan)
    args = ["archive", "--yes"]
    if file:
        args += ["--file", str(Path(file).expanduser().resolve())]
        args += ["--title", title] if title else []
        args += ["--time", time] if time else []
    else:
        for it in plan.new + plan.resume:  # 按计划里的 ID，不按时间范围：开始之后新录的不会混进来
            args += ["--id", it.uid]
        if include_deleted:
            args.append("--include-deleted")
    out.update(started=True, job=jobs.start(args))
    return out


@tool()
def pull(wait_minutes: Annotated[int, Field(description="how long the background job waits for Tingwu")] = 60) -> dict[str, Any]:
    """Save the recordings Tingwu is still transcribing (after an archive job stopped waiting). Starts a background job; follow it with status."""
    pending = [e.get("name") for _, e in Ledger(C.STATE_PATH).items("transcribing")]
    if not pending:
        return {"started": False, "note": "没有转写中的录音"}
    return {"started": True, "pending": pending, "job": jobs.start(["pull", "--wait", str(wait_minutes)])}


@tool(name="import")
def import_task(
    name: Annotated[str | None, Field(description="the task name in Tingwu's default folder, exactly")] = None,
    trans_id: Annotated[str | None, Field(description="the Tingwu task ID (when several tasks share a name)")] = None,
    title: Annotated[str | None, Field(description="title for the raw file name (default: the task name)")] = None,
    time: Annotated[str | None, Field(description="when it happened, for the raw file name (Beijing time); default: when Tingwu received it")] = None,
    all: Annotated[bool, Field(description="without name/trans_id: also list the tasks that are already in raw")] = False,
    confirm: Annotated[bool, Field(description="false: only return the plan; true: start the background job")] = False,
) -> dict[str, Any]:
    """Bring a task that already exists in Tingwu's default folder (for example a video uploaded by hand in the web page) into raw. With no name or trans_id: lists the tasks that are not in raw yet. With one of them: returns the plan (where it would be saved, whether it is already there). With confirm: starts a background job (export the docx, save it; for a video also save the frames list next to it) and returns at once: follow it with status, then read it with fetch. An existing raw file is never overwritten."""
    cfg = C.load()
    dav = ops.open_dav(cfg)
    with ops.tingwu_session(cfg) as tw:
        if not (name or trans_id):
            return ops.import_listing(cfg, dav, tw, everything=all)
        plan = ops.import_plan(cfg, dav, tw, name=name, trans_id=trans_id, title=title, time=time)
    out = {**plan, "started": False}
    if not confirm:
        return out
    args = ["import", "--yes", "--trans-id", plan["task"]["transId"]]
    args += ["--title", title] if title else []
    args += ["--time", time] if time else []
    out.update(started=True, job=jobs.start(args))
    return out


@tool(annotations=READ_ONLY)
def fetch(
    ref: Annotated[str, Field(description="recording ID or its 8-character short ID")],
    segments: Annotated[str | None, Field(description="only these segments, e.g. 3 or 10-40")] = None,
    max_chars: Annotated[int | None, Field(description="cut each segment (and each frame summary) to this many characters")] = None,
) -> dict[str, Any]:
    """Read a transcript from raw, split into segments (speaker, timestamp, text). For a long recording, read a range of segments at a time. For a video, `frames` lists the screenshots that belong after a segment: n, at (time in the video), summary (what Tingwu says was being talked about, not a description of the picture) and path, a local PNG you can open to look at the screen."""
    return ops.fetch(C.load(), ref, segments, max_chars)


@tool(annotations=READ_ONLY)
def search(
    query: Annotated[str, Field(description="words; a segment must contain all of them")],
    since: Since = None, until: Until = None, last: Last = None, limit: int = 20,
) -> dict[str, Any]:
    """Find words in the transcripts in raw, newest first. Each hit gives the recording, segment number, speaker, timestamp and a snippet; read around it with fetch."""
    return ops.search(C.load(), query, ops.Selection(since=since, until=until, last=last), limit)


@tool()
def content(
    action: Literal["list", "read", "write", "delete", "pull", "push"],
    path: Annotated[str, Field(description="path inside content/, e.g. notes/2026/11/x.md")] = "",
    text: Annotated[str | None, Field(description="write: the whole new text")] = None,
    expect: Annotated[str | None, Field(description="write or delete an existing file: its version from list or read")] = None,
    dir: Annotated[str | None, Field(description="pull/push: local folder, default ~/.voicememo/content")] = None,
    delete: Annotated[bool, Field(description="push: also delete remote files deleted locally")] = False,
    dry_run: Annotated[bool, Field(description="push: only show what would change")] = False,
    discard: Annotated[bool, Field(description="pull: drop local changes that were not pushed")] = False,
) -> dict[str, Any]:
    """The free-form notes area voicememo/content (how it is organised: the voicememo skill and content/README.md). list, read, write or delete one file; an existing file is only replaced or deleted when expect is its current version, so no one's edit is lost. pull copies all of it to a local folder for a big reorganisation; push sends the local changes back, and refuses if the remote changed after the pull."""
    store = Content(ops.open_dav(C.load()))
    local = Path(dir).expanduser() if dir else C.HOME / "content"
    if action == "list":
        return {"files": store.list(path)}
    if action == "read":
        return store.read(path)
    if action == "write":
        if text is None:
            raise UserError("write 要给出 text")
        return store.write(path, text.encode("utf-8"), expect)
    if action == "delete":
        return store.delete(path, expect)
    if action == "pull":
        return store.pull(local, discard=discard)
    return store.push(local, delete=delete, dry_run=dry_run)


def main() -> None:
    server.run()
