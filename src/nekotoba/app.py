"""HTTP + MCP，一个端口。除了 /health，都要带 Authorization: Bearer <NEKOTOBA_TOKEN>。

HTTP（给 Mac 上的 voicememo 和以后的跟会采集端）：
  GET  /health
  POST /recordings          multipart：file，可选 name / title / recorded_at / source_id
  GET  /jobs                最近的任务
  GET  /jobs/{id}           一个任务（id 也可以是名字）
  GET  /jobs/{id}/transcript
开会（一次一场）：
  POST /meetings                 {title, people:[名字…]}，回 id；写字模型不在卡上时 ready=false，约一分钟后好，声音可以先送
  POST /meetings/{id}/audio?at=N  16 kHz 单声道 16 位的原始声音；at 是从第几个采样点开始，断了重发不会重复
  GET  /meetings/{id}?last=60    现在的样子：定稿、草稿、有谁、延迟（id 写 now 就是正在开的）
  GET  /meetings/{id}/events?after=N&wait=20  第 N 条之后的记录，没有就等；以后的功能接着这个读
  POST /meetings/{id}/name       {who:"新人1", name:"张三"}
  POST /meetings/{id}/end        散会，整场排队重算
MCP（给 agent）：/mcp，streamable HTTP。
"""

from __future__ import annotations

import asyncio
import hmac
import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations

from . import people as P
from . import settings as S
from . import store, worker
from .gpu import GPU
from .live import LIVE

server = MCPServer(
    "nekotoba",
    instructions=(
        "Local transcription service (Qwen3-ASR + voiceprint diarization) on the user's Windows GPU box. "
        "Transcripts, raw audio, the glossary and the people list live in the user's WebDAV (nekotoba/). "
        "Read the nekotoba skill before using these tools. Times are Beijing time."
    ),
)
RO = ToolAnnotations(readOnlyHint=True)


def _job_view(j: dict) -> dict:
    return {k: j[k] for k in ("id", "name", "status", "created", "started", "finished", "progress", "error", "meta") if k in j}


# ---------------- HTTP ----------------

@server.custom_route("/health", methods=["GET"])
async def health(request: Request):
    st = worker.STATE
    ok = st["gpu"] is not None and not st["gpu_error"]
    return JSONResponse(
        dict(ok=ok, gpu=st["gpu"], gpu_error=st["gpu_error"], running=st["current"], jobs=store.counts(), dav=bool(store.dav()),
             writer=GPU.state, meeting=LIVE.now.id if LIVE.now and not LIVE.now.ended else None),
        status_code=200 if ok else 503,
    )


@server.custom_route("/recordings", methods=["POST"])
async def upload(request: Request):
    form = await request.form(max_part_size=2 * 1024**3)
    f = form.get("file")
    if f is None or not hasattr(f, "read"):
        return JSONResponse({"error": "要有 file"}, status_code=400)
    data = await f.read()
    if not data:
        return JSONResponse({"error": "文件是空的"}, status_code=400)
    ext = Path(f.filename or "a.m4a").suffix.lower() or ".m4a"
    title = str(form.get("title") or Path(f.filename or "录音").stem)
    try:
        name = store.safe_name(str(form["name"])) if form.get("name") else store.make_name(title, data, form.get("recorded_at"))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    meta = {k: str(form[k]) for k in ("title", "recorded_at", "source_id") if form.get(k)}
    meta["filename"] = f.filename
    meta["bytes"] = len(data)
    old = store.get_job(name)
    if old and old["status"] in ("queued", "running", "done") and form.get("force") != "1":
        return JSONResponse({"job": _job_view(old), "note": "同名任务已经有了；要重转加 force=1"})
    return JSONResponse({"job": _job_view(store.add_job(name, ext, data, meta))})


@server.custom_route("/jobs", methods=["GET"])
async def jobs(request: Request):
    return JSONResponse({"jobs": [_job_view(j) for j in store.list_jobs(int(request.query_params.get("limit", 50)))]})


@server.custom_route("/jobs/{jid}", methods=["GET"])
async def job(request: Request):
    j = store.get_job(request.path_params["jid"])
    return JSONResponse({"job": _job_view(j)} if j else {"error": "没有这个任务"}, status_code=200 if j else 404)


@server.custom_route("/jobs/{jid}/transcript", methods=["GET"])
async def transcript(request: Request):
    r = store.load_result(store.get_job(request.path_params["jid"]))
    return JSONResponse(r if r else {"error": "还没有结果"}, status_code=200 if r else 404)


# ---------------- 开会 ----------------

def _meeting_route(path: str, method: str):
    """没有这场会 → 404；说法不对 → 400，都带上原因。"""
    def wrap(f):
        async def g(request: Request):
            try:
                return JSONResponse(await f(request))
            except KeyError:
                return JSONResponse({"error": "没有这场会，或者它不是正在开的这场"}, status_code=404)
            except ValueError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
        server.custom_route(path, methods=[method])(g)
        return f
    return wrap


@_meeting_route("/meetings", "POST")
async def meeting_start(request: Request):
    b = await request.json()
    return await run_in_threadpool(LIVE.start, str(b.get("title") or "会议"), b.get("people"))


@_meeting_route("/meetings/{mid}/audio", "POST")
async def meeting_audio(request: Request):
    at = request.query_params.get("at")
    data = await request.body()
    return dict(received=await run_in_threadpool(LIVE.push, request.path_params["mid"], data, int(at) if at else None))


@_meeting_route("/meetings/{mid}", "GET")
async def meeting_now(request: Request):
    last = request.query_params.get("last")
    return dict(LIVE.get(request.path_params["mid"]).snapshot(float(last) if last else None), ready=GPU.ready.is_set(), gpu=GPU.state)


@_meeting_route("/meetings/{mid}/events", "GET")
async def meeting_events(request: Request):
    m = LIVE.get(request.path_params["mid"])
    after, wait = int(request.query_params.get("after", 0)), min(25.0, float(request.query_params.get("wait", 0)))
    for _ in range(int(wait / 0.1)):
        if m.seq > after or m.ended:
            break
        await asyncio.sleep(0.1)
    return dict(events=m.events(after), ended=m.ended)


@_meeting_route("/meetings/{mid}/name", "POST")
async def meeting_name(request: Request):
    b = await request.json()
    return LIVE.get(request.path_params["mid"]).rename(str(b.get("who", "")).strip(), str(b.get("name", "")).strip())


@_meeting_route("/meetings/{mid}/end", "POST")
async def meeting_end(request: Request):
    return await run_in_threadpool(LIVE.end, request.path_params["mid"])


# ---------------- MCP ----------------

def _fmt(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def _names(result: dict) -> dict[str, str]:
    """S1 → 人表里的名字（确认过的）或"可能是 某某"（没确认的）。"""
    return P.labels_for(result.get("name", ""))


@server.tool(annotations=RO)
def status() -> dict:
    """Queue, GPU and WebDAV state of the transcription service."""
    st = worker.STATE
    return dict(gpu=st["gpu"], gpu_error=st["gpu_error"], running=st["current"], jobs=store.counts(), dav=bool(store.dav()),
                recent=[_job_view(j) for j in store.list_jobs(10)])


@server.tool(annotations=RO)
def transcripts(limit: Annotated[int, Field(ge=1, le=500)] = 50) -> list[dict]:
    """List transcribed recordings (newest first): name, duration, speakers."""
    out = []
    for j in store.list_jobs(limit):
        r = store.load_result(j) if j["status"] == "done" else None
        out.append(dict(name=j["name"], status=j["status"], duration_s=r and r["duration_s"],
                        speakers=r and [s["id"] for s in r["speakers"]], progress=j["progress"]))
    return out


@server.tool(annotations=RO)
def fetch(
    name: Annotated[str, Field(description="recording name or job id")],
    start: Annotated[float, Field(description="seconds")] = 0,
    end: Annotated[float | None, Field(description="seconds; default: to the end")] = None,
    speaker: Annotated[str | None, Field(description="only this speaker, e.g. S2")] = None,
    max_chars: Annotated[int, Field(ge=500, le=60000)] = 20000,
) -> str:
    """Read a transcript as numbered lines: [#i mm:ss–mm:ss] S1(name): text."""
    j = store.get_job(name)
    r = store.load_result(j)
    if not r:
        return f"没有结果：{name}（{j['status'] if j else '没有这个任务'}）"
    names = _names(r)
    lines, n = [], 0
    for s in r["segments"]:
        if s["end"] < start or (end is not None and s["start"] > end) or (speaker and s["speaker"] != speaker):
            continue
        who = s["speaker"] + (f"({names[s['speaker']]})" if s["speaker"] in names else "")
        line = f"[#{s['i']} {_fmt(s['start'])}–{_fmt(s['end'])}] {who}: {s['text']}"
        n += len(line)
        if n > max_chars:
            lines.append(f"…（到 #{s['i']} 截断；用 start={s['start']:.0f} 接着读）")
            break
        lines.append(line)
    head = f"{r['name']} · {_fmt(r['duration_s'])} · 说话人 " + "、".join(f"{x['id']} {x['seconds']:.0f}s" for x in r["speakers"]) + f" · 词表 {r['glossary']['terms']} 条（{r['glossary']['sha']}）"
    return head + "\n" + "\n".join(lines)


@server.tool(annotations=RO)
def search(query: str, limit: Annotated[int, Field(ge=1, le=200)] = 30) -> list[dict]:
    """Find a word or phrase in all transcripts. Returns recording, segment number, time, speaker, text."""
    q = query.lower()
    hits = []
    for j in store.list_jobs(1000):
        r = store.load_result(j) if j["status"] == "done" else None
        if not r:
            continue
        names = _names(r)
        for s in r["segments"]:
            if q in s["text"].lower():
                hits.append(dict(name=r["name"], i=s["i"], at=_fmt(s["start"]), speaker=s["speaker"],
                                 who=names.get(s["speaker"]), text=s["text"][:300]))
                if len(hits) >= limit:
                    return hits
    return hits


@server.tool()
def glossary(
    action: Literal["list", "add", "remove"] = "list",
    term: str | None = None,
    note: str | None = None,
) -> dict:
    """The glossary fed to the ASR (names, organisations, products, jargon). Stored in WebDAV nekotoba/glossary.yaml.
    New terms apply to the next transcription; use retranscribe to redo old recordings."""
    items, src = store.load_glossary()
    if action == "list":
        return dict(source=src, terms=items)
    if not term or not term.strip():
        return dict(error="要给 term")
    term = term.strip()
    items = [x for x in items if x["term"] != term]
    if action == "add":
        items.append({"term": term, **({"note": note} if note else {})})
    return dict(saved=store.save_glossary(items), count=len(items))


@server.tool()
def retranscribe(name: str) -> dict:
    """Queue a recording again (e.g. after adding glossary terms). Uses the audio kept on the server."""
    j = store.get_job(name)
    if not j or not os.path.exists(j["audio"]):
        return dict(error="没有这条录音的音频")
    data = Path(j["audio"]).read_bytes()
    return dict(job=_job_view(store.add_job(j["name"], Path(j["audio"]).suffix, data, j["meta"])))


@server.tool()
def people(
    action: Literal["list", "name", "rebuild"] = "list",
    person: Annotated[str | None, Field(description="person id from list, e.g. P3")] = None,
    display_name: str | None = None,
) -> dict:
    """People recognised across recordings by voiceprint. list: everyone, with where they speak and sample lines;
    name: confirm a person's name (the user must say who it is — never guess); rebuild: recluster all transcripts."""
    if action == "rebuild":
        return P.rebuild()
    if action == "name":
        if not person or not display_name:
            return dict(error="要给 person 和 display_name")
        return P.set_name(person, display_name.strip())
    return P.summary()


@server.tool()
def meeting(
    action: Annotated[Literal["now", "name"], Field(description="now: who said what so far; name: tell who a newcomer is")] = "now",
    last_seconds: Annotated[float | None, Field(description="only the last N seconds; omit for the whole meeting")] = None,
    who: Annotated[str | None, Field(description="for name: the label shown now, e.g. 新人1")] = None,
    display_name: Annotated[str | None, Field(description="for name: the person's name, as the user said it")] = None,
) -> dict:
    """The meeting being recorded right now, updated every 5 seconds. `lines` are final; `drafts` (last ~10 s) may still change.
    Start and end meetings from the Mac with `voicememo meet`. Name someone only when the user says who it is — never guess."""
    m = LIVE.now
    if m is None:
        return dict(error="现在没有在开的会")
    if action == "name":
        if not who or not display_name:
            return dict(error="要给 who 和 display_name")
        try:
            return m.rename(who, display_name.strip())
        except ValueError as e:
            return dict(error=str(e))
    return m.snapshot(last_seconds)


# ---------------- 启动 ----------------

class Auth:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] != "/health":
            got = dict(scope["headers"]).get(b"authorization", b"").decode()
            if not hmac.compare_digest(got, f"Bearer {S.TOKEN}"):
                await JSONResponse({"error": "要带令牌"}, status_code=401)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def build():
    # 回普通 JSON、不保持会话：用不到服务器主动推送；本机代理转发 SSE 流时 Claude Code 的版本探测会超时（2026-12-21）
    app = server.streamable_http_app(
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        max_request_body_size=16 * 1024**2,
    )
    return Auth(app)


def main() -> None:
    import uvicorn

    if not S.TOKEN:
        raise SystemExit("没设 NEKOTOBA_TOKEN，不启动")
    worker.start()
    uvicorn.run(build(), host=S.HOST, port=S.PORT, log_level="info")


if __name__ == "__main__":
    main()
