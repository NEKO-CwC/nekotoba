"""voicememo 命令行。MCP 里有同名的工具（voicememo mcp）。

  scan     列出录音和处理状态（默认最近 7 天）
  status   听悟登录、剩余时长、WebDAV、没做完的录音、后台任务
  archive  上传转写（音频或视频），原文 docx 存进 raw；不加 --yes 只列计划
  pull     取回转写中的录音
  import   取回听悟里已有的任务（比如网页上手动传的）进 raw；不加参数列出还没进 raw 的任务
  fetch    按段读一条转写（视频的画面跟在对应的段后面）
  search   在 raw 的原文里找词
  content  content/ 的读写：ls、read、write、rm、pull、push
  storage  WebDAV：login 存密码、test 检查、init 建目录
  session  open：打开听悟的接管页面，重新登录
  mcp      以 MCP 服务器方式运行（stdio），给 Claude Code、Codex 用
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from pathlib import Path

from . import config as C
from . import keychain, ops
from .content import Content
from .dav import Dav, DavError
from .errors import UserError
from .memos import MemosError
from .sessions import SessionsError
from .tingwu import TingwuError


def dump(data) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def selection(args) -> ops.Selection:
    return ops.Selection(since=args.since, until=args.until, last=args.last,
                         ids=getattr(args, "id", []), include_deleted=getattr(args, "include_deleted", False))


def print_plan(p: dict) -> None:
    for x in p["upload"]:
        print(f"上传  {x['time']}  {x['duration']:>8}  {x['id']}  {x['title']}")
    for x in p["resume"]:
        print(f"取回  {x['time']}  {x['duration']:>8}  {x['id']}  {x['title']}（{x['reason']}）")
    for x in p["skip"]:
        print(f"跳过  {x['time']}  {x['duration']:>8}  {x['id']}  {x['title']}：{x['reason']}")


def report(result: dict) -> int:
    for x in result["done"]:
        print(f"  已进 raw：{x['raw']}")
    for x in result["transcribing"]:
        print(f"  还在转写：{x['name']}（稍后运行 voicememo pull 取回）")
    for x in result["failed"]:
        print(f"  {x['status']}：{x['name']}：{x['error'] or ''}")
    print(f"完成 {len(result['done'])} 条，转写中 {len(result['transcribing'])} 条，失败 {len(result['failed'])} 条。")
    return 1 if result["failed"] else 0


# ---------- 命令 ----------

def cmd_scan(args, cfg: C.Config) -> int:
    data = ops.scan(cfg, selection(args), args.all)
    if args.json:
        dump(data)
        return 0
    print(f"共 {len(data['recordings'])} 条（时间按{ops.zone_label(cfg.timezone)}）")
    for x in data["recordings"]:
        print(f"{x['time']}  {x['duration']:>8}  {x['status']}  {x['id']}  {x['title']}")
    if data["note"]:
        print(data["note"])
    return 0


def cmd_status(args, cfg: C.Config) -> int:
    data = ops.status(cfg)
    if args.json:
        dump(data)
        return 0
    t = data["tingwu"]
    if t.get("error"):
        print(f"听悟：查不到（{t['error']}）")
    elif t["loggedIn"]:
        print(f"听悟：已登录，剩余 {t['remaining_hours']} / {t['max_hours']} 小时")
    else:
        print(f"听悟：{ops.RELOGIN}")
    w = data["webdav"]
    if w["ok"]:
        print(f"WebDAV：可以访问 {w['folder']}" + ("" if w["exists"] else "（目录还没建，运行 voicememo storage init）"))
    else:
        print(f"WebDAV：{w['error']}")
    print("处理记录：" + ("，".join(f"{k} {v}" for k, v in data["ledger"].items()) or "还没有"))
    for u in data["unfinished"]:
        code = f"（听悟状态 {u['tingwuStatus']}）" if u.get("tingwuStatus") is not None else ""
        print(f"  {u['status']}：{u['name']}{code} {u['error'] or ''}".rstrip())
    job = data["job"]
    if job:
        if job["running"]:
            state = "正在运行"
        else:
            state = "上次运行成功" if job.get("ok") else f"上次运行出错：{job.get('error')}" if job.get("ended") else "上次运行中断了"
        print(f"后台任务：{job['command']}（{job['started']} 开始），{state}" + (f"\n  日志：{job['log']}" if job.get("log") else ""))
        if job["running"] or not job.get("ok"):
            for line in job.get("tail") or []:
                print(f"  | {line}")
    return 0


def cmd_archive(args, cfg: C.Config) -> int:
    sel = selection(args)
    if not args.file and sel.empty():
        raise UserError("要指定范围：--since/--until、--last 或 --id")
    dav = ops.open_dav(cfg)
    plan = ops.plan_archive(cfg, dav, ops.Ledger(C.STATE_PATH), sel=None if args.file else sel,
                            file=args.file, title=args.title, time=args.time)
    p = ops.plan_dict(plan, cfg)
    print_plan(p)
    if plan.empty:
        print("没有要处理的录音。")
        return 0
    print(f"要上传 {len(p['upload'])} 条，共 {p['upload_duration']}；接着取回 {len(p['resume'])} 条。时间按{ops.zone_label(cfg.timezone)}。")
    if not args.yes:
        print("这只是计划，还没有上传。确认后加 --yes 再运行一次。")
        return 0
    result = ops.run_archive(cfg, plan, dav, wait=not args.no_wait, speakers=args.speakers, lang=args.lang)
    if args.no_wait and result["transcribing"]:
        print(f"已提交 {len(result['transcribing'])} 条，稍后运行 voicememo pull 取回。")
    return report(result)


def cmd_pull(args, cfg: C.Config) -> int:
    result = ops.run_pull(cfg, args.wait * 60)
    if result.get("note"):
        print(result["note"])
        return 0
    return report(result)


def cmd_import(args, cfg: C.Config) -> int:
    dav = ops.open_dav(cfg)
    with ops.tingwu_session(cfg) as tw:
        if not (args.name or args.trans_id):
            data = ops.import_listing(cfg, dav, tw, everything=args.all)
            if args.json:
                dump(data)
                return 0
            what = "" if args.all else "还没进 raw 的"
            print(f"听悟默认文件夹里{what}任务 {len(data['tasks'])} 个（时间按{ops.zone_label(cfg.timezone)}）")
            for t in data["tasks"]:
                mark = "已在 raw" if t["in_raw"] else {"done": "转完了", "failed": "失败", "running": "没转完"}.get(t["state"], t["state"])
                print(f"{t['time'] or '时间不明':<16}  {t['duration']:>8}  {mark:<6}  {t['transId']}  {t['name']}")
            if data["tasks"] and not args.all:
                print("取回哪个：voicememo import --name <任务名>（先看计划，确认后加 --yes）")
            return 0
        plan = ops.import_plan(cfg, dav, tw, name=args.name, trans_id=args.trans_id, title=args.title, time=args.time)
        if args.json and not args.yes:
            dump(plan)
            return 0
        t = plan["task"]
        print(f"任务  {t['name']}  {t['duration']}  {t['format'] or ''}  {t['transId']}")
        print(f"存到  {plan['raw']}" + ("（已经在 raw，保留原文件；视频的话补上画面清单）" if plan["exists"] else ""))
        if not args.yes:
            print("这只是计划，还没有写进 raw。确认后加 --yes 再运行一次。")
            return 0
        result = ops.run_import(cfg, plan, dav, tw)
        if args.json:
            dump(result)
        elif result["frames"]:
            print(f"画面清单：{result['sidecar']}（{result['frames']} 张）")
    return 0


def print_frame(f: dict) -> None:
    where = f" · {f['at']}" if f.get("at") else ""
    print(f"  〔画面 {f['n']}{where}〕{f['path']}")
    if f.get("summary"):
        text = f["summary"].replace("\n", " ")
        print(f"    听悟摘要：{text[:60]}{'…' if len(text) > 60 else ''}")


def cmd_fetch(args, cfg: C.Config) -> int:
    data = ops.fetch(cfg, args.ref, args.segments, args.max_chars)
    if args.json:
        dump(data)
        return 0
    extra = f"，{data['frames']} 张画面（图在 {data['frames_dir']}）" if data.get("frames") else ""
    print(f"{data['title']}\n{data['date']}\nraw：{data['raw']}（共 {data['total']} 段）{extra}\n")
    for f in data.get("frames_before", []):
        print_frame(f)
    for s in data["segments"]:
        print(f"[{s['i']}] {s['speaker']}  {s['time']}\n{s['text']}\n")
        for f in s.get("frames", []):
            print_frame(f)
    return 0


def cmd_search(args, cfg: C.Config) -> int:
    data = ops.search(cfg, " ".join(args.query), selection(args), args.limit)
    if args.json:
        dump(data)
        return 0
    more = "（还有更多，加大 --limit 或缩小时间范围）" if data["more"] else ""
    print(f"找到 {len(data['hits'])} 处{more}，查了 {data['searched']} 份原文")
    for h in data["hits"]:
        if h.get("frame"):
            where = f"画面 {h['frame']} · {h['at']}" + (f"（#{h['segment']} 附近）" if h["segment"] else "")
        else:
            where = f"#{h['segment']} {h['speaker']} {h['at']}" if h["segment"] else "标题"
        print(f"{h['time']}  {h['id']}  {h['title']}  {where}\n  {h['snippet']}")
    return 0


def cmd_content(args, cfg: C.Config) -> int:
    store = Content(ops.open_dav(cfg))
    a = {"list": "ls", "delete": "rm"}.get(args.action, args.action)  # MCP 里叫 list、delete
    if a in ("read", "write", "rm") and not args.path:
        raise UserError(f"content {a} 要给出文件路径")
    if a == "ls":
        files = store.list(args.path or "")
        if args.json:
            dump(files)
            return 0
        for f in files:
            print(f"{f['size']:>9}  {f['modified'] or '':<29}  {f['path']}")
        print(f"共 {len(files)} 个文件")
    elif a == "read":
        d = store.read(args.path)
        if args.json:
            dump(d)
        elif d.get("binary"):
            print(f"{d['path']} 不是文本（{d['size']} 字节），用 voicememo content pull 拉到本地看")
        else:
            sys.stdout.write(d["text"])
    elif a == "write":
        data = Path(args.file).expanduser().read_bytes() if args.file else sys.stdin.buffer.read()
        d = store.write(args.path, data, args.expect)
        print(f"已{'新建' if d['created'] else '更新'} {d['path']}（{d['size']} 字节，version {d['version']}）")
    elif a == "rm":
        d = store.delete(args.path, args.expect)
        print(f"已删除 {d['path']}" if d["deleted"] else f"{d['path']} 本来就不在")
    elif a == "pull":
        d = store.pull(Path(args.dir), discard=args.discard)
        print(f"已把 content 拉到 {d['dir']}（{d['files']} 个文件）。改好以后运行 voicememo content push")
    elif a == "push":
        d = store.push(Path(args.dir), delete=args.delete, dry_run=args.dry_run)
        for p in d["upload"]:
            print(f"上传  {p}")
        for p in d["delete"]:
            print(f"删除  {p}")
        for p in d["kept"]:
            print(f"保留  {p}（本地删了；要在远端也删掉，加 --delete）")
        if not (d["upload"] or d["delete"]):
            print("没有要推的改动。")
        elif not d["pushed"]:
            print("这只是计划，去掉 --dry-run 再运行一次。")
    return 0


def cmd_storage(args, cfg: C.Config) -> int:
    C.need(cfg, "dav_url")
    if args.action == "login":
        if args.from_magpie:
            path = Path.home() / ".config/magpie/sync.json"
            try:
                sync = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise UserError(f"读不到 Magpie 的同步配置：{e}") from e
            same_host = urllib.parse.urlsplit(sync.get("url", "")).netloc == urllib.parse.urlsplit(cfg.dav_url).netloc
            if sync.get("user") != cfg.dav_user or not same_host:
                raise UserError("Magpie 同步用的不是同一个 WebDAV 地址或账户，没有导入")
            if not sync.get("password") or not keychain.store(cfg.dav_user, sync["password"]):
                raise UserError("没能从 Magpie 导入密码")
            print("已从 Magpie 的同步配置导入密码，存进了钥匙串（没有打印）。")
        else:
            print(f"给 WebDAV 账户 {cfg.dav_user}（{cfg.dav_url}）设置密码，输入时不显示：")
            if not keychain.prompt(cfg.dav_user):
                raise UserError("要在终端里运行。也可以用 --from-magpie 从 Magpie 的同步配置导入")
        args.action = "test"
    if args.action == "test":
        password = keychain.get(cfg.dav_user)
        if not password:
            raise UserError(ops.NO_PASSWORD)
        base = Dav(cfg.dav_url, cfg.dav_user, password, "")
        if base.stat("") is None:
            raise UserError(f"WebDAV 地址不存在：{cfg.dav_url}")
        exists = base.stat(cfg.dav_root) is not None
        print(f"WebDAV 可以访问：{cfg.dav_url}（账户 {cfg.dav_user}）")
        print(f"{cfg.dav_root}/ " + ("已存在" if exists else "还没建，运行 voicememo storage init"))
        return 0
    if args.action == "init":
        dav = ops.open_dav(cfg)
        dav.makedirs("raw")
        dav.makedirs("content")
        if dav.stat("content/README.md") is None:
            dav.put("content/README.md", ops.CONTENT_README.encode("utf-8"), "text/markdown; charset=utf-8")
        print(f"已建好 {dav.url}：raw/、content/（附 content/README.md）")
        return 0
    return 2


def cmd_session(args, cfg: C.Config) -> int:
    from .takeover import open_view

    return 0 if open_view(cfg) else 1


def cmd_mcp(args, cfg: C.Config) -> int:
    from .mcp_server import main as serve

    serve()
    return 0


# ---------- 入口 ----------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="voicememo", description="语音备忘录 → 听悟转写 → 原文 docx 存进你的 WebDAV。")
    sub = p.add_subparsers(dest="cmd", required=True)

    def time_range(sp):
        sp.add_argument("--since", help="开始时间（含），如 2026-11-29 或 '2026-11-29 14:00'（按配置的时区，默认北京时间）")
        sp.add_argument("--until", help="结束时间（不含）")
        sp.add_argument("--last", help="最近一段时间，如 6h、2d")

    def selection_args(sp):
        time_range(sp)
        sp.add_argument("--id", action="append", default=[], help="录音 ID 或 8 位短 ID，可写多次")
        sp.add_argument("--include-deleted", action="store_true", help="包括“最近删除”里的录音")

    sp = sub.add_parser("scan", help="列出录音和处理状态（默认最近 7 天）")
    selection_args(sp)
    sp.add_argument("--all", action="store_true", help="不限时间")
    sp.add_argument("--json", action="store_true")

    sp = sub.add_parser("status", help="听悟登录、剩余时长、WebDAV、没做完的录音、后台任务")
    sp.add_argument("--json", action="store_true")

    sp = sub.add_parser("archive", help="上传转写（音频或视频），原文 docx 存进 raw；不加 --yes 只列计划")
    selection_args(sp)
    sp.add_argument("--file", type=Path, help="转写任意一个音频或视频文件（不是语音备忘录里的）；视频会带上听悟按画面变化截的图")
    sp.add_argument("--title", help="和 --file 一起用：标题（默认文件名）")
    sp.add_argument("--time", help="和 --file 一起用：录音时间（默认文件修改时间）")
    sp.add_argument("--yes", action="store_true", help="确认上传")
    sp.add_argument("--no-wait", action="store_true", help="只上传，不等转写完；之后用 pull 取回")
    sp.add_argument("--speakers", type=int, choices=sorted(C.SPEAKERS), help="区分说话人：-1 不区分、1 单人、2 两人、0 多人（默认）")
    sp.add_argument("--lang", help="cn、en、ja、cant、cn_en")

    sp = sub.add_parser("pull", help="取回转写中的录音")
    sp.add_argument("--wait", type=int, default=30, help="最多等几分钟（默认 30）")

    sp = sub.add_parser("import", help="取回听悟里已有的任务（比如手动上传的）进 raw；不加参数列出还没进 raw 的，不加 --yes 只列计划")
    sp.add_argument("--name", help="听悟里的任务名（要一模一样）")
    sp.add_argument("--trans-id", help="听悟任务 ID（同名任务有好几个时用）")
    sp.add_argument("--title", help="raw 文件名里的标题（默认任务名）")
    sp.add_argument("--time", help="raw 文件名里的时间（默认听悟收到任务的时间），如 '2026-12-09 14:20'")
    sp.add_argument("--all", action="store_true", help="不带 --name 时：连已经在 raw 里的也列出来")
    sp.add_argument("--yes", action="store_true", help="确认存进 raw")
    sp.add_argument("--json", action="store_true")

    sp = sub.add_parser("fetch", help="按段读一条转写")
    sp.add_argument("ref", help="录音 ID 或 8 位短 ID")
    sp.add_argument("--segments", help="只取某几段，如 3 或 2-5")
    sp.add_argument("--max-chars", type=int, help="每段最多多少字")
    sp.add_argument("--json", action="store_true")

    sp = sub.add_parser("search", help="在 raw 的原文里找词（一段话里要包含所有的词）")
    sp.add_argument("query", nargs="+", help="要找的词")
    time_range(sp)
    sp.add_argument("--limit", type=int, default=20, help="最多列多少处（默认 20）")
    sp.add_argument("--json", action="store_true")

    sp = sub.add_parser("content", help="content/ 的读写：ls、read、write、rm、pull、push")
    sp.add_argument("action", choices=["ls", "list", "read", "write", "rm", "delete", "pull", "push"])
    sp.add_argument("path", nargs="?", help="content 里的路径，如 notes/2026/11/x.md")
    sp.add_argument("--expect", help="write、rm 已有的文件：读到的 version")
    sp.add_argument("--file", help="write：从这个文件读内容（默认读标准输入）")
    sp.add_argument("--dir", default=str(C.HOME / "content"), help="pull、push：本地目录（默认 ~/.voicememo/content）")
    sp.add_argument("--discard", action="store_true", help="pull：放弃本地没推回去的改动")
    sp.add_argument("--delete", action="store_true", help="push：本地删掉的，远端也删")
    sp.add_argument("--dry-run", action="store_true", help="push：只看要改什么")
    sp.add_argument("--json", action="store_true")

    sp = sub.add_parser("storage", help="WebDAV：login 存密码、test 检查、init 建目录")
    sp.add_argument("action", choices=["login", "test", "init"])
    sp.add_argument("--from-magpie", action="store_true", help="和 login 一起用：从 Magpie 的同步配置导入密码")

    sp = sub.add_parser("session", help="open：打开听悟的接管页面，重新登录（要在你自己的终端里运行）")
    sp.add_argument("action", choices=["open"])

    sp = sub.add_parser("send", help="把录音送到 nekotoba 服务做本地转写；不加 --yes 只列计划")
    selection_args(sp)
    sp.add_argument("--all", action="store_true", help="不限时间（初始化用）")
    sp.add_argument("--yes", action="store_true", help="确认发送")
    sp.add_argument("--force", action="store_true", help="服务上已有同名的也重转")
    sp.add_argument("--with", dest="people", nargs="+", default=[], metavar="名字", help="这场有谁（用户说的；一次只能给一条录音写）")
    sp.add_argument("--count", type=int, help="这场一共几个人，连用户自己；多出来的声音不算人")
    sp.add_argument("--login", action="store_true", help="把 nekotoba 的令牌存进钥匙串（提示输入，不回显）")

    sp = sub.add_parser("meet", help="开会：收麦克风，边开边看谁说了什么（nekotoba 服务）；Ctrl-C 散会")
    sp.add_argument("title", nargs="?", default="会议", help="会议名字")
    sp.add_argument("--with", dest="people", nargs="+", default=[], metavar="名字", help="参会的人；不写就拿人表里所有有名字的人来比")
    sp.add_argument("--count", type=int, help="一共几个人，连自己；多出来的声音不算人")
    sp.add_argument("--mic", help="用哪个麦克风（编号或名字，见 --mics）；默认用系统的")
    sp.add_argument("--mics", action="store_true", help="列出麦克风")
    sp.add_argument("--file", help="不收麦克风，把一条录音按原速放一遍（试用）")
    sp.add_argument("--resend", action="store_true", help="补送上次断线留在本机的会议录音")

    sub.add_parser("mcp", help="以 MCP 服务器方式运行（stdio），给 Claude Code、Codex 用")
    sub.add_parser("nekotoba-mcp", help="本机桥接：以 stdio MCP 方式把请求转给 nekotoba 服务（令牌从钥匙串取）")
    return p


def cmd_send(args, cfg: C.Config) -> int:
    from . import send

    if args.login:
        return send.login()
    sel = selection(args)
    if sel.empty() and not args.all:
        raise UserError("要指定范围：--since/--until、--last、--id，或 --all")
    recs = send.plan(cfg, sel)
    total = sum(r.duration for r in recs)
    for r in recs:
        print(f"{ops.local_time(r.start, cfg.timezone)}  {ops.fmt_duration(r.duration):>8}  {r.short}  {r.title}")
    print(f"共 {len(recs)} 条，{ops.fmt_duration(total)}。")
    if not args.yes:
        print("这只是计划，还没有发送。确认后加 --yes 再运行一次。")
        return 0
    out = send.run(cfg, recs, force=args.force, people=args.people, count=args.count)
    bad = [x for x in out if x.get("error")]
    print(f"送出 {len(out) - len(bad)} 条" + (f"，失败 {len(bad)} 条" if bad else "") + "。进度看服务的 /jobs 或 MCP 的 status。")
    return 1 if bad else 0


def cmd_meet(args, cfg: C.Config) -> int:
    from . import meet, send

    if args.mics:
        return meet.mics()
    if args.resend:
        return meet.resend(send.server_url(cfg), send.token())
    return meet.run(cfg, args.title, args.people, args.mic, args.file, args.count)


def cmd_nekotoba_mcp(args, cfg: C.Config) -> int:
    from . import nekotoba_bridge

    return nekotoba_bridge.main()


COMMANDS = {
    "scan": cmd_scan, "status": cmd_status, "archive": cmd_archive, "pull": cmd_pull, "import": cmd_import,
    "fetch": cmd_fetch, "search": cmd_search, "content": cmd_content, "storage": cmd_storage, "session": cmd_session,
    "mcp": cmd_mcp, "send": cmd_send, "meet": cmd_meet, "nekotoba-mcp": cmd_nekotoba_mcp,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = C.load()
        return COMMANDS[args.cmd](args, cfg)
    except (UserError, MemosError, DavError, SessionsError, TingwuError) as e:
        print(f"出错：{e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断。做完的步骤记在 ~/.voicememo/state.json，下次运行会接着做。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
