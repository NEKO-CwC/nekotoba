"""开会：收麦克风，送到 nekotoba 服务，边开边看"谁说了什么"。

  voicememo meet "周会" --with 张三 李四        开始；按 Ctrl-C 散会
  开着的时候输入  新人1=王五  再回车，就告诉它那个声音是谁。

声音先写进本机的 ~/.voicememo/meetings/，再送出去：网断了接着录，通了从断的地方补送；
服务整个没了，散会时把本机这份当成一条录音送去转。
"""

from __future__ import annotations

import datetime as dt
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path

import requests

from . import config as C
from . import send
from .errors import UserError

SR = 16000
GREY, RESET = "\x1b[90m", "\x1b[0m"


def _ffmpeg() -> str:
    f = shutil.which("ffmpeg")
    if not f:
        raise UserError("要先装 ffmpeg：brew install ffmpeg")
    return f


NO_MIC = "这台 Mac 上没有麦克风：换一台有麦克风的（比如 MacBook），或者接一个 USB 麦克风。"


def found_mics() -> list[str]:
    r = subprocess.run([_ffmpeg(), "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""], capture_output=True, text=True)
    out, on = [], False
    for line in r.stderr.splitlines():
        if "video devices" in line or "audio devices" in line:
            on = "audio devices" in line
        elif on and "] [" in line:
            out.append(line.split("] ", 1)[1])
    return out


def mics() -> int:
    """列出这台 Mac 上能用的麦克风。"""
    got = found_mics()
    print("\n".join(got) if got else NO_MIC)
    return 0 if got else 1


def source(mic: str | None, file: str | None) -> list[str]:
    """--file 是拿一条录音按原速放一遍，试用和测试时用。"""
    inp = ["-re", "-i", file] if file else ["-f", "avfoundation", "-i", f":{mic or 'default'}"]
    return [_ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error", *inp, "-ac", "1", "-ar", str(SR), "-flush_packets", "1", "-f", "s16le", "-"]


def folder() -> Path:
    d = C.HOME / "meetings"
    d.mkdir(parents=True, exist_ok=True)
    return d


def width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def line_text(x: dict) -> str:
    m, s = divmod(int(x["start"]), 60)
    return f"[{m:02d}:{s:02d}] {x['name']}：{x['text']}"


class Screen:
    """定稿的往上滚，最近十来秒的草稿用灰字留在最下面，每次重画。"""

    def __init__(self, out=None):
        out = out or sys.stdout
        self.out, self.tty, self.rows = out, out.isatty(), 0

    def show(self, finals: list[str], drafts: list[str]) -> None:
        if not self.tty:
            for t in finals:
                print(t, file=self.out, flush=True)
            return
        cols = shutil.get_terminal_size().columns
        s = f"\x1b[{self.rows}F\x1b[J" if self.rows else ""
        s += "".join(t + "\n" for t in finals) + "".join(f"{GREY}{t}{RESET}\n" for t in drafts)
        self.rows = sum(max(1, -(-width(t) // cols)) for t in drafts)
        self.out.write(s)
        self.out.flush()


class Client:
    def __init__(self, url: str, tok: str):
        self.url = url
        self.http = requests.Session()
        self.http.trust_env = False  # 不走本机代理：服务在内网
        self.http.headers["Authorization"] = f"Bearer {tok}"

    def call(self, method: str, path: str, timeout=(5, 40), **kw) -> dict:
        r = self.http.request(method, self.url + path, timeout=timeout, **kw)
        try:
            d = r.json()
        except ValueError:
            d = {"error": f"HTTP {r.status_code}"}
        if r.status_code == 404:
            raise LookupError(d.get("error", "没有这场会"))
        if r.status_code >= 400:
            raise UserError(d.get("error", f"HTTP {r.status_code}"))
        return d


class Sender(threading.Thread):
    """从本机那份文件里读，送到服务收到的地方为止；断了就等一会儿从断的地方接着送。"""

    def __init__(self, c: Client, mid: str, path: Path):
        super().__init__(daemon=True)
        self.c, self.mid, self.path = c, mid, path
        self.sent, self.stop, self.lost, self.trouble = 0, threading.Event(), False, ""

    def left(self) -> int:
        return self.path.stat().st_size // 2 - self.sent

    def run(self) -> None:
        with open(self.path, "rb") as f:
            while not self.lost:
                n = self.left()
                if n < SR // 4 and not (self.stop.is_set() and n > 0):
                    if self.stop.is_set():
                        return
                    time.sleep(0.05)
                    continue
                f.seek(self.sent * 2)
                data = f.read(min(n, 30 * SR) * 2)
                try:
                    self.sent = self.c.call("POST", f"/meetings/{self.mid}/audio?at={self.sent}", data=data)["received"]
                    self.trouble = ""
                except LookupError:
                    self.lost = True  # 服务重启过，这场会在它那边已经没了
                except (requests.RequestException, UserError) as e:
                    self.trouble = f"送不出去，在重试（声音都录着）：{e}"[:120]
                    time.sleep(1)


def run(cfg: C.Config, title: str, people: list[str], mic: str | None = None, file: str | None = None, count: int | None = None) -> int:
    if not file and not found_mics():
        raise UserError(NO_MIC)
    url, tok = send.server_url(cfg), send.token()
    post, watch = Client(url, tok), Client(url, tok)
    try:
        s = post.call("POST", "/meetings", json=dict(title=title, people=people, count=count))
    except requests.RequestException as e:
        raise UserError(f"连不上 nekotoba（{url}）：{e}") from e
    mid, started = s["id"], s["started"]
    pcm = folder() / f"{mid}.pcm"
    print(f"开始：{title}。" + (f"认得声音的：{'、'.join(p['name'] for p in s['people'])}。" if s["people"] else ""))
    if s["no_voice_yet"]:
        print(f"还没听过声音的：{'、'.join(s['no_voice_yet'])}。他们开口后会显示成“新人1”，输入 新人1=名字 告诉它。")
    if not s["ready"]:
        print("写字模型正在装，约一分钟后开始出字；声音已经在录了。")
    print("按 Ctrl-C 散会。\n")
    with open(pcm, "wb") as f:
        rec = subprocess.Popen(source(mic, file), stdout=f, start_new_session=True)  # 自己一组：Ctrl-C 只到我们这里
    tx = Sender(post, mid, pcm)
    tx.start()
    screen, after, drafts, said = Screen(), 0, [], ""
    if sys.stdin.isatty():
        threading.Thread(target=_names, args=(Client(url, tok), mid, screen), daemon=True).start()
    try:
        while rec.poll() is None and not tx.lost:
            after, drafts, _ = _follow(watch, mid, after, drafts, screen, 2)
            if tx.trouble != said:
                said = tx.trouble
                if said:
                    screen.show([f"（{said}）"], drafts)
    except KeyboardInterrupt:
        pass
    if rec.poll() is None:
        rec.terminate()
    rec.wait()
    if pcm.stat().st_size == 0:
        print("没录到声音：到“系统设置 → 隐私与安全性 → 麦克风”里允许终端用麦克风，再试一次。", file=sys.stderr)
    tx.stop.set()
    print("\n正在收尾…", flush=True)
    tx.join(60)
    try:
        if tx.lost or tx.is_alive():
            raise LookupError
        r = post.call("POST", f"/meetings/{mid}/end", timeout=(5, 180))
        _follow(watch, mid, after, [], screen, 0)
    except (LookupError, requests.RequestException):
        return _rescue(url, tok, pcm, title, started)
    pcm.unlink()
    print(f"\n散会。{len(r['lines'])} 段，{r['seconds'] / 60:.0f} 分钟。" + (f"整场正在重算，正式稿的名字是：{r['recording']}" if r.get("recording") else ""))
    return 0 if r["seconds"] else 1


def _follow(c: Client, mid: str, after: int, drafts: list[str], screen: Screen, wait: float) -> tuple[int, list[str], bool]:
    try:
        d = c.call("GET", f"/meetings/{mid}/events?after={after}&wait={wait}")
    except LookupError:
        return after, drafts, True
    except (requests.RequestException, UserError):
        time.sleep(1)
        return after, drafts, False
    out = []
    for e in d["events"]:
        after = e["seq"]
        if e["type"] == "line":
            out.append(line_text(e))
        elif e["type"] == "draft":
            drafts = [line_text(x) for x in e["lines"]]
        elif e["type"] == "newcomer":
            out.append(f"（听到不认识的声音：{'、'.join(e['people'])}。知道是谁就输入  {e['people'][0]}=名字）")
        elif e["type"] == "speaker":
            out.append(f"（更正：第 {e['id']} 段是 {e['name']} 说的）")
        elif e["type"] == "name":
            out.append(f"（记住了：{e['name']}）")
        elif e["type"] == "problem":
            out.append(f"（{e['text']}）")
    if d["events"]:
        screen.show(out, drafts)
    return after, drafts, d["ended"]


def _names(c: Client, mid: str, screen: Screen) -> None:
    for line in sys.stdin:
        screen.rows += 1  # 输入的这一行也占一行，重画时一起擦掉
        who, eq, name = line.strip().replace("＝", "=").partition("=")
        if not eq or not who.strip() or not name.strip():
            continue
        try:
            c.call("POST", f"/meetings/{mid}/name", json=dict(who=who.strip(), name=name.strip()))
        except (LookupError, UserError, requests.RequestException) as e:
            print(f"（没记上：{e}）")


def _rescue(url: str, tok: str, pcm: Path, title: str, started: str) -> int:
    """服务那边没有这场会了：把本机这份当成一条录音送去转；送不出去就留在本机，等 --resend。"""
    m4a = pcm.with_name(f"{dt.datetime.fromisoformat(started):%Y-%m-%d_%H%M}_{title.replace('/', ' ')}_{pcm.stem[-4:]}.m4a")
    subprocess.run([_ffmpeg(), "-nostdin", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", str(pcm),
                    "-c:a", "aac", "-b:a", "64k", str(m4a)], check=True)
    pcm.unlink()
    print("服务中途断过，实时的字不全。整场录音在本机，现在补送。")
    return resend(url, tok)


def resend(url: str, tok: str) -> int:
    """把留在本机、没送出去的会议录音补送给服务。"""
    left = sorted(folder().glob("*.m4a"))
    if not left:
        print("没有要补送的。")
        return 0
    bad = 0
    for f in left:
        title = f.stem.split("_", 2)[-1].rsplit("_", 1)[0]
        started = dt.datetime.strptime(f.stem[:15], "%Y-%m-%d_%H%M").astimezone().isoformat()
        try:
            send.send_one(url, tok, f, f.stem, title, started)
            f.unlink()
            print(f"已送去转：{f.stem}")
        except Exception as e:
            bad += 1
            print(f"没送出去，录音还在 {f}：{e}\n服务通了以后运行：voicememo meet --resend", file=sys.stderr)
    return 1 if bad else 0
