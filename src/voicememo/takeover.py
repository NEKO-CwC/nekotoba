"""打开 browser-sessions 的接管页面，让用户在浏览器里重新登录听悟。

要在用户自己的终端里运行：命令一直开着 SSH 隧道，等用户登录好回来按回车。
链接只能用一次、10 分钟内有效；打开以后，这个浏览器能用 2 小时。
"""

from __future__ import annotations

import subprocess
import time

import requests

from .errors import UserError
from .sessions import BrowserSessions, _free_port
from .tingwu import Tingwu


def open_view(cfg, out=print, wait=input) -> bool:
    from . import config as C

    C.need(cfg, "sessions_host")
    k = f"sudo -n k3s kubectl -n {cfg.sessions_namespace}"
    cmd = (
        f"{k} get svc browser-sessions -o jsonpath='{{.spec.clusterIP}}' && echo && "
        f"{k} exec deploy/browser-sessions -- node src/cli.js ticket {cfg.sessions_name}"
    )
    try:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", cfg.sessions_host, cmd],
                           capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired as e:
        raise UserError(f"SSH 到 {cfg.sessions_host} 超时") from e
    lines = r.stdout.split()
    if r.returncode != 0 or len(lines) != 2 or not lines[1].startswith("/view/"):
        raise UserError(f"从 {cfg.sessions_host} 拿不到接管页面的链接：{r.stderr.strip()[:200]}")
    ip, path = lines

    port = _free_port()
    tunnel = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
         "-N", "-L", f"127.0.0.1:{port}:{ip}:8080", cfg.sessions_host],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        http = requests.Session()
        http.trust_env = False  # 本机隧道不走代理
        deadline = time.time() + 30
        while True:
            try:
                if http.get(f"http://127.0.0.1:{port}/healthz", timeout=3).ok:
                    break
            except requests.RequestException:
                pass
            if tunnel.poll() is not None or time.time() > deadline:
                raise UserError("到 browser-sessions 的 SSH 隧道没建起来")
            time.sleep(0.3)
        url = f"http://127.0.0.1:{port}{path}"
        subprocess.run(["open", url], check=False)
        out(f"已在浏览器里打开听悟的接管页面：\n  {url}\n在页面里登录听悟（手机号收验证码，或者扫码）。登录好以后回到这里按回车。")
        try:
            wait()
        except (EOFError, KeyboardInterrupt):
            out("")
    finally:
        tunnel.terminate()
        try:
            tunnel.wait(timeout=5)
        except subprocess.TimeoutExpired:
            tunnel.kill()

    with BrowserSessions(cfg.sessions_host, cfg.sessions_namespace, cfg.sessions_name) as bs:
        ok = bool(Tingwu(bs).health().get("loggedIn"))
    out("听悟已登录。" if ok else "听悟还没登录上：再运行一次 voicememo session open。")
    return ok
