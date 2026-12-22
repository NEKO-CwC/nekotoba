"""把语音备忘录里的录音送到 nekotoba 服务（本地转写），代替交给听悟。

服务地址：config.toml 里的 nekotoba_url（或环境变量 NEKOTOBA_URL）。
令牌：钥匙串里服务名 nekotoba、账户 token（`voicememo send --login` 存进去，不回显）；
或环境变量 NEKOTOBA_TOKEN。名字和 raw 一样：年-月-日_时分_标题_短ID，服务端按名字去重。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import requests

from . import config as C
from . import memos, naming, ops
from .errors import UserError

SERVICE = "nekotoba"


def token() -> str:
    t = os.environ.get("NEKOTOBA_TOKEN")
    if t:
        return t
    r = subprocess.run(["security", "find-generic-password", "-s", SERVICE, "-a", "token", "-w"], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise UserError("没有 nekotoba 的令牌：在自己的终端里运行 voicememo send --login")
    return r.stdout.strip()


def login() -> int:
    if not sys.stdin.isatty():
        raise UserError("要在自己的终端里运行（会提示输入令牌，不回显）")
    return subprocess.run(["security", "add-generic-password", "-U", "-s", SERVICE, "-a", "token", "-w"]).returncode


def server_url(cfg: C.Config) -> str:
    url = os.environ.get("NEKOTOBA_URL") or getattr(cfg, "nekotoba_url", "")
    if not url:
        raise UserError("没配 nekotoba 服务地址：在 ~/.voicememo/config.toml 里写 nekotoba_url = \"http://<机器>:8765\"")
    return url.rstrip("/")


def plan(cfg: C.Config, sel: ops.Selection) -> list[memos.Recording]:
    recs = memos.load(cfg.recordings_dir)
    zone = ops.ZoneInfo(cfg.timezone)
    return [r for r in ops.select(recs, sel, zone) if r.duration >= cfg.min_seconds]


def _session() -> requests.Session:
    """不走环境变量里的代理：服务在内网（Tailscale）里，本机的代理软件转发大文件上传会 502。"""
    s = requests.Session()
    s.trust_env = False
    return s


def send_one(url: str, tok: str, path: Path, name: str, title: str, recorded_at: str, source_id: str = "", force: bool = False,
             people: list[str] | None = None, count: int | None = None) -> dict:
    with open(path, "rb") as f, _session() as http:
        r = http.post(
            f"{url}/recordings",
            headers={"Authorization": f"Bearer {tok}"},
            files={"file": (path.name, f)},
            data={k: v for k, v in dict(name=name, title=title, recorded_at=recorded_at, source_id=source_id, force="1" if force else "",
                                         people="、".join(people or []), count=count).items() if v},
            timeout=(10, 1800),
        )
    if r.status_code == 401:
        raise UserError("nekotoba 拒绝了令牌：运行 voicememo send --login 重新存")
    if r.status_code == 400:
        raise UserError(f"nekotoba 没收：{r.json().get('error', r.text[:200])}")
    r.raise_for_status()
    return r.json()


def run(cfg: C.Config, recs: list[memos.Recording], force: bool = False, log=print, people: list[str] | None = None, count: int | None = None) -> list[dict]:
    """people、count：这场有谁、几个人，用户说的；只能给一条录音写。"""
    if (people or count) and len(recs) != 1:
        raise UserError(f"参会人一次只能写给一条录音，现在选了 {len(recs)} 条：用 --id 一条一条送")
    url, tok = server_url(cfg), token()
    out = []
    for k, r in enumerate(recs, 1):
        name = naming.base_name(r.start, r.title, r.short, cfg.timezone)
        try:
            res = send_one(url, tok, r.path, name, r.title, r.start.isoformat(), r.uid, force, people, count)
            job = res["job"]
            log(f"[{k}/{len(recs)}] {name} → {job['status']}" + (f"（{res['note']}）" if res.get("note") else ""))
            out.append(dict(name=name, job=job["id"], status=job["status"]))
        except (requests.RequestException, OSError) as e:
            log(f"[{k}/{len(recs)}] {name} 失败：{e}")
            out.append(dict(name=name, error=str(e)))
    return out
