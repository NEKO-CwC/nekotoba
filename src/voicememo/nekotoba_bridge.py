"""本机的 MCP 桥接：Claude Code、Codex 以 stdio 方式启动它，它把每条 JSON-RPC 消息原样转给 nekotoba 服务的 /mcp。

为什么要它（2026-12-21）：这台 Mac 上 Claude Code 自己连 Tailscale 地址不通——走环境变量里的代理时，Clash 的“直连”
绑在物理网卡上，到不了 Tailscale；不走代理时它自带的网络层报 EBADF。Python 直连是通的。
服务端是无状态、回普通 JSON 的，所以这里一条请求对一条响应，不用管会话。
令牌每次从钥匙串（或环境变量 NEKOTOBA_TOKEN）取，不写进任何 MCP 配置。
"""

from __future__ import annotations

import json
import sys

import requests

from . import config as C
from .send import server_url, token


def _error(msg_id, text: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32000, "message": text}}


def main() -> int:
    cfg = C.load()
    url, tok = server_url(cfg) + "/mcp", token()
    http = requests.Session()
    http.trust_env = False  # 不走代理：见上
    headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json",
               "Accept": "application/json, text/event-stream"}
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        ids = [m.get("id") for m in (msg if isinstance(msg, list) else [msg]) if isinstance(m, dict) and "id" in m]
        try:
            r = http.post(url, data=line.encode(), headers=headers, timeout=(10, 600))
        except requests.RequestException as e:
            for i in ids:
                print(json.dumps(_error(i, f"连不上 nekotoba：{e}"), ensure_ascii=False), flush=True)
            continue
        if r.status_code == 202 or not r.content.strip():
            continue  # 通知，没有响应
        if r.status_code >= 400 and not r.headers.get("content-type", "").startswith("application/json"):
            for i in ids:
                print(json.dumps(_error(i, f"nekotoba 返回 HTTP {r.status_code}"), ensure_ascii=False), flush=True)
            continue
        print(r.text.strip(), flush=True)
    return 0
