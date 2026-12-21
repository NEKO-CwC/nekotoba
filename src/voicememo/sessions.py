"""browser-sessions 客户端。

听悟的请求都交给另一台机器上的 browser-sessions，在已登录的浏览器里发出；本机不碰听悟的 cookie。
每次使用时自己开一条 SSH 隧道（随机本地端口），用完就关；令牌经 SSH 从 k8s Secret 读进内存，不落盘。
"""

from __future__ import annotations

import base64
import socket
import subprocess
import time

import requests


class SessionsError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class BrowserSessions:
    def __init__(self, host: str, namespace: str, session: str):
        self.host = host
        self.namespace = namespace
        self.session = session
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> "BrowserSessions":
        ns = self.namespace
        cmd = (
            f"sudo -n k3s kubectl -n {ns} get svc browser-sessions -o jsonpath='{{.spec.clusterIP}}' && echo && "
            f"sudo -n k3s kubectl -n {ns} get secret browser-sessions-tokens -o jsonpath='{{.data.TOKEN_VOICEMEMO}}'"
        )
        try:
            out = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", self.host, cmd],
                capture_output=True, text=True, timeout=90,
            )
        except subprocess.TimeoutExpired as e:
            raise SessionsError(f"SSH 到 {self.host} 超时") from e
        lines = out.stdout.split()
        if out.returncode != 0 or len(lines) != 2:
            raise SessionsError(f"从 {self.host} 读 browser-sessions 的地址和令牌失败：{out.stderr.strip()[:200]}")
        ip, token = lines[0], base64.b64decode(lines[1]).decode()

        port = _free_port()
        self.proc = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
             "-N", "-L", f"127.0.0.1:{port}:{ip}:8080", self.host],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        self.base = f"http://127.0.0.1:{port}"
        self.http = requests.Session()
        self.http.trust_env = False  # 本机隧道不走代理
        self.http.headers["Authorization"] = f"Bearer {token}"
        deadline = time.time() + 30
        while True:
            try:
                if self.http.get(f"{self.base}/healthz", timeout=3).ok:
                    return self
            except requests.RequestException:
                pass
            if self.proc.poll() is not None or time.time() > deadline:
                err = self.proc.stderr.read().decode(errors="replace")[:200] if self.proc.poll() is not None else "超时"
                self.__exit__(None, None, None)
                raise SessionsError(f"到 browser-sessions 的 SSH 隧道没建起来：{err}")
            time.sleep(0.3)

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def run(self, script: str, args: dict | None = None, timeout_ms: int = 120_000):
        try:
            r = self.http.post(
                f"{self.base}/v1/sessions/{self.session}/run",
                json={"script": script, "args": args or {}, "timeoutMs": timeout_ms},
                timeout=timeout_ms / 1000 + 30,
            )
        except requests.RequestException as e:
            raise SessionsError(f"调 browser-sessions 失败：{e}") from e
        try:
            body = r.json()
        except ValueError as e:
            raise SessionsError(f"{script}：HTTP {r.status_code}", r.status_code) from e
        if not body.get("ok"):
            raise SessionsError(f"{script}：{body.get('error')}", r.status_code)
        return body["result"]
