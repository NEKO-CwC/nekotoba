"""DAV 密码存在 macOS 钥匙串里（服务名 voicememo-dav，账户是 DAV 用户名）。

写入时要么让 security 自己在终端里提示输入（不回显），要么经它的交互模式从标准输入传入
（十六进制），密码都不会出现在命令行参数里，也不打印。
"""

from __future__ import annotations

import re
import subprocess
import sys

SERVICE = "voicememo-dav"  # 也是钥匙串里显示的名字
_ACCOUNT = re.compile(r"^[\w.@+-]+$")


def _check(account: str) -> None:
    if not _ACCOUNT.match(account):
        raise ValueError(f"不支持的账户名：{account}")


def get(account: str) -> str | None:
    _check(account)
    r = subprocess.run(["security", "find-generic-password", "-s", SERVICE, "-a", account, "-w"], capture_output=True, text=True)
    return r.stdout.rstrip("\n") if r.returncode == 0 else None


def prompt(account: str) -> bool:
    """在终端里由 security 提示输入两次（不回显）。不在终端里就返回 False。"""
    _check(account)
    if not sys.stdin.isatty():
        return False
    cmd = ["security", "add-generic-password", "-U", "-s", SERVICE, "-a", account, "-w"]
    return subprocess.run(cmd).returncode == 0


def store(account: str, password: str) -> bool:
    """经 security 的交互模式从标准输入写入（十六进制），再读回来核对。"""
    _check(account)
    line = f"add-generic-password -U -s {SERVICE} -a {account} -X {password.encode('utf-8').hex()}\n"
    subprocess.run(["security", "-i"], input=line, capture_output=True, text=True)
    return get(account) == password
