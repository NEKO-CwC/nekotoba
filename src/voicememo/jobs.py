"""会改处理记录的任务（archive、pull）同一时间只跑一个：终端里跑的、MCP 放到后台的都算。

MCP 的工具调用有时限（Codex 默认 60 秒），所以 MCP 把上传、等转写、取回放到后台进程里做，
马上返回。日志写在 ~/.voicememo/logs/，进度用 status 看（会带上日志的最后几行）。
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from . import config as C
from .errors import UserError

KEEP_LOGS = 50


def _lock_path() -> Path:
    return C.HOME / "job.lock"


def _info_path() -> Path:
    return C.HOME / "job.json"


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _read_info() -> dict | None:
    try:
        return json.loads(_info_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_info(info: dict) -> None:
    path = _info_path()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def describe(info: dict | None) -> str:
    if not info:
        return "另一个任务"
    return f"{info.get('command')}（pid {info.get('pid')}，{info.get('started')} 开始）"


@contextlib.contextmanager
def exclusive(command: str):
    """拿到锁才往下做；别的任务在跑就报错。结束时把结果记进 job.json。"""
    lock = _lock_path()
    lock.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise UserError(f"已经有一个任务在跑：{describe(_read_info())}。等它结束再来，进度用 status 看") from None
        info = {"command": command, "pid": os.getpid(), "started": _now(), "log": os.environ.get("VOICEMEMO_JOB_LOG")}
        _write_info(info)
        try:
            yield
        except BaseException as e:
            info.update(ended=_now(), ok=False, error=(str(e) or type(e).__name__)[:300])
            _write_info(info)
            raise
        info.update(ended=_now(), ok=True)
        _write_info(info)
    finally:
        os.close(fd)


def running() -> bool:
    lock = _lock_path()
    if not lock.exists():
        return False
    fd = os.open(lock, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def current(tail: int = 12) -> dict | None:
    """最近一个任务：在不在跑、结果、日志的最后几行。"""
    info = _read_info()
    if not info:
        return None
    info["running"] = running()
    if info.get("log"):
        try:
            info["tail"] = Path(info["log"]).read_text(encoding="utf-8", errors="replace").splitlines()[-tail:]
        except OSError:
            pass
    return info


def start(args: list[str]) -> dict:
    """在后台跑 voicememo <args>（和终端里一样的命令），马上返回。MCP 退出了它也会接着跑完。"""
    if running():
        raise UserError(f"已经有一个任务在跑：{describe(_read_info())}。等它结束再来，进度用 status 看")
    logs = C.HOME / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for old in sorted(logs.glob("*.log"))[:-KEEP_LOGS]:
        old.unlink(missing_ok=True)
    log = logs / f"{dt.datetime.now():%Y%m%d-%H%M%S}-{args[0]}.log"
    env = {**os.environ, "VOICEMEMO_JOB_LOG": str(log), "PYTHONUNBUFFERED": "1"}
    with open(log, "ab") as out:
        proc = subprocess.Popen(
            [sys.executable, "-m", "voicememo", *args],
            stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )
    threading.Thread(target=proc.wait, daemon=True).start()  # 结束后回收，不留僵尸进程
    return {"pid": proc.pid, "command": "voicememo " + " ".join(args), "log": str(log)}
