"""听悟的转写流程，建在 browser-sessions 之上。

接口细节都是 2026-11-30 实测确认的：
- 上传：generatePutLink 返回 getLink 和 STS 临时凭证（没有 putLink），音频从本机直传 OSS，
  再 syncPutLink（fileLink 用 getLink，duration 以秒为单位）开始转写。
- 状态：getTransStatus；转写中 status=1，完成是 status=3，或 status=0 且 transStartTime 有值，失败是 4。
  2026-12-01 实测一段 4 秒的录音：1 → 16 秒后变成 0。也遇到过 7 秒的录音一直是 1、过了 7.5 分钟才完成。
- 区分说话人：tag.roleSplitNum 取 -1 不区分、1 单人演讲、2 两人对话、0 多人讨论（网页前端 0.1.40 里的选项）。
  转完之后还能用 /api/trans/request?triggerRoleSplit（tag.roleSplitNum）重新区分，这个还没用过。
- 导出：exportTrans 的 userId 必须用 /api/tingwu/account/info 的 userId；
  docType=1（原文）、fileType=0（docx）。下载地址是 OSS 临时签名链接，不需要登录态。
- 视频（2026-12-09 实测，一个手动传的 mp4 任务）：上传时 tag.originalTag 写 {"isVideo":1}、fileFormat 写 mp4
  这类（网页前端 0.1.40 就是这样发的）。听悟按画面变化截整屏图，导出的 docx 里自带（图叫 .jpeg，
  内容是 PNG）；每张图在视频里的时间和摘要要另外问：/api/lab/getAllLabInfo（content=["labPptInfo"]）→
  data.labCardsMap.labPptInfo[0].contents[0].contentValues[]，每条有 index、id、time（毫秒）、pptSummary、
  pictureOssLink（带过期时间的签名链接）。pptSummary 是那段时间里说了什么的摘要，不描述画面内容。
- 列任务：/api/trans/request?getTransList，filter.dirId=0 是默认文件夹（请求格式取自网页前端 0.1.40）。
"""

from __future__ import annotations

import base64
import json
import time
import uuid
import warnings
from pathlib import Path

import requests

from .sessions import BrowserSessions


class TingwuError(RuntimeError):
    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.code = code


def _task(item: dict) -> dict:
    """getTransList 里的一项 → 我们用的几个字段。state：done、failed、running（还没转完或状态不明）。"""
    tag = item.get("tag") or {}
    try:
        original = json.loads(tag.get("originalTag") or "{}")
    except ValueError:
        original = {}
    status = item.get("status")
    if status == 3 or (status == 0 and item.get("transStartTime")):
        state = "done"
    elif status == 4:
        state = "failed"
    else:
        state = "running"
    return {
        "transId": item.get("transId"), "taskId": item.get("taskId"), "name": tag.get("showName") or "",
        "state": state, "status": status, "duration": item.get("duration"), "size": item.get("fileSize"),
        "time_ms": item.get("showTime") or item.get("transStartTime"),
        "format": tag.get("fileFormat"), "video": bool(original["isVideo"]) if "isVideo" in original else None,
        "sample": item.get("taskId") == "from-user-default",  # 听悟送的几条【示例】
    }


class Tingwu:
    def __init__(self, sessions: BrowserSessions):
        self.bs = sessions
        self._account_user_id = None

    def _api(self, path: str, body: dict | None = None, method: str = "POST", whole: bool = False):
        """whole=True 返回整个 JSON（要 total 这类 data 以外的字段时用），默认只返回 data。"""
        args = {"path": path, "method": method}
        if body is not None:
            args["body"] = body
        res = self.bs.run("tingwu/api", args)
        j = res.get("json") or {}
        if j.get("code") != "0":
            what = j.get("code") or f"HTTP {res.get('status')}"
            raise TingwuError(f"{path.split('?')[0]}：{what} {j.get('message') or res.get('text') or ''}".strip(), j.get("code"))
        return j if whole else j.get("data")

    def health(self) -> dict:
        return self.bs.run("tingwu/health")

    def account_user_id(self):
        if self._account_user_id is None:
            h = self.health()
            if not h.get("loggedIn"):
                raise TingwuError("听悟登录已失效", h.get("code"))
            self._account_user_id = (h.get("account") or {}).get("userId")
        return self._account_user_id

    def quota(self) -> dict:
        d = self._api("/api/subscription/equity/queryUserEquityInfo?c=web", {})
        total, used, cap = d.get("equityAllTimeFlow") or 0, d.get("equityExpendTimeFlow") or 0, d.get("maxTimeFlow") or 0
        return {"remaining_hours": round((total - used) / 3600, 1), "max_hours": round(cap / 3600, 1)}

    def create_upload(self, size: int, name: str, lang: str, speakers: int, fmt: str, content_type: str,
                      is_video: bool = False) -> dict:
        task_id = f"local-{uuid.uuid4().hex[:16]}"
        d = self._api("/api/trans/request?generatePutLink&c=web", {
            "action": "generatePutLink", "version": "1.0", "taskId": task_id, "useSts": 1,
            "fileSize": size, "dirId": 0, "fileContentType": content_type,
            "tag": {
                "showName": name[:150], "fileFormat": fmt, "fileType": "local", "lang": lang,
                "roleSplitNum": speakers, "translateSwitch": 0, "transTargetValue": 0,
                "originalTag": json.dumps({"isVideo": 1 if is_video else 0}, separators=(",", ":")), "client": "web",
            },
        })
        if not d.get("sts") or not d.get("getLink"):
            raise TingwuError("generatePutLink 没返回上传凭证")
        return {"transId": d["transId"], "taskId": task_id, "getLink": d["getLink"], "sts": d["sts"]}

    @staticmethod
    def upload(sts: dict, path: Path, checkpoint_dir: Path) -> None:
        with warnings.catch_warnings():  # oss2 第一次导入时会报它自己源码里的 SyntaxWarning
            warnings.simplefilter("ignore", SyntaxWarning)
            import oss2  # 只有上传时才需要

        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        bucket = oss2.Bucket(oss2.StsAuth(sts["accessKeyId"], sts["accessKeySecret"], sts["securityToken"]), sts["endpoint"], sts["bucket"])
        oss2.resumable_upload(bucket, sts["fileKey"], str(path), store=oss2.ResumableStore(root=str(checkpoint_dir)), num_threads=4)

    def start(self, trans_id: str, get_link: str, size: int, duration: float) -> None:
        self._api("/api/trans/request?syncPutLink&c=web", {
            "action": "syncPutLink", "version": "1.0", "fileLink": get_link,
            "fileSize": size, "transId": trans_id, "duration": int(duration),
        })

    def statuses(self, jobs: list[tuple[str, str]]) -> dict[str, dict]:
        """jobs：[(transId, taskId)]。返回 transId → {state: running|done|failed, status, message}。"""
        data = self._api("/api/trans/request?getTransStatus&c=web", {
            "action": "getTransStatus", "version": "1.0", "userId": "",
            "transIds": [t for t, _ in jobs], "taskIds": [k for _, k in jobs], "preview": 1,
        })
        out = {}
        for item in data or []:
            st = item.get("status")
            if st == 3 or (st == 0 and item.get("transStartTime")):
                state = "done"
            elif st == 4:
                state = "failed"
            else:
                state = "running"
            out[item.get("transId")] = {"state": state, "status": st, "message": item.get("statusMsg")}
        return out

    def export_docx(self, trans_id: str, timeout: float = 180) -> str:
        d = self._api("/api/export/request?exportTrans&c=web", {
            "action": "exportTrans", "transIds": [trans_id], "userId": self.account_user_id(),
            "exportDetails": [{"docType": 1, "fileType": 0, "withSpeaker": True, "withTimeStamp": True}],
        })
        export_id = d["exportTaskId"]
        deadline = time.time() + timeout
        while True:
            s = self._api("/api/export/request?getExportStatus&c=web", {"action": "getExportStatus", "exportTaskId": export_id})
            if s.get("exportStatus") == 1:
                for u in s.get("exportUrls") or []:
                    if u.get("success") and u.get("url") and u.get("transIdStr") in (None, trans_id):
                        return u["url"]
                raise TingwuError("导出完成，但没有下载地址")
            if s.get("exportStatus") == -1:
                raise TingwuError("导出失败")
            if time.time() > deadline:
                raise TingwuError(f"导出等了 {timeout:.0f} 秒还没好")
            time.sleep(2)

    def tasks(self, name: str = "", page_size: int = 100) -> list[dict]:
        """听悟默认文件夹里的任务（包括网页上手动传的），新的在前。name 非空时只要任务名里带它的。"""
        out: list[dict] = []
        page = 1
        while True:
            j = self._api("/api/trans/request?getTransList&c=web", {
                "action": "getTransList", "version": "1.0", "userId": "",
                "filter": {"status": [0, 1, 2, 3], "fileTypes": [], "beginTime": "", "mediaType": "", "endTime": "",
                           "showName": name, "read": "", "dirId": 0, "lang": "", "shareUserId": "", "client": ""},
                "preview": 0, "pageNo": page, "pageSize": page_size,
            }, whole=True)
            items = j.get("data") or []
            out += [_task(i) for i in items]
            if len(items) < page_size or len(out) >= (j.get("total") or 0):
                return out
            page += 1

    def frames_info(self, trans_id: str) -> dict:
        """视频任务的画面（听悟叫“PPT 结果”）：{"status": 状态码, "frames": [...]}。

        frames 每条是一张截图的序号、视频里的时间（毫秒）、听悟写的摘要。状态码（网页前端的枚举，
        2026-12-09 实测见到的有 0 和 4）：0 做好了，4 没有画面（音频任务、或听悟没在视频里找到），
        1 和 5 还在做，2 和 7 失败。没有这张卡片是 None。
        """
        data = self._api("/api/lab/getAllLabInfo?c=web", {
            "action": "getAllLabInfo", "version": "1.0", "transId": trans_id, "content": ["labPptInfo"],
        })
        cards = ((data or {}).get("labCardsMap") or {}).get("labPptInfo") or []
        out = []
        for card in cards:
            for block in card.get("contents") or []:
                for v in block.get("contentValues") or []:
                    if v.get("time") is not None:
                        out.append({"index": v.get("index"), "id": v.get("id"), "time": int(v["time"]),
                                    "summary": v.get("pptSummary") or ""})
        out.sort(key=lambda f: (f["index"] is None, f["index"] or 0, f["time"]))
        return {"status": cards[0].get("status") if cards else None, "frames": out}

    def frames(self, trans_id: str) -> list[dict]:
        """画面清单。音频任务、没有画面或还没截好返回空列表。"""
        return self.frames_info(trans_id)["frames"]

    def download(self, url: str) -> bytes:
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 200 and r.content[:2] == b"PK":
                return r.content
        except requests.RequestException:
            pass
        res = self.bs.run("common/fetch", {"url": url})  # 直接下载不行时，改用 session 下载
        return base64.b64decode(res["base64"])
