"""WebDAV（OpenList）客户端：所有路径都相对于 <dav_url>/<dav_root>。

线路：WebDAV 服务器有 IPv6（直连）和 IPv4（经中转，握手要 0.7 秒，直连 0.15 秒）两个地址。先走 IPv6，不行再走 IPv4：
把连接绑到那个地址族的通配地址上，另一族的候选地址就会被跳过。

为什么不交给系统挑：
- 中转那条上传极慢。2026-12-22 在 Windows 显卡机上实测，同一个服务器，IPv6 传 37 MB 用 4.4 秒（8.6 MB/s），
  IPv4 每秒只有 51 到 65 KB，几十 MB 的录音写不完就断。
- 系统常常先挑 IPv4：Docker 容器里的 IPv6 是内网地址（fd00::/8），按 RFC 6724 的默认规则排在 IPv4 后面。
- 一条坏了的时候 TCP 照样连得上，TLS 握手却失败，requests 不会因此换地址（2026-12-01 实测）。

IPv6 不通、退到 IPv4 时，记在 ~/.voicememo/net.json，一小时之内先走 IPv4，省得每次先等 IPv6 超时；
只记一小时，因为在中转上多待一天，大文件就一天写不进去。
"""

from __future__ import annotations

import datetime as dt
import json
import posixpath
import urllib.parse
import xml.etree.ElementTree as ET

import requests
from requests.adapters import HTTPAdapter

from . import config as C
from .naming import frames_name, short_id_of

D = "{DAV:}"
ROUTES = {"ipv6": ("::", 0), "ipv4": ("0.0.0.0", 0)}  # 按这个顺序试：直连在前
CONNECT_TIMEOUT = 4  # 握手正常不到 0.5 秒；坏的时候要 10 秒才报错，不等它
FIRST_ROUTE_TRIES = 3  # 首选线路多试几次：2026-12-01 实测 IPv6 那条也偶尔握手失败（10 次里 2 次）
RETRY = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)  # 含 SSLError；握手卡住有时报成 ReadTimeout
ROUTE_TTL = dt.timedelta(hours=1)
PREFERRED = next(iter(ROUTES))


class DavError(RuntimeError):
    pass


class _Bind(HTTPAdapter):
    def __init__(self, source: tuple[str, int]):
        self._source = source
        super().__init__()

    def init_poolmanager(self, *args, **kwargs):
        kwargs["source_address"] = self._source
        super().init_poolmanager(*args, **kwargs)


def _routes_file():
    return C.HOME / "net.json"


def _saved_route(host: str) -> str | None:
    try:
        entry = json.loads(_routes_file().read_text(encoding="utf-8"))[host]
        at = dt.datetime.fromisoformat(entry["at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if dt.datetime.now(dt.timezone.utc) - at > ROUTE_TTL:
        return None
    return entry.get("route") if entry.get("route") in ROUTES else None


def _save_route(host: str, route: str) -> None:
    path = _routes_file()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if route == PREFERRED:
        data.pop(host, None)
    else:
        data[host] = {"route": route, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


def _text(prop, tag: str) -> str | None:
    return (prop.findtext(f"{D}{tag}") if prop is not None else None) or None


class Dav:
    def __init__(self, url: str, user: str, password: str, root: str):
        self.base = url.rstrip("/") + "/"
        self.root = root.strip("/")
        self.host = urllib.parse.urlsplit(self.base).netloc
        self.sessions: dict[str, requests.Session] = {}
        for name, source in ROUTES.items():
            s = requests.Session()
            s.auth = (user, password)
            adapter = _Bind(source)
            s.mount("https://", adapter)
            s.mount("http://", adapter)
            self.sessions[name] = s
        saved = _saved_route(self.host)
        self.order = [saved, *(r for r in ROUTES if r != saved)] if saved else list(ROUTES)

    @property
    def url(self) -> str:
        """给人看的根地址。"""
        return self.base + (f"{self.root}/" if self.root else "")

    def _url(self, rel: str = "", folder: bool = False) -> str:
        path = "/".join(p for p in (self.root, rel.strip("/")) if p)
        return self.base + urllib.parse.quote(path, safe="/") + ("/" if folder else "")

    def _request(self, method: str, url: str, **kw) -> requests.Response:
        timeout = kw.pop("timeout", 60)
        connect = kw.pop("connect_timeout", CONNECT_TIMEOUT)
        last: Exception | None = None
        r = None
        for i, route in enumerate(self.order):
            for _ in range(FIRST_ROUTE_TRIES if i == 0 else 1):
                try:
                    r = self.sessions[route].request(method, url, timeout=(connect, timeout), **kw)
                    break
                except RETRY as e:
                    last = e
                except requests.RequestException as e:
                    raise DavError(f"连不上 WebDAV：{e}") from e
            if r is not None:
                if i:  # 换了线路才通：以后先走这条
                    self.order = [route, *(x for x in self.order if x != route)]
                    _save_route(self.host, route)
                break
        else:
            raise DavError(f"连不上 WebDAV（IPv6、IPv4 两条线路都试过）：{last}") from last
        if r.status_code == 401:
            raise DavError("WebDAV 认证失败：用户名或密码不对。请用户在终端里运行 voicememo storage login 重新设置")
        return r

    def stat(self, rel: str = "") -> dict | None:
        r = self._request("PROPFIND", self._url(rel), headers={"Depth": "0"})
        if r.status_code == 404:
            return None
        if r.status_code not in (200, 207):
            raise DavError(f"PROPFIND {rel or '/'}：HTTP {r.status_code}")
        items = self._parse(r.content)
        return items[0] if items else None

    def list(self, rel: str) -> list[dict]:
        url = self._url(rel, folder=True)
        r = self._request("PROPFIND", url, headers={"Depth": "1"})
        if r.status_code == 404:
            return []
        if r.status_code not in (200, 207):
            raise DavError(f"PROPFIND {rel}：HTTP {r.status_code}")
        me = urllib.parse.unquote(urllib.parse.urlsplit(url).path).rstrip("/")
        return [i for i in self._parse(r.content) if i["path"].rstrip("/") != me]

    def walk(self, rel: str = "") -> list[dict]:
        """rel 下面的所有文件（递归）。每个都带 rel：相对 dav_root 的路径。"""
        files, todo = [], [rel.strip("/")]
        while todo:
            folder = todo.pop()
            for item in self.list(folder):
                child = f"{folder}/{item['name']}" if folder else item["name"]
                if item["dir"]:
                    todo.append(child)
                else:
                    files.append({**item, "rel": child})
        return files

    def makedirs(self, rel_dir: str = "") -> None:
        cur = ""
        for part in [self.root, *[p for p in rel_dir.strip("/").split("/") if p]]:
            if not part:
                continue
            cur = f"{cur}/{part}" if cur else part
            url = self.base + urllib.parse.quote(cur, safe="/") + "/"
            r = self._request("MKCOL", url)
            if r.status_code in (200, 201, 405):  # 405：已经存在
                continue
            check = self._request("PROPFIND", url, headers={"Depth": "0"})
            if check.status_code not in (200, 207):
                raise DavError(f"建目录 {cur} 失败：HTTP {r.status_code}")

    def put(self, rel: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        # urllib3 2.x 发请求体时用的是"连接"超时：4 秒对大文件太短，网络一卡就断（2026-12-21 容器里传 5.8 MB 录音时遇到）
        r = self._request("PUT", self._url(rel), data=data, headers={"Content-Type": content_type},
                          timeout=600, connect_timeout=60 if len(data) > 1_000_000 else CONNECT_TIMEOUT)
        if r.status_code not in (200, 201, 204):
            raise DavError(f"上传 {rel} 失败：HTTP {r.status_code}")

    def get(self, rel: str) -> bytes:
        r = self._request("GET", self._url(rel), timeout=300)
        if r.status_code != 200:
            raise DavError(f"下载 {rel} 失败：HTTP {r.status_code}")
        return r.content

    def delete(self, rel: str) -> None:
        r = self._request("DELETE", self._url(rel))
        if r.status_code not in (200, 202, 204, 404):  # 404：本来就不在
            raise DavError(f"删除 {rel} 失败：HTTP {r.status_code}")

    def raw_files(self) -> list[dict]:
        """raw 里已有的转写：每个带 rel、size 和短 ID；有画面清单（同名 .frames.json）的再带 frames、frames_size。"""
        out = []
        for year in self.list("raw"):
            if not year["dir"]:
                continue
            for month in self.list(f"raw/{year['name']}"):
                if not month["dir"]:
                    continue
                folder = f"raw/{year['name']}/{month['name']}"
                listing = self.list(folder)
                names = {f["name"]: f for f in listing if not f["dir"]}
                for f in listing:
                    sid = None if f["dir"] else short_id_of(f["name"])
                    if sid:
                        item = {**f, "rel": f"{folder}/{f['name']}", "short": sid}
                        side = names.get(frames_name(f["name"]))
                        if side:
                            item.update(frames=f"{folder}/{side['name']}", frames_size=side["size"])
                        out.append(item)
        return out

    def raw_index(self) -> dict[str, str]:
        """raw 里已有的转写：短 ID → 相对路径。"""
        index: dict[str, str] = {}
        for f in self.raw_files():
            index.setdefault(f["short"], f["rel"])
        return index

    @staticmethod
    def _parse(content: bytes) -> list[dict]:
        out = []
        for resp in ET.fromstring(content).iter(f"{D}response"):
            href = resp.findtext(f"{D}href") or ""
            path = urllib.parse.unquote(urllib.parse.urlsplit(href).path)
            prop = resp.find(f".//{D}prop")
            is_dir = prop is not None and prop.find(f"{D}resourcetype/{D}collection") is not None
            out.append({
                "path": path, "name": posixpath.basename(path.rstrip("/")), "dir": is_dir,
                "size": int(_text(prop, "getcontentlength") or 0),
                "modified": _text(prop, "getlastmodified"),
                "etag": (_text(prop, "getetag") or "").strip('"') or None,
            })
        return out
