"""连 WebDAV 先走 IPv6（直连）；不通才走 IPv4（经中转，上传每秒几十 KB），并只记一小时。"""

import datetime as dt
import json

import pytest
import requests

from voicememo import config as C
from voicememo import dav as D


class Resp:
    status_code = 207
    content = b'<?xml version="1.0"?><D:multistatus xmlns:D="DAV:"><D:response><D:href>/dav/voicememo/</D:href><D:propstat><D:prop><D:resourcetype><D:collection/></D:resourcetype></D:prop></D:propstat></D:response></D:multistatus>'


HOST = "openlist.example:8443"


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "HOME", tmp_path)


def new():
    return D.Dav(f"https://{HOST}/dav/", "dav", "pw", "voicememo")


def broken(*a, **k):
    raise requests.exceptions.SSLError("EOF occurred in violation of protocol")


def saved() -> dict:
    p = C.HOME / "net.json"
    return json.loads(p.read_text()) if p.exists() else {}


def test_ipv6_first_even_when_both_work(monkeypatch):
    """系统可能先挑 IPv4（容器里的 IPv6 是内网地址），那条经中转上传极慢：不交给系统挑。"""
    calls = []
    dav = new()
    for route, s in dav.sessions.items():
        monkeypatch.setattr(s, "request", lambda *a, route=route, **k: calls.append(route) or Resp())
    assert dav.stat("")["dir"]
    assert calls == ["ipv6"]
    assert saved() == {}


def test_every_route_binds_its_family():
    """绑到哪一族的通配地址，另一族的候选地址就连不上、被跳过。"""
    dav = new()
    for route, source in (("ipv6", ("::", 0)), ("ipv4", ("0.0.0.0", 0))):
        pool = dav.sessions[route].get_adapter("https://x/").poolmanager
        assert pool.connection_pool_kw["source_address"] == source


def test_falls_back_to_ipv4_and_remembers_it_for_an_hour(monkeypatch):
    calls = []
    dav = new()
    monkeypatch.setattr(dav.sessions["ipv6"], "request", lambda *a, **k: calls.append("ipv6") or broken())
    monkeypatch.setattr(dav.sessions["ipv4"], "request", lambda *a, **k: calls.append("ipv4") or Resp())
    assert dav.stat("")["dir"]
    assert calls == ["ipv6"] * D.FIRST_ROUTE_TRIES + ["ipv4"]  # 首选线路先多试几次
    assert dav.order[0] == "ipv4"
    assert saved()[HOST]["route"] == "ipv4"
    assert new().order[0] == "ipv4"  # 一小时内先走它，省得每次先等 IPv6 超时

    entry = saved()
    entry[HOST]["at"] = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=61)).isoformat()
    (C.HOME / "net.json").write_text(json.dumps(entry))
    assert new().order[0] == "ipv6"  # 过了一小时回到直连：在中转上多待，大文件就写不进去


def test_all_routes_broken_is_a_clear_error(monkeypatch):
    dav = new()
    for s in dav.sessions.values():
        monkeypatch.setattr(s, "request", broken)
    with pytest.raises(D.DavError, match="两条线路都试过"):
        dav.stat("")


def test_back_to_ipv6_clears_the_saved_route(monkeypatch):
    D._save_route(HOST, "ipv4")
    dav = new()
    assert dav.order[0] == "ipv4"
    monkeypatch.setattr(dav.sessions["ipv4"], "request", broken)
    monkeypatch.setattr(dav.sessions["ipv6"], "request", lambda *a, **k: Resp())
    dav.stat("")
    assert HOST not in saved()


def test_old_auto_entry_is_ignored():
    """旧版本可能记过别的线路名：认不得就按默认顺序。"""
    (C.HOME / "net.json").write_text(json.dumps({HOST: {"route": "auto", "at": dt.datetime.now(dt.timezone.utc).isoformat()}}))
    assert new().order == ["ipv6", "ipv4"]
