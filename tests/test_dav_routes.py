"""连 WebDAV 时一条线路坏了（TCP 通、TLS 握手失败），要自动换另一条，并记住能用的。"""

import json

import pytest
import requests

from voicememo import config as C
from voicememo import dav as D


class Resp:
    status_code = 207
    content = b'<?xml version="1.0"?><D:multistatus xmlns:D="DAV:"><D:response><D:href>/dav/voicememo/</D:href><D:propstat><D:prop><D:resourcetype><D:collection/></D:resourcetype></D:prop></D:propstat></D:response></D:multistatus>'


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "HOME", tmp_path)


def broken(*a, **k):
    raise requests.exceptions.SSLError("EOF occurred in violation of protocol")


def test_falls_back_to_ipv6_and_remembers_it(monkeypatch):
    calls = []
    dav = D.Dav("https://openlist.example:8443/dav/", "dav", "pw", "voicememo")
    monkeypatch.setattr(dav.sessions["auto"], "request", lambda *a, **k: calls.append("auto") or broken())
    monkeypatch.setattr(dav.sessions["ipv6"], "request", lambda *a, **k: calls.append("ipv6") or Resp())
    assert dav.stat("")["dir"]
    assert calls == ["auto"] * D.FIRST_ROUTE_TRIES + ["ipv6"]  # 首选线路先多试几次
    assert dav.order[0] == "ipv6"
    assert json.loads((C.HOME / "net.json").read_text())["openlist.example:8443"]["route"] == "ipv6"
    assert D.Dav("https://openlist.example:8443/dav/", "dav", "pw", "voicememo").order[0] == "ipv6"  # 下次先走它


def test_all_routes_broken_is_a_clear_error(monkeypatch):
    dav = D.Dav("https://openlist.example:8443/dav/", "dav", "pw", "voicememo")
    for s in dav.sessions.values():
        monkeypatch.setattr(s, "request", broken)
    with pytest.raises(D.DavError, match="三条线路都试过"):
        dav.stat("")


def test_back_to_default_clears_the_saved_route(monkeypatch):
    D._save_route("openlist.example:8443", "ipv4")
    dav = D.Dav("https://openlist.example:8443/dav/", "dav", "pw", "voicememo")
    assert dav.order[0] == "ipv4"
    monkeypatch.setattr(dav.sessions["ipv4"], "request", broken)
    monkeypatch.setattr(dav.sessions["auto"], "request", lambda *a, **k: Resp())
    dav.stat("")
    assert "openlist.example:8443" not in json.loads((C.HOME / "net.json").read_text())
