"""Mac 上的开会命令对着真的服务（HTTP、令牌都是真的，只有显卡是假的）走一遍。"""

import shutil
import socket
import threading
import wave

import pytest

pytest.importorskip("scipy")
pytest.importorskip("sklearn")
uvicorn = pytest.importorskip("uvicorn")
if not shutil.which("ffmpeg"):
    pytest.skip("没有 ffmpeg", allow_module_level=True)

from nekotoba import app, store  # noqa: E402
from nekotoba import settings as S  # noqa: E402
from test_live import FakeGpu, live, until  # noqa: E402, F401
from test_meeting import SR, talk  # noqa: E402
from voicememo import config as C  # noqa: E402
from voicememo import meet  # noqa: E402


@pytest.fixture
def site(live, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(app, "LIVE", live)
    monkeypatch.setattr(app, "GPU", live.gpu)
    monkeypatch.setattr(S, "TOKEN", "test-token")
    monkeypatch.setattr(C, "HOME", tmp_path / "mac")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app.build(), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    until(lambda: srv.started)
    monkeypatch.setenv("NEKOTOBA_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("NEKOTOBA_TOKEN", "test-token")
    x = talk([(1, 8), (0, 0.5), (3, 9), (0, 0.5), (2, 7)])
    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setparams((1, 2, SR, 0, "NONE", ""))
        w.writeframes(x.tobytes())
    real = meet.source
    monkeypatch.setattr(meet, "source", lambda mic, file: [a for a in real(mic, file) if a != "-re"])  # 不按原速，快放
    yield live, str(tmp_path / "a.wav"), x
    srv.should_exit = True


def test_a_meeting_from_the_mac(site, capsys):
    svc, wav, x = site
    assert meet.run(None, "周会", ["张三", "李四", "王五"], file=wav) == 0
    out = capsys.readouterr().out
    assert "认得声音的：张三、李四" in out and "还没听过声音的：王五" in out
    assert "听到不认识的声音：新人1" in out
    assert "[00:00] 张三：10000" in out and "] 李四：2003" in out
    assert "整场正在重算" in out
    assert svc.now.received == len(x)  # 一个采样点都不少
    assert store.list_jobs()[0]["meta"]["title"] == "周会"
    assert list((C.HOME / "meetings").iterdir()) == []  # 散会后本机不留


def test_network_drops_then_recovers(site, capsys, monkeypatch):
    svc, wav, x = site
    real, n = meet.Client.call, []

    def flaky(self, method, path, **kw):
        if "/audio" in path:
            n.append(1)
            if len(n) in (1, 2):
                if len(n) == 2:  # 第二次：其实送到了，但回话丢了
                    real(self, method, path, **kw)
                raise meet.requests.ConnectionError("断了")
        return real(self, method, path, **kw)

    monkeypatch.setattr(meet.Client, "call", flaky)
    assert meet.run(None, "周会", ["张三", "李四"], file=wav) == 0
    assert svc.now.received == len(x)


def test_service_restarted_in_the_middle(site, capsys, monkeypatch):
    svc, wav, _ = site
    real = meet.Client.call

    def restart(self, method, path, **kw):
        if "/audio" in path:
            svc.now = None  # 重启后不认得这场会了
        return real(self, method, path, **kw)

    monkeypatch.setattr(meet.Client, "call", restart)
    assert meet.run(None, "周/会", ["张三"], file=wav) == 0
    assert "整场录音在本机，现在补送" in capsys.readouterr().out
    assert any(j["meta"].get("filename", "").endswith(".m4a") and "会" in j["name"] for j in store.list_jobs())


def test_wrong_token_and_bad_requests(site):
    import requests

    url = __import__("os").environ["NEKOTOBA_URL"]
    assert requests.post(f"{url}/meetings", json={}).status_code == 401
    h = {"Authorization": "Bearer test-token"}
    assert requests.get(f"{url}/meetings/now", headers=h).status_code == 404
    mid = requests.post(f"{url}/meetings", json={"title": "x"}, headers=h).json()["id"]
    assert requests.post(f"{url}/meetings", json={"title": "y"}, headers=h).status_code == 400
    assert requests.post(f"{url}/meetings/{mid}/audio?at=5", data=b"\0\0", headers=h).status_code == 400
    assert requests.post(f"{url}/meetings/{mid}/name", json={"who": "没有", "name": "x"}, headers=h).status_code == 400
    assert requests.post(f"{url}/meetings/{mid}/end", headers=h).json()["ended"]


def test_a_recording_can_say_who_was_there(site, tmp_path):
    import os

    from voicememo import send
    from voicememo.errors import UserError

    url, f = os.environ["NEKOTOBA_URL"], tmp_path / "a.wav"
    j = send.send_one(url, "test-token", f, "2026-12-22_2100_例会_abcd1234", "例会", "2026-12-22T21:00:00+08:00", people=["张三", "王五"], count=3)["job"]
    assert (j["meta"]["people"], j["meta"]["count"]) == (["张三", "王五"], 3)
    again = send.send_one(url, "test-token", f, j["name"], "例会", "", count=4)
    assert again["job"]["id"] == j["id"] and "attendees" in again["note"]  # 已经有了：不重转，告诉他怎么补
    with pytest.raises(UserError, match="说了有 1 个人"):
        send.send_one(url, "test-token", f, "x", "例会", "", people=["张三", "王五"], count=1)
    with pytest.raises(UserError, match="一次只能写给一条"):
        send.run(None, [1, 2], people=["张三"])
    assert "people" not in send.send_one(url, "test-token", f, "y", "例会", "")["job"]["meta"]


def test_a_meeting_can_say_how_many(site, capsys):
    svc, wav, x = site
    assert meet.run(None, "周会", ["张三", "李四"], file=wav, count=2) == 0
    out = capsys.readouterr().out
    assert "听到不认识的声音" not in out and "其他声音：" in out  # 两个人都认识，第三个声音不算人
    assert [p["name"] for p in svc.now.snapshot()["people"]] == ["张三", "李四"]
    meta = store.list_jobs()[0]["meta"]
    assert (meta["people"], meta["count"]) == (["张三", "李四"], 2)  # 会后整场重算时照它排
