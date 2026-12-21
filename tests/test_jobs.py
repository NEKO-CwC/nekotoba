import pytest

from voicememo import config as C
from voicememo import jobs
from voicememo.errors import UserError


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "HOME", tmp_path)


def test_only_one_job_at_a_time():
    assert not jobs.running()
    with jobs.exclusive("archive"):
        assert jobs.running()
        with pytest.raises(UserError, match="已经有一个任务在跑"):
            with jobs.exclusive("pull"):
                pass
        with pytest.raises(UserError, match="已经有一个任务在跑"):
            jobs.start(["pull"])
    assert not jobs.running()
    info = jobs.current()
    assert info["command"] == "archive" and info["ok"] and not info["running"]


def test_failure_is_recorded():
    with pytest.raises(RuntimeError):
        with jobs.exclusive("pull"):
            raise RuntimeError("听悟登录已失效")
    info = jobs.current()
    assert info["ok"] is False and "登录已失效" in info["error"]
