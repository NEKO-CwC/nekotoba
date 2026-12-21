import pytest

from fakes import FakeDav
from voicememo.content import MANIFEST, Content, clean
from voicememo.errors import UserError


@pytest.fixture
def store():
    return Content(FakeDav())


def test_paths_stay_inside_content():
    assert clean("/notes/a.md") == "notes/a.md"
    assert clean("notes/./b/../a.md") == "notes/a.md"
    assert clean("", folder=True) == ""
    for bad in ["../raw/x.docx", "notes/../../x", "..", ""]:
        with pytest.raises(UserError):
            clean(bad)


def test_write_new_then_update_with_version(store):
    first = store.write("notes/a.md", "一".encode(), None)
    assert first["created"] and store.dav.files["content/notes/a.md"] == "一".encode()
    with pytest.raises(UserError, match="已经存在"):
        store.write("notes/a.md", b"x", None)
    second = store.write("notes/a.md", "二".encode(), first["version"])
    assert not second["created"] and second["version"] != first["version"]
    with pytest.raises(UserError, match="又被改过"):
        store.write("notes/a.md", b"stale", first["version"])
    assert store.read("notes/a.md")["text"] == "二"


def test_write_with_version_of_a_deleted_file_is_refused(store):
    v = store.write("a.md", b"x", None)["version"]
    store.dav.delete("content/a.md")
    with pytest.raises(UserError, match="不在了"):
        store.write("a.md", b"y", v)


def test_list_read_and_delete(store):
    store.write("README.md", b"# content", None)
    store.write("notes/2026/11/x.md", b"note", None)
    store.dav.files["content/backup/a.bin"] = b"\xff\xfe\x00"
    files = store.list()
    assert [f["path"] for f in files] == ["README.md", "backup/a.bin", "notes/2026/11/x.md"]
    assert [f["path"] for f in store.list("notes")] == ["notes/2026/11/x.md"]
    assert store.read("backup/a.bin") == {"path": "backup/a.bin", "version": "e0", "size": 3, "binary": True}
    with pytest.raises(UserError, match="version"):
        store.delete("notes/2026/11/x.md", None)
    version = next(f["version"] for f in files if f["path"] == "notes/2026/11/x.md")
    assert store.delete("notes/2026/11/x.md", version)["deleted"]
    assert "content/notes/2026/11/x.md" not in store.dav.files


def test_pull_edit_push(store, tmp_path):
    store.write("README.md", b"# v1", None)
    store.write("notes/a.md", b"a1", None)
    store.write("notes/old.md", b"old", None)
    local = tmp_path / "copy"
    assert store.pull(local)["files"] == 3
    assert (local / "notes/a.md").read_bytes() == b"a1" and (local / MANIFEST).exists()

    (local / "notes/a.md").write_bytes(b"a2")
    (local / "topics").mkdir()
    (local / "topics/new.md").write_bytes(b"new")
    (local / "notes/old.md").unlink()
    plan = store.push(local, dry_run=True)
    assert plan == {"upload": ["notes/a.md", "topics/new.md"], "delete": [], "kept": ["notes/old.md"], "pushed": False}
    assert store.dav.files["content/notes/a.md"] == b"a1"  # dry run 不动远端

    store.push(local)
    assert store.dav.files["content/notes/a.md"] == b"a2"
    assert store.dav.files["content/topics/new.md"] == b"new"
    assert "content/notes/old.md" in store.dav.files  # 没加 delete：远端保留
    store.push(local, delete=True)
    assert "content/notes/old.md" not in store.dav.files
    assert store.push(local) == {"upload": [], "delete": [], "kept": [], "pushed": True}


def test_push_refuses_when_remote_changed_after_pull(store, tmp_path):
    store.write("notes/a.md", b"a1", None)
    local = tmp_path / "copy"
    store.pull(local)
    v = store.list()[0]["version"]
    store.write("notes/a.md", b"changed elsewhere", v)
    (local / "notes/a.md").write_bytes(b"mine")
    with pytest.raises(UserError, match="pull 之后被改过"):
        store.push(local)
    assert store.dav.files["content/notes/a.md"] == b"changed elsewhere"


def test_pull_keeps_unpushed_changes_unless_discarded(store, tmp_path):
    store.write("notes/a.md", b"a1", None)
    local = tmp_path / "copy"
    store.pull(local)
    (local / "notes/a.md").write_bytes(b"mine")
    (local / "draft.md").write_bytes(b"draft")
    with pytest.raises(UserError, match="没推回去的改动"):
        store.pull(local)
    store.pull(local, discard=True)
    assert (local / "notes/a.md").read_bytes() == b"a1" and not (local / "draft.md").exists()


def test_pull_into_a_folder_with_other_things_is_refused(store, tmp_path):
    (tmp_path / "mine.txt").write_text("x")
    with pytest.raises(UserError, match="别的东西"):
        store.pull(tmp_path)
