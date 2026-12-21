"""content/ 的读写。怎么组织由 agent 决定（写在 content/README.md 里），这里只保证两件事：

- 路径出不了 content/；
- 不覆盖别人改过的东西：改、删已有文件要带上读到的 version（WebDAV 的 etag），对不上就不动；
  pull 下来的整份副本推回去之前，核对远端在 pull 之后有没有被改过。
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import posixpath
from pathlib import Path

from .errors import UserError
from .ledger import now_iso

ROOT = "content"
MANIFEST = ".voicememo-content.json"
IGNORED = {MANIFEST, ".DS_Store"}
TEXT_SUFFIXES = (".md", ".txt", ".json", ".csv", ".yaml", ".yml", ".html")


def clean(path: str | None, *, folder: bool = False) -> str:
    """content/ 里的相对路径。开头的 / 不算；.. 走出 content/ 的不行。"""
    p = (path or "").replace("\\", "/").strip().strip("/")
    norm = posixpath.normpath(p) if p else "."
    if norm == ".":
        if folder:
            return ""
        raise UserError("要给出 content 里的文件路径，比如 notes/2026/11/xxx.md")
    if norm == ".." or norm.startswith("../"):
        raise UserError(f"路径走出了 content/：{path}")
    return norm


def version(st: dict) -> str:
    return st.get("etag") or f"{st.get('size')}-{st.get('modified')}"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _type(path: str) -> str:
    guessed, _ = mimetypes.guess_type(path)
    if path.lower().endswith(TEXT_SUFFIXES) or (guessed or "").startswith("text/"):
        return f"{guessed or 'text/plain'}; charset=utf-8"
    return guessed or "application/octet-stream"


def _load_manifest(local: Path) -> dict | None:
    try:
        return json.loads((local / MANIFEST).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as e:
        raise UserError(f"{local / MANIFEST} 坏了：{e}") from e


def _save_manifest(local: Path, manifest: dict) -> None:
    (local / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _local_files(local: Path) -> list[str]:
    return sorted(p.relative_to(local).as_posix() for p in local.rglob("*") if p.is_file() and p.name not in IGNORED)


def _local_changes(local: Path, known: dict) -> list[str]:
    here = _local_files(local)
    changed = [p for p in here if p not in known or _sha((local / p).read_bytes()) != known[p]["sha256"]]
    return changed + [p for p in sorted(known) if p not in here]


def _prune_empty_dirs(local: Path) -> None:
    for d in sorted((p for p in local.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()


class Content:
    def __init__(self, dav):
        self.dav = dav

    def _rel(self, path: str) -> str:
        return f"{ROOT}/{path}" if path else ROOT

    def _stat_file(self, path: str) -> dict | None:
        st = self.dav.stat(self._rel(path))
        if st is not None and st["dir"]:
            raise UserError(f"{path} 是目录")
        return st

    def remote_id(self) -> str:
        return self.dav.url + ROOT

    # ---------- 单个文件 ----------

    def list(self, path: str = "") -> list[dict]:
        base = clean(path, folder=True)
        files = self.dav.walk(self._rel(base))
        out = [
            {"path": f["rel"][len(ROOT) + 1:], "size": f["size"], "modified": f.get("modified"), "version": version(f)}
            for f in files if f["name"] not in IGNORED
        ]
        return sorted(out, key=lambda f: f["path"])

    def read(self, path: str) -> dict:
        p = clean(path)
        st = self._stat_file(p)
        if st is None:
            raise UserError(f"content 里没有 {p}")
        data = self.dav.get(self._rel(p))
        out = {"path": p, "version": version(st), "size": len(data)}
        try:
            out["text"] = data.decode("utf-8")
        except UnicodeDecodeError:
            out["binary"] = True
        return out

    def write(self, path: str, data: bytes, expect: str | None = None) -> dict:
        p = clean(path)
        st = self._stat_file(p)
        if st is None and expect:
            raise UserError(f"{p} 已经不在了（可能被删掉或改了名），没有写。先 list 看看现在的样子")
        if st is not None and expect != version(st):
            if not expect:
                raise UserError(f"{p} 已经存在，没有覆盖。要改它，先 read 拿到 version，改好后把它作为 expect 传回来")
            raise UserError(f"{p} 在你读过之后又被改过，没有覆盖。重新 read，把两边的改动合在一起再写")
        rel = self._rel(p)
        self.dav.makedirs(posixpath.dirname(rel))
        self.dav.put(rel, data, _type(p))
        after = self.dav.stat(rel)
        if after is None or after["size"] != len(data):
            raise UserError(f"写进 WebDAV 后大小对不上：{p}")
        return {"path": p, "version": version(after), "size": after["size"], "created": st is None}

    def delete(self, path: str, expect: str | None) -> dict:
        p = clean(path)
        st = self._stat_file(p)
        if st is None:
            return {"path": p, "deleted": False, "note": "本来就不在"}
        if expect != version(st):
            raise UserError(f"删除要带上 {p} 现在的 version（先 list 或 read），免得删掉别人刚改过的内容")
        self.dav.delete(self._rel(p))
        return {"path": p, "deleted": True}

    # ---------- 整份副本：大改时用 ----------

    def pull(self, local: Path, discard: bool = False) -> dict:
        local = Path(local).expanduser()
        manifest = _load_manifest(local)
        if manifest is None and local.exists() and any(p.name not in IGNORED for p in local.iterdir()):
            raise UserError(f"{local} 里已经有别的东西，不是 content pull 拉下来的副本。换一个空目录")
        if manifest is not None:
            if manifest.get("remote") != self.remote_id():
                raise UserError(f"{local} 是从 {manifest.get('remote')} 拉下来的，换一个目录")
            changed = _local_changes(local, manifest.get("files", {}))
            if changed and not discard:
                raise UserError("本地还有没推回去的改动：" + "、".join(changed[:10]) + "。先 push；不要这些改动就加 discard")
        files = {}
        for f in self.list():
            data = self.dav.get(self._rel(f["path"]))
            dest = local / f["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            files[f["path"]] = {"version": f["version"], "sha256": _sha(data)}
        local.mkdir(parents=True, exist_ok=True)
        for p in _local_files(local):  # 远端已经没有的：以前拉下来的（没改过）或者 discard 掉的本地新文件
            if p not in files:
                (local / p).unlink()
        _prune_empty_dirs(local)
        _save_manifest(local, {"remote": self.remote_id(), "pulledAt": now_iso(), "files": files})
        return {"dir": str(local), "files": len(files)}

    def push(self, local: Path, delete: bool = False, dry_run: bool = False) -> dict:
        local = Path(local).expanduser()
        manifest = _load_manifest(local)
        if manifest is None:
            raise UserError(f"{local} 不是用 content pull 拉下来的副本，先 pull")
        if manifest.get("remote") != self.remote_id():
            raise UserError(f"{local} 是从 {manifest.get('remote')} 拉下来的，不能推到这里")
        known = manifest.setdefault("files", {})
        here = _local_files(local)
        upload = [p for p in here if p not in known or _sha((local / p).read_bytes()) != known[p]["sha256"]]
        removed = [p for p in sorted(known) if p not in here]
        remote = {f["path"]: f for f in self.list()}
        conflicts = []
        for p in upload:
            r = remote.get(p)
            if (p in known and (r is None or r["version"] != known[p]["version"])) or (p not in known and r is not None):
                conflicts.append(p)
        if delete:
            conflicts += [p for p in removed if p in remote and remote[p]["version"] != known[p]["version"]]
        plan = {"upload": upload, "delete": removed if delete else [], "kept": [] if delete else removed}
        if conflicts:
            raise UserError(
                "远端在 pull 之后被改过，什么都没推：" + "、".join(sorted(set(conflicts))[:10])
                + "。先把这些文件的本地版本另存一份，再 pull（加 discard）拿到最新的，合并以后再 push"
            )
        if dry_run:
            return {**plan, "pushed": False}
        for p in upload:
            data = (local / p).read_bytes()
            rel = self._rel(p)
            self.dav.makedirs(posixpath.dirname(rel))
            self.dav.put(rel, data, _type(p))
            after = self.dav.stat(rel)
            if after is None or after["size"] != len(data):
                raise UserError(f"写进 WebDAV 后大小对不上：{p}")
            known[p] = {"version": version(after), "sha256": _sha(data)}
            _save_manifest(local, manifest)  # 推一个记一个：中途断了，推过的不会被当成冲突
        for p in plan["delete"]:
            self.dav.delete(self._rel(p))
            known.pop(p, None)
            _save_manifest(local, manifest)
        return {**plan, "pushed": True}
