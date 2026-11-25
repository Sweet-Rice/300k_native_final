"""Fetch, sha256-check and extract upstream archives (untrusted: extracted, never executed), and source globbing."""
from __future__ import annotations

import glob
import hashlib
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from .common import USER_AGENT, InputError


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(project: dict, work: Path) -> Path:
    dest = work / "downloads" / project["name"] / project["archive"]
    if dest.exists():
        if sha256_file(dest) == project["sha256"]:
            return dest
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"[fetch] {project['name']}: {project['url']}", flush=True)
    request = urllib.request.Request(project["url"], headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as resp, part.open("wb") as out:
        shutil.copyfileobj(resp, out)
    digest = sha256_file(part)
    if digest != project["sha256"]:
        part.unlink()
        raise InputError(f"sha256 mismatch for {project['name']}: got {digest}, "
                         f"manifest {project['sha256']}")
    part.rename(dest)
    return dest


def extract(project: dict, archive: Path, work: Path) -> Path:
    """Extract into a fresh <work>/src/<name>/; returns the project root inside it."""
    dest = work / "src" / project["name"]
    stamp = work / "src" / f"{project['name']}.extracted"
    root = dest / project["root"]
    if stamp.exists() and stamp.read_text().strip() == project["sha256"] and root.is_dir():
        return root
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            base = dest.resolve()
            for info in zf.infolist():
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise InputError(f"{archive.name}: symlink member {info.filename} refused")
                target = (dest / info.filename).resolve()
                if target != base and base not in target.parents:
                    raise InputError(f"{archive.name}: member escapes extraction dir: {info.filename}")
                zf.extract(info, dest)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(dest, filter="data")
    if not root.is_dir():
        raise InputError(f"{project['name']}: archive has no top directory {project['root']!r}")
    stamp.write_text(project["sha256"] + "\n")
    return root


def expand(root: Path, patterns: list[str]) -> list[str]:
    """Expand globs relative to ``root``; results are root-relative, sorted, inside root."""
    base = root.resolve()
    out: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern, root_dir=root))
        if not matches:
            raise InputError(f"source glob matched nothing: {pattern}")
        for rel in matches:
            resolved = (root / rel).resolve()
            if base not in resolved.parents or not resolved.is_file():
                raise InputError(f"source {rel} is not a regular file inside the project")
            if rel not in out:
                out.append(rel)
    return out


def program_sources(root: Path, prog: dict) -> list[str]:
    """Expand a program's ``sources`` globs, minus files matched by its ``exclude`` globs.

    Each exclude glob must remove at least one file the program's sources matched.
    """
    sources = expand(root, prog["sources"])
    for pattern in prog.get("exclude", []):
        removed = set(glob.glob(pattern, root_dir=root)) & set(sources)
        if not removed:
            raise InputError(f"program {prog['name']}: exclude glob matched none of its sources: {pattern}")
        sources = [s for s in sources if s not in removed]
    if not sources:
        raise InputError(f"program {prog['name']}: exclude removed every source")
    return sources
