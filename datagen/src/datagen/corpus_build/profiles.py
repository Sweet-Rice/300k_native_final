"""Build profiles (corpus/profiles.toml): compiler + code-generation flags, toolchain prefix, image names."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

from .common import InputError, OPTS, REPO

COMPILERS = ("clang", "gcc")
PLAIN_PROFILE = "gcc-base"  # its images keep the pre-profile names (no suffix)
PROFILE_KEYS = {"name", "compiler", "driver", "description", "cflags", "nolibc_cflags", "opts"}
TOOLCHAIN_ROOT = "<toolchain>"  # placeholder in cflags for the GNU toolchain root


def _check(ok: bool, msg: str) -> None:
    if not ok:
        raise InputError(f"profiles: {msg}")


def load_profiles(path: Path) -> dict:
    """Load and strictly validate ``corpus/profiles.toml``: ``{"prefix": str, "profiles": [...]}``."""
    with path.open("rb") as fh:
        doc = tomllib.load(fh)
    unknown = sorted(set(doc) - {"toolchain", "profile"})
    _check(not unknown, f"unknown top-level key {unknown[:1]}")
    tc = doc.get("toolchain")
    _check(isinstance(tc, dict) and isinstance(tc.get("prefix"), str), "[toolchain] with a string 'prefix' is required")
    _check(set(tc) == {"prefix"}, f"unknown key {sorted(set(tc) - {'prefix'})[:1]} in [toolchain]")
    profiles = doc.get("profile")
    _check(isinstance(profiles, list) and bool(profiles), "no [[profile]] tables")
    names = set()
    for i, prof in enumerate(profiles):
        where = f"profile {prof.get('name', f'#{i + 1}')!r}"
        _check(set(prof) == PROFILE_KEYS, f"{where} must have exactly the keys {sorted(PROFILE_KEYS)}")
        for key in ("name", "compiler", "driver", "description"):
            _check(isinstance(prof[key], str) and bool(prof[key]), f"{key!r} in {where} must be a non-empty string")
        for key in ("cflags", "nolibc_cflags", "opts"):
            _check(isinstance(prof[key], list) and all(isinstance(v, str) for v in prof[key]),
                   f"{key!r} in {where} must be a list of strings")
        name, opts = prof["name"], prof["opts"]
        _check(name[0].isalpha() and all(c.islower() or c.isdigit() or c == "-" for c in name),
               f"{where}: name must be lowercase letters, digits and '-'")
        _check(name not in names, f"duplicate {where}")
        names.add(name)
        _check(prof["compiler"] in COMPILERS, f"{where}: compiler must be one of {', '.join(COMPILERS)}")
        _check("\n" not in prof["description"], f"{where}: description must be one line")
        _check(bool(opts) and len(set(opts)) == len(opts) and not set(opts) - set(OPTS),
               f"{where}: opts must be distinct values from {', '.join(OPTS)}")
    return {"prefix": tc["prefix"], "profiles": profiles}


def resolve_profiles(loaded: dict, toolchain_prefix: str | None) -> tuple[str, list[dict]]:
    """Absolute link prefix plus each profile with ``cc`` (the compile executable).

    ``toolchain_prefix`` (--toolchain-prefix) overrides the link prefix and every gcc profile's driver.
    """
    def repo_path(p: str) -> str:
        return p if os.path.isabs(p) else str(REPO / p)

    out = []
    for prof in loaded["profiles"]:
        gcc = prof["compiler"] == "gcc"
        cc = (toolchain_prefix or repo_path(prof["driver"])) + "gcc" if gcc else repo_path(prof["driver"])
        out.append(dict(prof, cc=cc))
    return toolchain_prefix or repo_path(loaded["prefix"]), out


def select_profiles(profiles: list[dict], spec: str) -> list[dict]:
    """``--profiles a,b``: those profiles in file order; empty spec selects all."""
    wanted = {s for s in spec.split(",") if s}
    unknown = wanted - {p["name"] for p in profiles}
    if unknown:
        raise InputError(f"unknown profiles: {', '.join(sorted(unknown))}")
    return [p for p in profiles if not wanted or p["name"] in wanted]


def toolchain_root(prefix: str) -> str:
    """``<root>/bin/riscv-none-elf-`` -> ``<root>``."""
    return str(Path(prefix).parent.parent)


def image_name(stem: str, lane: str, isa: str, opt: str, profile: str) -> str:
    suffix = "" if profile == PLAIN_PROFILE else f"-{profile}"
    return f"{stem}{'-nolibc' if lane == 'nolibc' else ''}-{isa}-{opt}{suffix}"


def related_tags(project: dict, program: dict) -> list[str]:
    """Project tags plus the program's own, sorted and deduplicated."""
    return sorted(set(project.get("related", [])) | set(program.get("related", [])))
