"""Build profiles (corpus/profiles.toml): compiler + code-generation flags, toolchain prefix, image names."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

from .common import InputError, OPTS, REPO


COMPILERS = ("clang", "gcc")
PLAIN_PROFILE = "gcc-base"  # its images keep the pre-profile names (no suffix)
PROFILE_FILE_KEYS = {"toolchain", "profile"}
TOOLCHAIN_KEYS = {"prefix"}
PROFILE_KEYS = {"name", "compiler", "driver", "description", "cflags", "nolibc_cflags", "opts"}
TOOLCHAIN_ROOT = "<toolchain>"  # placeholder in cflags for the GNU toolchain root


def _profile_error(msg: str):
    return InputError(f"profiles: {msg}")


def load_profiles(path: Path) -> dict:
    """Load and strictly validate ``corpus/profiles.toml``.

    Returns ``{"prefix": <toolchain prefix as written>, "profiles": [profile, ...]}``.
    """
    with path.open("rb") as fh:
        doc = tomllib.load(fh)
    unknown = sorted(set(doc) - PROFILE_FILE_KEYS)
    if unknown:
        raise _profile_error(f"unknown top-level key {unknown[0]!r}")
    tc = doc.get("toolchain")
    if not isinstance(tc, dict) or not isinstance(tc.get("prefix"), str):
        raise _profile_error("[toolchain] with a string 'prefix' is required")
    unknown = sorted(set(tc) - TOOLCHAIN_KEYS)
    if unknown:
        raise _profile_error(f"unknown key {unknown[0]!r} in [toolchain]")
    profiles = doc.get("profile")
    if not isinstance(profiles, list) or not profiles:
        raise _profile_error("no [[profile]] tables")
    names = set()
    for i, prof in enumerate(profiles):
        where = f"profile {prof.get('name', f'#{i + 1}')!r}"
        unknown = sorted(set(prof) - PROFILE_KEYS)
        if unknown:
            raise _profile_error(f"unknown key {unknown[0]!r} in {where}")
        missing = sorted(PROFILE_KEYS - set(prof))
        if missing:
            raise _profile_error(f"{where} lacks {missing[0]!r}")
        for key in ("name", "compiler", "driver", "description"):
            if not isinstance(prof[key], str) or not prof[key]:
                raise _profile_error(f"{key!r} in {where} must be a non-empty string")
        name = prof["name"]
        if not all(c.islower() or c.isdigit() or c == "-" for c in name) or not name[0].isalpha():
            raise _profile_error(f"{where}: name must be lowercase letters, digits and '-'")
        if name in names:
            raise _profile_error(f"duplicate {where}")
        names.add(name)
        if prof["compiler"] not in COMPILERS:
            raise _profile_error(f"{where}: compiler {prof['compiler']!r} must be one of "
                                 f"{', '.join(COMPILERS)}")
        if "\n" in prof["description"]:
            raise _profile_error(f"{where}: description must be one line")
        for key in ("cflags", "nolibc_cflags", "opts"):
            value = prof[key]
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise _profile_error(f"{key!r} in {where} must be a list of strings")
        opts = prof["opts"]
        if not opts or len(set(opts)) != len(opts) or set(opts) - set(OPTS):
            raise _profile_error(f"{where}: opts must be distinct values from {', '.join(OPTS)}")
    return {"prefix": tc["prefix"], "profiles": profiles}


def resolve_profiles(loaded: dict, toolchain_prefix: str | None) -> tuple[str, list[dict]]:
    """Absolute link prefix plus each profile with ``cc`` (the compile executable).

    ``toolchain_prefix`` (from --toolchain-prefix) overrides the link prefix and the
    driver prefix of every gcc profile.
    """
    def repo_path(p: str) -> str:
        return p if os.path.isabs(p) else str(REPO / p)

    prefix = toolchain_prefix or repo_path(loaded["prefix"])
    out = []
    for prof in loaded["profiles"]:
        if prof["compiler"] == "gcc":
            cc = (toolchain_prefix or repo_path(prof["driver"])) + "gcc"
        else:
            cc = repo_path(prof["driver"])
        out.append(dict(prof, cc=cc))
    return prefix, out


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
