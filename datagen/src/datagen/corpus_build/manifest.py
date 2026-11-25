"""corpus/sources.toml: loading and validating the pinned upstream project manifest."""
from __future__ import annotations

import tomllib
from pathlib import Path

from .common import CUTOFF, InputError


TIERS = ("pretraining", "purposeful")
PROJECT_KEYS = {"name", "upstream", "url", "archive", "sha256", "tag", "tag_date", "tag_date_source",
                "license", "license_file", "root", "cstd", "include_dirs", "defines", "libs", "link",
                "allow_undefined", "common_sources", "notes", "nolibc", "program", "tier", "related",
                "summary", "license_note"}  # summary, license_note: SOURCES.md only, never in a build
NOLIBC_KEYS = {"sources", "notes"}
PROGRAM_KEYS = {"name", "sources", "related", "defines", "include_dirs", "exclude"}


def _check_keys(table: dict, allowed: set[str], where: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise InputError(f"manifest: unknown key {unknown[0]!r} in {where}")


def _check_str_list(table: dict, key: str, where: str) -> None:
    value = table.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise InputError(f"manifest: {key!r} in {where} must be a list of strings")


def load_manifest(path: Path) -> list[dict]:
    with path.open("rb") as fh:
        projects = tomllib.load(fh)["project"]
    names = set()
    for p in projects:
        where = f"project {p.get('name')!r}"
        _check_keys(p, PROJECT_KEYS, where)
        for key in ("name", "upstream", "url", "archive", "sha256", "tag", "tag_date", "license",
                    "root", "link", "tier", "program"):
            if key not in p:
                raise InputError(f"manifest: project {p.get('name')!r} lacks {key!r}")
        if p["name"] in names:
            raise InputError(f"manifest: duplicate project {p['name']}")
        names.add(p["name"])
        if str(p["tag_date"]) >= CUTOFF:
            raise InputError(f"manifest: {p['name']} tag date {p['tag_date']} is not before {CUTOFF}")
        if p["link"] not in ("app", "library"):
            raise InputError(f"manifest: {p['name']} link must be app or library")
        if p["tier"] not in TIERS:
            raise InputError(f"manifest: {p['name']} tier {p['tier']!r} must be one of {', '.join(TIERS)}")
        for key in ("include_dirs", "defines", "libs", "allow_undefined", "common_sources", "related"):
            _check_str_list(p, key, where)
        for key in ("summary", "license_note"):
            if not isinstance(p.get(key, ""), str) or "\n" in p.get(key, ""):
                raise InputError(f"manifest: {key!r} in {where} must be a one-line string")
        if "nolibc" in p:
            _check_keys(p["nolibc"], NOLIBC_KEYS, f"[project.nolibc] of {where}")
            if "sources" not in p["nolibc"]:
                raise InputError(f"manifest: [project.nolibc] of {where} lacks 'sources'")
            _check_str_list(p["nolibc"], "sources", f"[project.nolibc] of {where}")
        programs = set()
        for i, prog in enumerate(p["program"]):
            pwhere = f"program {prog.get('name', f'#{i + 1}')!r} of {where}"
            _check_keys(prog, PROGRAM_KEYS, pwhere)
            for key in ("name", "sources"):
                if key not in prog:
                    raise InputError(f"manifest: {pwhere} lacks {key!r}")
            if prog["name"] in programs:
                raise InputError(f"manifest: duplicate {pwhere}")
            programs.add(prog["name"])
            for key in ("sources", "related", "defines", "include_dirs", "exclude"):
                _check_str_list(prog, key, pwhere)
    return projects
