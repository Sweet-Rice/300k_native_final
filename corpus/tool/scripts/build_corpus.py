#!/usr/bin/env python3
"""Corpus acquisition: fetch -> verify sha256 -> compile -> link -> ingest -> render SOURCES.md.

Builds flat RV32 firmware images plus scrambler sidecars from the pinned upstream
projects in ``corpus/sources.toml``. Archives are untrusted data: each is extracted
into its own directory under ``--work`` and only compiled with the generic recipe
below; no upstream build system, script or configure step is ever run.

Each image is one program x lane x ISA x optimisation level x build profile. A profile
(``corpus/profiles.toml``) is a compiler (Clang or GCC) plus code-generation flags; every
profile links with the GNU toolchain driver and ld, so startup code, libraries, linker
script and map format are the same for all of them. ``gcc-base`` images are named
``<stem>[-nolibc]-<isa>-<opt>``; other profiles append ``-<profile>``.

Each image is ingested by ``harness.corpus.elf`` (flat-image layout and code-range
rules are in its docstring). Its code ranges are then validated with the scrambler's
``analyze_image`` and cross-checked instruction by instruction against the toolchain's
``objdump -d``; a mismatch rejects the image. ``-nolibc`` images (projects with a
``[project.nolibc]`` table) additionally go through the scrambler's reference exporter,
whose ``ad-relocations/2`` sidecar (plus our ``corpus`` key) is written instead of the
ordinary one; an exporter error rejects the image.

A project's ``allow_undefined`` symbols are bound to address 0 with ``--defsym``, which GNU
ld lets override a real definition silently. The link therefore traces those symbols
(``ld -y``) and the image fails if any object linked into it (a project object or a loaded
archive member) defines one, globally or weakly.

Outputs:
  <out>/<image>.bin, <out>/<image>.ranges.json   ordinary lane (levels 0-4)
  <out>/<image>.ranges.json with randomize_ok    randomized lane (exporter sidecar)
  <work>/build/...                                objects, unstripped ELF, linker map, logs
  <work>/results/<image>.json                     per-image build record (sizes, code
                                                  bytes by origin, carve-outs, sha256,
                                                  sources, project function names)

The sidecar's ``corpus`` key carries group, project, program, tier, lane, related
(project plus program tags), program_related (the program entry's own tags),
isa, opt, profile, compiler, randomize_ok, provenance (tag, flags, compiler and link
toolchain version strings), sources ({object, path, sha256, role} per compiled
file; ``object`` matches ``regions[].object``), excluded_ranges and regions.
  corpus/SOURCES.md                               provenance summary from manifest + results
  corpus/images.sha256                            sha256 of every ok image's .bin, sorted
                                                  (cd corpus/images && sha256sum -c ../images.sha256)

SOURCES.md and images.sha256 are committed; images and build records are not. Both
are written next to each other (--sources-md picks the directory) and depend only on
the manifest and the build records, so --render-only reproduces them byte for byte.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from elftools.elf.elffile import ELFFile  # noqa: E402
from elftools.elf.sections import SymbolTableSection  # noqa: E402

from harness.corpus.elf import (  # noqa: E402
    PROJECT,
    TOOLCHAIN,
    ingest_elf,
    object_label,
    objdump_instruction_offsets,
    parse_linker_map,
    sidecar,
)
from harness.scrambler import analyze_image, load_code_map  # noqa: E402

EXPORTER = REPO / "tests/harness/scrambler/fixtures/export_sidecar.py"
ISAS = {"rv32imc": ["-march=rv32imc", "-mabi=ilp32"], "rv32i": ["-march=rv32i", "-mabi=ilp32"]}
# Compiler and code-generation flags live in corpus/profiles.toml; link flags are shared.
OPTS = ("O0", "O1", "O2", "O3", "Os", "Oz")  # levels a profile may list, in display order
LDFLAGS = ["--specs=nosys.specs", "-Wl,--no-relax,--emit-relocs"]
NOLIBC_LDFLAGS = ["-nostdlib", "-Wl,--no-relax,--emit-relocs"]
MAX_CARVE_FRACTION = 0.02
CUTOFF = "2022-06-01"
USER_AGENT = "corpus-build/1"


# --------------------------------------------------------------------------- manifest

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
        raise SystemExit(f"manifest: unknown key {unknown[0]!r} in {where}")


def _check_str_list(table: dict, key: str, where: str) -> None:
    value = table.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise SystemExit(f"manifest: {key!r} in {where} must be a list of strings")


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
                raise SystemExit(f"manifest: project {p.get('name')!r} lacks {key!r}")
        if p["name"] in names:
            raise SystemExit(f"manifest: duplicate project {p['name']}")
        names.add(p["name"])
        if str(p["tag_date"]) >= CUTOFF:
            raise SystemExit(f"manifest: {p['name']} tag date {p['tag_date']} is not before {CUTOFF}")
        if p["link"] not in ("app", "library"):
            raise SystemExit(f"manifest: {p['name']} link must be app or library")
        if p["tier"] not in TIERS:
            raise SystemExit(f"manifest: {p['name']} tier {p['tier']!r} must be one of {', '.join(TIERS)}")
        for key in ("include_dirs", "defines", "libs", "allow_undefined", "common_sources", "related"):
            _check_str_list(p, key, where)
        for key in ("summary", "license_note"):
            if not isinstance(p.get(key, ""), str) or "\n" in p.get(key, ""):
                raise SystemExit(f"manifest: {key!r} in {where} must be a one-line string")
        if "nolibc" in p:
            _check_keys(p["nolibc"], NOLIBC_KEYS, f"[project.nolibc] of {where}")
            if "sources" not in p["nolibc"]:
                raise SystemExit(f"manifest: [project.nolibc] of {where} lacks 'sources'")
            _check_str_list(p["nolibc"], "sources", f"[project.nolibc] of {where}")
        programs = set()
        for i, prog in enumerate(p["program"]):
            pwhere = f"program {prog.get('name', f'#{i + 1}')!r} of {where}"
            _check_keys(prog, PROGRAM_KEYS, pwhere)
            for key in ("name", "sources"):
                if key not in prog:
                    raise SystemExit(f"manifest: {pwhere} lacks {key!r}")
            if prog["name"] in programs:
                raise SystemExit(f"manifest: duplicate {pwhere}")
            programs.add(prog["name"])
            for key in ("sources", "related", "defines", "include_dirs", "exclude"):
                _check_str_list(prog, key, pwhere)
    return projects


# --------------------------------------------------------------------------- profiles

COMPILERS = ("clang", "gcc")
PLAIN_PROFILE = "gcc-base"  # its images keep the pre-profile names (no suffix)
PROFILE_FILE_KEYS = {"toolchain", "profile"}
TOOLCHAIN_KEYS = {"prefix"}
PROFILE_KEYS = {"name", "compiler", "driver", "description", "cflags", "nolibc_cflags", "opts"}
TOOLCHAIN_ROOT = "<toolchain>"  # placeholder in cflags for the GNU toolchain root


def _profile_error(msg: str):
    return SystemExit(f"profiles: {msg}")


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
        raise SystemExit(f"unknown profiles: {', '.join(sorted(unknown))}")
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


# --------------------------------------------------------------------------- fetch / extract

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
        raise SystemExit(f"sha256 mismatch for {project['name']}: got {digest}, "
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
                    raise SystemExit(f"{archive.name}: symlink member {info.filename} refused")
                target = (dest / info.filename).resolve()
                if target != base and base not in target.parents:
                    raise SystemExit(f"{archive.name}: member escapes extraction dir: {info.filename}")
                zf.extract(info, dest)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(dest, filter="data")
    if not root.is_dir():
        raise SystemExit(f"{project['name']}: archive has no top directory {project['root']!r}")
    stamp.write_text(project["sha256"] + "\n")
    return root


def expand(root: Path, patterns: list[str]) -> list[str]:
    """Expand globs relative to ``root``; results are root-relative, sorted, inside root."""
    base = root.resolve()
    out: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern, root_dir=root))
        if not matches:
            raise SystemExit(f"source glob matched nothing: {pattern}")
        for rel in matches:
            resolved = (root / rel).resolve()
            if base not in resolved.parents or not resolved.is_file():
                raise SystemExit(f"source {rel} is not a regular file inside the project")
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
            raise SystemExit(f"program {prog['name']}: exclude glob matched none of its sources: {pattern}")
        sources = [s for s in sources if s not in removed]
    if not sources:
        raise SystemExit(f"program {prog['name']}: exclude removed every source")
    return sources


# --------------------------------------------------------------------------- build one image

def object_name(rel: str) -> str:
    return rel.replace("/", "__").rsplit(".", 1)[0] + ".o"


def run(cmd: list[str], cwd: Path, log) -> str:
    """Run ``cmd``, appending its combined output to ``log``; returns that output."""
    log.write("$ " + " ".join(cmd) + "\n")
    log.flush()
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.write(proc.stdout)
    if proc.returncode:
        tail = "\n".join(proc.stdout.strip().splitlines()[-6:])
        raise BuildError(f"{Path(cmd[0]).name} exited {proc.returncode}: {tail}")
    return proc.stdout


class BuildError(Exception):
    pass


def compile_flags(job: dict) -> list[str]:
    """Compile flags as recorded (``<toolchain>`` unexpanded; see ``expand_flags``)."""
    flags = [*ISAS[job["isa"]], *job["cflags"]]
    if job["lane"] == "nolibc":
        flags += job["nolibc_cflags"]
    flags += [f"-{job['opt']}", f"-std={job['cstd']}"]
    flags += [f"-D{d}" for d in job["defines"]]
    flags += [f"-I{d}" for d in job["include_dirs"]]
    return flags


def expand_flags(flags: list[str], prefix: str) -> list[str]:
    root = toolchain_root(prefix)
    return [f.replace(TOOLCHAIN_ROOT, root) for f in flags]


def link_flags(job: dict) -> list[str]:
    """Link flags after the object list (also used to render SOURCES.md)."""
    if job["lane"] == "nolibc":
        return list(NOLIBC_LDFLAGS)
    flags = list(LDFLAGS)
    if job["link"] == "library":
        flags.insert(0, "-nostartfiles")
    flags += [f"-Wl,--defsym={sym}=0" for sym in job.get("allow_undefined", [])]
    flags += [f"-l{lib}" for lib in job.get("libs", [])]
    return flags


def bound_symbols(job: dict) -> list[str]:
    """Symbols the link binds to address 0 (``allow_undefined``; ordinary lane only)."""
    return [] if job["lane"] == "nolibc" else list(job.get("allow_undefined", []))


def trace_flags(symbols: list[str]) -> list[str]:
    """``ld -y`` for each bound symbol: ld reports every input object (project object or
    loaded archive member) that defines it, global or weak. Diagnostics only; the flags do
    not change the output and are not recorded."""
    return [f"-Wl,-y,{sym}" for sym in symbols]


def overridden_definitions(link_output: str, symbols: list[str]) -> list[tuple[str, str]]:
    """``(symbol, object)`` for each ``ld -y`` "definition of" line naming a bound symbol.

    GNU ld lets ``--defsym=<sym>=0`` silently override a real definition, so calls that
    would reach that definition jump to address 0 instead; such an image must not be built.
    """
    wanted = set(symbols)
    found = []
    for line in link_output.splitlines():
        head, sep, sym = line.rstrip().rpartition(": definition of ")
        if sep and sym in wanted:
            found.append((sym, head.rsplit(": ", 1)[-1]))
    return found


RECORD_KEYS = ("image", "project", "program", "group", "tier", "related", "program_related", "isa", "opt", "lane",
               "profile", "compiler")


def source_entries(job: dict) -> list[dict]:
    """``{object, path, sha256, role}`` for every source compiled into the image.

    ``object`` is the object file name the link sees, which is also the label
    ``harness.corpus.elf`` writes into ``regions[].object`` for that file's code.
    """
    root = Path(job["root"])
    return [{"object": object_name(rel), "path": rel, "sha256": sha256_file(root / rel), "role": role}
            for rel, role in zip(job["sources"], job["roles"])]


def project_functions(elf: Path, mapfile: Path, project_objects: set[str]) -> list[str]:
    """Global or weak function symbols defined inside input sections of project objects."""
    spans = [(s.address, s.address + s.size)
             for s in parse_linker_map(mapfile.read_text(encoding="utf-8", errors="replace"))
             if object_label(s.object) in project_objects]
    names = set()
    with elf.open("rb") as stream:
        for sec in ELFFile(stream).iter_sections():
            if not isinstance(sec, SymbolTableSection) or sec.name != ".symtab":
                continue
            for sym in sec.iter_symbols():
                info = sym["st_info"]
                if (info["type"] != "STT_FUNC" or info["bind"] not in ("STB_GLOBAL", "STB_WEAK")
                        or sym["st_shndx"] in ("SHN_UNDEF", "SHN_ABS")):
                    continue
                if any(a <= sym["st_value"] < b for a, b in spans):
                    names.add(sym.name)
    return sorted(names)


def build_image(job: dict) -> dict:
    """Compile, link and ingest one (program, lane, isa, opt, profile) image; returns its record.

    Compiles with the profile's compiler (``job["cc"]``); always links with the GNU
    toolchain driver ``<prefix>gcc`` and cross-checks with ``<prefix>objdump``.
    """
    name = job["image"]
    record = {k: job[k] for k in RECORD_KEYS}
    record.update(status="failed", reason=None)
    out = Path(job["out"])
    for suffix in (".bin", ".ranges.json"):
        (out / f"{name}{suffix}").unlink(missing_ok=True)
    objdir = Path(job["objdir"])
    if objdir.exists():
        shutil.rmtree(objdir)
    objdir.mkdir(parents=True)
    root = Path(job["root"])
    cc, gcc, objdump = job["cc"], job["prefix"] + "gcc", job["prefix"] + "objdump"
    cflags = compile_flags(job)
    cc_flags = expand_flags(cflags, job["prefix"])
    lflags = link_flags(job)
    record["compile_flags"] = cflags
    record["link_flags"] = lflags + ["-Wl,-Map=<image>.map"]
    record["sources"] = source_entries(job)
    try:
        with (objdir / "build.log").open("w") as log:
            objects = []
            for rel in job["sources"]:
                obj = object_name(rel)
                run([cc, *cc_flags, "-c", rel, "-o", str(objdir / obj)], root, log)
                objects.append(obj)
            elf, mapfile = objdir / f"{name}.elf", objdir / f"{name}.map"
            bound = bound_symbols(job)
            link_output = run([gcc, *ISAS[job["isa"]], f"-{job['opt']}", *trace_flags(bound), *objects,
                               *lflags, f"-Wl,-Map={mapfile.name}", "-o", elf.name], objdir, log)
            overridden = overridden_definitions(link_output or "", bound)
            if overridden:
                raise BuildError("allow_undefined symbol defined by a linked object, so --defsym=0 "
                                 "would override the real definition: "
                                 + ", ".join(f"{sym} in {obj}" for sym, obj in overridden))
        project_objects = set(objects)
        result = ingest_elf(elf, mapfile, lambda o: o in project_objects,
                            max_carve_fraction=MAX_CARVE_FRACTION)
    except BuildError as exc:
        record["reason"] = str(exc)
        return record
    except ValueError as exc:
        record.update(status="rejected", reason=str(exc))
        return record

    # Cross-check against the toolchain disassembler.
    code_map_ranges = result.code_ranges
    from harness.scrambler.image import CodeMap
    analysis = analyze_image(result.data, CodeMap(code_ranges=tuple(code_map_ranges),
                                                  base_address=result.base_address), level=0)
    dump = subprocess.run([objdump, "-d", str(elf)], capture_output=True, text=True, check=True).stdout
    ours = [inst.offset for inst in analysis.instructions]
    theirs = objdump_instruction_offsets(dump, result.base_address, code_map_ranges)
    if ours != theirs:
        first = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
        record.update(status="rejected", reason=f"objdump cross-check failed: {len(ours)} vs {len(theirs)} "
                                                f"instructions, first difference at index {first}")
        return record

    corpus = {
        "group": job["group"], "project": job["project"], "program": job["program"],
        "tier": job["tier"], "lane": job["lane"], "related": job["related"],
        "program_related": job["program_related"],
        "isa": job["isa"], "opt": job["opt"], "profile": job["profile"], "compiler": job["compiler"],
        "randomize_ok": False, "sources": record["sources"],
        "provenance": {"tag": job["tag"], "flags": cflags + record["link_flags"],
                       "compiler": job["compiler_version"], "toolchain": job["toolchain"]},
    }
    meta = sidecar(result, corpus)
    if job["lane"] == "nolibc":
        try:
            meta = randomized_sidecar(elf, result, meta)
        except ValueError as exc:
            record.update(status="rejected", reason=f"exporter: {exc}")
            return record
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.bin").write_bytes(result.data)
    (out / f"{name}.ranges.json").write_text(json.dumps(meta, indent=1) + "\n")
    # The scrambler must accept exactly what was written.
    written = load_code_map(out / f"{name}.ranges.json")
    if len(analyze_image(result.data, written, level=0).instructions) != len(ours):
        raise RuntimeError(f"{name}: written sidecar disagrees with ingest")
    record.update(
        status="ok", reason=None,
        image_bytes=len(result.data), base_address=result.base_address,
        code_bytes=result.code_bytes, candidate_bytes=result.candidate_bytes,
        project_code_bytes=result.origin_bytes(PROJECT),
        toolchain_code_bytes=result.origin_bytes(TOOLCHAIN),
        instructions=len(ours), objdump_instructions=len(theirs),
        carves=[{"start": c.start, "end": c.end, "object": c.object, "origin": c.origin,
                 "symbol": c.symbol, "reason": c.reason} for c in result.carves],
        randomize_ok=meta["corpus"]["randomize_ok"],
        bin_sha256=hashlib.sha256(result.data).hexdigest(),
        project_functions=project_functions(elf, mapfile, project_objects),
    )
    return record


def randomized_sidecar(elf: Path, result, meta: dict) -> dict:
    """Run the scrambler's reference exporter on ``elf``; return its sidecar plus our key."""
    proc = subprocess.run([sys.executable, str(EXPORTER), str(elf)], capture_output=True, text=True)
    if proc.returncode:
        raise ValueError(proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "exporter failed")
    exported = json.loads(elf.with_suffix(".ranges.json").read_text())
    if elf.with_suffix(".bin").read_bytes() != result.data:
        raise ValueError("exporter image differs from ingest image")
    ranges = [tuple(r) for r in exported["code_ranges"]]
    if ranges != [tuple(r) for r in result.code_ranges] or result.carves:
        raise ValueError("exporter code ranges (whole executable sections) differ from validated ranges")
    exported.pop("provenance", None)  # carries the ELF file name only; ours is under corpus
    meta = dict(meta)
    corpus = dict(meta["corpus"], randomize_ok=True)
    exported["corpus"] = corpus
    return exported


# --------------------------------------------------------------------------- jobs

def plan_jobs(projects, selected, isas, opts, profiles, args, toolchain) -> list[dict]:
    """One job per program x lane x ISA x opt x profile.

    ``opts`` (None = no filter) filters each profile's own ``opts``; ``profiles`` are
    resolved profiles (``resolve_profiles``) carrying ``version``, the compiler's
    version string. ``toolchain`` is the link toolchain's version string.
    """
    jobs = []
    for p in projects:
        if selected and p["name"] not in selected:
            continue
        archive = fetch(p, args.work)
        root = extract(p, archive, args.work)
        common = expand(root, p.get("common_sources", []))
        nolibc = expand(root, p["nolibc"]["sources"]) if "nolibc" in p else None
        for prog in p["program"]:
            own = [s for s in program_sources(root, prog) if s not in common]
            sources = common + own
            roles = ["common"] * len(common) + ["program"] * len(own)
            lanes = [("ordinary", sources, roles)]
            if nolibc is not None:
                extra = [s for s in nolibc if s not in sources]
                lanes.append(("nolibc", sources + extra, roles + ["nolibc"] * len(extra)))
            for _, srcs, _ in lanes:
                objects = [object_name(s) for s in srcs]
                if len(set(objects)) != len(objects):
                    raise SystemExit(f"{p['name']}/{prog['name']}: two sources map to one object name")
            stem = prog["name"] if prog["name"] == p["name"] else f"{p['name']}-{prog['name']}"
            for prof in profiles:
                for lane, srcs, roles_ in lanes:
                    for isa in isas:
                        for opt in prof["opts"]:
                            if opts is not None and opt not in opts:
                                continue
                            image = image_name(stem, lane, isa, opt, prof["name"])
                            objdir = f"{lane}-{isa}-{opt}" + (
                                "" if prof["name"] == PLAIN_PROFILE else f"-{prof['name']}")
                            jobs.append(dict(
                                image=image, project=p["name"], program=prog["name"],
                                group=f"{p['name']}/{prog['name']}", isa=isa, opt=opt, lane=lane,
                                profile=prof["name"], compiler=prof["compiler"], cc=prof["cc"],
                                cflags=prof["cflags"], nolibc_cflags=prof["nolibc_cflags"],
                                compiler_version=prof["version"],
                                tier=p["tier"], related=related_tags(p, prog),
                                program_related=sorted(set(prog.get("related", []))),
                                sources=srcs, roles=roles_, root=str(root), cstd=p.get("cstd", "gnu17"),
                                defines=p.get("defines", []) + prog.get("defines", []),
                                include_dirs=p.get("include_dirs", []) + prog.get("include_dirs", []),
                                libs=p.get("libs", []), link=p["link"],
                                allow_undefined=p.get("allow_undefined", []), tag=p["tag"],
                                objdir=str(args.work / "build" / p["name"] / prog["name"] / objdir),
                                out=str(args.out), prefix=args.toolchain_prefix, toolchain=toolchain,
                                weight=sum((root / s).stat().st_size for s in srcs)))
    jobs.sort(key=lambda j: -j["weight"])  # big compiles first
    return jobs


def toolchain_version(driver: str) -> str:
    """First line of ``<driver> --version`` (a compiler or the link driver)."""
    out = subprocess.run([driver, "--version"], capture_output=True, text=True, check=True).stdout
    return out.splitlines()[0].strip()


# --------------------------------------------------------------------------- render

def human(n: int) -> str:
    return f"{n:,}"


def code_list(items) -> str:
    return ", ".join(f"`{x}`" for x in items)


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def load_records(results_dir: Path) -> dict[str, dict]:
    records = {}
    for f in sorted(results_dir.glob("*.json")):
        r = json.loads(f.read_text())
        records[r["image"]] = r
    return records


def render_sha256_list(records: dict[str, dict]) -> str:
    """``sha256sum -c`` input for every ok image's ``.bin``, sorted by file name."""
    return "".join(f"{r['bin_sha256']}  {r['image']}.bin\n"
                   for _, r in sorted(records.items()) if r["status"] == "ok")


def carve_reason(reason: str) -> str:
    """Drop the per-image ``offset 0x...:`` prefix so equal causes group together."""
    head, sep, rest = reason.partition(": ")
    return rest if sep and head.startswith("offset 0x") else reason


def shared_functions(projects: list[dict], records: dict[str, dict]) -> dict[str, list[str]]:
    """Function names defined with project origin (global or weak) in more than one project."""
    by_name: dict[str, set[str]] = {}
    for r in records.values():
        if r["status"] == "ok":
            for fn in r.get("project_functions", []):
                by_name.setdefault(fn, set()).add(r["project"])
    order = {p["name"]: i for i, p in enumerate(projects)}
    return {fn: sorted(ps, key=lambda n: (order.get(n, len(order)), n))
            for fn, ps in sorted(by_name.items()) if len(ps) > 1}


def record_profile(r: dict) -> str:
    """Build records from before profiles existed are ``gcc-base``."""
    return r.get("profile", PLAIN_PROFILE)


def record_compiler_version(r: dict) -> str:
    if r.get("compiler_version"):
        return r["compiler_version"]
    return r.get("toolchain", "") if r.get("compiler", "gcc") == "gcc" else ""


SHARED_PAIRS_MAX = 10  # project pairs listed under shared function names
SHARED_EXAMPLES = 3
BOUND_EXAMPLES = 3


def first_sentence(text: str) -> str:
    """Text up to the first ". " outside parentheses (the whole text if there is none)."""
    depth = 0
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(depth - 1, 0)
        elif ch == "." and depth == 0 and text[i + 1:i + 2] in (" ", "\n"):
            return text[:i + 1]
    return text.strip()


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def megabytes(n: int) -> str:
    return f"{n / 1e6:.2f}"


def short_version(compiler: str, versions: list[str]) -> str:
    """``GCC 15.2.0`` / ``Clang 19.1.1`` from ``--version`` first lines."""
    name = "GCC" if compiler == "gcc" else "Clang" if compiler == "clang" else compiler
    nums = set()
    for v in versions:  # first dotted version, else the last bare number
        m = re.search(r"\d+(?:\.\d+)+", v)
        nums.update([m.group(0)] if m else re.findall(r"\b\d+\b", v)[-1:])
    nums = sorted(nums)
    return " ".join([name, ", ".join(nums)]).strip()


def rejection_reason(reason: str) -> str:
    """Drop per-image addresses (``at 0x...``) so equal causes group together."""
    return cell(re.sub(r" at 0x[0-9a-fA-F]+", "", reason))[:200]


def profile_extra_flags(prof: dict, earlier: list[dict]) -> str:
    """The flags a profile adds to the earlier profile it extends, else empty."""
    bases = [b for b in earlier if b["compiler"] == prof["compiler"]
             and b["nolibc_cflags"] == prof["nolibc_cflags"]
             and len(b["cflags"]) < len(prof["cflags"]) and prof["cflags"][:len(b["cflags"])] == b["cflags"]]
    if not bases:
        return ""
    base = max(bases, key=lambda b: len(b["cflags"]))
    return cell(f"`{' '.join(prof['cflags'][len(base['cflags']):])}`")


def render_markdown(projects: list[dict], records: dict[str, dict], sha256_name: str,
                    profiles: list[dict] | None = None) -> str:
    """SOURCES.md text; ``profiles`` defaults to the repo's ``corpus/profiles.toml``."""
    if profiles is None:
        profiles = load_profiles(REPO / "corpus" / "profiles.toml")["profiles"]
    projects = sorted(projects, key=lambda p: TIERS.index(p["tier"]))  # stable: manifest order within a tier
    recs = [records[k] for k in sorted(records)]
    ok_all = [r for r in recs if r["status"] == "ok"]
    by_project: dict[str, list[dict]] = {}
    for r in recs:
        by_project.setdefault(r["project"], []).append(r)
    toolchains = sorted({r.get("toolchain", "") for r in ok_all} - {""})
    built_isas = {r["isa"] for r in recs}
    isas = [i for i in ISAS if i in built_isas] + sorted(built_isas - set(ISAS)) or list(ISAS)
    profile_names = [p["name"] for p in profiles]
    profile_names += sorted({record_profile(r) for r in recs} - set(profile_names))
    known = {p["name"]: p for p in profiles}

    def counts(rs: list[dict]) -> tuple[int, int, int]:
        ok = [r for r in rs if r["status"] == "ok"]
        return len(ok), len(rs) - len(ok), sum(r["project_code_bytes"] for r in ok)

    n_ok, n_bad, n_code = counts(recs)
    tier_counts = {t: sum(1 for p in projects if p["tier"] == t) for t in TIERS}
    lines = [
        "# Corpus sources",
        "",
        "<!-- Generated by scripts/build_corpus.py from corpus/sources.toml and build results."
        " Do not edit by hand. -->",
        "",
        "Flat RV32 firmware images compiled from "
        f"{plural(len(projects), 'pinned upstream C release')} dated before "
        f"{CUTOFF[:7]}: {tier_counts['pretraining']} `pretraining` (benchmark and test suites) and "
        f"{tier_counts['purposeful']} `purposeful` (real software). Each archive is checked against "
        "its sha256; no upstream build system is run and no code written for this corpus is linked in. "
        "Every image is linked by the GNU toolchain"
        + (f" ({', '.join(toolchains)})" if toolchains else "")
        + "; its startup code, C library and libgcc are tagged `toolchain-lib` and not counted as project code.",
        "",
        f"Images are named `<project>-<program>[-nolibc]-<isa>-<opt>[-<profile>]` for ISAs {code_list(isas)}: "
        f"no profile suffix for `{PLAIN_PROFILE}`, and just `<project>` when the program has the project's name. "
        "Each compile passes `-march=<isa> -mabi=ilp32`, the profile's flags, `-O<n> -std=<cstd>` and the "
        f"project's defines and include directories; each link passes `{' '.join(LDFLAGS)}` "
        "(plus `-nostartfiles` for library projects) and the project's libraries.",
        "",
        f"Images are not committed. `corpus/{sha256_name}` lists the sha256 of every built `.bin`; check a "
        f"rebuild with `cd corpus/images && sha256sum -c ../{sha256_name}`.",
        "",
        "Per-program sources, defines, include directories, full project notes (`notes`, including per-directory "
        "licence terms) and the evidence for each release date are in `corpus/sources.toml`.",
        "",
        "## Build profiles",
        "",
        "| Profile | Compiler | Description | Adds to base | Opt levels | Images ok | Rejected | Code MB |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    versions_seen: dict[str, set[str]] = {}
    base_lines = []
    for i, name in enumerate(profile_names):
        rs = [r for r in recs if record_profile(r) == name]
        ok, bad, code = counts(rs)
        prof = known.get(name)
        compiler = prof["compiler"] if prof else rs[0].get("compiler", "gcc")
        versions = sorted({record_compiler_version(r) for r in rs if r["status"] == "ok"} - {""})
        versions_seen.setdefault(compiler, set()).update(versions)
        if prof is not None:
            extends = profile_extra_flags(prof, profiles[:i])
            desc = cell(prof["description"])
            levels = prof["opts"]
            if not extends:
                text = f"`{name}` flags: `{' '.join(prof['cflags'])}`"
                if prof["nolibc_cflags"]:
                    text += f"; `-nolibc` images add `{' '.join(prof['nolibc_cflags'])}`"
                base_lines.append(text + ".")
        else:
            desc, extends = "not in `corpus/profiles.toml`", ""
            levels = sorted({r["opt"] for r in rs}, key=OPTS.index)
        lines.append(f"| `{name}` | {short_version(compiler, versions)} | {desc} | {extends} | "
                     f"{', '.join(levels)} | {human(ok)} | {human(bad)} | {megabytes(code)} |")
    full = [f"{short_version(c, sorted(v))} is `{x}`" for c, v in sorted(versions_seen.items()) for x in sorted(v)]
    lines += [""]
    if full:
        lines += ["Compiler versions: " + "; ".join(full) + f". `{TOOLCHAIN_ROOT}` is the GNU toolchain's "
                  "install directory.", ""]
    lines += base_lines

    # Projects
    lines += ["", "## Projects", "",
              "Code MB is project code (not toolchain code) summed over every ok image. `related` tags name "
              "upstream code a project or one of its programs contains or derives from.", "",
              "| Project | Tier | What it is | Build | Programs | Images ok | Rejected | Code MB | Related |",
              "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for tier in TIERS:
        tier_projects = [p for p in projects if p["tier"] == tier]
        if not tier_projects:
            continue
        tier_recs = []
        for p in tier_projects:
            rs = by_project.get(p["name"], [])
            tier_recs += rs
            ok, bad, code = counts(rs)
            related = sorted(set(p.get("related", [])).union(*(prog.get("related", []) for prog in p["program"])))
            build = "lib" if p["link"] == "library" else p["link"]
            lines.append(f"| {p['name']} | {tier} | {cell(p.get('summary', ''))} | {build} | "
                         f"{len(p['program'])} | "
                         f"{human(ok)} | {human(bad)} | {megabytes(code)} | {code_list(related)} |")
        ok, bad, code = counts(tier_recs)
        lines.append(f"| {tier} total | {tier} |  |  | {sum(len(p['program']) for p in tier_projects)} | "
                     f"{human(ok)} | {human(bad)} | {megabytes(code)} |  |")
    lines.append(f"| total |  |  |  | {sum(len(p['program']) for p in projects)} | {human(n_ok)} | "
                 f"{human(n_bad)} | {megabytes(n_code)} |  |")
    n_random = sum(1 for r in ok_all if r.get("randomize_ok"))
    lines += ["", f"Totals: {human(n_ok)} images ok ({human(n_random)} in the randomized lane), "
              f"{n_bad} rejected or failed, "
              f"{human(n_code)} project code bytes."]

    # Provenance
    lines += ["", "## Provenance", "",
              "| Project | Release | Licence (file) | Archive | sha256 |",
              "| --- | --- | --- | --- | --- |"]
    for p in projects:
        lic = cell(p["license"]) + (f" (`{p['license_file']}`)" if p.get("license_file") else "")
        lines.append(f"| [{p['name']}]({p['upstream']}) | `{p['tag']}` ({p['tag_date']}) | {lic} | "
                     f"<{p['url']}> | `{p['sha256']}` |")
    terms = [f"- {p['name']}: {cell(p['license_note'])}" for p in projects if p.get("license_note")]
    if terms:
        lines += ["", "Terms that differ from the project licence:", ""] + terms

    # Build notes
    rows = []
    has_nolibc = False
    for p in projects:
        rs = by_project.get(p["name"], [])
        cstd = p.get("cstd", "gnu17")
        nolibc = ""
        if "nolibc" in p:
            has_nolibc = True
            nl = [r for r in rs if r["lane"] == "nolibc"]
            nolibc = f"{human(sum(1 for r in nl if r['status'] == 'ok'))} of {human(len(nl))}"
        bound = p.get("allow_undefined", [])
        names = ""
        if bound:
            more = ", ..." if len(bound) > BOUND_EXAMPLES else ""
            names = f"{len(bound)}: " + code_list(bound[:BOUND_EXAMPLES]) + more
        if cstd != "gnu17" or nolibc or names:
            rows.append(f"| {p['name']} | {'' if cstd == 'gnu17' else f'`{cstd}`'} | {nolibc} | {names} |")
    lines += ["", "## Build notes", "",
              "Projects that differ from the defaults (`-std=gnu17`, no `-nolibc` lane, nothing bound to 0). "
              "A symbol bound to 0 has no upstream definition in what is compiled; the link binds it to "
              "address 0 with `--defsym` so the project links."]
    if rows:
        lines += ["", "| Project | C std | `-nolibc` images ok | Symbols bound to 0 |",
                  "| --- | --- | ---: | --- |"]
        lines += rows
    else:
        lines += ["", "None."]
    if has_nolibc:
        lines += ["", "`-nolibc` images (randomized lane) add the project's upstream dummy runtime files and link "
                  f"`{' '.join(NOLIBC_LDFLAGS)}` instead of the C library; those runtime functions are no-op "
                  "stubs, so the images are not functional programs."]

    # Excluded and rejected
    carves: dict[tuple, dict] = {}
    for r in ok_all:
        for c in r["carves"]:
            key = (c["symbol"] or "?", c["object"], c["origin"], carve_reason(c["reason"] or ""))
            entry = carves.setdefault(key, {"images": 0, "projects": set(), "sizes": {}})
            entry["images"] += 1
            entry["projects"].add(r["project"])
            entry["sizes"].setdefault(r["isa"], set()).add(c["end"] - c["start"])
    order = {p["name"]: i for i, p in enumerate(projects)}

    def by_order(names) -> list[str]:
        return sorted(names, key=lambda n: (order.get(n, len(order)), n))

    lines += ["", "## Excluded and rejected", "",
              "A function containing an instruction outside RV32IMC is excluded from the image's code ranges; "
              f"an image whose exclusions exceed {MAX_CARVE_FRACTION:.0%} of its code is rejected.", ""]
    if carves:
        for (sym, obj, origin, reason), e in sorted(carves.items()):
            sizes = ", ".join(f"{'/'.join(str(s) for s in sorted(v))} B on {isa}"
                              for isa, v in sorted(e["sizes"].items()))
            images = human(e["images"]) + (" image" if e["images"] == 1 else " images")
            lines.append(f"- Excluded `{sym}` in `{obj}` ({origin}; {sizes}) in {images} of "
                         f"{plural(len(e['projects']), 'project')}: {reason}.")
    else:
        lines.append("- Nothing is excluded from the code ranges of any image.")
    bad_groups: dict[tuple, dict] = {}
    for r in recs:
        if r["status"] != "ok":
            key = (order.get(r["project"], len(order)), r["project"], r["status"],
                   rejection_reason(r.get("reason") or "no reason recorded"))
            g = bad_groups.setdefault(key, {"images": 0, "programs": set(), "lanes": set()})
            g["images"] += 1
            g["programs"].add(r["program"])
            g["lanes"].add(r["lane"])
    groups = sorted(bad_groups.items())
    why = {}  # group index -> the manifest's explanation, on the group whose reason it quotes
    for name in dict.fromkeys(k[1] for k, _ in groups):
        p = next((q for q in projects if q["name"] == name), {})
        text = first_sentence(p.get("nolibc", {}).get("notes", ""))
        if text:
            idx = [i for i, (k, _) in enumerate(groups) if k[1] == name]
            quoted = [i for i in idx if groups[i][0][3].rpartition(": ")[2] in text]
            why[(quoted or idx)[-1]] = text
    for i, ((_, project, status, reason), g) in enumerate(groups):
        lane = " `-nolibc`" if g["lanes"] == {"nolibc"} else ""
        line = (f"- {project}: {human(g['images'])}{lane} image{'s' if g['images'] > 1 else ''} {status} "
                f"({reason}); programs {code_list(sorted(g['programs']))}.")
        lines.append(line + (f" Why: {cell(why[i])}" if i in why else ""))
    if not bad_groups:
        lines.append("- No image is rejected or failed.")

    # Shared function names
    shared = shared_functions(projects, records)
    many = {fn: ps for fn, ps in shared.items() if len(ps) > 2}
    pairs: dict[tuple, list[str]] = {}
    for fn, ps in shared.items():
        if len(ps) == 2:
            pairs.setdefault(tuple(ps), []).append(fn)
    lines += ["", "## Shared function names", "",
              "Global or weak function names defined in project code of more than one project: a lead for "
              "`related` tags, not proof of shared code."]
    if not shared:
        lines += ["", "None."]
    else:
        ranked = sorted(pairs.items(),
                        key=lambda kv: (-len(kv[1]), order.get(kv[0][0], 0), order.get(kv[0][1], 0)))
        if ranked:
            lines += ["", "| Projects | Names | Examples |", "| --- | ---: | --- |"]
            for (a, b), fns in ranked[:SHARED_PAIRS_MAX]:
                lines.append(f"| {a}, {b} | {len(fns)} | {code_list(fns[:SHARED_EXAMPLES])} |")
            rest = ranked[SHARED_PAIRS_MAX:]
            if rest:
                lines += ["", f"And {len(rest)} more pairs sharing {sum(len(f) for _, f in rest)} names."]
        if many:
            ranked_many = sorted(many.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            lines += ["", "In three or more projects: "
                      + ", ".join(f"`{fn}` ({', '.join(by_order(ps))})" for fn, ps in ranked_many) + "."]
    return "\n".join(lines).rstrip() + "\n"


def render(projects: list[dict], results_dir: Path, path: Path, sha256_path: Path | None = None,
           profiles: list[dict] | None = None) -> None:
    """Write SOURCES.md and, next to it, the ``sha256sum -c`` list of image hashes."""
    records = load_records(results_dir)
    sha256_path = sha256_path or path.with_name("images.sha256")
    sha256_path.write_text(render_sha256_list(records))
    path.write_text(render_markdown(projects, records, sha256_path.name, profiles))


# --------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=REPO / "corpus/sources.toml")
    ap.add_argument("--out", type=Path, default=REPO / "corpus/images")
    ap.add_argument("--work", type=Path, default=REPO / "corpus/_work")
    ap.add_argument("--sources-md", type=Path, default=REPO / "corpus/SOURCES.md",
                    help="provenance markdown; images.sha256 is written beside it")
    ap.add_argument("--profiles-file", type=Path, default=REPO / "corpus/profiles.toml")
    ap.add_argument("--toolchain-prefix", default=None,
                    help="GNU toolchain prefix for linking, objdump and gcc profiles "
                         "(default: [toolchain] prefix in the profiles file)")
    ap.add_argument("--projects", default="", help="comma-separated project names (default: all)")
    ap.add_argument("--profiles", default="", help="comma-separated profile names (default: all)")
    ap.add_argument("--isa", default="rv32imc,rv32i")
    ap.add_argument("--opt", default="", help="comma-separated levels, filtering each profile's opts "
                                              "(default: all of them)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--render-only", action="store_true", help="only re-render SOURCES.md and images.sha256 from build records")
    args = ap.parse_args(argv)
    args.out, args.work = args.out.resolve(), args.work.resolve()

    projects = load_manifest(args.manifest)
    loaded = load_profiles(args.profiles_file)
    results_dir = args.work / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.render_only:
        render(projects, results_dir, args.sources_md, profiles=loaded["profiles"])
        print(f"rendered {args.sources_md}")
        return 0

    selected = {s for s in args.projects.split(",") if s}
    unknown = selected - {p["name"] for p in projects}
    if unknown:
        raise SystemExit(f"unknown projects: {', '.join(sorted(unknown))}")
    args.toolchain_prefix, profiles = resolve_profiles(loaded, args.toolchain_prefix)
    profiles = select_profiles(profiles, args.profiles)
    isas = [s for s in args.isa.split(",") if s]
    opts = {s for s in args.opt.split(",") if s} or None
    if set(isas) - set(ISAS) or (opts or set()) - set(OPTS):
        raise SystemExit("unsupported --isa/--opt value")
    toolchain = toolchain_version(args.toolchain_prefix + "gcc")
    for prof in profiles:
        prof["version"] = toolchain_version(prof["cc"])
        print(f"[profile] {prof['name']}: {prof['version']}", flush=True)
    jobs = plan_jobs(projects, selected, isas, opts, profiles, args, toolchain)
    if not jobs:
        raise SystemExit("no images selected")
    print(f"[build] {len(jobs)} images, {args.jobs} jobs", flush=True)
    counts = {"ok": 0, "rejected": 0, "failed": 0}
    with futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(build_image, job): job for job in jobs}
        for fut in futures.as_completed(pending):
            job = pending[fut]
            try:
                record = fut.result()
            except Exception as exc:  # internal error: record, keep going
                record = {k: job[k] for k in RECORD_KEYS}
                record.update(status="failed", reason=f"internal error: {exc!r}")
            record["toolchain"] = toolchain
            record["compiler_version"] = job["compiler_version"]
            (results_dir / f"{record['image']}.json").write_text(json.dumps(record, indent=1) + "\n")
            counts[record["status"]] += 1
            extra = (f"{record['code_bytes']} code B, {record['project_code_bytes']} project B"
                     if record["status"] == "ok" else record["reason"])
            print(f"[{record['status']}] {record['image']}: {extra}", flush=True)
    render(projects, results_dir, args.sources_md, profiles=loaded["profiles"])
    print(f"[done] ok={counts['ok']} rejected={counts['rejected']} failed={counts['failed']}; "
          f"rendered {args.sources_md}")
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
