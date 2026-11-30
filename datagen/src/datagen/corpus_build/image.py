"""Fetch and extract pinned archives; compile, link, ingest and cross-check one image."""
from __future__ import annotations

import glob
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection

from datagen.corpus.elf import (
    PROJECT, TOOLCHAIN, ingest_elf, object_label, objdump_instruction_offsets, parse_linker_map, sidecar,
)
from datagen.scrambler import analyze_image, load_code_map

REPO = Path(__file__).resolve().parents[3]  # datagen/
ROOT = REPO.parent
EXPORTER = REPO / "scripts/export_sidecar.py"
ISAS = {"rv32imc": ["-march=rv32imc", "-mabi=ilp32"], "rv32i": ["-march=rv32i", "-mabi=ilp32"]}
OPTS = ("O0", "O1", "O2", "O3", "Os", "Oz")
LDFLAGS = ["--specs=nosys.specs", "-Wl,--no-relax,--emit-relocs"]
NOLIBC_LDFLAGS = ["-nostdlib", "-Wl,--no-relax,--emit-relocs"]
MAX_CARVE_FRACTION = 0.02
CUTOFF = "2022-06-01"
TIERS = ("pretraining", "purposeful")
PLAIN_PROFILE = "gcc-base"  # images without a profile suffix
TOOLCHAIN_ROOT = "<toolchain>"  # cflags placeholder for the GNU toolchain root
RECORD_KEYS = ("image", "project", "program", "group", "tier", "related", "program_related", "isa", "opt",
               "lane", "profile", "compiler")


class InputError(Exception):
    """Bad manifest, profiles, selection or archive (exit 2)."""


class BuildError(Exception):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(p: dict, work: Path) -> Path:
    """The project's archive under <work>/downloads, downloaded if missing and sha256-checked."""
    dest = work / "downloads" / p["name"] / p["archive"]
    if dest.exists():
        if sha256_file(dest) == p["sha256"]:
            return dest
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"[fetch] {p['name']}: {p['url']}", flush=True)
    req = urllib.request.Request(p["url"], headers={"User-Agent": "corpus-build/1"})
    with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
        shutil.copyfileobj(resp, out)
    digest = sha256_file(part)
    if digest != p["sha256"]:
        part.unlink()
        raise InputError(f"sha256 mismatch for {p['name']}: got {digest}, manifest {p['sha256']}")
    part.rename(dest)
    return dest


def extract(p: dict, archive: Path, work: Path) -> Path:
    """Extract (untrusted: no symlinks or escapes) into <work>/src/<name>/; returns the project root."""
    dest, stamp = work / "src" / p["name"], work / "src" / f"{p['name']}.extracted"
    root = dest / p["root"]
    if stamp.exists() and stamp.read_text().strip() == p["sha256"] and root.is_dir():
        return root
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            base = dest.resolve()
            for info in zf.infolist():
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise InputError(f"{archive.name}: symlink member {info.filename} refused")
                target = (dest / info.filename).resolve()
                if target != base and base not in target.parents:
                    raise InputError(f"{archive.name}: member escapes extraction dir: {info.filename}")
                zf.extract(info, dest)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(dest, filter="data")
    if not root.is_dir():
        raise InputError(f"{p['name']}: archive has no top directory {p['root']!r}")
    stamp.write_text(p["sha256"] + "\n")
    return root


def expand(root: Path, patterns: list[str]) -> list[str]:
    """Root-relative regular files matching the globs, sorted per glob, deduplicated."""
    out: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern, root_dir=root))
        if not matches:
            raise InputError(f"source glob matched nothing: {pattern}")
        for rel in matches:
            resolved = (root / rel).resolve()
            if root.resolve() not in resolved.parents or not resolved.is_file():
                raise InputError(f"source {rel} is not a regular file inside the project")
            if rel not in out:
                out.append(rel)
    return out


def program_sources(root: Path, prog: dict) -> list[str]:
    """A program's sources minus its excludes (each must remove something)."""
    sources = expand(root, prog["sources"])
    for pattern in prog.get("exclude", []):
        removed = set(glob.glob(pattern, root_dir=root)) & set(sources)
        if not removed:
            raise InputError(f"program {prog['name']}: exclude glob matched none of its sources: {pattern}")
        sources = [s for s in sources if s not in removed]
    if not sources:
        raise InputError(f"program {prog['name']}: exclude removed every source")
    return sources


def object_name(rel: str) -> str:
    return rel.replace("/", "__").rsplit(".", 1)[0] + ".o"


def run(cmd: list[str], cwd: Path, log) -> str:
    log.write("$ " + " ".join(cmd) + "\n")
    log.flush()
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.write(proc.stdout)
    if proc.returncode:
        tail = "\n".join(proc.stdout.strip().splitlines()[-6:])
        raise BuildError(f"{Path(cmd[0]).name} exited {proc.returncode}: {tail}")
    return proc.stdout


def compile_flags(job: dict) -> list[str]:
    """Compile flags as recorded (<toolchain> unexpanded)."""
    flags = [*ISAS[job["isa"]], *job["cflags"], *(job["nolibc_cflags"] if job["lane"] == "nolibc" else [])]
    return (flags + [f"-{job['opt']}", f"-std={job['cstd']}"] + [f"-D{d}" for d in job["defines"]]
            + [f"-I{d}" for d in job["include_dirs"]])


def link_flags(job: dict) -> list[str]:
    if job["lane"] == "nolibc":
        return list(NOLIBC_LDFLAGS)
    return ((["-nostartfiles"] if job["link"] == "library" else []) + LDFLAGS
            + [f"-Wl,--defsym={s}=0" for s in job["allow_undefined"]] + [f"-l{lib}" for lib in job["libs"]])


def project_functions(elf: Path, mapfile: Path, project_objects: set[str]) -> list[str]:
    """Global or weak function symbols defined inside input sections of project objects."""
    spans = [(s.address, s.address + s.size)
             for s in parse_linker_map(mapfile.read_text(encoding="utf-8", errors="replace"))
             if object_label(s.object) in project_objects]
    names = set()
    with elf.open("rb") as stream:
        for sec in ELFFile(stream).iter_sections():
            if isinstance(sec, SymbolTableSection) and sec.name == ".symtab":
                for sym in sec.iter_symbols():
                    info = sym["st_info"]
                    if (info["type"] == "STT_FUNC" and info["bind"] in ("STB_GLOBAL", "STB_WEAK")
                            and sym["st_shndx"] not in ("SHN_UNDEF", "SHN_ABS")
                            and any(a <= sym["st_value"] < b for a, b in spans)):
                        names.add(sym.name)
    return sorted(names)


def build_image(job: dict) -> dict:
    """Compile with job["cc"], link with <prefix>gcc, ingest, check against objdump; returns the record."""
    name, out, objdir = job["image"], Path(job["out"]), Path(job["objdir"])
    record = {k: job[k] for k in RECORD_KEYS}
    record.update(status="failed", reason=None)
    for suffix in (".bin", ".ranges.json"):
        (out / f"{name}{suffix}").unlink(missing_ok=True)
    if objdir.exists():
        shutil.rmtree(objdir)
    objdir.mkdir(parents=True)
    record["compile_flags"] = compile_flags(job)
    record["link_flags"] = link_flags(job) + ["-Wl,-Map=<image>.map"]
    root = Path(job["root"])
    record["sources"] = [{"object": object_name(rel), "path": rel, "sha256": sha256_file(root / rel), "role": role}
                         for rel, role in zip(job["sources"], job["roles"])]
    elf, mapfile = objdir / f"{name}.elf", objdir / f"{name}.map"
    try:
        objects = set(_compile_and_link(job, objdir, elf, mapfile))
        result = ingest_elf(elf, mapfile, lambda o: o in objects, max_carve_fraction=MAX_CARVE_FRACTION)
    except BuildError as exc:
        record["reason"] = str(exc)
        return record
    except ValueError as exc:
        record.update(status="rejected", reason=str(exc))
        return record
    ours = result.instruction_offsets
    dump = subprocess.run([job["prefix"] + "objdump", "-d", str(elf)], capture_output=True, text=True,
                          check=True).stdout
    theirs = objdump_instruction_offsets(dump, result.base_address, result.code_ranges)
    if ours != theirs:
        first = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
        record.update(status="rejected", reason=f"objdump cross-check failed: {len(ours)} vs {len(theirs)} "
                                                f"instructions, first difference at index {first}")
        return record
    corpus = {k: job[k] for k in ("group", "project", "program", "tier", "lane", "related", "program_related",
                                  "isa", "opt", "profile", "compiler")}
    corpus.update(randomize_ok=False, sources=record["sources"], provenance={
        "tag": job["tag"], "flags": record["compile_flags"] + record["link_flags"],
        "compiler": job["compiler_version"], "toolchain": job["toolchain"]})
    try:
        meta = sidecar(result, corpus)
        if job["lane"] == "nolibc":
            meta = randomized_sidecar(elf, result, meta)
    except ValueError as exc:
        record.update(status="rejected", reason=f"exporter: {exc}")
        return record
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.bin").write_bytes(result.data)
    (out / f"{name}.ranges.json").write_text(json.dumps(meta, indent=1) + "\n")
    written = load_code_map(out / f"{name}.ranges.json")  # the scrambler must accept what was written
    if len(analyze_image(result.data, written, level=0).instructions) != len(ours):
        raise RuntimeError(f"{name}: written sidecar disagrees with ingest")
    record.update(
        status="ok", reason=None, image_bytes=len(result.data), base_address=result.base_address,
        code_bytes=result.code_bytes, candidate_bytes=result.candidate_bytes,
        project_code_bytes=result.origin_bytes(PROJECT), toolchain_code_bytes=result.origin_bytes(TOOLCHAIN),
        instructions=len(ours), objdump_instructions=len(theirs),
        carves=[{"start": c.start, "end": c.end, "object": c.object, "origin": c.origin,
                 "symbol": c.symbol, "reason": c.reason} for c in result.carves],
        randomize_ok=meta["corpus"]["randomize_ok"], bin_sha256=hashlib.sha256(result.data).hexdigest(),
        project_functions=project_functions(elf, mapfile, objects))
    return record


def _compile_and_link(job: dict, objdir: Path, elf: Path, mapfile: Path) -> list[str]:
    """Compile every source and link; refuse a --defsym=0 that overrides a real definition."""
    tc_root = str(Path(job["prefix"]).parent.parent)
    cc_flags = [f.replace(TOOLCHAIN_ROOT, tc_root) for f in compile_flags(job)]
    objects = [object_name(rel) for rel in job["sources"]]
    with (objdir / "build.log").open("w") as log:
        for rel, obj in zip(job["sources"], objects):
            run([job["cc"], *cc_flags, "-c", rel, "-o", str(objdir / obj)], Path(job["root"]), log)
        bound = [] if job["lane"] == "nolibc" else job["allow_undefined"]
        link_output = run([job["prefix"] + "gcc", *ISAS[job["isa"]], f"-{job['opt']}",
                           *(f"-Wl,-y,{sym}" for sym in bound), *objects, *link_flags(job),
                           f"-Wl,-Map={mapfile.name}", "-o", elf.name], objdir, log)
    overridden = []  # ld -y "definition of <sym>" lines
    for line in link_output.splitlines():
        head, sep, sym = line.rstrip().rpartition(": definition of ")
        if sep and sym in bound:
            overridden.append(f"{sym} in {head.rsplit(': ', 1)[-1]}")
    if overridden:
        raise BuildError("allow_undefined symbol defined by a linked object, so --defsym=0 "
                         "would override the real definition: " + ", ".join(overridden))
    return objects


def randomized_sidecar(elf: Path, result, meta: dict) -> dict:
    """The reference exporter's sidecar for ``elf`` plus our ``corpus`` key (randomize_ok)."""
    proc = subprocess.run([sys.executable, str(EXPORTER), str(elf)], capture_output=True, text=True)
    if proc.returncode:
        raise ValueError(proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "exporter failed")
    exported = json.loads(elf.with_suffix(".ranges.json").read_text())
    if elf.with_suffix(".bin").read_bytes() != result.data:
        raise ValueError("exporter image differs from ingest image")
    if [tuple(r) for r in exported["code_ranges"]] != [tuple(r) for r in result.code_ranges] or result.carves:
        raise ValueError("exporter code ranges (whole executable sections) differ from validated ranges")
    exported.pop("provenance", None)  # only the ELF file name; ours is under corpus
    exported["corpus"] = dict(meta["corpus"], randomize_ok=True)
    return exported
