"""Building one image: compile, link (with allow_undefined tracing), ingest, cross-check, sidecar."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection

from datagen.corpus.elf import (
    PROJECT, TOOLCHAIN, ingest_elf, object_label, objdump_instruction_offsets, parse_linker_map, sidecar,
)
from datagen.scrambler import analyze_image, load_code_map

from .common import EXPORTER, ISAS, LDFLAGS, MAX_CARVE_FRACTION, NOLIBC_LDFLAGS
from .fetch import sha256_file
from .profiles import TOOLCHAIN_ROOT, toolchain_root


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
    ``datagen.corpus.elf`` writes into ``regions[].object`` for that file's code.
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
    from datagen.scrambler.image import CodeMap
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
