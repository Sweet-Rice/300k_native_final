#!/usr/bin/env python3
"""Corpus acquisition: fetch -> verify sha256 -> compile -> link -> ingest -> render SOURCES.md.

Builds flat RV32 firmware images plus scrambler sidecars from the pinned upstream
projects in ``corpus/sources.toml``. Archives are untrusted data: each is extracted
into its own directory under ``--work`` and only compiled with the generic recipe
below; no upstream build system, script or configure step is ever run.

Outputs:
  <out>/<image>.bin, <out>/<image>.ranges.json   ordinary lane (levels 0-4)
  <out>/<image>.ranges.json with randomize_ok    randomized lane (exporter sidecar)
  <work>/build/...                                objects, unstripped ELF, linker map, logs
  <work>/results/<image>.json                     per-image build record
  corpus/SOURCES.md                               rendered from manifest + results
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import glob
import hashlib
import json
import os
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

from harness.corpus.elf import (  # noqa: E402
    PROJECT,
    TOOLCHAIN,
    ingest_elf,
    objdump_instruction_offsets,
    sidecar,
)
from harness.scrambler import analyze_image, load_code_map  # noqa: E402

DEFAULT_PREFIX = ".tools/xpack-riscv-none-elf-gcc-15.2.0-1/bin/riscv-none-elf-"
EXPORTER = REPO / "tests/harness/scrambler/fixtures/export_sidecar.py"
ISAS = {"rv32imc": ["-march=rv32imc", "-mabi=ilp32"], "rv32i": ["-march=rv32i", "-mabi=ilp32"]}
OPTS = ("O0", "O1", "O2", "O3", "Os")
CFLAGS = ["-mno-relax", "-fno-pic", "-fno-pie", "-msmall-data-limit=0",
          "-fno-asynchronous-unwind-tables", "-fno-unwind-tables", "-fno-stack-protector",
          "-falign-functions=2", "-falign-jumps=1", "-falign-labels=1", "-falign-loops=1"]
# -nolibc lane only: without section anchors every data reference is relocated against
# the data symbol itself. With anchors, GCC may place a local .LANCHOR past the end of
# .bss (outside the image) and reach real data at negative offsets from it, which the
# reference exporter rejects as a nonabsolute external target.
NOLIBC_CFLAGS = ["-fno-section-anchors"]
LDFLAGS = ["--specs=nosys.specs", "-Wl,--no-relax,--emit-relocs"]
NOLIBC_LDFLAGS = ["-nostdlib", "-Wl,--no-relax,--emit-relocs"]
MAX_CARVE_FRACTION = 0.02
CUTOFF = "2022-06-01"
USER_AGENT = "corpus-build/1"


# --------------------------------------------------------------------------- manifest

def load_manifest(path: Path) -> list[dict]:
    with path.open("rb") as fh:
        projects = tomllib.load(fh)["project"]
    names = set()
    for p in projects:
        for key in ("name", "upstream", "url", "archive", "sha256", "tag", "tag_date", "license",
                    "root", "link", "program"):
            if key not in p:
                raise SystemExit(f"manifest: project {p.get('name')!r} lacks {key!r}")
        if p["name"] in names:
            raise SystemExit(f"manifest: duplicate project {p['name']}")
        names.add(p["name"])
        if str(p["tag_date"]) >= CUTOFF:
            raise SystemExit(f"manifest: {p['name']} tag date {p['tag_date']} is not before {CUTOFF}")
        if p["link"] not in ("app", "library"):
            raise SystemExit(f"manifest: {p['name']} link must be app or library")
    return projects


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


# --------------------------------------------------------------------------- build one image

def object_name(rel: str) -> str:
    return rel.replace("/", "__").rsplit(".", 1)[0] + ".o"


def run(cmd: list[str], cwd: Path, log) -> None:
    log.write("$ " + " ".join(cmd) + "\n")
    log.flush()
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.write(proc.stdout)
    if proc.returncode:
        tail = "\n".join(proc.stdout.strip().splitlines()[-6:])
        raise BuildError(f"{Path(cmd[0]).name} exited {proc.returncode}: {tail}")


class BuildError(Exception):
    pass


def compile_flags(job: dict) -> list[str]:
    flags = [*ISAS[job["isa"]], *CFLAGS]
    if job["lane"] == "nolibc":
        flags += NOLIBC_CFLAGS
    flags += [f"-{job['opt']}", f"-std={job['cstd']}"]
    flags += [f"-D{d}" for d in job["defines"]]
    flags += [f"-I{d}" for d in job["include_dirs"]]
    return flags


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


def build_image(job: dict) -> dict:
    """Compile, link and ingest one (program, isa, opt[, lane]) image; returns its record."""
    name = job["image"]
    record = {k: job[k] for k in ("image", "project", "program", "group", "isa", "opt", "lane")}
    record.update(status="failed", reason=None)
    out = Path(job["out"])
    for suffix in (".bin", ".ranges.json"):
        (out / f"{name}{suffix}").unlink(missing_ok=True)
    objdir = Path(job["objdir"])
    if objdir.exists():
        shutil.rmtree(objdir)
    objdir.mkdir(parents=True)
    root = Path(job["root"])
    gcc, objdump = job["prefix"] + "gcc", job["prefix"] + "objdump"
    cflags = compile_flags(job)
    lflags = link_flags(job)
    record["compile_flags"] = cflags
    record["link_flags"] = lflags + ["-Wl,-Map=<image>.map"]
    try:
        with (objdir / "build.log").open("w") as log:
            objects = []
            for rel in job["sources"]:
                obj = object_name(rel)
                run([gcc, *cflags, "-c", rel, "-o", str(objdir / obj)], root, log)
                objects.append(obj)
            elf, mapfile = objdir / f"{name}.elf", objdir / f"{name}.map"
            run([gcc, *ISAS[job["isa"]], f"-{job['opt']}", *objects, *lflags,
                 f"-Wl,-Map={mapfile.name}", "-o", elf.name], objdir, log)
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
        "group": job["group"], "project": job["project"], "isa": job["isa"], "opt": job["opt"],
        "randomize_ok": False,
        "provenance": {"tag": job["tag"], "flags": cflags + record["link_flags"],
                       "toolchain": job["toolchain"]},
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

def plan_jobs(projects, selected, isas, opts, args, toolchain) -> list[dict]:
    jobs = []
    for p in projects:
        if selected and p["name"] not in selected:
            continue
        archive = fetch(p, args.work)
        root = extract(p, archive, args.work)
        common = expand(root, p.get("common_sources", []))
        nolibc = expand(root, p["nolibc"]["sources"]) if "nolibc" in p else None
        for prog in p["program"]:
            sources = common + [s for s in expand(root, prog["sources"]) if s not in common]
            lanes = [("ordinary", sources)]
            if nolibc is not None:
                lanes.append(("nolibc", sources + [s for s in nolibc if s not in sources]))
            for lane, srcs in lanes:
                for isa in isas:
                    for opt in opts:
                        stem = prog["name"] if prog["name"] == p["name"] else f"{p['name']}-{prog['name']}"
                        suffix = "-nolibc" if lane == "nolibc" else ""
                        image = f"{stem}{suffix}-{isa}-{opt}"
                        jobs.append(dict(
                            image=image, project=p["name"], program=prog["name"],
                            group=f"{p['name']}/{prog['name']}", isa=isa, opt=opt, lane=lane,
                            sources=srcs, root=str(root), cstd=p.get("cstd", "gnu17"),
                            defines=p.get("defines", []), include_dirs=p.get("include_dirs", []),
                            libs=p.get("libs", []), link=p["link"],
                            allow_undefined=p.get("allow_undefined", []), tag=p["tag"],
                            objdir=str(args.work / "build" / p["name"] / prog["name"] / f"{lane}-{isa}-{opt}"),
                            out=str(args.out), prefix=args.toolchain_prefix, toolchain=toolchain,
                            weight=sum((root / s).stat().st_size for s in srcs)))
    jobs.sort(key=lambda j: -j["weight"])  # big compiles first
    return jobs


def toolchain_version(prefix: str) -> str:
    out = subprocess.run([prefix + "gcc", "--version"], capture_output=True, text=True, check=True).stdout
    return out.splitlines()[0].strip()


# --------------------------------------------------------------------------- render

def human(n: int) -> str:
    return f"{n:,}"


def render(projects: list[dict], results_dir: Path, path: Path) -> None:
    records = {}
    for f in sorted(results_dir.glob("*.json")):
        r = json.loads(f.read_text())
        records[r["image"]] = r
    lines = [
        "# Corpus sources",
        "",
        "<!-- Generated by scripts/build_corpus.py from corpus/sources.toml and build results."
        " Do not edit by hand. -->",
        "",
        "Every image is compiled from pinned upstream source released before 2022-06 with the",
        "generic recipe in `scripts/build_corpus.py`; no upstream build system is run and no",
        "code written for this corpus is linked in. Startup code, C library, libgcc and the",
        "linker script come from the toolchain; their code regions are tagged `toolchain-lib`",
        "in each sidecar and are not project code. Images are rebuildable and not committed.",
        "",
        "Image layout: allocated sections are flattened by load address from the lowest one",
        "(`base_address`); gaps between sections and `.bss`/`.sbss` are materialized as zero",
        "bytes. Code ranges are the input sections inside executable sections (linker fill",
        "excluded), minus `$d` data, validated with the scrambler's `analyze_image` and",
        "cross-checked instruction by instruction against `objdump -d`. A function holding an",
        "instruction outside RV32IMC (e.g. the CSR write in the toolchain's `crt0.o` `_start`)",
        f"is carved out whole and listed under Exclusions; images whose carve-outs exceed "
        f"{MAX_CARVE_FRACTION:.0%} of",
        "candidate code are rejected.",
        "",
    ]
    ok_all = [r for r in records.values() if r["status"] == "ok"]
    if ok_all:
        toolchains = sorted({r.get("toolchain", "") for r in ok_all} - {""})
        lines += [f"Toolchain: {', '.join(toolchains) or 'unknown'}.", ""]
    lines += ["## Summary", "",
              "| Project | Images ok | Rejected/failed | Project code bytes | Randomized-lane images |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for p in projects:
        rs = [r for r in records.values() if r["project"] == p["name"]]
        ok = [r for r in rs if r["status"] == "ok"]
        lines.append(f"| {p['name']} | {len(ok)} | {len(rs) - len(ok)} | "
                     f"{human(sum(r['project_code_bytes'] for r in ok))} | "
                     f"{sum(1 for r in ok if r['randomize_ok'])} |")
    for p in projects:
        rs = sorted((r for r in records.values() if r["project"] == p["name"]), key=lambda r: r["image"])
        lines += ["", f"## {p['name']}", "",
                  f"- Upstream: <{p['upstream']}>",
                  f"- Tag: `{p['tag']}`, dated {p['tag_date']}; date source: {p.get('tag_date_source', 'n/a')}",
                  f"- License: {p['license']}; license text: `{p.get('license_file', 'n/a')}` in the archive",
                  f"- Source available: yes, <{p['url']}>",
                  f"- Download: <{p['url']}>",
                  f"- Archive sha256: `{p['sha256']}`",
                  f"- Link mode: `{p['link']}`" + (
                      f"; undefined hooks bound to 0: {', '.join(f'`{s}`' for s in p['allow_undefined'])}"
                      if p.get("allow_undefined") else ""),
                  f"- C standard: `{p.get('cstd', 'gnu17')}`",
                  f"- Defines: {', '.join(f'`{d}`' for d in p.get('defines', [])) or 'none'}",
                  f"- Include dirs: {', '.join(f'`{d}`' for d in p.get('include_dirs', [])) or 'none'}",
                  f"- Extra libraries: {', '.join(f'`-l{x}`' for x in p.get('libs', [])) or 'none'}",
                  f"- Programs (groups): {', '.join(prog['name'] for prog in p['program'])}"]
        if p.get("notes"):
            lines.append(f"- Notes: {p['notes']}")
        if "nolibc" in p:
            lines.append("- Randomized-lane attempt (`-nolibc` images): linked `-nostdlib` with upstream "
                         + ", ".join(f"`{s}`" for s in p["nolibc"]["sources"]))
        tail = ["-O<n>", f"-std={p.get('cstd', 'gnu17')}"]
        cflags = ["-march=<isa>", "-mabi=ilp32", *CFLAGS, *tail]
        lflags = link_flags(dict(p, lane="ordinary")) + ["-Wl,-Map=<image>.map"]
        lines += ["", f"Compile flags: `{' '.join(cflags)}` plus the defines and include dirs above.",
                  "", f"Link flags (after the objects): `{' '.join(lflags)}`."]
        if "nolibc" in p:
            nl = link_flags(dict(p, lane="nolibc")) + ["-Wl,-Map=<image>.map"]
            ncflags = ["-march=<isa>", "-mabi=ilp32", *CFLAGS, *NOLIBC_CFLAGS, *tail]
            lines += ["", f"`-nolibc` images: the same sources plus the files above, compiled "
                      f"`{' '.join(ncflags)}` (adds {', '.join(f'`{f}`' for f in NOLIBC_CFLAGS)}) and "
                      f"linked `{' '.join(nl)}`. "
                      "They contain only upstream project code, but the upstream dummy runtime "
                      "functions are no-op stubs, so these images are not functional programs. "
                      "Their sidecars are written by the scrambler's reference exporter "
                      "(`ad-relocations/2`) with the `corpus` key added."]
            if p["nolibc"].get("notes"):
                lines += ["", f"`-nolibc` notes: {p['nolibc']['notes']}"]
        lines.append("")
        if not rs:
            lines += ["No build results yet.", ""]
            continue
        lines += ["| Image | Group | Status | Size | Code bytes | Project code | Toolchain code | "
                  "Exclusions | Randomized lane |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |"]
        for r in rs:
            if r["status"] == "ok":
                excl = "; ".join(f"`{c['symbol'] or '?'}` in {c['object']} ({c['end'] - c['start']} B)"
                                 for c in r["carves"]) or "none"
                lines.append(f"| {r['image']} | {r['group']} | ok | {human(r['image_bytes'])} | "
                             f"{human(r['code_bytes'])} | {human(r['project_code_bytes'])} | "
                             f"{human(r['toolchain_code_bytes'])} | {excl} | "
                             f"{'yes' if r['randomize_ok'] else 'no'} |")
            else:
                reason = (r.get("reason") or "").replace("|", "\\|").replace("\n", " ")
                lines.append(f"| {r['image']} | {r['group']} | {r['status']}: {reason[:300]} | | | | | | no |")
        lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n")


# --------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=REPO / "corpus/sources.toml")
    ap.add_argument("--out", type=Path, default=REPO / "corpus/images")
    ap.add_argument("--work", type=Path, default=REPO / "corpus/_work")
    ap.add_argument("--sources-md", type=Path, default=REPO / "corpus/SOURCES.md")
    ap.add_argument("--toolchain-prefix", default=str(REPO / DEFAULT_PREFIX))
    ap.add_argument("--projects", default="", help="comma-separated project names (default: all)")
    ap.add_argument("--isa", default="rv32imc,rv32i")
    ap.add_argument("--opt", default=",".join(OPTS))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--render-only", action="store_true", help="only re-render SOURCES.md from results")
    args = ap.parse_args(argv)
    args.out, args.work = args.out.resolve(), args.work.resolve()

    projects = load_manifest(args.manifest)
    results_dir = args.work / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.render_only:
        render(projects, results_dir, args.sources_md)
        print(f"rendered {args.sources_md}")
        return 0

    selected = {s for s in args.projects.split(",") if s}
    unknown = selected - {p["name"] for p in projects}
    if unknown:
        raise SystemExit(f"unknown projects: {', '.join(sorted(unknown))}")
    isas = [s for s in args.isa.split(",") if s]
    opts = [s for s in args.opt.split(",") if s]
    if set(isas) - set(ISAS) or set(opts) - set(OPTS):
        raise SystemExit("unsupported --isa/--opt value")
    toolchain = toolchain_version(args.toolchain_prefix)
    jobs = plan_jobs(projects, selected, isas, opts, args, toolchain)
    print(f"[build] {len(jobs)} images, {args.jobs} jobs", flush=True)
    counts = {"ok": 0, "rejected": 0, "failed": 0}
    with futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(build_image, job): job for job in jobs}
        for fut in futures.as_completed(pending):
            job = pending[fut]
            try:
                record = fut.result()
            except Exception as exc:  # internal error: record, keep going
                record = {k: job[k] for k in ("image", "project", "program", "group", "isa", "opt", "lane")}
                record.update(status="failed", reason=f"internal error: {exc!r}")
            record["toolchain"] = toolchain
            (results_dir / f"{record['image']}.json").write_text(json.dumps(record, indent=1) + "\n")
            counts[record["status"]] += 1
            extra = (f"{record['code_bytes']} code B, {record['project_code_bytes']} project B"
                     if record["status"] == "ok" else record["reason"])
            print(f"[{record['status']}] {record['image']}: {extra}", flush=True)
    render(projects, results_dir, args.sources_md)
    print(f"[done] ok={counts['ok']} rejected={counts['rejected']} failed={counts['failed']}; "
          f"rendered {args.sources_md}")
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
