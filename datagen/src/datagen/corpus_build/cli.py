"""Command line: load manifest and profiles, plan the jobs, build them in a pool, render SOURCES.md."""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

from . import __doc__ as OVERVIEW
from .image import (CUTOFF, ISAS, OPTS, PLAIN_PROFILE, RECORD_KEYS, REPO, ROOT, TIERS, InputError,
                    build_image, expand, extract, fetch, object_name, program_sources)
from .render import render


def need(ok: bool, msg: str) -> None:
    if not ok:
        raise InputError(msg)


def check(t: dict, where: str, required: str, lists: str = "", lines: str = "", other: str = "") -> None:
    """Strict table keys: ``required`` present, ``lists`` lists of strings, ``lines`` one-line strings."""
    required, lists, lines = required.split(), lists.split(), lines.split()
    unknown = sorted(set(t) - set(required + lists + lines + other.split()))
    need(not unknown, f"{where}: unknown key {unknown[:1]}")
    for k in required:
        need(k in t, f"{where} lacks {k!r}")
    for k in lists:
        need(isinstance(t.get(k, []), list) and all(isinstance(x, str) for x in t.get(k, [])),
             f"{where}: {k!r} must be a list of strings")
    for k in lines:
        need(isinstance(t.get(k, ""), str) and "\n" not in t.get(k, ""), f"{where}: {k!r} must be a one-line string")


def load_manifest(path: Path) -> list[dict]:
    with path.open("rb") as fh:
        projects = tomllib.load(fh)["project"]
    for i, p in enumerate(projects):
        where = f"manifest: project {p.get('name')!r}"
        check(p, where, "name upstream url archive sha256 tag tag_date license root link tier program",
              "include_dirs defines libs allow_undefined common_sources related", "summary license_note",
              "tag_date_source license_file cstd notes nolibc")  # summary, license_note: SOURCES.md only
        need(p["name"] not in [q["name"] for q in projects[:i]], f"duplicate {where}")
        need(str(p["tag_date"]) < CUTOFF, f"{where}: tag date {p['tag_date']} is not before {CUTOFF}")
        need(p["link"] in ("app", "library") and p["tier"] in TIERS, f"{where}: bad link or tier")
        if "nolibc" in p:
            check(p["nolibc"], f"[project.nolibc] of {where}", "sources", "sources", other="notes")
        for j, prog in enumerate(p["program"]):
            pwhere = f"program {prog.get('name', f'#{j + 1}')!r} of {where}"
            check(prog, pwhere, "name sources", "sources related defines include_dirs exclude")
            need(prog["name"] not in [q["name"] for q in p["program"][:j]], f"duplicate {pwhere}")
    return projects


def load_profiles(path: Path) -> dict:
    """corpus/profiles.toml: {"prefix": str, "profiles": [...]}, strictly validated."""
    with path.open("rb") as fh:
        doc = tomllib.load(fh)
    tc, profiles = doc.get("toolchain"), doc.get("profile")
    need(set(doc) <= {"toolchain", "profile"} and isinstance(tc, dict) and set(tc) == {"prefix"}
         and isinstance(tc["prefix"], str) and isinstance(profiles, list) and bool(profiles),
         "profiles: need exactly [toolchain] prefix = \"...\" and [[profile]] tables")
    for i, prof in enumerate(profiles):
        where = f"profiles: profile {prof.get('name', f'#{i + 1}')!r}"
        strs = "name compiler driver description"
        check(prof, where, strs + " cflags nolibc_cflags opts", "cflags nolibc_cflags opts", strs)
        name, opts = prof["name"], prof["opts"]
        need(all(prof[k] for k in strs.split()), f"{where}: empty {strs}")
        need(name[0].isalpha() and all(c.islower() or c.isdigit() or c == "-" for c in name),
             f"{where}: name must be lowercase letters, digits and '-'")
        need(name not in [q["name"] for q in profiles[:i]], f"duplicate {where}")
        need(prof["compiler"] in ("clang", "gcc"), f"{where}: compiler must be clang or gcc")
        need(bool(opts) and len(set(opts)) == len(opts) and not set(opts) - set(OPTS),
             f"{where}: opts must be distinct values from {', '.join(OPTS)}")
    return {"prefix": tc["prefix"], "profiles": profiles}


def toolchain_version(driver: str) -> str:
    out = subprocess.run([driver, "--version"], capture_output=True, text=True, check=True).stdout
    return out.splitlines()[0].strip()


def plan_jobs(projects, selected, isas, opts, profiles, args, toolchain) -> list[dict]:
    """One job per program x lane x profile x ISA x opt, biggest compiles first."""
    jobs = []
    for p in projects:
        if selected and p["name"] not in selected:
            continue
        root = extract(p, fetch(p, args.sources), args.sources)
        common = expand(root, p.get("common_sources", []))
        nolibc = expand(root, p["nolibc"]["sources"]) if "nolibc" in p else None
        for prog in p["program"]:
            own = [s for s in program_sources(root, prog) if s not in common]
            sources, roles = common + own, ["common"] * len(common) + ["program"] * len(own)
            lanes = [("ordinary", sources, roles)]
            if nolibc is not None:
                extra = [s for s in nolibc if s not in sources]
                lanes.append(("nolibc", sources + extra, roles + ["nolibc"] * len(extra)))
            for _, srcs, _ in lanes:
                need(len({object_name(s) for s in srcs}) == len(srcs),
                     f"{p['name']}/{prog['name']}: two sources map to one object name")
            stem = prog["name"] if prog["name"] == p["name"] else f"{p['name']}-{prog['name']}"
            for prof in profiles:
                suffix = "" if prof["name"] == PLAIN_PROFILE else f"-{prof['name']}"
                for lane, srcs, lane_roles in lanes:
                    for isa in isas:
                        for opt in prof["opts"]:
                            if opts is not None and opt not in opts:
                                continue
                            jobs.append(dict(
                                image=f"{stem}{'-nolibc' if lane == 'nolibc' else ''}-{isa}-{opt}{suffix}",
                                project=p["name"], program=prog["name"], group=f"{p['name']}/{prog['name']}",
                                isa=isa, opt=opt, lane=lane, profile=prof["name"], compiler=prof["compiler"],
                                cc=prof["cc"], cflags=prof["cflags"], nolibc_cflags=prof["nolibc_cflags"],
                                compiler_version=prof["version"], tier=p["tier"],
                                related=sorted(set(p.get("related", [])) | set(prog.get("related", []))),
                                program_related=sorted(set(prog.get("related", []))),
                                sources=srcs, roles=lane_roles, root=str(root), cstd=p.get("cstd", "gnu17"),
                                defines=p.get("defines", []) + prog.get("defines", []),
                                include_dirs=p.get("include_dirs", []) + prog.get("include_dirs", []),
                                libs=p.get("libs", []), link=p["link"],
                                allow_undefined=p.get("allow_undefined", []), tag=p["tag"],
                                objdir=str(args.work / "build" / p["name"] / prog["name"]
                                           / f"{lane}-{isa}-{opt}{suffix}"),
                                out=str(args.out), prefix=args.toolchain_prefix, toolchain=toolchain,
                                weight=sum((root / s).stat().st_size for s in srcs)))
    jobs.sort(key=lambda j: -j["weight"])
    return jobs


def main(argv=None) -> int:
    try:
        return build(argv)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def build(argv=None) -> int:
    ap = argparse.ArgumentParser(description=OVERVIEW, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag, default in (("--manifest", "corpus/sources.toml"), ("--profiles-file", "corpus/profiles.toml"),
                          ("--sources", "corpus/_sources"), ("--work", "build_corpus/_work"),
                          ("--out", "build_corpus/images"), ("--sources-md", "corpus/SOURCES.md")):
        ap.add_argument(flag, type=Path, default=ROOT / default)
    ap.add_argument("--toolchain-prefix", help="GNU prefix for linking, objdump and gcc profiles")
    for flag in ("--projects", "--profiles", "--opt"):
        ap.add_argument(flag, default="", help="comma-separated (default: all)")
    ap.add_argument("--isa", default="rv32imc,rv32i")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--render-only", action="store_true", help="only re-render SOURCES.md and images.sha256")
    args = ap.parse_args(argv)
    args.out, args.work, args.sources = args.out.resolve(), args.work.resolve(), args.sources.resolve()
    projects, loaded = load_manifest(args.manifest), load_profiles(args.profiles_file)
    results_dir = args.work / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.render_only:
        render(projects, results_dir, args.sources_md, loaded["profiles"])
        print(f"rendered {args.sources_md}")
        return 0
    split = lambda s: {x for x in s.split(",") if x}
    selected, wanted, opts = split(args.projects), split(args.profiles), split(args.opt) or None
    for kind, sel, known in (("projects", selected, projects), ("profiles", wanted, loaded["profiles"])):
        unknown = sel - {p["name"] for p in known}
        need(not unknown, f"unknown {kind}: {', '.join(sorted(unknown))}")
    isas = [s for s in args.isa.split(",") if s]
    need(not (set(isas) - set(ISAS) or (opts or set()) - set(OPTS)), "unsupported --isa/--opt value")
    repo_path = lambda p: p if os.path.isabs(p) else str(REPO / p)
    tp = args.toolchain_prefix  # overrides the link prefix and every gcc profile's driver
    profiles = [dict(prof, cc=(tp or repo_path(prof["driver"])) + "gcc" if prof["compiler"] == "gcc"
                     else repo_path(prof["driver"]))
                for prof in loaded["profiles"] if not wanted or prof["name"] in wanted]
    args.toolchain_prefix = tp or repo_path(loaded["prefix"])
    toolchain = toolchain_version(args.toolchain_prefix + "gcc")
    for prof in profiles:
        prof["version"] = toolchain_version(prof["cc"])
        print(f"[profile] {prof['name']}: {prof['version']}", flush=True)
    jobs = plan_jobs(projects, selected, isas, opts, profiles, args, toolchain)
    need(bool(jobs), "no images selected")
    print(f"[build] {len(jobs)} images, {args.jobs} jobs", flush=True)
    counts = {"ok": 0, "rejected": 0, "failed": 0}
    with futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(build_image, job): job for job in jobs}
        for fut in futures.as_completed(pending):
            job = pending[fut]
            try:
                record = fut.result()
            except Exception as exc:  # internal error: record it, keep going
                record = {k: job[k] for k in RECORD_KEYS}
                record.update(status="failed", reason=f"internal error: {exc!r}")
            record["toolchain"], record["compiler_version"] = toolchain, job["compiler_version"]
            (results_dir / f"{record['image']}.json").write_text(json.dumps(record, indent=1) + "\n")
            counts[record["status"]] += 1
            extra = (f"{record['code_bytes']} code B, {record['project_code_bytes']} project B"
                     if record["status"] == "ok" else record["reason"])
            print(f"[{record['status']}] {record['image']}: {extra}", flush=True)
    render(projects, results_dir, args.sources_md, loaded["profiles"])
    print(f"[done] ok={counts['ok']} rejected={counts['rejected']} failed={counts['failed']}; "
          f"rendered {args.sources_md}")
    return 0 if counts["failed"] == 0 else 4
