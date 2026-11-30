"""Command line of the corpus builder (scripts/build_corpus.py); exit statuses are in the package docstring."""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import sys
from pathlib import Path

from . import OVERVIEW
from .common import InputError, ISAS, OPTS, ROOT
from .image import RECORD_KEYS, build_image
from .jobs import plan_jobs, toolchain_version
from .manifest import load_manifest
from .profiles import load_profiles, resolve_profiles, select_profiles
from .render import render

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_IMAGES_FAILED = 4


def main(argv=None) -> int:
    try:
        return build(argv)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=OVERVIEW, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "corpus/sources.toml")
    ap.add_argument("--out", type=Path, default=ROOT / "build_corpus/images")
    ap.add_argument("--sources", type=Path, default=ROOT / "corpus/_sources",
                    help="downloaded archives (downloads/) and extracted sources (src/)")
    ap.add_argument("--work", type=Path, default=ROOT / "build_corpus/_work",
                    help="build trees (build/) and per-image build records (results/)")
    ap.add_argument("--sources-md", type=Path, default=ROOT / "corpus/SOURCES.md",
                    help="provenance markdown; images.sha256 is written beside it")
    ap.add_argument("--profiles-file", type=Path, default=ROOT / "corpus/profiles.toml")
    ap.add_argument("--toolchain-prefix", default=None,
                    help="GNU toolchain prefix for linking, objdump and gcc profiles "
                         "(default: [toolchain] prefix in the profiles file)")
    ap.add_argument("--projects", default="", help="comma-separated project names (default: all)")
    ap.add_argument("--profiles", default="", help="comma-separated profile names (default: all)")
    ap.add_argument("--isa", default="rv32imc,rv32i")
    ap.add_argument("--opt", default="", help="comma-separated levels, filtering each profile's opts "
                                              "(default: all of them)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--render-only", action="store_true",
                    help="only re-render SOURCES.md and images.sha256 from build records")
    return ap


def build(argv=None) -> int:
    args = _parser().parse_args(argv)
    args.out, args.work, args.sources = args.out.resolve(), args.work.resolve(), args.sources.resolve()
    projects = load_manifest(args.manifest)
    loaded = load_profiles(args.profiles_file)
    results_dir = args.work / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.render_only:
        render(projects, results_dir, args.sources_md, loaded["profiles"])
        print(f"rendered {args.sources_md}")
        return EXIT_OK
    selected = {s for s in args.projects.split(",") if s}
    unknown = selected - {p["name"] for p in projects}
    if unknown:
        raise InputError(f"unknown projects: {', '.join(sorted(unknown))}")
    args.toolchain_prefix, profiles = resolve_profiles(loaded, args.toolchain_prefix)
    profiles = select_profiles(profiles, args.profiles)
    isas = [s for s in args.isa.split(",") if s]
    opts = {s for s in args.opt.split(",") if s} or None
    if set(isas) - set(ISAS) or (opts or set()) - set(OPTS):
        raise InputError("unsupported --isa/--opt value")
    toolchain = toolchain_version(args.toolchain_prefix + "gcc")
    for prof in profiles:
        prof["version"] = toolchain_version(prof["cc"])
        print(f"[profile] {prof['name']}: {prof['version']}", flush=True)
    jobs = plan_jobs(projects, selected, isas, opts, profiles, args, toolchain)
    if not jobs:
        raise InputError("no images selected")
    counts = _run_jobs(jobs, args.jobs, results_dir, toolchain)
    render(projects, results_dir, args.sources_md, loaded["profiles"])
    print(f"[done] ok={counts['ok']} rejected={counts['rejected']} failed={counts['failed']}; "
          f"rendered {args.sources_md}")
    return EXIT_OK if counts["failed"] == 0 else EXIT_IMAGES_FAILED


def _run_jobs(jobs: list[dict], workers: int, results_dir: Path, toolchain: str) -> dict[str, int]:
    """Build every job in a process pool, writing each build record as it finishes."""
    print(f"[build] {len(jobs)} images, {workers} jobs", flush=True)
    counts = {"ok": 0, "rejected": 0, "failed": 0}
    with futures.ProcessPoolExecutor(max_workers=workers) as pool:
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
    return counts
