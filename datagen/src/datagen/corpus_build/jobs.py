"""The job list: program x lane x ISA x optimisation level x profile."""
from __future__ import annotations

import subprocess

from .common import InputError
from .fetch import expand, extract, fetch, program_sources
from .image import object_name
from .profiles import PLAIN_PROFILE, image_name, related_tags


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
        archive = fetch(p, args.sources)
        root = extract(p, archive, args.sources)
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
                    raise InputError(f"{p['name']}/{prog['name']}: two sources map to one object name")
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
