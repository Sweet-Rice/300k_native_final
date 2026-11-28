"""SOURCES.md and images.sha256, rendered from the manifest and the per-image build records."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .common import CUTOFF, ISAS, LDFLAGS, MAX_CARVE_FRACTION, NOLIBC_LDFLAGS, OPTS, ROOT
from .manifest import TIERS
from .profiles import PLAIN_PROFILE, TOOLCHAIN_ROOT, load_profiles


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
        profiles = load_profiles(ROOT / "corpus" / "profiles.toml")["profiles"]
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
        f"rebuild with `cd build_corpus/images && sha256sum -c ../../corpus/{sha256_name}`.",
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
