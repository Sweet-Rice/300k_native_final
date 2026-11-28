"""Writes sources.toml beside this file: the 300k pretraining-tier additions part of the corpus manifest
(merged into corpus/sources.toml). Rerunnable; copy changes into corpus/sources.toml by hand."""
from pathlib import Path

LLVM = dict(
    upstream="https://github.com/llvm/llvm-test-suite",
    url="https://github.com/llvm/llvm-test-suite/archive/refs/tags/llvmorg-14.0.4.tar.gz",
    archive="llvm-test-suite-llvmorg-14.0.4.tar.gz",
    sha256="c26f25ea6e7a93b6fb72f2621c88d4c53352f9d6eb228588866e01360772465a",
    tag="llvmorg-14.0.4", tag_date="2022-01-31",
    tag_date_source="annotated tag object ff6b7793e3c74862762034f99f6cb76a1758fa62 (tagger date 2022-05-25T03:16:30Z) pointing at commit d52a93a891cde7a76aca63f7a201c5a5fe459f41 (committer date 2022-01-31T23:38:59Z), GitHub API; same archive and sha256 as llvm-test-suite in native_final/datagen/corpus/sources.toml",
    license="Apache-2.0 WITH LLVM-exception (root LICENSE.TXT); per-directory terms in notes",
    license_file="LICENSE.TXT", root="llvm-test-suite-llvmorg-14.0.4", link="app", libs=["m"],
    tier="pretraining",
)
MS = "MultiSource/"
B = MS + "Benchmarks/"
A = MS + "Applications/"

def prog(name, d, defines=(), related=(), inc=(), sources=None, exclude=()):
    p = dict(name=name, sources=sources or [f"{d}/*.c"])
    if defines: p["defines"] = list(defines)
    if inc: p["include_dirs"] = list(inc)
    if related: p["related"] = list(related)
    if exclude: p["exclude"] = list(exclude)
    return p

tsvc = [prog("tsvc-" + k.lower(), B + "TSVC/" + k, related=["tsvc"]) for k in
        [f"{c}-{t}" for c in ["ControlFlow", "ControlLoops", "CrossingThresholds", "Equivalencing", "Expansion",
                              "GlobalDataFlow", "IndirectAddressing", "InductionVariable", "LinearDependence",
                              "LoopRerolling", "LoopRestructuring", "NodeSplitting", "Packing", "Recurrences",
                              "Reductions", "Searching", "StatementReordering", "Symbolics"] for t in ("dbl", "flt")]]
c99 = dict(LLVM, name="llvm-ms", cstd="gnu99", allow_undefined=["posix_memalign"],
    summary="C99 MultiSource programs from LLVM's test suite not in the earlier corpora (DOE proxy apps, ASC, TSVC, Rodinia, mafft, NPB dc)",
    notes="Pretraining additions for the 300k corpus. Built from the sources and defines each directory's CMakeLists.txt lists (read as data). Licences: DOE-ProxyApps-C per app (CoMD BSD-3 LICENSE.md; Pathfinder LGPL-3 COPYING.LESSER; RSBench, XSBench, SimpleMOC MIT-style LICENSE; miniGMG LBNL BSD), ASC_Sequoia (LLNL notices in sources), ASCI_Purple SMG2000 (LLNL COPYRIGHT/COPYING notice, LGPL-2.1), TSVC (TSVC/LICENSE.TXT), Rodinia (Rodinia/LICENSE: Univ. of Virginia BSD-style), mafft (BSD notice in sources), NPB-serial dc (NASA Open Source Agreement 1.3, NPB-serial/LICENSE). Left out: miniAMR and IRSmk (need -fcommon), sphot (Fortran), NPB is (too large, as before).",
    program=[
        prog("doe-comd", B + "DOE-ProxyApps-C/CoMD", defines=["DOUBLE"]),
        prog("doe-pathfinder", B + "DOE-ProxyApps-C/Pathfinder"),
        prog("doe-rsbench", B + "DOE-ProxyApps-C/RSBench"),
        prog("doe-simplemoc", B + "DOE-ProxyApps-C/SimpleMOC"),
        prog("doe-xsbench", B + "DOE-ProxyApps-C/XSBench", defines=["VERIFICATION"]),
        prog("doe-minigmg", B + "DOE-ProxyApps-C/miniGMG", defines=["__PRINT_NORM"]),
        prog("asc-amgmk", B + "ASC_Sequoia/AMGmk"),
        prog("asc-crystalmk", B + "ASC_Sequoia/CrystalMk"),
        prog("asci-smg2000", B + "ASCI_Purple/SMG2000", defines=["_POSIX_SOURCE", "HYPRE_TIMING", "HYPRE_SEQUENTIAL"], inc=[B + "ASCI_Purple/SMG2000"]),
        prog("mafft", B + "mafft", defines=["LLVM"]),
        prog("npb-dc", B + "NPB-serial/dc", defines=["SMALL_PROBLEM_SIZE"]),
        prog("rodinia-backprop", B + "Rodinia/backprop", sources=[B + "Rodinia/backprop/*.c", B + "Rodinia/Common/glibc_compat_rand.c"], inc=[B + "Rodinia/Common"], related=["rodinia-backprop"]),
        prog("rodinia-hotspot", B + "Rodinia/hotspot", sources=[B + "Rodinia/hotspot/*.c", B + "Rodinia/Common/glibc_compat_rand.c"], inc=[B + "Rodinia/Common"]),
        prog("rodinia-pathfinder", B + "Rodinia/pathfinder", sources=[B + "Rodinia/pathfinder/*.c", B + "Rodinia/Common/glibc_compat_rand.c"], inc=[B + "Rodinia/Common"]),
        prog("rodinia-srad", B + "Rodinia/srad", sources=[B + "Rodinia/srad/*.c", B + "Rodinia/Common/glibc_compat_rand.c"], inc=[B + "Rodinia/Common"], defines=["FMA_DISABLED=1"]),
    ] + tsvc)

typeset_defs = ["OS_UNIX=1", "OS_DOS=0", "OS_MAC=0", "DB_FIX=0", "USE_STAT=1", "SAFE_DFT=0", "COLLATE=1",
    'LIB_DIR="lout.lib"', 'FONT_DIR="font"', 'MAPS_DIR="maps"', 'INCL_DIR="include"', 'DATA_DIR="data"',
    'HYPH_DIR="hyph"', 'LOCALE_DIR="locale"', "CHAR_IN=1", "CHAR_OUT=0", "LOCALE_ON=1", "ASSERT_ON=1", "DEBUG_ON=0", "PDF_COMPRESSION=0"]
g89 = dict(LLVM, name="llvm-ms-gnu89", cstd="gnu89", allow_undefined=["getrusage", "re_comp", "re_exec"],
    summary="Older MultiSource programs from LLVM's test suite not in the earlier corpora (MiBench, MediaBench, small applications)",
    notes="Pretraining additions for the 300k corpus; K&R-era code, gnu89. Licences: MiBench per directory LICENSE files (mostly GPL or the original authors' notices); mediabench per directory LICENSE.TXT; Applications per directory LICENSE.TXT/COPYRIGHT (siod, spiff, sgefa, SIBsim4, viterbi, aha, lemon public domain). MiBench network-patricia left out (needs <err.h>, which newlib lacks). Left out as copies of programs already in the corpus or untagged relatives of them: MiBench basicmath, bitcount, sha, FFT, network-dijkstra (copy of held-out tacle-bench/dijkstra), mediabench g721 (tacle g723_enc) and mpeg2 (tacle mpeg2), Applications/JM (tacle h264_dec), lua and sqlite3 (purposeful projects), ClamAV (bundles bzip2 and zlib). Left out as generated or needing flags the manifest cannot express: Burg (y.tab.c), treecc (skels.c), obsequi (cppflags.h), MiBench blowfish (bf_locl.h generated), d (generated grammar tables), SPASS and oggenc (-fno-strict-aliasing), ALAC (C++ main), Fhourstones (older copy of Fhourstones-3.1).",
    program=[
        prog("mibench-susan", B + "MiBench/automotive-susan"),
        prog("mibench-jpeg", B + "MiBench/consumer-jpeg", related=["ijg-jpeg"]),
        prog("mibench-lame", B + "MiBench/consumer-lame", defines=["HAVEMPGLIB", "LAMEPARSE", "NDEBUG", "__NO_MATH_INLINES", "LAMESNDFILE"]),
        prog("mibench-typeset", B + "MiBench/consumer-typeset", defines=typeset_defs),
        # patricia: needs <err.h> (newlib lacks it)
        prog("mibench-ispell", B + "MiBench/office-ispell", defines=["const="]),
        prog("mibench-stringsearch", B + "MiBench/office-stringsearch"),
        prog("mibench-rijndael", B + "MiBench/security-rijndael", related=["aes", "gladman-aes"]),
        prog("mibench-crc32", B + "MiBench/telecomm-CRC32", related=["crc"]),
        prog("mibench-adpcm", B + "MiBench/telecomm-adpcm", related=["adpcm"]),
        prog("mibench-gsm", B + "MiBench/telecomm-gsm", related=["gsm"], defines=["SASR", "STUPID_COMPILER", "NeedFunctionPrototypes=1"]),
        prog("mediabench-rawcaudio", B + "mediabench/adpcm/rawcaudio", related=["adpcm"]),
        prog("mediabench-rawdaudio", B + "mediabench/adpcm/rawdaudio", related=["adpcm"]),
        prog("mediabench-toast", B + "mediabench/gsm/toast", related=["gsm"], defines=["SASR", "STUPID_COMPILER", "NeedFunctionPrototypes=1"]),
        prog("mediabench-cjpeg", B + "mediabench/jpeg/jpeg-6a", related=["ijg-jpeg"]),
        prog("sibsim4", A + "SIBsim4"),
        prog("aha", A + "aha"),
        prog("lemon", A + "lemon"),
        prog("sgefa", A + "sgefa", defines=["SCALE=40"]),
        prog("siod", A + "siod", defines=["__USE_MISC", "__USE_GNU", "__USE_SVID", "__USE_XOPEN_EXTENDED", "__USE_XOPEN", "unix"]),
        prog("spiff", A + "spiff"),
        prog("viterbi", A + "viterbi", inc=[A + "viterbi"], defines=['PROJ_SRC_DIR="."']),
    ])

MSUITE = "6236e593012cb86b0d2f08d9fb9ba0411ff989b4"
ms_k = [("aes", "aes/aes", ["aes"]), ("backprop", "backprop/backprop", ["rodinia-backprop"]), ("bfs-bulk", "bfs/bulk", []),
        ("bfs-queue", "bfs/queue", []), ("fft-strided", "fft/strided", []), ("fft-transpose", "fft/transpose", []),
        ("gemm-blocked", "gemm/blocked", []), ("gemm-ncubed", "gemm/ncubed", []), ("kmp", "kmp/kmp", []),
        ("md-grid", "md/grid", []), ("md-knn", "md/knn", []), ("nw", "nw/nw", []), ("sort-merge", "sort/merge", []),
        ("sort-radix", "sort/radix", []), ("spmv-crs", "spmv/crs", []), ("spmv-ellpack", "spmv/ellpack", []),
        ("stencil2d", "stencil/stencil2d", []), ("stencil3d", "stencil/stencil3d", []), ("viterbi", "viterbi/viterbi", [])]
machsuite = dict(name="machsuite", summary="Accelerator-design benchmark kernels (MachSuite)",
    upstream="https://github.com/breagen/MachSuite",
    url=f"https://github.com/breagen/MachSuite/archive/{MSUITE}.tar.gz", archive=f"MachSuite-{MSUITE}.tar.gz",
    sha256="cad4601097d3bb64465ed30b8c2907b75f7840cbfadae61e070c4fcba4169cfa", tag=MSUITE, tag_date="2016-10-04",
    tag_date_source=f"commit {MSUITE} (committer date 2016-10-04T17:43:42Z, head of master; no release tags), GitHub API",
    license="BSD-3-Clause (MachSuite LICENSE; aes ISC, backprop Univ. of Virginia BSD-3, fft/transpose UT-Battelle)",
    license_file="LICENSE", root=f"MachSuite-{MSUITE}", cstd="gnu99", include_dirs=["common"], libs=["m"], link="app",
    common_sources=["common/harness.c", "common/support.c"], tier="pretraining",
    notes="Each kernel is kernel.c + local_support.c + upstream common/harness.c and common/support.c (main reads input.data through newlib's nosys stubs). generate.c (input-data generators) and *_test.c are left out.",
    program=[dict(name=n, sources=[f"{d}/{d.split('/')[0]}.c", f"{d}/local_support.c"], include_dirs=[d], **({"related": r} if r else {})) for n, d, r in ms_k])

CT = "a7136ec8b58b6f14660fffe67ffffd63d24a53a8"
mad_src = ['audio.c', 'audio_aiff.c', 'audio_cdda.c', 'audio_esd.c', 'audio_null.c', 'audio_oss.c', 'audio_raw.c', 'audio_snd.c', 'audio_wave.c', 'bit.c', 'compat.c', 'crc.c', 'debug.c', 'decoder.c', 'equalizer.c', 'field.c', 'file.c', 'filter.c', 'fixed.c', 'frame.c', 'frame2.c', 'frametype.c', 'genre.c', 'huffman.c', 'latin1.c', 'layer12.c', 'layer3.c', 'madplay.c', 'parse.c', 'player.c', 'render.c', 'resample.c', 'stream.c', 'synth.c', 'tag.c', 'timer.c', 'ucs4.c', 'utf16.c', 'utf8.c', 'util.c', 'version.c', 'version3.c', 'getopt.c', 'getopt1.c', 'xing.c', 'zutil.c', 'deflate.c', 'compress.c', 'trees.c', 'crc32.c', 'uncompr.c', 'adler32.c', 'inflate.c', 'inffast.c', 'inftrees.c']
pgp_src = ['armor.c', 'charset.c', 'config.c', 'crypto.c', 'fileio.c', 'genprime.c', 'getopt.c', 'gettime.c', 'idea.c', 'keyadd.c', 'keymaint.c', 'keymgmt.c', 'language.c', 'md5.c', 'mdfile.c', 'more.c', 'mpiio.c', 'mpilib.c', 'mpw32asm.c', 'noise.c', 'passwd.c', 'pgp.c', 'random.c', 'randpool.c', 'rsagen.c', 'rsaglue1.c', 'sleep.c', 'system.c', 'zbits.c', 'zdeflate.c', 'zfile_io.c', 'zglobals.c', 'zinflate.c', 'zip.c', 'zipup.c', 'ztrees.c', 'zunzip.c']
ctuning = dict(name="cbench", summary="cBench PGP 2.x from the cTuning collection",
    upstream="https://github.com/ctuning/ctuning-programs",
    url=f"https://github.com/ctuning/ctuning-programs/archive/{CT}.tar.gz", archive=f"ctuning-programs-{CT}.tar.gz",
    sha256="1bde1b80877d89512f8d113a46af24c21519edeacbacafcb184ce1373b76de3d", tag=CT, tag_date="2021-09-21",
    tag_date_source=f"commit {CT} (committer date 2021-09-21T08:05:20Z, last commit before 2022-06), GitHub API",
    license="per program LICENSE (madplay/libmad GPL-2.0-or-later with bundled zlib licence; PGP 2.x MIT/RSAREF-era notice)",
    license_file="README.md", root=f"ctuning-programs-{CT}", cstd="gnu89", libs=["m"], link="app",
    allow_undefined=[], tier="pretraining",
    notes="Sources are each program's .cm/meta.json source_files (read as data) with its build_compiler_vars minus XOPENME (the cTuning timing hook). Only programs not already in the corpus: no bzip2, jpeg, dijkstra, sha, adpcm, gsm, rijndael, qsort, bitcount, susan, crc32, patricia, stringsearch, blowfish copies. libtiff programs (tiff2bw, tiff2dither, tiff2median, tiff2rgba) left out: tif_fax3sm.c is generated by mkg3states. consumer-mad left out: its shipped configure-generated config.h targets the host and conflicts with newlib (read() prototype); fails to compile.",
    program=[
        dict(name="pgp", sources=[f"program/cbench-security-pgp/{s}" for s in pgp_src], include_dirs=["program/cbench-security-pgp"],
             defines=["PORTABLE"], related=["md5", "infozip"]),
    ])

def val(v):
    if isinstance(v, list): return "[" + ", ".join(val(x) for x in v) + "]"
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'

out = ["# 300k corpus, pretraining-tier additions. Same format and rules as",
       "# native_final/datagen/corpus/sources.toml (see its header). Generated by gen/make_manifest.py.",
       "# New related tags: tsvc, rodinia-backprop, infozip (existing infozip-zip/unzip projects carry no tag yet",
       "# and would need it). Reused: aes, gladman-aes, ijg-jpeg, crc, adpcm, gsm, md5, zlib.", "", "# === pretraining tier", ""]
for p in (c99, g89, machsuite, ctuning):
    out.append("[[project]]")
    for k, v in p.items():
        if k != "program": out.append(f"{k} = {val(v)}")
    out.append("")
    for pr in p["program"]:
        out.append("[[project.program]]")
        for k, v in pr.items(): out.append(f"{k} = {val(v)}")
    out.append("")
Path(__file__).resolve().parent.joinpath("sources.toml").write_text("\n".join(out))
print(sum(len(p["program"]) for p in (c99, g89, machsuite, ctuning)), "programs")
