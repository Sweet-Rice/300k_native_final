#!/bin/bash
# The two pinned cross toolchains, from their official release pages, checked against
# corpus/records/tools/toolchain-sha256.txt, unpacked into toolchains/ (datagen/.tools points there).
source "$(dirname "$0")/../lib.sh"
set -euo pipefail
T=$AD_REPO/toolchains; mkdir -p "$T/downloads"; cd "$T/downloads"
curl -fL --retry 3 -O https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack/releases/download/v15.2.0-1/xpack-riscv-none-elf-gcc-15.2.0-1-linux-x64.tar.gz
curl -fL --retry 3 -O https://github.com/llvm/llvm-project/releases/download/llvmorg-19.1.1/LLVM-19.1.1-Linux-X64.tar.xz
sha256sum -c "$C/records/tools/toolchain-sha256.txt"
tar -xzf xpack-riscv-none-elf-gcc-15.2.0-1-linux-x64.tar.gz -C "$T"
tar -xJf LLVM-19.1.1-Linux-X64.tar.xz -C "$T"
ln -sfn ../toolchains "$AD_REPO/datagen/.tools"
"$T/xpack-riscv-none-elf-gcc-15.2.0-1/bin/riscv-none-elf-gcc" --version | head -1
"$T/LLVM-19.1.1-Linux-X64/bin/clang" --version | head -1
