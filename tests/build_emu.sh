#!/bin/bash
# Build CPU-emulated versions of the kernels: name<<<grid, block>>>(args) -> emu_launch(...)
cd "$(dirname "$0")/.." && mkdir -p bin/emu
for f in src/cuda_common.h src/common.h src/sw_cuda_*.cu; do
    out=bin/emu/$(basename "${f%.cu}"); [[ $f == *.cu ]] && out=$out.cpp
    perl -0pe 's/(\w+)<<<(.*?)>>>\((.*?)\);/emu_launch($2, [=]{ $1($3); });/sg' "$f" > "$out"
done
for v in naive tiled opt; do
    g++ -O2 -std=c++17 -w -Itests/emu bin/emu/sw_cuda_$v.cpp -o bin/emu/sw_cuda_$v || exit 1
done
