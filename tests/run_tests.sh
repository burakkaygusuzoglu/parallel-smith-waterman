#!/bin/bash
# Correctness tests. A test passes if best, i, j and checksum are all equal.
# usage: tests/run_tests.sh [number of random cases]     EMU=1: use the emulated kernels
cd "$(dirname "$0")/.."
CASES=${1:-40}
MPI="mpirun --oversubscribe -np"
GPU=bin; [ "$EMU" = 1 ] && GPU=bin/emu
pass=0; fail=0
core() { sed 's/ time=.*//' ; }
check() {   # expected, command...
    local want=$1; shift
    local got; got=$("$@" 2>/dev/null | core)
    if [ "$got" == "$want" ]; then pass=$((pass+1))
    else fail=$((fail+1)); echo "FAIL: $*"; echo "   want $want"; echo "   got  $got"; fi
}
all_versions() {   # expected N M ID
    local want=$1 N=$2 M=$3 ID=$4
    check "$want" bin/sw_seq $N $M $ID
    if [ -x bin/sw_omp_tiled ]; then
        check "$want" env OMP_NUM_THREADS=$((RANDOM%4+1)) bin/sw_omp_diag $N $M $ID
        check "$want" env OMP_NUM_THREADS=$((RANDOM%4+1)) bin/sw_omp_tiled $N $M $ID $((RANDOM%150+20))
    fi
    if [ -x bin/sw_mpi ]; then
        check "$want" $MPI $((RANDOM%4+1)) bin/sw_mpi $N $M $ID $((RANDOM%200+10))
    fi
    if [ -x bin/sw_hybrid ]; then
        check "$want" env OMP_NUM_THREADS=2 $MPI $((RANDOM%3+1)) bin/sw_hybrid $N $M $ID $((RANDOM%300+30)) $((RANDOM%60+15)) $([ $((RANDOM%3)) = 0 ] && echo barriers)
    fi
    if [ -x $GPU/sw_cuda_opt ]; then
        check "$want" $GPU/sw_cuda_naive $N $M $ID
        check "$want" $GPU/sw_cuda_tiled $N $M $ID $((RANDOM%120+2))
        check "$want" $GPU/sw_cuda_opt   $N $M $ID $((RANDOM%40+1)) $((RANDOM%200+1))
    fi
}
for v in bin/sw_omp_tiled bin/sw_mpi bin/sw_hybrid $GPU/sw_cuda_opt; do
    [ -x $v ] || echo "note: $v is not built, skipping it"
done

echo "== public test cases (ID 0)"
all_versions "best=4 i=3 j=5 checksum=53" 10 10 0
all_versions "best=22 i=356 j=813 checksum=1026557" 1000 1000 0
all_versions "best=24 i=1994 j=2135 checksum=6187447" 2000 3000 0
[ "$EMU" = 1 ] || all_versions "best=32 i=4969 j=18131 checksum=411094352" 20000 20000 0

echo "== small and random sizes against the full table"
for s in "1 1" "1 9" "9 1" "2 3" "1 700" "700 1"; do
    for id in 0 3 5; do all_versions "$(bin/full_table $s $id | core)" $s $id; done
done
for ((c = 0; c < CASES; c++)); do
    N=$((RANDOM%900+1)); M=$((RANDOM%900+1)); ID=$((RANDOM%40))
    all_versions "$(bin/full_table $N $M $ID | core)" $N $M $ID
done
echo "passed $pass, failed $fail"
[ $fail -eq 0 ]
