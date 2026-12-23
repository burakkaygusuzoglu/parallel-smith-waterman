#!/bin/bash
# Reproduces every number of the report. Raw output goes to logs/, plots to plots/.
#   ./run_all.sh            everything
#   ./run_all.sh omp mpi    only some parts: hw test omp mpi cuda hybrid profile plots
# Settings: ID (personal ID, default 1007418), N (table size, N = M), RUNS (repetitions, median is used)
cd "$(dirname "$0")"
[ -f env.sh ] && source env.sh
ID=${ID:-1007418}; N=${N:-100000}; RUNS=${RUNS:-5}
CORES=$(nproc)
PHYS=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)
[ "$PHYS" -ge 1 ] || PHYS=$CORES
# Waiting threads sleep after a short spin. Without this, the anti-diagonal version becomes very
# slow when it uses all cores and the system needs one of them (about 200,000 barriers).
export GOMP_SPINCOUNT=${GOMP_SPINCOUNT:-10000}
MPI="mpirun --bind-to none --oversubscribe -np"
mkdir -p logs plots

powers() { local p=1; while [ $p -lt $1 ]; do echo $p; p=$((p*2)); done; echo $1; }  # 1 2 4 .. $1
P2=1; while [ $((P2*2)) -le $PHYS ]; do P2=$((P2*2)); done                          # power of 2 <= cores

# run LOG "key=value ..." command...   repeats the command and logs one line per run
run() {
    local log=logs/$1.log tag=$2; shift 2
    for ((k = 1; k <= RUNS; k++)); do
        local out; out=$("$@" 2>/dev/null | grep '^best=')
        [ -n "$out" ] || { echo "FAILED: $*"; exit 1; }
        echo "$tag run=$k $out" | tee -a $log
    done
}
# fastest LOG KEY   value of KEY with the smallest median time
fastest() {
    python3 scripts/analyze.py --fastest logs/$1.log $2
}
start() { echo; echo "===== $1"; }

hw() {
    start "hardware"
    { date; uname -a; lscpu; echo "physical_cores=$PHYS logical_cores=$CORES"; free -h
      gcc --version | head -1; ompi_info --version | head -1; grep '^CFLAGS\|^NVFLAGS' Makefile
      command -v nvcc && nvcc --version | tail -2
      command -v nvidia-smi && nvidia-smi && nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem --format=csv
    } > logs/hardware.log 2>&1
    grep -E "Model name|physical_cores" logs/hardware.log
}
tests() { start "correctness"; tests/run_tests.sh 20 | tee logs/tests.log; [ ${PIPESTATUS[0]} -eq 0 ] || exit 1; }

seq_base() {
    rm -f logs/seq.log
    run seq "N=$N M=$N ID=$ID" bin/sw_seq $N $N $ID
    : > logs/memory.log
    mem() { local name=$1; shift; echo "$name $(/usr/bin/time -v "$@" 2>&1 | grep Maximum)" | tee -a logs/memory.log; }
    mem seq bin/sw_seq $N $N $ID
    export OMP_NUM_THREADS=8
    mem omp_diag bin/sw_omp_diag $N $N $ID
    mem omp_tiled bin/sw_omp_tiled $N $N $ID
    unset OMP_NUM_THREADS
    $MPI $P2 /usr/bin/time -f "mpi P=$P2 per rank: %M kbytes" bin/sw_mpi $N $N $ID 2>&1 | grep per | tee -a logs/memory.log
}
omp() {
    start "Part A: sequential and OpenMP"; seq_base
    rm -f logs/omp_*.log
    for T in 64 128 256 512 1024 2048 4096; do
        OMP_NUM_THREADS=$CORES run omp_tilesize "T=$T threads=$CORES" bin/sw_omp_tiled $N $N $ID $T
    done
    local T; T=$(fastest omp_tilesize T); echo "using T=$T"
    for t in $(powers $CORES); do
        OMP_NUM_THREADS=$t run omp_diag  "threads=$t" bin/sw_omp_diag $N $N $ID
        OMP_NUM_THREADS=$t run omp_tiled "threads=$t T=$T" bin/sw_omp_tiled $N $N $ID $T
    done
}
mpi() {
    start "Part B: MPI"
    [ -f logs/seq.log ] || seq_base
    rm -f logs/pingpong.log logs/mpi_*.log
    for ((k = 1; k <= RUNS; k++)); do $MPI 2 bin/pingpong | sed "s/$/ run=$k/" >> logs/pingpong.log; done
    for B in 4 16 32 64 128 256 512 1024 4096 16384; do
        run mpi_blocksize "P=$P2 Bh=$B" $MPI $P2 bin/sw_mpi $N $N $ID $B
    done
    local B; B=$(fastest mpi_blocksize Bh); echo "using Bh=$B"
    for P in $(powers $PHYS); do
        run mpi_strong "P=$P Bh=$B" $MPI $P bin/sw_mpi $N $N $ID $B
        run mpi_weak "P=$P Bh=$B M=$((N / PHYS * P))" $MPI $P bin/sw_mpi $N $((N / PHYS * P)) $ID $B
    done
}
cuda() {
    start "Part C: CUDA"
    [ -x bin/sw_cuda_opt ] || { echo "CUDA versions are not built, skipped"; return; }
    [ -f logs/seq.log ] || seq_base
    rm -f logs/cuda_*.log
    run cuda_naive "version=naive" bin/sw_cuda_naive $N $N $ID
    for T in 32 64 128 256 512 1024; do run cuda_tiled "T=$T" bin/sw_cuda_tiled $N $N $ID $T; done
    for t in 32 64 128 256; do for W in 256 512 1024 2048; do
        run cuda_opt "tile=${t}x$W threads=$t W=$W" bin/sw_cuda_opt $N $N $ID $t $W
    done; done
    for v in naive tiled opt; do
        echo "$v $(bin/sw_cuda_$v $N $N $ID 2>&1 >/dev/null | grep gpu_bytes)" >> logs/cuda_memory.log
    done
}
hybrid() {
    start "Part D2: MPI + OpenMP, $P2 cores in every configuration"
    rm -f logs/hybrid*.log
    [ -f logs/mpi_blocksize.log ] || mpi
    local best=4096x512
    if [ $P2 -ge 4 ]; then
        for B in 2048 4096 8192 16384; do for T in 256 512 1024; do
            OMP_NUM_THREADS=$((P2/2)) run hybrid_tune "BhT=${B}x$T Bh=$B T=$T P=2 threads=$((P2/2))" \
                $MPI 2 bin/sw_hybrid $N $N $ID $B $T
        done; done
        best=$(fastest hybrid_tune BhT)
    fi
    local B=${best%x*} T=${best#*x}
    run hybrid "config=${P2}x1 mode=pure_MPI" $MPI $P2 bin/sw_mpi $N $N $ID $(fastest mpi_blocksize Bh)
    for ((P = P2/2; P >= 1; P /= 2)); do
        OMP_NUM_THREADS=$((P2/P)) run hybrid "config=${P}x$((P2/P)) mode=barriers Bh=$B T=$T" \
            $MPI $P bin/sw_hybrid $N $N $ID $B $T barriers
        OMP_NUM_THREADS=$((P2/P)) run hybrid "config=${P}x$((P2/P)) mode=tasks Bh=$B T=$T" \
            $MPI $P bin/sw_hybrid $N $N $ID $B $T
    done
}
profile() {   # one kernel from the middle of each run, where the diagonals are longest
    start "Profiling with Nsight Compute"
    command -v ncu >/dev/null || { echo "Nsight Compute (ncu) not found, skipped"; return; }
    local t=$(fastest cuda_opt tile) T=$(fastest cuda_tiled T)
    ncu --kernel-name tile_diagonal --launch-skip $((N / ${t#*x} / 2 + N / ${t%x*} / 16)) --launch-count 1 --set full \
        bin/sw_cuda_opt $N $N $ID ${t%x*} ${t#*x} > logs/ncu_opt.log 2>&1
    ncu --kernel-name tile_diagonal --launch-skip $((N / T)) --launch-count 1 --set full \
        bin/sw_cuda_tiled $N $N $ID $T > logs/ncu_tiled.log 2>&1
    ncu --kernel-name diagonal --launch-skip $N --launch-count 1 --set full \
        bin/sw_cuda_naive $N $N $ID > logs/ncu_naive.log 2>&1
    if grep -q NVGPUCTRPERM logs/ncu_opt.log; then echo "PROFILE FAILED: no permission for GPU counters"
    else grep -hE "Duration|SM Active|Memory Throughput|Max Bandwidth" logs/ncu_opt.log; echo "PROFILE OK"; fi
}
plots() { start "Plots"; python3 scripts/analyze.py; }

make || exit 1
if command -v nvcc >/dev/null; then make cuda || exit 1; fi
[ $# -gt 0 ] || set -- hw test omp mpi cuda hybrid profile plots
for part in "$@"; do
    case $part in test) tests;; hw|omp|mpi|cuda|hybrid|profile|plots) $part;; *) echo "unknown part $part"; exit 1;; esac
done
