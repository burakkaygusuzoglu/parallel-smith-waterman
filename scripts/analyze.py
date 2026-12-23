#!/usr/bin/env python3
"""Reads logs/*.log, writes the plots and plots/summary.md. Every value is a median."""
import collections, math, os, re, statistics as st, sys

def read(name):
    path = name if os.path.exists(name) else f"logs/{name}.log"
    if not os.path.exists(path): return []
    return [dict(re.findall(r"(\w+)=(\S+)", line)) for line in open(path) if "run=" in line]

def medians(rows, key, value="time", num=True):
    groups = collections.defaultdict(list)
    for r in rows: groups[int(r[key]) if num else r[key]].append(float(r[value]))
    med = {k: st.median(v) for k, v in groups.items()}
    return dict(sorted(med.items())) if num else med

if len(sys.argv) > 1 and sys.argv[1] == "--fastest":
    m = medians(read(sys.argv[2]), sys.argv[3], num=False)
    print(min(m, key=m.get)); sys.exit()

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.figsize": (6.4, 4), "axes.grid": True, "grid.alpha": .3,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "font.size": 10,
    "axes.prop_cycle": plt.cycler(color=["#1f5fa8", "#c8551b", "#2e8b57", "#7a4fa3"])})
def save(name):
    plt.tight_layout(); plt.savefig(f"plots/{name}.png"); plt.close(); print("wrote plots/" + name + ".png")

out = []
def say(s=""): out.append(s); print(s)

seq = read("seq")
if not seq: sys.exit("logs/seq.log is missing, run: ./run_all.sh omp")
N, M = int(seq[0]["N"]), int(seq[0]["M"])
cells = N * M
t_seq = st.median(float(r["time"]) for r in seq)
t_c = t_seq / cells

# every run of the same size must give the same answer
ans = lambda r: (r["best"], r["i"], r["j"], r["checksum"])
bad = [n for n in ("omp_tilesize", "omp_diag", "omp_tiled", "mpi_blocksize", "mpi_strong", "cuda_naive",
       "cuda_tiled", "cuda_opt", "hybrid_tune", "hybrid") for r in read(n) if ans(r) != ans(seq[0])]
say(f"# Summary for N = {N}, M = {M}, ID = {seq[0]['ID']}\n")
say("Answer: best=%s i=%s j=%s checksum=%s\n" % ans(seq[0]))
say("Same answer in every run: " + ("**yes**" if not bad else "**NO** -> " + ", ".join(sorted(set(bad)))) + "\n")
say(f"Sequential: {t_seq:.3f} s, t_c = {t_c*1e9:.3f} ns per cell\n")
table = [("Sequential", t_seq)]

# (1) OpenMP
diag, tiled = medians(read("omp_diag"), "threads"), medians(read("omp_tiled"), "threads")
if diag and tiled:
    for m, name, mark in ((diag, "anti-diagonal", "o-"), (tiled, "tiled", "s-")):
        plt.plot(list(m), [t_seq / t for t in m.values()], mark, label=name)
        p = min(m, key=m.get); table.append((f"OpenMP {name}, {p} threads", m[p]))
    top = max(diag); plt.plot([1, top], [1, top], "--", color="gray", label="ideal")
    plt.xlabel("threads"); plt.ylabel("speedup over sequential"); plt.legend(); save("1_openmp_speedup")
ts = medians(read("omp_tilesize"), "T")
if ts:
    plt.semilogx(list(ts), [cells / t / 1e9 for t in ts.values()], "s-", base=2)
    plt.xlabel("tile size T"); plt.ylabel("GCUPS"); save("1b_openmp_tile_size")

# (2) ping-pong: fit T(n) = alpha + beta n, minimising the RELATIVE error, because the
# times cover several orders of magnitude and large n would hide alpha otherwise
pp = medians(read("pingpong"), "n", "t_oneway")
alpha = beta = None
if pp:
    n, t = np.array(list(pp), float), np.array(list(pp.values()))
    X = np.column_stack([np.ones_like(n), n]) / t[:, None]
    alpha, beta = np.linalg.lstsq(X, np.ones_like(t), rcond=None)[0]
    say(f"Ping-pong fit: alpha = {alpha*1e6:.3f} us, beta = {beta*1e9:.4f} ns/byte ({1/beta/1e9:.2f} GB/s)\n")
    plt.loglog(n, t * 1e6, "o", label="measured")
    plt.loglog(n, (alpha + beta * n) * 1e6, "-", label=r"$\alpha+\beta n$")
    plt.xlabel("message size n (bytes)"); plt.ylabel("one-way time (µs)"); plt.legend(); save("2_pingpong")

# (3) block height: T(B) = (N/B + P - 1) * (B * M/P * t_c + alpha + 4 beta (B + 1))
bs = read("mpi_blocksize")
if bs and pp:
    P, m = int(bs[0]["P"]), medians(bs, "Bh")
    model = lambda b: (lambda B: (N / B + P - 1) * (B * M / P * t_c + (alpha + 4 * beta * (B + 1) if P > 1 else 0)))(np.minimum(b, N))   # a block is never higher than N
    x = np.logspace(math.log2(min(m)), math.log2(max(m)), 200, base=2)
    plt.loglog(x, model(x), "-", label="model"); plt.loglog(list(m), list(m.values()), "o", label="measured")
    if P > 1:
        opt = math.sqrt(N * (alpha + 4 * beta) / ((P - 1) * (M / P * t_c + 4 * beta)))
        plt.axvline(opt, color="gray", ls="--", label=f"predicted optimum {opt:.0f}")
        say(f"P = {P}: predicted Bh* = {opt:.1f}, best measured Bh = {min(m, key=m.get)}\n")
    say("| Bh | measured (s) | model (s) | measured / model |\n|---|---|---|---|")
    for B, t in m.items(): say(f"| {B} | {t:.3f} | {model(B):.3f} | {t/model(B):.2f} |")
    say()
    plt.xlabel("block height Bh (rows)"); plt.ylabel("time (s)"); plt.legend(); save("3_block_height")

# (4) MPI scaling
s, w = medians(read("mpi_strong"), "P"), medians(read("mpi_weak"), "P")
if s and w:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    ax[0].plot(list(s), [t_seq / t for t in s.values()], "o-", label="measured")
    ax[0].plot([1, max(s)], [1, max(s)], "--", color="gray", label="ideal")
    ax[0].set(xlabel="ranks P", ylabel="speedup over sequential", title="Strong scaling"); ax[0].legend()
    ax[1].plot(list(w), [w[1] / t for t in w.values()], "o-"); ax[1].set_ylim(0, 1.1)
    ax[1].axhline(1, ls="--", color="gray")
    ax[1].set(xlabel="ranks P", ylabel="efficiency T(1) / T(P)", title="Weak scaling"); save("4_mpi_scaling")
    say("| P | strong time (s) | speedup | efficiency | weak time (s) | weak efficiency |\n|---|---|---|---|---|---|")
    for P in s: say(f"| {P} | {s[P]:.3f} | {t_seq/s[P]:.2f} | {t_seq/s[P]/P:.2f} | {w[P]:.3f} | {w[1]/w[P]:.2f} |")
    say()
    p = min(s, key=s.get); table.append((f"MPI, {p} ranks", s[p]))

# (5) CUDA
nv, ct = read("cuda_naive"), medians(read("cuda_tiled"), "T")
co = medians(read("cuda_opt"), "tile", num=False)
if nv and ct and co:
    g = lambda t: cells / t / 1e9
    t_nv = st.median(float(r["time"]) for r in nv)
    bT, bo = min(ct, key=ct.get), min(co, key=co.get)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    bars = ax[0].bar(["naive", "tiled", "optimized"], [g(t_nv), g(ct[bT]), g(co[bo])])
    ax[0].bar_label(bars, fmt="%.1f"); ax[0].margins(y=.12); ax[0].set(ylabel="GCUPS", title="Best of each version")
    ax[1].plot(list(ct), [g(t) for t in ct.values()], "s-"); ax[1].set_xscale("log", base=2)
    ax[1].set(xlabel="tile size T", ylabel="GCUPS", title="Tiled")
    for th in sorted({int(k.split("x")[0]) for k in co}):
        pts = sorted((int(k.split("x")[1]), t) for k, t in co.items() if k.startswith(f"{th}x"))
        ax[2].plot([a for a, _ in pts], [g(t) for _, t in pts], "o-", label=f"{th} threads")
    ax[2].set_xscale("log", base=2); ax[2].legend()
    ax[2].set(xlabel="tile width W", ylabel="GCUPS", title="Optimized"); save("5_cuda")
    table += [("CUDA naive", t_nv), (f"CUDA tiled, T = {bT}", ct[bT]), (f"CUDA optimized, {bo}", co[bo])]

hy = read("hybrid")
if hy:
    g = {(r["config"], r["mode"]): 0 for r in hy}
    for c, m in g: g[c, m] = st.median(float(r["time"]) for r in hy if (r["config"], r["mode"]) == (c, m))
    say("| ranks x threads | version | time (s) | speedup |\n|---|---|---|---|")
    for (c, m), t in g.items(): say(f"| {c} | {m} | {t:.3f} | {t_seq/t:.2f} |")
    say()
    k = min((k for k in g if k[1] != "pure_MPI"), key=g.get)
    table.append((f"Hybrid MPI+OpenMP, {k[0]}, {k[1]}", g[k]))

say("## (6) All versions\n\n| Version | Time (s) | GCUPS | Speedup |\n|---|---|---|---|")
for name, t in table: say(f"| {name} | {t:.3f} | {cells/t/1e9:.2f} | {t_seq/t:.1f} |")
open("plots/summary.md", "w").write("\n".join(out) + "\n")
if bad: sys.exit("WRONG RESULTS in: " + ", ".join(sorted(set(bad))))
